// Aurora Vulkan ICD -- a Vulkan 1.3 compute + headless graphics driver for
// the AISA RefBackend.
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
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "aurora/rasterizer.hpp"
#include "aurora/trace.hpp"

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

// Core vkCmdDrawIndirect/vkCmdDrawIndexedIndirect and the bounded
// VK_KHR_draw_indirect_count entry points execute one draw at a time through
// the same path as vkCmdDraw.  The limit is reported as
// VkPhysicalDeviceLimits::maxDrawIndirectCount; a command above it is
// rejected at record time rather than looping for an unbounded time.
constexpr uint32_t kMaxDrawIndirectCount = 64;
// G6.10 instancing bounds. These are real backend limits (the vertex output
// staging is one contiguous block per instance) and are documented in
// docs/vulkan-rtl-backend.md before any draw is accepted.
constexpr uint32_t kMaxInstanceCount = 64;
constexpr uint32_t kMaxVertexAttribDivisor = 32;
constexpr uint32_t kMaxInstancedVertexRecords = 1u << 20;

// AURORA_VK_BACKEND selects how dispatches execute: unset or "ref" uses the
// host AISA interpreter, "sim" uses the Verilator RTL model through
// `aurora_sim`.  Any other value fails device creation loudly.
const char* backend_env() { return std::getenv("AURORA_VK_BACKEND"); }

// Every shader goes through the LLVM pipeline (SPIR-V -> LLVM IR -> opt ->
// AISA).  A missing LLVM toolchain is a loud compile failure, never a silent
// fallback.
aurora::CompileResult compile_shader(const uint8_t* data, size_t size,
                                     const aurora::CompileOptions& options) {
    aurora::CompileResult r = aurora::compile_spirv(data, size, options);
    if (!r.ok && r.error.find("LLVM `opt` was not found") != std::string::npos)
        ICD_ERROR("shader compiler: %s", r.error.c_str());
    return r;
}

bool sim_backend_requested() {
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
    // Original buffer byte size and descriptor offset, kept so a non-zero
    // dynamic offset can be bounds-checked at submit time (offset +
    // dynamicOffset + range <= buffer size).
    uint64_t buffer_size = 0;
    uint64_t base_offset = 0;
    bool valid = false;
};

struct VkDescriptorSet_T;

// A bound descriptor set snapshot for a command.  Dynamic offsets apply only
// to VK_DESCRIPTOR_TYPE_*_BUFFER_DYNAMIC bindings and are keyed by
// (binding << 32) | array_element.
struct BoundDescriptorSet {
    uint32_t set = 0;
    VkDescriptorSet_T* descriptor_set = nullptr;
    std::map<uint64_t, uint32_t> dynamic_offsets;
};

struct VkDevice_T;

struct VkCommandBuffer_T;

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
    VkImageCreateInfo info{};
    VkDeviceSize size = 0;
    VkDeviceSize row_pitch = 0;
    bool bound = false;
    VkDeviceMemory_T* memory = nullptr;
    VkDeviceSize memory_offset = 0;
    uint64_t device_address = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VkImageView_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkImage_T* image = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    // Mip levels visible through this view (base mip is always 0).
    uint32_t mip_levels = 1;
    // G6.6j: array subresource range selected by the view.
    uint32_t base_array_layer = 0;
    uint32_t layer_count = 1;
};

struct VkRenderSubpassDesc {
    // G6.9g.2 bounded multi-subpass description: colour references are
    // subpass slot -> global attachment index; input attachments must refer to
    // earlier colour attachments; preserve entries stay untouched through the
    // subpass.
    std::vector<VkAttachmentReference> colors;
    std::vector<VkAttachmentReference> resolves;
    std::vector<VkAttachmentReference> inputs;
    std::vector<uint32_t> preserves;
    bool has_depth = false;
    VkAttachmentReference depth{};
};

struct VkRenderPass_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    // Colour/depth attachment sample count (1 or 4).
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    // G6.9.2: one entry per render-pass subpass (1..4, single-subpass legacy
    // paths alias subpass 0).  All attachment properties below describe the
    // canonical colour/depth/resolve attachment list shared by the subpasses.
    std::vector<VkRenderSubpassDesc> subpasses;
    // G6.9g.4: validated bounded subpass dependency chain in declaration
    // order, including VK_SUBPASS_EXTERNAL source/destination edges.
    std::vector<VkSubpassDependency> dependencies;
    // G6.9: one entry per colour attachment (1..4). The scalar fields below
    // remain the target-0 aliases used by older paths.
    std::vector<VkFormat> color_formats;
    std::vector<VkAttachmentLoadOp> color_load_ops;
    std::vector<VkAttachmentStoreOp> color_store_ops;
    std::vector<VkImageLayout> color_initial_layouts;
    std::vector<VkImageLayout> color_final_layouts;
    VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE;
    VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    // Optional per-attachment 1x colour resolve attachments (after the
    // colour/depth attachments), resolved automatically at
    // vkCmdEndRenderPass. One entry per colour attachment when present.
    bool has_resolve = false;
    std::vector<VkFormat> resolve_formats;
    std::vector<VkImageLayout> resolve_initial_layouts;
    std::vector<VkImageLayout> resolve_final_layouts;
    // Optional depth attachment (VK_FORMAT_D32_SFLOAT) at attachment index 1.
    bool has_depth = false;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkAttachmentLoadOp depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkAttachmentStoreOp depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    // G6.8: stencil load/store for D24S8 / D32_S8 attachments.
    VkAttachmentLoadOp stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp stencil_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkImageLayout depth_initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout depth_final_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    // G6.5 depth/stencil resolve attachment via
    // VkSubpassDescriptionDepthStencilResolve: one 1x matching-format image
    // appended after the colour/depth/resolve attachments.
    bool has_ds_resolve = false;
    VkFormat ds_resolve_format = VK_FORMAT_UNDEFINED;
    VkImageLayout ds_resolve_initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout ds_resolve_final_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t depth_resolve_mode = 0;    // ROP encoding 0..4
    uint32_t stencil_resolve_mode = 0;  // ROP encoding 0..4 (2 unsupported)
};

struct VkFramebuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkRenderPass_T* render_pass = nullptr;
    std::vector<VkImageView_T*> color_views;
    VkImageView_T* color_view = nullptr;  // alias of color_views[0]
    VkImageView_T* depth_view = nullptr;
    std::vector<VkImageView_T*> resolve_views;
    VkImageView_T* resolve_view = nullptr;  // alias of resolve_views[0]
    VkImageView_T* ds_resolve_view = nullptr;  // optional depth/stencil resolve
    uint32_t width = 0;
    uint32_t height = 0;
};

struct VkSampler_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkFilter filter = VK_FILTER_NEAREST;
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
    VkDescriptorBindingFlags flags = 0;
    bool variable_count = false;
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
    VkDescriptorPoolCreateFlags flags = 0;
    std::vector<VkDescriptorSet_T*> sets;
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
    // Effective element count for a variable-count binding (last binding).
    std::map<uint32_t, uint32_t> variable_counts;
};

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
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    // G6.11 wide lines: lineWidth is quantised to the advertised 1/16 grid.
    float line_width = 1.0f;
    uint32_t line_width_fixed = 65536u;
    // G6.9 per-attachment colour state (attachmentCount 1..4). The scalar
    // fields mirror entry 0 for legacy call sites.
    std::vector<VkColorComponentFlags> color_write_masks{0xF};
    std::vector<bool> blend_enables{false};
    std::vector<uint32_t> blend_modes{0};
    VkColorComponentFlags color_write_mask = 0xF;
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    VkCompareOp depth_compare_op = VK_COMPARE_OP_ALWAYS;
    // G6.3b depth state.
    bool depth_bounds_enable = false;
    float depth_bounds_min = 0.0f;
    float depth_bounds_max = 1.0f;
    bool depth_clamp_enable = false;
    float depth_bias_constant = 0.0f;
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
};

struct VkPipeline_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkPipelineLayout_T* layout = nullptr;
    aurora::Kernel kernel;  // code/smem template; constants filled at dispatch
    std::vector<aurora::BindingSlot> used_bindings;
    uint32_t local_size[3] = {1, 1, 1};

    PipelineKind kind = PipelineKind::Compute;
    // Graphics pipelines (both stages are compiled to AISA kernels at
    // vkCreateGraphicsPipelines time; vkCmdDraw runs them through RefBackend
    // with the software rasterizer between them).
    VkRenderPass_T* render_pass = nullptr;
    uint32_t subpass = 0;
    // Dynamic-rendering pipelines carry no render pass; the attachment formats
    // from VkPipelineRenderingCreateInfo are checked against the active
    // VkRenderingInfo at draw time.
    bool dynamic_rendering = false;
    std::vector<VkFormat> dynamic_color_formats;
    VkFormat dynamic_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat dynamic_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits dynamic_samples = VK_SAMPLE_COUNT_1_BIT;
    GraphicsPipelineState graphics;
    aurora::Kernel vertex_kernel;
    aurora::Kernel fragment_kernel;
    aurora::GraphicsInfo vertex_info;
    aurora::GraphicsInfo fragment_info;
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

struct Cmd {
    enum class Kind {
        Dispatch,
        CopyBuffer,
        FillBuffer,
        UpdateBuffer,
        Barrier,
        ClearColorImage,
        ClearDepthStencilImage,
        CopyImageToBuffer,
        CopyBufferToImage,
        CopyImage,
        BlitImage,
        ResolveImage,
        BeginRenderPass,
        EndRenderPass,
        BeginRendering,
        EndRendering,
        Draw,
        WriteTimestamp,
        ResetQueryPool,
        BeginQuery,
        EndQuery,
        CopyQueryPoolResults,
        BeginConditionalRendering,
        EndConditionalRendering,
        ExecuteCommands,
        NextSubpass,
    } kind = Kind::Dispatch;

    // Dispatch snapshot (push constants are captured at record time, matching
    // Vulkan; descriptor sets are dereferenced at submit time).
    VkPipeline_T* pipeline = nullptr;
    std::vector<BoundDescriptorSet> sets;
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

    // Images.
    VkImage_T* image = nullptr;
    VkClearColorValue clear_color{};
    VkBuffer_T* image_buffer = nullptr;
    std::vector<VkBufferImageCopy> regions;
    std::vector<ImageCopyRegion> image_copy_regions;
    std::vector<ImageBlitRegion> blit_regions;
    VkImage_T* copy_src_image = nullptr;
    VkImage_T* copy_dst_image = nullptr;
    VkFilter blit_filter = VK_FILTER_NEAREST;
    VkImage_T* resolve_src = nullptr;
    VkImage_T* resolve_dst = nullptr;

    // Render pass / dynamic rendering / draw.
    VkRenderPass_T* render_pass = nullptr;
    VkFramebuffer_T* framebuffer = nullptr;
    // Dynamic rendering (VkRenderingInfo): the attachments replace the
    // render-pass/framebuffer pair and are validated against the same backend
    // subset.  has_depth also covers a pipeline-created depth attachment.
    bool dynamic_rendering = false;
    bool render_pass_drew = false;  // any draw executed in the active pass
    // G6.9.2: subpass this draw/transition belongs to within render_pass.
    uint32_t subpass = 0;
    uint32_t next_subpass = 0;
    std::vector<VkImageView_T*> color_views;  // 1..4 colour attachment views
    std::vector<VkImageView_T*> color_resolve_views;  // optional 1x resolves
    std::vector<VkImageLayout> color_resolve_layouts;
    VkImageView_T* depth_view = nullptr;
    bool has_depth = false;
    VkImageView_T* stencil_view = nullptr;
    bool has_stencil = false;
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
    uint32_t vertex_count = 0;
    uint32_t first_vertex = 0;
    // G6.10 instancing: the draw covers instance indices
    // [first_instance, first_instance + instance_count). A zero count is a
    // recorded no-op and is never submitted to the backend.
    uint32_t instance_count = 1;
    uint32_t first_instance = 0;

    // G6.1b indexed draw state captured at record time.
    bool indexed = false;
    VkBuffer_T* index_buffer = nullptr;
    VkDeviceSize index_offset = 0;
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
    VkPipelineStageFlags timestamp_stage = 0;
    // G6.9c: vkCmdCopyQueryPoolResults destination.
    VkBuffer_T* query_dst = nullptr;
    uint64_t query_dst_offset = 0;
    uint64_t query_stride = 0;
    VkQueryResultFlags query_result_flags = 0;
    // G6.9c conditional rendering predicate snapshot.
    VkBuffer_T* cond_buffer = nullptr;
    uint64_t cond_offset = 0;
    bool cond_inverted = false;
    // G6.9g render-pass secondary command buffers executed in order.
    std::vector<VkCommandBuffer_T*> secondary_cmds;
};

struct VkCommandBuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkCommandPool_T* pool = nullptr;
    bool recording = false;
    bool executable = false;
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
    VkRenderingFlags inherited_rendering_flags = 0;
    std::vector<VkFormat> inherited_color_formats;
    VkFormat inherited_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat inherited_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t inherited_view_mask = 0;
    bool secondary_drew = false;
    VkPipeline_T* pipeline = nullptr;
    std::vector<BoundDescriptorSet> bound_sets;
    uint8_t push[kMaxPushConstantBytes] = {0};
    std::map<uint32_t, std::pair<VkBuffer_T*, VkDeviceSize>> vertex_buffers;
    VkBuffer_T* index_buffer = nullptr;
    VkDeviceSize index_offset = 0;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    VkRenderPass_T* active_render_pass = nullptr;
    VkFramebuffer_T* active_framebuffer = nullptr;
    uint32_t active_subpass = 0;
    bool active_render_pass_drew = false;
    bool active_secondary_contents = false;
    bool active_dynamic_rendering = false;
    VkRenderingFlags active_rendering_flags = 0;
    std::vector<VkImageView_T*> active_color_views;
    std::vector<VkFormat> active_color_formats;
    std::vector<VkImageView_T*> active_color_resolve_views;
    std::vector<VkImageLayout> active_color_resolve_layouts;
    VkImageView_T* active_depth_view = nullptr;
    bool active_has_depth = false;
    VkImageView_T* active_stencil_view = nullptr;
    bool active_has_stencil = false;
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
    // G6.9b: one active occlusion query per recording command buffer and the
    // render-pass/dynamic-rendering scope it was begun in (0 outside, 1 render
    // pass, 2 dynamic rendering).
    VkQueryPool_T* active_query_pool = nullptr;
    uint32_t active_query_index = 0;
    VkQueryControlFlags active_query_flags = 0;
    int active_query_scope = 0;
    // G6.9c: conditional rendering must be ended before render-pass or
    // command-buffer boundaries and cannot be nested.
    bool active_conditional = false;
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
    bool binary_signaled = false;
    std::mutex mutex;
    std::condition_variable cv;
};

struct VkEvent_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    bool signaled = false;
};

// A query pool is a device-memory array of 64-bit results. Timestamp pools
// use the RTL CP TIMESTAMP command on the simulator and the host steady clock
// on the reference backend. Occlusion pools accumulate passed fragments (1x)
// or passed samples (4x/8x) into the same u64 storage slot: the RTL ROP does a
// real 64-bit device-memory increment, and SimBackend maps begin/end to CP
// QUERY_BEGIN/QUERY_END commands. Pipeline-statistics pools remain rejected.
// Query availability is tracked per index because submission is synchronous:
// a query becomes available when its EndQuery executes and remains so until a
// reset makes it unavailable again.
struct VkQueryPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkQueryType type = VK_QUERY_TYPE_TIMESTAMP;
    uint32_t count = 0;
    uint64_t base = 0;  // device address of the result array
    std::vector<uint8_t> available;
};

// Execution-time query state shared across the commands of one command buffer
// submission. Vulkan requires only one occlusion query active at a time; the
// result address is captured at BeginQuery so draws between begin/end update
// the same device-memory slot.
struct QueryExecuteState {
    bool active = false;
    VkQueryPool_T* pool = nullptr;
    uint32_t index = 0;
    uint64_t result_addr = 0;
    VkQueryControlFlags flags = 0;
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
    std::set<std::string> enabled_extensions;
    // VK_KHR_timeline_semaphore (Vulkan 1.2 core) is implemented, but a
    // timeline semaphore may only be created when the application enabled the
    // feature.  Binary semaphores are always available.
    bool timeline_semaphore = false;
    // VK_EXT_conditional_rendering: enabled extension + feature. Commands are
    // rejected loudly unless both are present.
    bool conditional_rendering = false;
    // G5.4: enabled robustness features.  robust_buffer_access emits guarded
    // storage-buffer accesses; null_descriptor additionally treats unwritten
    // null descriptors as zero/discard resources.
    bool robust_buffer_access = false;
    bool null_descriptor = false;
    // G5.xb: bufferDeviceAddress feature was requested at device creation.
    // Pipelines using PhysicalStorageBuffer are rejected unless it is enabled;
    // on the RTL SimBackend it also selects the image-address device space.
    bool buffer_device_address = false;
    // Lazy 64-byte zero-load and discard-store scratch allocations backing
    // guarded buffer accesses, plus a 4 KiB zero texture backing null sampled
    // image descriptors.  Released in vkDestroyDevice.
    uint64_t robust_load_addr = 0;
    uint64_t robust_store_addr = 0;
    uint64_t zero_texel_addr = 0;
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
                      sim_backend_requested()
                          ? "Aurora GPU (AISA SimBackend)"
                          : "Aurora GPU (AISA RefBackend)");
        p.pipelineCacheUUID[0] = 0xA0;
        p.pipelineCacheUUID[1] = 0x52;

        VkPhysicalDeviceLimits& l = p.limits;
        std::memset(&l, 0, sizeof l);
        l.maxImageDimension1D = 1;
        l.maxImageDimension2D = 4096;
        l.maxImageDimension3D = aurora::abi::TEXTURE_MAX_DEPTH;
        l.maxImageDimensionCube = 4096;
        l.maxImageArrayLayers = 64;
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
        l.maxPerStageDescriptorSampledImages = 16;
        l.maxPerStageDescriptorStorageImages = 8;
        l.maxPerStageDescriptorInputAttachments = 4;
        l.maxPerStageResources = 32;
        l.maxDescriptorSetSamplers = 0;
        l.maxDescriptorSetUniformBuffers = 64;
        l.maxDescriptorSetUniformBuffersDynamic = 16;
        l.maxDescriptorSetStorageBuffers = 64;
        l.maxDescriptorSetStorageBuffersDynamic = 64;
        l.maxDescriptorSetSampledImages = 32;
        l.maxDescriptorSetStorageImages = 32;
        l.maxDescriptorSetInputAttachments = 4;
        l.maxVertexInputAttributes = 16;
        l.maxVertexInputBindings = 4;
        l.maxVertexInputAttributeOffset = 2047;
        l.maxVertexInputBindingStride = 2048;
        l.maxVertexOutputComponents = 16;
        l.maxFragmentInputComponents = 16;
        l.maxFragmentOutputAttachments = 4;
        l.maxFragmentCombinedOutputResources = 4;
        l.maxComputeSharedMemorySize = 32 * 1024;
        // Bounded 3-D dispatch shape matching the AISA/CP/RTL ABI: each grid
        // axis up to 16 bits (total product must fit the 32-bit workgroup
        // index), max 128 threads per workgroup and per axis.
        l.maxComputeWorkGroupCount[0] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupCount[1] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupCount[2] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupInvocations = aurora::kAisaMaxWorkgroupInvocations;
        l.maxComputeWorkGroupSize[0] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.maxComputeWorkGroupSize[1] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.maxComputeWorkGroupSize[2] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.subPixelPrecisionBits = 4;
        l.subTexelPrecisionBits = 0;
        l.mipmapPrecisionBits = 0;
        // UINT32 indices are supported; the backend stages a contiguous
        // effective vertex range of at most 2^16 entries, which is a range
        // bound, not an index-value bound.
        l.maxDrawIndexedIndexValue = 0xFFFFFFFFu;
        l.maxDrawIndirectCount = kMaxDrawIndirectCount;
        l.maxSamplerLodBias = 8.0f;
        // Bounded rotated elliptical anisotropy: the TMU supports a
        // 1/2/4/8-tap budget and the derivative covariance eigen-ratio selects
        // the actual count up to this cap.
        l.maxSamplerAnisotropy = 8.0f;
        l.maxViewportDimensions[0] = 4096;
        l.maxViewportDimensions[1] = 4096;
        l.viewportBoundsRange[0] = -8192.0f;
        l.viewportBoundsRange[1] = 8191.0f;
        l.viewportSubPixelBits = 4;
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
        l.maxFramebufferWidth = 4096;
        l.maxFramebufferHeight = 4096;
        l.maxFramebufferLayers = 1;
        l.framebufferColorSampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
            VK_SAMPLE_COUNT_8_BIT;
        // 1x, fixed-pattern 4x and 8x D32 depth attachments are supported.
        l.framebufferDepthSampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
            VK_SAMPLE_COUNT_8_BIT;
        l.framebufferStencilSampleCounts = 0;
        l.framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        l.maxColorAttachments = 4;
        l.sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        l.sampledImageIntegerSampleCounts = 0;
        l.sampledImageDepthSampleCounts = 0;
        l.sampledImageStencilSampleCounts = 0;
        l.storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        l.maxSampleMaskWords = 1;
        // Timestamp queries execute on the graphics/compute queue: the host
        // steady clock on RefBackend and the RTL CP TIMESTAMP counter on the
        // simulator.  The model treats one tick as one nanosecond (1 GHz
        // nominal timestamp clock), so timestampPeriod is 1.0.
        l.timestampComputeAndGraphics = VK_TRUE;
        l.timestampPeriod = 1.0f;
        l.maxClipDistances = 0;
        l.maxCullDistances = 0;
        l.maxCombinedClipAndCullDistances = 0;
        l.discreteQueuePriorities = 1;
        // Point primitives use the Vulkan default 1.0 because the compiler
        // subset has no gl_PointSize output; the raw RTL/model supports
        // 1.0..64.0 in 1/16 steps.
        l.pointSizeRange[0] = 1.0f;
        l.pointSizeRange[1] = 1.0f;
        // Wide lines are supported for LINE_LIST/LINE_STRIP (including
        // adjacency and indexed strip restart) on the 1x path, in 1/16-pixel
        // steps from 1.0 to 8.0.  Width 1.0 keeps the diamond-exit rule.
        l.lineWidthRange[0] = 1.0f;
        l.lineWidthRange[1] = 8.0f;
        l.pointSizeGranularity = 0.0f;
        l.lineWidthGranularity = 1.0f / 16.0f;
        l.strictLines = VK_FALSE;
        l.standardSampleLocations = VK_TRUE;
        l.optimalBufferCopyOffsetAlignment = 1;
        l.optimalBufferCopyRowPitchAlignment = 1;
        l.nonCoherentAtomSize = 64;

        VkPhysicalDeviceFeatures& f = g_physical.features;
        std::memset(&f, 0, sizeof f);
        // Descriptor arrays are indexed dynamically in the shader; the
        // descriptor-indexing extension adds the non-uniform/partial/variable
        // binding flags below.
        f.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        // G5.4: image arrays support dynamically uniform sampled indexing and
        // per-lane storage-image indexing; null/out-of-range buffer accesses
        // return zero / discard stores when robustBufferAccess is enabled.
        f.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        f.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
        f.robustBufferAccess = VK_TRUE;
        // G6.9b: the occlusion counter is exact (64-bit accumulation), so the
        // precise occlusion-query control flag is supported and advertised.
        f.occlusionQueryPrecise = VK_TRUE;
        // G6.5: sample-rate shading is supported for 4x/8x MSAA with
        // minSampleShading in (0, 1] (lowest N covered samples, replicated).
        f.sampleRateShading = VK_TRUE;
        // G6.5h: alpha-to-one is supported on the bounded 4x/8x MSAA path.
        f.alphaToOne = VK_TRUE;
        // G5.x: scalar 64-bit integer shaders (arithmetic, bit operations,
        // conversions, 64-bit push constants and storage/shared memory) are
        // lowered and execute on both backends; 64-bit graphics stage I/O
        // and Float64 conversions are rejected loudly.
        f.shaderInt64 = VK_TRUE;
        // Batch-14 shader breadth: 16-bit integer arithmetic/conversions are
        // lowered as 32-bit ALU operations with explicit per-op truncation and
        // sign/zero extension, matching the storage path on both backends.
        f.shaderInt16 = VK_TRUE;
        // G5.xa: R32_UINT storage-image load/store/atomics are implemented on
        // both backends, so the extended storage-image format feature is
        // honest for this bounded integer slice (RGBA8_UNORM remains the
        // default float storage format).
        f.shaderStorageImageExtendedFormats = VK_TRUE;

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
        q.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                       VK_QUEUE_TRANSFER_BIT;
        q.queueCount = 1;
        // 64-bit CP TIMESTAMP results / host steady-clock nanoseconds.
        q.timestampValidBits = 64;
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
    ICD_ERROR("%s is not supported by the Aurora Vulkan ICD", what);
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

// ---------------------------------------------------------------------------
// Graphics subset format / layout helpers
// ---------------------------------------------------------------------------

bool is_srgb_image_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_SRGB;
}

bool is_color_image_format(VkFormat format) {
    // Legacy 4-byte RGBA8 UNORM: the sampled/storage/transfer path. The ROP
    // v2 render-target formats are listed by is_color_attachment_format().
    return format == VK_FORMAT_R8G8B8A8_UNORM;
}

// G6.8: the ROP v2 colour formats a render pass / pipeline can select.
bool is_color_attachment_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R16G16B16A16_UNORM:
            return true;
        default:
            return false;
    }
}

bool is_numeric_color_format(VkFormat format) {
    return format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           format == VK_FORMAT_R16G16B16A16_UNORM;
}

// G6.6d: block-compressed sampled formats. BC1/BC4 are 8-byte blocks; BC2,
// BC3 and BC5 are 16-byte blocks (two 8-byte halves).
uint32_t format_bytes_per_pixel(VkFormat format);  // defined below

bool is_bc_image_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
            return true;
        default:
            return false;
    }
}

uint32_t bc_block_bytes(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
            return 16;
        default:
            return 8;
    }
}

// G6.6h/G6.6r: bounded ASTC LDR 2D footprints (all 14 standard 2D
// footprints, UNORM and sRGB).
bool is_astc_image_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
            return true;
        default:
            return false;
    }
}

bool is_compressed_image_format(VkFormat format) {
    return is_bc_image_format(format) || is_astc_image_format(format);
}

void compressed_block_dims(VkFormat format, uint32_t* bw, uint32_t* bh) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
            *bw = 4; *bh = 4; return;
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
            *bw = 6; *bh = 6; return;
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
            *bw = 8; *bh = 8; return;
        case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
            *bw = 5; *bh = 4; return;
        case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
            *bw = 5; *bh = 5; return;
        case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
            *bw = 6; *bh = 5; return;
        case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
            *bw = 8; *bh = 5; return;
        case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
            *bw = 8; *bh = 6; return;
        case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
            *bw = 10; *bh = 5; return;
        case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
            *bw = 10; *bh = 6; return;
        case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
            *bw = 10; *bh = 8; return;
        case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
            *bw = 10; *bh = 10; return;
        case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
            *bw = 12; *bh = 10; return;
        case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
            *bw = 12; *bh = 12; return;
        default:
            *bw = 4;
            *bh = 4;
            return;
    }
}

uint32_t compressed_block_bytes(VkFormat format) {
    return is_astc_image_format(format) ? 16 : bc_block_bytes(format);
}

// Bytes on one storage row: pixels are packed 4-byte RGBA8, compressed rows
// hold ceil(width/block_w) blocks.
uint64_t format_row_bytes(VkFormat format, uint32_t width) {
    if (is_compressed_image_format(format)) {
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(format, &bw, &bh);
        return static_cast<uint64_t>((width + bw - 1) / bw) *
               compressed_block_bytes(format);
    }
    return static_cast<uint64_t>(width) * format_bytes_per_pixel(format);
}

uint32_t format_row_count(VkFormat format, uint32_t height) {
    if (!is_compressed_image_format(format)) return height;
    uint32_t bw = 4, bh = 4;
    compressed_block_dims(format, &bw, &bh);
    return (height + bh - 1) / bh;
}

// Formats the float sampled-image path (TEX/TLD) accepts: UNORM and sRGB share
// the same 4-byte layout, only the decode differs; BC1..BC5 blocks decode to
// RGBA8 before filtering.  Integer RGBA8 formats are sampled through the
// companion usampler2D/isampler2D path below.
bool is_sampled_color_format(VkFormat format) {
    return is_color_image_format(format) || is_srgb_image_format(format) ||
           is_bc_image_format(format) || is_astc_image_format(format);
}

// G6.6g: integer sampled formats.  The RTL/emulator TMU implements RGBA8
// UINT/SINT (nearest-only, mip 0, raw 32-bit lanes); R8/RG8 integer formats
// are not expressible by the 4-bit RGBA8 TEX format encoding and stay
// rejected loudly.
bool is_integer_sampled_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT;
}

// G5.xa/G5.xc/Batch-14: bounded storage-image-only formats.  R32_UINT and
// R32_SINT support integer load/store plus bounded image atomics; R32_SFLOAT,
// RGBA16F and packed RGBA16_UINT/SINT support load/store without image
// atomics.  These are valid only through the storage/transfer path (no
// sampled texture, colour attachment or compressed/array/mip/MSAA use);
// RGBA8_UINT/SINT are dual-use and handled separately.
bool is_storage_r32_integer_format(VkFormat format) {
    return format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT;
}
bool is_storage_rgba16f_format(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT;
}
bool is_storage_only_format(VkFormat format) {
    return is_storage_r32_integer_format(format) ||
           is_storage_rgba16f_format(format) ||
           format == VK_FORMAT_R32_SFLOAT ||
           format == VK_FORMAT_R16G16B16A16_UINT ||
           format == VK_FORMAT_R16G16B16A16_SINT;
}
// Formats accepted by the storage-image descriptor/shader path.  RGBA8
// UINT/SINT are dual-use: they remain sampled integer textures and also
// support bounded storage access.
bool is_storage_image_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           is_storage_only_format(format);
}

// Batch-14 bounded storage-image layout rule: storage-only formats may only
// move among layouts meaningful for the storage/transfer path.
bool is_storage_image_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return true;
        default:
            return false;
    }
}

// G6.6e shadow-sampled formats: one depth/R channel compared against a
// reference.  R8/R16 are colour-aspect, D16/D32 depth-aspect in Vulkan, but the
// TEX unit treats them uniformly as a 1/2/4-byte scalar.
bool is_shadow_sample_format(VkFormat format) {
    return format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R16_UNORM ||
           format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT;
}

// G6.6l/G6.6r.4: bounded 3D/volume sampled formats.  Supported are
// uncompressed RGBA8 UNORM/sRGB/UINT/SINT, the scalar shadow formats
// R8/R16/D16/D32 and bounded 2D-slice ASTC volumes using the standard 2D
// ASTC footprints (4x4..12x12 UNORM/sRGB).  BC volumes, non-standard ASTC
// footprints (internal descriptors 44..59), HDR-profile volumes and ASTC
// HDR *SFLOAT formats are rejected loudly.
bool is_volume_image_format(VkFormat format) {
    if (is_compressed_image_format(format)) return is_astc_image_format(format);
    return format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           is_shadow_sample_format(format);
}

bool is_depth_image_format(VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT ||
           format == VK_FORMAT_D24_UNORM_S8_UINT ||
           format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool is_stencil_image_format(VkFormat format) {
    return format == VK_FORMAT_D24_UNORM_S8_UINT ||
           format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

// Storage bytes per pixel for the linear image layout the ICD uses. The ROP
// staging matches this layout for RGBA8/RGB10A2/sRGB (4) and RGBA16 (8);
// D24S8 is a packed u32 and D32S8 is depth float + stencil byte (8).
uint32_t format_bytes_per_pixel(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 8;
        case VK_FORMAT_R8_UNORM:
            return 1;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_D16_UNORM:
            return 2;
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
            return 4;
        default:
            return 4;
    }
}

// G6.3: early-Z is enabled by default for the supported 1x depth path. The
// environment switch exists only for A/B testing/diagnostics; it is not a
// Vulkan-visible feature toggle.
bool rtl_graphics_early_z() {
    const char* v = std::getenv("AURORA_VK_EARLY_Z");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// G6.3b: conservative 8x8 Hi-Z is on by default for the eligible early-Z
// path; AURORA_VK_HIZ=0 keeps the per-fragment early-Z A/B comparison.
bool rtl_graphics_hiz() {
    const char* v = std::getenv("AURORA_VK_HIZ");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// ROP v2 colour-format encoding (hw/src/main/scala/aurora/ROP.scala).
bool rtl_color_format(VkFormat format, uint32_t* out) {    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
            *out = 0;
            return true;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            *out = 1;
            return true;
        case VK_FORMAT_R8G8B8A8_SRGB:
            *out = 2;
            return true;
        case VK_FORMAT_R16G16B16A16_UNORM:
            *out = 3;
            return true;
        default:
            return false;
    }
}

// ROP v2 depth-format encoding: D24, packed D24S8, or 32-bit depth with a
// separate u8 stencil.
bool rtl_depth_format(VkFormat format, uint32_t* out) {
    switch (format) {
        case VK_FORMAT_D32_SFLOAT:
            *out = 0;
            return true;
        case VK_FORMAT_D24_UNORM_S8_UINT:
            *out = 1;
            return true;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            *out = 2;
            return true;
        default:
            return false;
    }
}

bool is_supported_image_format(VkFormat format) {
    return is_sampled_color_format(format) ||
           is_integer_sampled_format(format) ||
           is_storage_only_format(format) ||
           is_numeric_color_format(format) || is_shadow_sample_format(format) ||
           is_depth_image_format(format);
}

bool is_supported_color_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return true;
        default:
            return false;
    }
}

bool is_supported_depth_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            return true;
        default:
            return false;
    }
}

bool is_supported_image_layout(VkImageLayout layout) {
    return is_supported_color_layout(layout) ||
           is_supported_depth_layout(layout);
}

// G6.9g.4 bounded subpass-dependency validation.  The synchronous host/RTL
// render-pass path supports graphics stages that can take part in the bounded
// attachment flow (plus the standard pipe-boundary stages) and attachment
// access bits; broad compute/transfer/geometry/tessellation/host stages and
// unknown flags are rejected loudly at vkCreateRenderPass(2).
bool is_supported_subpass_stage_mask(VkPipelineStageFlags mask) {
    const VkPipelineStageFlags supported =
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    return (mask & ~supported) == 0;
}

bool is_supported_subpass_access_mask(VkAccessFlags mask) {
    const VkAccessFlags supported =
        VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_MEMORY_READ_BIT |
        VK_ACCESS_MEMORY_WRITE_BIT;
    return (mask & ~supported) == 0;
}

// Framebuffer-space stages for the bounded Vulkan 1.0 self-dependency rule.
VkPipelineStageFlags framebuffer_space_stages() {
    return VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
}

bool validate_subpass_dependency(const VkSubpassDependency& d,
                                 uint32_t subpass_count, uint32_t index,
                                 const char* api, std::string* error) {
    const bool src_external = d.srcSubpass == VK_SUBPASS_EXTERNAL;
    const bool dst_external = d.dstSubpass == VK_SUBPASS_EXTERNAL;
    const bool src_ok = src_external || d.srcSubpass < subpass_count;
    const bool dst_ok = dst_external || d.dstSubpass < subpass_count;
    if (!src_ok || !dst_ok) {
        *error = std::string(api) +
                 ": subpass dependency " + std::to_string(index) +
                 " refers to a missing subpass (src=" +
                 std::to_string(d.srcSubpass) + " dst=" +
                 std::to_string(d.dstSubpass) + ", count=" +
                 std::to_string(subpass_count) + ")";
        return false;
    }
    if (src_external && dst_external) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses VK_SUBPASS_EXTERNAL for both source and destination";
        return false;
    }
    if (!src_external && !dst_external && d.srcSubpass > d.dstSubpass) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) + " goes backwards from subpass " +
                 std::to_string(d.srcSubpass) + " to " +
                 std::to_string(d.dstSubpass);
        return false;
    }
    if (d.dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "0x%x",
                      static_cast<unsigned>(d.dependencyFlags));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported dependencyFlags " + buf;
        return false;
    }
    if (d.srcStageMask == 0 || d.dstStageMask == 0) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " has a zero source/destination stage mask";
        return false;
    }
    if (!is_supported_subpass_stage_mask(d.srcStageMask) ||
        !is_supported_subpass_stage_mask(d.dstStageMask)) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "0x%x -> 0x%x",
                      static_cast<unsigned>(d.srcStageMask),
                      static_cast<unsigned>(d.dstStageMask));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported stage masks " + buf;
        return false;
    }
    if (!is_supported_subpass_access_mask(d.srcAccessMask) ||
        !is_supported_subpass_access_mask(d.dstAccessMask)) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "0x%x -> 0x%x",
                      static_cast<unsigned>(d.srcAccessMask),
                      static_cast<unsigned>(d.dstAccessMask));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported access masks " + buf;
        return false;
    }
    if (!src_external && !dst_external && d.srcSubpass == d.dstSubpass) {
        const VkPipelineStageFlags fb = framebuffer_space_stages();
        if ((d.srcStageMask & fb) && (d.dstStageMask & ~fb)) {
            *error = std::string(api) + ": self-dependency " +
                     std::to_string(index) +
                     " with a framebuffer-space source stage requires only "
                     "framebuffer-space destination stages";
            return false;
        }
        if ((d.srcStageMask & fb) && (d.dstStageMask & fb) &&
            !(d.dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT)) {
            *error = std::string(api) + ": framebuffer-space self-dependency " +
                     std::to_string(index) +
                     " requires VK_DEPENDENCY_BY_REGION_BIT";
            return false;
        }
    }
    return true;
}

bool is_supported_image_usage(VkFormat format, VkImageUsageFlags usage) {
    if (usage == 0) return false;
    if (is_storage_only_format(format)) {
        // G5.xa/G5.xc storage images (R32_UINT/R32_SINT/RGBA16F) are uploaded
        // and read back through the ordinary transfer path and accessed by
        // compute load/store (and R32_UINT atomics).  Sampling, attachments,
        // arrays, mips and MSAA stay rejected loudly.
        const VkImageUsageFlags storage_only_allowed =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return (usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 &&
               (usage & ~storage_only_allowed) == 0;
    }
    if (is_shadow_sample_format(format) &&
        (usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 &&
        (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) {
        // G6.6e: shadow-sampled scalar images may be uploaded and sampled.
        const VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return (usage & ~allowed) == 0;
    }
    if (is_depth_image_format(format)) {
        // Depth images are depth attachments only: there is no DEPTH-aspect
        // image copy/blit path, so transfer usage is rejected instead of
        // being accepted and handled incorrectly.
        const VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        return (usage & ~allowed) == 0;
    }
    if (is_compressed_image_format(format)) {
        // Compressed images (BC1..BC5 and the bounded ASTC subset) are
        // sample/transfer sources: the decoder is in the TEX unit, and there
        // is no attachment or storage path.
        const VkImageUsageFlags bc_allowed =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        return usage != 0 && (usage & ~bc_allowed) == 0;
    }
    if (is_integer_sampled_format(format)) {
        // Integer RGBA8 images are sampled/transfer textures and, since
        // Batch-14, may additionally carry STORAGE usage for the bounded
        // storage-image matrix (still restricted to 1x/mip1/layer1 2D).
        const VkImageUsageFlags int_allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_STORAGE_BIT;
        return usage != 0 && (usage & ~int_allowed) == 0;
    }
    if (is_srgb_image_format(format)) {
        // G6.8: the ROP encodes sRGB writes, so an sRGB attachment is now a
        // legal render target in addition to sampled/transfer usage.
        const VkImageUsageFlags srgb_allowed =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        return usage != 0 && (usage & ~srgb_allowed) == 0;
    }
    if (is_numeric_color_format(format)) {
        // RGB10A2/RGBA16 are ROP v2 render targets only: the transfer and
        // sampling paths assume 4-byte RGBA8 storage.
        return usage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    const VkImageUsageFlags allowed = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT;
    if (!is_color_image_format(format)) return false;
    return usage != 0 && (usage & ~allowed) == 0;
}

uint32_t vertex_format_components(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R32_SFLOAT:
            return 1;
        case VK_FORMAT_R32G32_SFLOAT:
            return 2;
        case VK_FORMAT_R32G32B32_SFLOAT:
            return 3;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 4;
        default:
            return 0;  // unsupported
    }
}

uint64_t image_byte_size(uint32_t width, uint32_t height) {
    return static_cast<uint64_t>(width) * 4ull * height;
}

// Mip ladder layout.  Level 0 uses the image row pitch; each next level halves
// the extents (minimum 1) and is tightly packed at (width>>i)*4 bytes/row.
// This is exactly TEXTURE_MIP_STRIDE == 0 in the TEX descriptor ABI.
uint32_t image_mip_width(const VkImage_T* image, uint32_t mip) {
    const uint32_t w = image->info.extent.width >> mip;
    return w ? w : 1;
}
uint32_t image_mip_height(const VkImage_T* image, uint32_t mip) {
    const uint32_t h = image->info.extent.height >> mip;
    return h ? h : 1;
}
uint32_t image_mip_depth(const VkImage_T* image, uint32_t mip) {
    if (image->info.imageType != VK_IMAGE_TYPE_3D) return 1;
    const uint32_t d = image->info.extent.depth >> mip;
    return d ? d : 1;
}
uint64_t image_mip_pitch(const VkImage_T* image, uint32_t mip) {
    if (mip == 0) return image->row_pitch;
    return format_row_bytes(image->info.format, image_mip_width(image, mip));
}
uint64_t image_mip_slice_size(const VkImage_T* image, uint32_t mip) {
    return image_mip_pitch(image, mip) *
           format_row_count(image->info.format, image_mip_height(image, mip));
}
uint64_t image_mip_offset(const VkImage_T* image, uint32_t mip) {
    uint64_t off = 0;
    for (uint32_t i = 0; i < mip; ++i)
        off += image_mip_slice_size(image, i) * image_mip_depth(image, i);
    return off;
}
// Per-layer packed mip ladder size (level 0 plus all finer levels; each volume
// mip level packs its depth_i z-slices consecutively).
uint64_t image_layer_size(const VkImage_T* image) {
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    return image_mip_offset(image, mips);
}
uint64_t image_mip_size(const VkImage_T* image, uint32_t mip) {
    return image_mip_slice_size(image, mip) * image_mip_depth(image, mip);
}
uint32_t image_array_layers(const VkImage_T* image) {
    return image->info.arrayLayers ? image->info.arrayLayers : 1;
}
uint64_t image_subresource_offset(const VkImage_T* image, uint32_t layer,
                                  uint32_t mip) {
    return static_cast<uint64_t>(layer) * image_layer_size(image) +
           image_mip_offset(image, mip);
}
uint32_t max_mip_levels_for(uint32_t width, uint32_t height,
                            uint32_t depth = 1) {
    uint32_t n = 1;
    uint32_t m = width > height ? width : height;
    if (depth > m) m = depth;
    while (m > 1) {
        m >>= 1;
        ++n;
    }
    return n;
}

uint8_t unorm8(float value) {
    if (!(value > 0.0f)) return 0;  // NaN and negative clamp to 0
    if (value >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(value * 255.0f));
}

// Defined with the RTL staging helpers below; the host reference ROP and the
// clear path need them earlier.
uint32_t depth24_from_float(float depth);
float depth_from_24(uint32_t depth);
uint32_t depth32_from_float(float depth);
float depth_from_32(uint32_t depth);

uint16_t unorm16(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 65535;
    return static_cast<uint16_t>(std::lround(value * 65535.0f));
}

uint32_t unorm10(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 1023;
    return static_cast<uint32_t>(std::lround(value * 1023.0f));
}

uint32_t unorm2(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 3;
    return static_cast<uint32_t>(std::lround(value * 3.0f));
}

// Exact IEC 61966-2-1 EOTF quantised to 16-bit linear, the same table the ROP
// and tests/test_rop_model.py use. Built once from the standard formula.
const uint16_t* srgb_decode16_table() {
    static const std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(256);
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            const double lin = c <= 0.04045
                                   ? c / 12.92
                                   : std::pow((c + 0.055) / 1.055, 2.4);
            t[static_cast<size_t>(i)] =
                static_cast<uint16_t>(std::lround(lin * 65535.0));
        }
        return t;
    }();
    return table.data();
}

// Nearest 8-bit sRGB code for a 16-bit linear value (ties to the upper code),
// matching ROP.srgbEncode / test_rop_model.srgb_encode16.
uint8_t srgb_encode16(uint16_t linear) {
    const uint16_t* dec = srgb_decode16_table();
    uint32_t hi = 0;
    while (hi < 256 && dec[hi] < linear) ++hi;
    if (hi == 0) return 0;
    if (hi >= 256) return 255;
    const uint16_t upper = dec[hi];
    const uint16_t lower = dec[hi - 1];
    return static_cast<uint8_t>(
        (static_cast<uint32_t>(upper) - linear <=
         static_cast<uint32_t>(linear) - lower)
            ? hi
            : hi - 1);
}

uint8_t srgb_encode_linear(float value) {
    return srgb_encode16(unorm16(value));
}

// Pack a clear/shaded linear colour into the ROP v2 storage layout.
void pack_color_storage(VkFormat format, const float rgba[4], uint32_t* w0,
                        uint32_t* w1) {
    switch (format) {
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            *w0 = unorm10(rgba[0]) | (unorm10(rgba[1]) << 10) |
                  (unorm10(rgba[2]) << 20) | (unorm2(rgba[3]) << 30);
            *w1 = 0;
            break;
        case VK_FORMAT_R8G8B8A8_SRGB:
            *w0 = static_cast<uint32_t>(srgb_encode_linear(rgba[0])) |
                  (static_cast<uint32_t>(srgb_encode_linear(rgba[1])) << 8) |
                  (static_cast<uint32_t>(srgb_encode_linear(rgba[2])) << 16) |
                  (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
            *w1 = 0;
            break;
        case VK_FORMAT_R16G16B16A16_UNORM:
            *w0 = static_cast<uint32_t>(unorm16(rgba[0])) |
                  (static_cast<uint32_t>(unorm16(rgba[1])) << 16);
            *w1 = static_cast<uint32_t>(unorm16(rgba[2])) |
                  (static_cast<uint32_t>(unorm16(rgba[3])) << 16);
            break;
        default:  // RGBA8 UNORM
            *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
                  (static_cast<uint32_t>(unorm8(rgba[1])) << 8) |
                  (static_cast<uint32_t>(unorm8(rgba[2])) << 16) |
                  (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
            *w1 = 0;
            break;
    }
}

// G6.5h alpha-to-coverage: sample s (0-based, lowest ids first) survives iff
// alpha * N >= (s + 1) * alphaMax on the target-0 source alpha field in its
// storage format. alpha = 0 drops every sample, alpha = 1 keeps all N. The
// same integer rule runs in ROP.scala and tests/test_rop_model.py.
uint32_t alpha_to_coverage_mask(uint32_t word0, uint32_t word1,
                                uint32_t format, uint32_t samples) {
    uint32_t alpha = 0, alpha_max = 255;
    if (format == 3) {
        alpha = (word1 >> 16) & 0xFFFFu;
        alpha_max = 65535;
    } else if (format == 1) {
        alpha = (word0 >> 30) & 3u;
        alpha_max = 3;
    } else {
        alpha = (word0 >> 24) & 0xFFu;
        alpha_max = 255;
    }
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        if (static_cast<uint64_t>(alpha) * samples >=
            static_cast<uint64_t>(s + 1) * alpha_max) {
            mask |= 1u << s;
        }
    }
    return mask;
}

// G6.5h alpha-to-one: replace a target's source alpha field with its format
// maximum (1.0) before blending and storage.
void apply_alpha_to_one(uint32_t format, uint32_t* word0, uint32_t* word1) {
    switch (format) {
        case 3:
            *word1 |= 0xFFFF0000u;
            break;
        case 1:
            *word0 |= 0xC0000000u;
            break;
        default:
            *word0 |= 0xFF000000u;
            break;
    }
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

// Device extensions whose behaviour is actually implemented.  Nothing here
// implies Vulkan conformance; see sw/vulkan/README.md for the exact subset.
struct ExtEntry {
    const char* name;
    uint32_t spec_version;
};
const ExtEntry kDeviceExtensions[] = {
    {"VK_KHR_shader_float16_int8", 1},
    {"VK_KHR_16bit_storage", 1},
    {"VK_KHR_8bit_storage", 1},
    {"VK_KHR_storage_buffer_storage_class", 1},
    {"VK_KHR_shader_float_controls", 1},
    {"VK_KHR_shader_integer_dot_product", 1},
    {"VK_KHR_timeline_semaphore", 1},
    {"VK_KHR_synchronization2", 1},
    {"VK_KHR_copy_commands2", 1},
    // Bounded: the count is read from a device buffer at submit time and is
    // clamped against maxDrawIndirectCount (reported as 64).
    {"VK_KHR_draw_indirect_count", 1},
    // G6.10: per-instance step rate (divisor) with non-zero firstInstance.
    {"VK_EXT_vertex_attribute_divisor", 3},
    {"VK_EXT_descriptor_indexing", 2},
    {"VK_EXT_conditional_rendering", 2},
    {"VK_EXT_robustness2", 1},
    {"VK_KHR_buffer_device_address", 1},
    {"VK_KHR_cooperative_matrix", 2},
};
// Subgroup operations executed by the bounded wave32 compiler/backends:
// one 32-lane wave is one subgroup (compute stage only).  Clustered/partitioned
// forms and 64-bit extended types are rejected by the compiler and are not
// advertised.
constexpr VkSubgroupFeatureFlags kSubgroupOperations =
    VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
    VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
    VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
constexpr VkShaderStageFlags kSubgroupStages = VK_SHADER_STAGE_COMPUTE_BIT;

const ExtEntry* find_device_extension(const char* name) {
    for (const ExtEntry& e : kDeviceExtensions)
        if (std::strcmp(e.name, name) == 0) return &e;
    return nullptr;
}

// Cooperative matrix configurations the RefBackend lowering actually
// executes.  The compiler supports M=N=K=16 with Subgroup scope and either
// 8-bit signed integer inputs (SINT32 accumulate) or FP16 inputs (FP32
// accumulate); see the cooperative matrix case in
// sw/vulkan/llvm/ and the extension matrix in sw/vulkan/README.md.
struct CoopMatProperty {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    VkComponentTypeKHR a;
    VkComponentTypeKHR b;
    VkComponentTypeKHR c;
    VkComponentTypeKHR r;
    VkBool32 saturating;
    VkScopeKHR scope;
};
const CoopMatProperty kCoopMatProperties[] = {
    {16, 16, 16, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
     VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR, VK_FALSE,
     VK_SCOPE_SUBGROUP_KHR},
    {16, 16, 16, VK_COMPONENT_TYPE_FLOAT16_KHR,
     VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR,
     VK_COMPONENT_TYPE_FLOAT32_KHR, VK_FALSE, VK_SCOPE_SUBGROUP_KHR},
};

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
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(VkQueue, uint32_t,
                                              const VkSubmitInfo2*, VkFence);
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
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2(
    VkCommandBuffer, const VkDependencyInfo*);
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
VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(
    VkDevice, const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*,
    VkQueryPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice, VkQueryPool,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkResetQueryPool(VkDevice, VkQueryPool, uint32_t,
                                            uint32_t);
VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(
    VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize,
    VkQueryResultFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool,
                                               uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer,
                                               VkPipelineStageFlagBits,
                                               VkQueryPool, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginQuery(VkCommandBuffer, VkQueryPool,
                                           uint32_t, VkQueryControlFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdEndQuery(VkCommandBuffer, VkQueryPool,
                                         uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyQueryPoolResults(
    VkCommandBuffer, VkQueryPool, uint32_t, uint32_t, VkBuffer, VkDeviceSize,
    VkDeviceSize, VkQueryResultFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer, const VkConditionalRenderingBeginInfoEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndConditionalRenderingEXT(VkCommandBuffer);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance,
                                                               const char*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceToolProperties(
    VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceCooperativeMatrixFeaturesKHR(
    VkPhysicalDevice, VkPhysicalDeviceCooperativeMatrixFeaturesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue2(VkDevice,
                                             const VkDeviceQueueInfo2*,
                                             VkQueue*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass(
    VkDevice, const VkRenderPassCreateInfo*, const VkAllocationCallbacks*,
    VkRenderPass*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2(
    VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*,
    VkRenderPass*);
VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(VkDevice, VkRenderPass,
                                               const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFramebuffer(
    VkDevice, const VkFramebufferCreateInfo*, const VkAllocationCallbacks*,
    VkFramebuffer*);
VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(VkDevice, VkFramebuffer,
                                                const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout(
    VkDevice, VkImage, const VkImageSubresource*, VkSubresourceLayout*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass(VkCommandBuffer,
                                            VkSubpassContents);
VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2(
    VkCommandBuffer, const VkSubpassBeginInfo*, const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRendering(VkCommandBuffer,
                                               const VkRenderingInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRendering(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL vkCmdExecuteCommands(VkCommandBuffer, uint32_t,
                                                const VkCommandBuffer*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(
    VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*,
    const VkDeviceSize*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(VkCommandBuffer, VkBuffer,
                                                VkDeviceSize, VkIndexType);
VKAPI_ATTR void VKAPI_CALL vkCmdDraw(VkCommandBuffer, uint32_t, uint32_t,
                                     uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(VkCommandBuffer, uint32_t, uint32_t,
                                            uint32_t, int32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(VkCommandBuffer, VkBuffer,
                                             VkDeviceSize, uint32_t,
                                             uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirect(VkCommandBuffer, VkBuffer,
                                                    VkDeviceSize, uint32_t,
                                                    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCount(VkCommandBuffer, VkBuffer,
                                                  VkDeviceSize, VkBuffer,
                                                  VkDeviceSize, uint32_t,
                                                  uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCountKHR(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*,
    uint32_t, const VkImageSubresourceRange*);
VKAPI_ATTR void VKAPI_CALL vkCmdClearDepthStencilImage(
    VkCommandBuffer, VkImage, VkImageLayout, const VkClearDepthStencilValue*,
    uint32_t, const VkImageSubresourceRange*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(
    VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t,
    const VkBufferImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(
    VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t,
    const VkBufferImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageResolve*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageBlit*, VkFilter);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2(
    VkCommandBuffer, const VkCopyBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2(
    VkCommandBuffer, const VkCopyImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2(
    VkCommandBuffer, const VkCopyBufferToImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2(
    VkCommandBuffer, const VkCopyImageToBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2(
    VkCommandBuffer, const VkBlitImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2(
    VkCommandBuffer, const VkResolveImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2KHR(
    VkCommandBuffer, const VkCopyBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2KHR(
    VkCommandBuffer, const VkCopyImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2KHR(
    VkCommandBuffer, const VkCopyBufferToImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2KHR(
    VkCommandBuffer, const VkCopyImageToBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2KHR(
    VkCommandBuffer, const VkBlitImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2KHR(
    VkCommandBuffer, const VkResolveImageInfo2*);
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
    AURORA_FN(vkGetPhysicalDeviceCooperativeMatrixFeaturesKHR),
    AURORA_FN(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR),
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
    AURORA_FN(vkQueueSubmit2),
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
    AURORA_FN(vkGetBufferDeviceAddress),
    AURORA_FN(vkGetBufferDeviceAddressKHR),
    AURORA_FN(vkGetImageMemoryRequirements),
    AURORA_FN(vkBindImageMemory),
    AURORA_FN(vkCreateBuffer),
    AURORA_FN(vkDestroyBuffer),
    AURORA_FN(vkCreateImage),
    AURORA_FN(vkDestroyImage),
    AURORA_FN(vkCreateImageView),
    AURORA_FN(vkDestroyImageView),
    AURORA_FN(vkGetImageSubresourceLayout),
    AURORA_FN(vkCreateRenderPass),
    AURORA_FN(vkDestroyRenderPass),
    AURORA_FN(vkCreateFramebuffer),
    AURORA_FN(vkDestroyFramebuffer),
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
    AURORA_FN(vkCmdBindVertexBuffers),
    AURORA_FN(vkCmdBindIndexBuffer),
    AURORA_FN(vkCmdPushConstants),
    AURORA_FN(vkCmdDispatch),
    AURORA_FN(vkCmdDispatchIndirect),
    AURORA_FN(vkCmdDraw),
    AURORA_FN(vkCmdDrawIndexed),
    AURORA_FN(vkCmdDrawIndirect),
    AURORA_FN(vkCmdDrawIndexedIndirect),
    AURORA_FN(vkCmdDrawIndirectCount),
    AURORA_FN(vkCmdDrawIndexedIndirectCount),
    AURORA_FN(vkCmdDrawIndirectCountKHR),
    AURORA_FN(vkCmdDrawIndexedIndirectCountKHR),
    AURORA_FN(vkCmdBeginRenderPass),
    AURORA_FN(vkCmdEndRenderPass),
    AURORA_FN(vkCmdNextSubpass),
    AURORA_FN(vkCmdNextSubpass2),
    AURORA_FN(vkCmdBeginRendering),
    AURORA_FN(vkCmdEndRendering),
    AURORA_FN(vkCmdExecuteCommands),
    AURORA_FN(vkCmdClearColorImage),
    AURORA_FN(vkCmdClearDepthStencilImage),
    AURORA_FN(vkCmdCopyImageToBuffer),
    AURORA_FN(vkCmdCopyBufferToImage),
    AURORA_FN(vkCmdCopyImage),
    AURORA_FN(vkCmdBlitImage),
    AURORA_FN(vkCmdResolveImage),
    AURORA_FN(vkCmdCopyBuffer2),
    AURORA_FN(vkCmdCopyImage2),
    AURORA_FN(vkCmdCopyBufferToImage2),
    AURORA_FN(vkCmdCopyImageToBuffer2),
    AURORA_FN(vkCmdBlitImage2),
    AURORA_FN(vkCmdResolveImage2),
    AURORA_FN(vkCmdCopyBuffer2KHR),
    AURORA_FN(vkCmdCopyImage2KHR),
    AURORA_FN(vkCmdCopyBufferToImage2KHR),
    AURORA_FN(vkCmdCopyImageToBuffer2KHR),
    AURORA_FN(vkCmdBlitImage2KHR),
    AURORA_FN(vkCmdResolveImage2KHR),
    AURORA_FN(vkCreateRenderPass2),
    AURORA_FN(vkCmdCopyBuffer),
    AURORA_FN(vkCmdFillBuffer),
    AURORA_FN(vkCmdUpdateBuffer),
    AURORA_FN(vkCmdPipelineBarrier),
    AURORA_FN(vkCmdPipelineBarrier2),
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
    AURORA_FN(vkCreateQueryPool),
    AURORA_FN(vkDestroyQueryPool),
    AURORA_FN(vkResetQueryPool),
    AURORA_FN(vkGetQueryPoolResults),
    AURORA_FN(vkCmdResetQueryPool),
    AURORA_FN(vkCmdWriteTimestamp),
    AURORA_FN(vkCmdBeginQuery),
    AURORA_FN(vkCmdEndQuery),
    AURORA_FN(vkCmdCopyQueryPoolResults),
    AURORA_FN(vkCmdBeginConditionalRenderingEXT),
    AURORA_FN(vkCmdEndConditionalRenderingEXT),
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
        "vkGetPhysicalDeviceCooperativeMatrixFeaturesKHR",
        "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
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

const LayoutBinding* find_layout_binding(const VkPipelineLayout_T* layout,
                                         uint32_t set, uint32_t binding);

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
    auto image_array_extra = [](const LayoutBinding* lb) -> uint32_t {
        const bool image_array =
            (lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
             lb->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
             lb->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) &&
            lb->count > 1;
        return image_array ? 1u : 0u;
    };
    uint32_t slots = 0;
    for (const B& b : bindings) {
        const LayoutBinding* lb = find_layout_binding(layout, b.set, b.binding);
        if (!lb) {
            ICD_ERROR("internal error: missing layout binding");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        slots += (lb->count ? lb->count : 1) + image_array_extra(lb);
    }
    if (slots > aurora::abi::DESCRIPTOR_MAX_SLOTS) {
        ICD_ERROR("pipeline layout uses %u descriptor slots, max is %u", slots,
                  aurora::abi::DESCRIPTOR_MAX_SLOTS);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t cursor = 0;
    for (const B& b : bindings) {
        const LayoutBinding* lb = find_layout_binding(layout, b.set, b.binding);
        const uint32_t stride =
            (lb->count ? lb->count : 1) + image_array_extra(lb);
        if (lb->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            lb->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            if (cursor + stride > aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
                ICD_ERROR("pipeline layout sampled-image descriptors end at "
                          "slot %u, max is %u", cursor + stride,
                          aurora::abi::TEXTURE_DESCRIPTOR_MAX);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (lb->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
            cursor + stride > aurora::abi::STORAGE_IMAGE_DESCRIPTOR_MAX) {
            ICD_ERROR("pipeline layout storage-image descriptors end at slot "
                      "%u, max is %u", cursor + stride,
                      aurora::abi::STORAGE_IMAGE_DESCRIPTOR_MAX);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        layout->slot_offsets[{b.set, b.binding}] =
            aurora::abi::DESCRIPTOR_TABLE +
            cursor * aurora::abi::DESCRIPTOR_SLOT_BYTES;
        cursor += stride;
    }
    return VK_SUCCESS;
}

// Populate the bounded descriptorCount map consumed by the compiler for
// runtime-sized descriptor arrays (OpTypeRuntimeArray).  Fixed arrays still
// take their length from SPIR-V and are checked against the layout after
// compilation.
void collect_binding_counts(const VkPipelineLayout_T* layout,
                            aurora::CompileOptions* opts) {
    if (!layout || !opts) return;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        const VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl) continue;
        for (const LayoutBinding& lb : sl->bindings)
            opts->binding_counts[{s, lb.binding}] = lb.count;
    }
}

const LayoutBinding* find_layout_binding(const VkPipelineLayout_T* layout,
                                         uint32_t set, uint32_t binding) {
    if (!layout || set >= layout->set_layouts.size()) return nullptr;
    const VkDescriptorSetLayout_T* sl = layout->set_layouts[set];
    if (!sl) return nullptr;
    for (const LayoutBinding& lb : sl->bindings)
        if (lb.binding == binding) return &lb;
    return nullptr;
}

// Rejects a shader/layout descriptor-type mismatch instead of silently
// treating a storage image as a sampled image (or vice versa).  This is the
// pipeline-layout half of the storage-image validation; the runtime half
// checks usage bits, layout and format at dispatch.
bool validate_used_binding_kinds(const VkPipelineLayout_T* layout,
                                 const std::vector<aurora::BindingSlot>& used,
                                 std::string* error) {
    for (const aurora::BindingSlot& b : used) {
        const LayoutBinding* lb =
            find_layout_binding(layout, b.set, b.binding);
        if (!lb) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) +
                     " is used by the shader but missing from the pipeline "
                     "layout";
            return false;
        }
        bool ok = false;
        const char* want = "";
        switch (b.kind) {
            case aurora::BindingSlot::Kind::Buffer:
                ok = lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                     lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                     lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
                     lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
                want = "storage/uniform buffer";
                break;
            case aurora::BindingSlot::Kind::SampledImage:
                ok = lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                     lb->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                want = "combined/sampled image";
                break;
            case aurora::BindingSlot::Kind::StorageImage:
                ok = lb->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                want = "storage image";
                break;
            case aurora::BindingSlot::Kind::InputAttachment:
                ok = lb->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
                want = "input attachment";
                break;
        }
        if (!ok) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) + " is declared with type " +
                     std::to_string(static_cast<int>(lb->type)) +
                     " but the shader uses it as a " + want;
            return false;
        }
        // The constant-bank slot layout must agree exactly: the compiler
        // reserves one slot per shader-visible array element, the pipeline
        // layout reserves descriptorCount, and the next binding's offset is
        // derived from that count.
        if (b.count != lb->count) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) + " has descriptorCount " +
                     std::to_string(lb->count) +
                     " but the shader declares a " + std::to_string(b.count) +
                     "-element array";
            return false;
        }
    }
    return true;
}

struct ResolvedDescriptor {
    uint64_t address = 0;
    uint64_t range = 0;
    uint64_t buffer_size = 0;
    uint64_t base_offset = 0;
    bool valid = false;
};

bool resolve_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                        uint32_t element, ResolvedDescriptor* out,
                        bool* has_dynamic_offset = nullptr,
                        uint32_t* dynamic_offset = nullptr) {
    if (has_dynamic_offset) *has_dynamic_offset = false;
    if (dynamic_offset) *dynamic_offset = 0;
    for (const BoundDescriptorSet& bs : cmd.sets) {
        if (bs.set != set) continue;
        VkDescriptorSet_T* ds = bs.descriptor_set;
        if (!ds || ds->h.magic != kMagic) return false;
        const uint64_t key = (static_cast<uint64_t>(binding) << 32) | element;
        auto it = ds->buffers.find(key);
        if (it == ds->buffers.end()) return false;
        out->address = it->second.address;
        out->range = it->second.range;
        out->buffer_size = it->second.buffer_size;
        out->base_offset = it->second.base_offset;
        out->valid = it->second.valid;
        auto dit = bs.dynamic_offsets.find(key);
        if (dit != bs.dynamic_offsets.end()) {
            if (has_dynamic_offset) *has_dynamic_offset = true;
            if (dynamic_offset) *dynamic_offset = dit->second;
        }
        return true;
    }
    return false;
}

bool resolve_image_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                              uint32_t element, AuroraImageDesc* out) {
    for (const BoundDescriptorSet& bs : cmd.sets) {
        if (bs.set != set) continue;
        VkDescriptorSet_T* ds = bs.descriptor_set;
        if (!ds || ds->h.magic != kMagic) return false;
        const uint64_t key =
            (static_cast<uint64_t>(binding) << 32) | element;
        auto it = ds->images.find(key);
        if (it == ds->images.end()) return false;
        *out = it->second;
        return true;
    }
    return false;
}

bool ensure_robust_scratch(VkDevice_T* device, std::string* error) {
    if (!device->robust_load_addr) {
        std::string err;
        device->robust_load_addr =
            device->memory.allocate(aurora::abi::ROBUST_NULL_SCRATCH_BYTES, 64,
                                    &err);
        if (!device->robust_load_addr) {
            *error = "robust buffer scratch allocation failed: " + err;
            return false;
        }
    }
    if (!device->robust_store_addr) {
        std::string err;
        device->robust_store_addr =
            device->memory.allocate(aurora::abi::ROBUST_NULL_SCRATCH_BYTES, 64,
                                    &err);
        if (!device->robust_store_addr) {
            *error = "robust buffer scratch allocation failed: " + err;
            return false;
        }
    }
    return true;
}

uint64_t ensure_zero_texel(VkDevice_T* device, std::string* error) {
    if (device->zero_texel_addr) return device->zero_texel_addr;
    std::string err;
    const uint64_t base = device->memory.allocate(4096, 64, &err);
    if (!base) {
        *error = "null sampled-image descriptor allocation failed: " + err;
        return 0;
    }
    device->zero_texel_addr = base;
    return base;
}

// Conservative null sampled-image descriptor: a valid 1x1 descriptor over a
// zero-filled 4 KiB device page with nearest/clamp sampling, format matching
// the shader's sampled type (R8_UNORM + compare NEVER for shadow samplers),
// and the binding's array/cube/volume shape so normal sampling returns zero
// and in-range texel fetches return zero.  Out-of-range layer/volume
// coordinates still follow the documented deterministic code-3 policy.
bool fill_null_sampled_descriptor(VkDevice_T* device,
                                  const aurora::BindingSlot& b,
                                  uint32_t tex,
                                  std::vector<uint8_t>* constants,
                                  std::string* error) {
    if (static_cast<uint64_t>(tex) +
            aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
        constants->size()) {
        *error = "null TEX descriptor offset is outside the constant bank";
        return false;
    }
    const uint64_t base = ensure_zero_texel(device, error);
    if (!base) return false;
    uint8_t* d = constants->data() + tex;
    std::memset(d, 0, aurora::abi::TEXTURE_DESCRIPTOR_BYTES);
    const uint32_t one = 1;
    const uint32_t height = 1;
    const uint32_t row_pitch = 4;
    uint32_t format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
    if (b.sampled_depth)
        format = aurora::abi::TEXTURE_FORMAT_R8_UNORM;
    else if (b.sampled == aurora::BindingSlot::SampledType::Uint)
        format = aurora::abi::TEXTURE_FORMAT_RGBA8_UINT;
    else if (b.sampled == aurora::BindingSlot::SampledType::Sint)
        format = aurora::abi::TEXTURE_FORMAT_RGBA8_SINT;
    uint32_t high_word = 0;
    uint32_t flags = 0;
    if (b.sampled_volume) {
        high_word = aurora::abi::TEXTURE_MAX_DEPTH;
        flags |= aurora::abi::TEXTURE_FLAG_VOLUME;
    } else if (b.sampled_cube) {
        high_word = b.sampled_arrayed ? aurora::abi::TEXTURE_CUBE_MAX_LAYERS
                                      : aurora::abi::TEXTURE_CUBE_FACES;
        flags |= aurora::abi::TEXTURE_FLAG_CUBE;
        if (b.sampled_arrayed) flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
    } else if (b.sampled_arrayed) {
        high_word = aurora::abi::TEXTURE_MAX_LAYERS;
        flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
    }
    if (b.sampled_depth) {
        flags |= aurora::abi::TEXTURE_FLAG_COMPARE;
        // compare_op = VK_COMPARE_OP_NEVER (0): a shadow comparison yields
        // false/zero.
    }
    const uint32_t mip_word = (1u & 0xFFFFu) | (high_word << 16);
    std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
    std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &one, 4);
    std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
    std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch, 4);
    std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
    std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word, 4);
    std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
    return true;
}

VkResult fill_pipeline_descriptors(VkDevice_T* device, const Cmd& cmd,
                                   const VkPipeline_T* p,
                                   std::vector<uint8_t>* constants,
                                   std::string* error) {
    if (device->robust_buffer_access || device->null_descriptor) {
        if (!ensure_robust_scratch(device, error))
            return VK_ERROR_INITIALIZATION_FAILED;
        const uint64_t load_addr = device->robust_load_addr;
        const uint64_t store_addr = device->robust_store_addr;
        std::memcpy(constants->data() + aurora::abi::ROBUST_NULL_LOAD_ADDR,
                    &load_addr, 8);
        std::memcpy(constants->data() + aurora::abi::ROBUST_NULL_STORE_ADDR,
                    &store_addr, 8);
    }
    // G5.xb: publish the contiguous live-allocation window for the
    // compiler-emitted PhysicalStorageBuffer range/alignment guard.  The
    // fields live in previously unused constant-bank space (no MMIO/ISA
    // change) and are ignored by shaders that do not use BDA.
    {
        const std::vector<aurora::Memory::RegionInfo> regions =
            device->memory.regions();
        if (!regions.empty()) {
            uint64_t lo = ~uint64_t{0}, hi = 0;
            for (const aurora::Memory::RegionInfo& r : regions) {
                if (r.base < lo) lo = r.base;
                if (r.base + r.size > hi) hi = r.base + r.size;
            }
            if (lo != ~uint64_t{0} && hi > lo) {
                std::memcpy(constants->data() + aurora::abi::BDA_VALID_BASE,
                            &lo, 8);
                std::memcpy(constants->data() + aurora::abi::BDA_VALID_LIMIT,
                            &hi, 8);
            }
        }
    }
    const uint64_t zero = 0;

    auto fill_sampled_valid = [&](uint32_t slot_off,
                                  const aurora::BindingSlot& b,
                                  const AuroraImageDesc& img) -> VkResult {
            VkImage_T* image = img.view->image;
            const bool view_cube =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            const bool view_arrayed =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            const bool view_volume =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_3D;
            if (b.sampled_cube != view_cube) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_cube
                              ? " is a cube sampler and requires a "
                                "VK_IMAGE_VIEW_TYPE_CUBE/CUBE_ARRAY view"
                              : " is a non-cube sampler and cannot sample a "
                                "VK_IMAGE_VIEW_TYPE_CUBE/CUBE_ARRAY view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled_arrayed != view_arrayed) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_arrayed
                              ? " is an arrayed sampler and requires a "
                                "matching 2D_ARRAY/CUBE_ARRAY view"
                              : " is a non-arrayed sampler and requires a "
                                "matching 2D/CUBE view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled_volume != view_volume) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_volume
                              ? " is a 3D volume sampler (sampler3D) and "
                                "requires a VK_IMAGE_VIEW_TYPE_3D view"
                              : " is a non-volume sampler and cannot sample "
                                "a VK_IMAGE_VIEW_TYPE_3D view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_volume &&
                (image->info.imageType != VK_IMAGE_TYPE_3D ||
                 image->info.arrayLayers != 1 ||
                 image->info.extent.depth == 0 ||
                 image->info.extent.depth >
                     aurora::abi::TEXTURE_MAX_DEPTH)) {
                *error = "3D sampler requires a VK_IMAGE_TYPE_3D image with "
                         "arrayLayers=1 and depth in 1.." +
                         std::to_string(aurora::abi::TEXTURE_MAX_DEPTH);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_arrayed &&
                (img.view->layer_count == 0 ||
                 img.view->layer_count > 64)) {
                *error = "array view layer count is outside 1..64";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_cube &&
                ((image->info.flags &
                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0 ||
                 (view_arrayed ? ((img.view->layer_count % 6) != 0 ||
                                  img.view->layer_count > 60)
                               : img.view->layer_count != 6))) {
                *error = "cube sampler requires a cube-compatible image and "
                         "a 6-layer CUBE view or 6*N-layer CUBE_ARRAY view";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if ((image->info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0) {
                *error = "image for descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " lacks VK_IMAGE_USAGE_SAMPLED_BIT";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                image->layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "image for descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " is in layout " +
                         std::to_string(static_cast<int>(image->layout)) +
                         "; transition it to SHADER_READ_ONLY_OPTIMAL before "
                         "sampling";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool shadow_image =
                is_shadow_sample_format(image->info.format);
            const bool compare_on =
                img.sampler && img.sampler->compare_enable;
            if (compare_on && !shadow_image) {
                *error = "sampler compareEnable requires an R8/R16/D16/D32 "
                         "sampled image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (shadow_image && !compare_on) {
                *error = "sampled R8/R16/D16/D32 images need a sampler with "
                         "compareEnable";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool integer_image =
                is_integer_sampled_format(image->info.format);
            if (!is_sampled_color_format(image->info.format) &&
                !shadow_image && !integer_image) {
                *error = "sampled image must be RGBA8 UNORM/SRGB/UINT/SINT, "
                         "BC1/BC2/BC3/BC4/BC5, an ASTC LDR 2D footprint or a shadow "
                         "R8/R16/D16/D32 format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            // The SPIR-V sampled type must match the image format class:
            // usampler2D requires UINT, isampler2D requires SINT, and plain
            // sampler2D requires a non-integer format.
            if (b.sampled == aurora::BindingSlot::SampledType::Uint &&
                image->info.format != VK_FORMAT_R8G8B8A8_UINT) {
                *error = "usampler2D binding requires a "
                         "VK_FORMAT_R8G8B8A8_UINT sampled image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled == aurora::BindingSlot::SampledType::Sint &&
                image->info.format != VK_FORMAT_R8G8B8A8_SINT) {
                *error = "isampler2D binding requires a "
                         "VK_FORMAT_R8G8B8A8_SINT sampled image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled == aurora::BindingSlot::SampledType::Float &&
                integer_image) {
                *error = "float sampler2D binding cannot sample an integer "
                         "format image (use usampler2D/isampler2D)";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (integer_image) {
                if (image->info.mipLevels != 1 ||
                    (img.view->mip_levels && img.view->mip_levels != 1)) {
                    *error = "integer sampled images support exactly one mip "
                             "level (no mip/LOD sampling)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!img.sampler) {
                    *error = "integer sampled image is missing its sampler";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.sampler->filter != VK_FILTER_NEAREST) {
                    *error = "integer sampled images require "
                             "VK_FILTER_NEAREST (linear filtering is invalid "
                             "for integer formats)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.sampler->mipmap_mode !=
                    VK_SAMPLER_MIPMAP_MODE_NEAREST) {
                    *error = "integer sampled images require nearest "
                             "mipmapMode (no mip LOD sampling)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.sampler->compare_enable) {
                    *error = "integer sampled images do not support "
                             "compareEnable";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.sampler->max_anisotropy > 1) {
                    *error = "integer sampled images do not support "
                             "anisotropy";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const VkBorderColor bc = img.sampler->border_color;
                if (bc != VK_BORDER_COLOR_INT_TRANSPARENT_BLACK &&
                    bc != VK_BORDER_COLOR_INT_OPAQUE_BLACK &&
                    bc != VK_BORDER_COLOR_INT_OPAQUE_WHITE) {
                    *error = "integer sampled images require an integer border "
                             "colour (VK_BORDER_COLOR_INT_*)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            } else if (!shadow_image) {
                const VkBorderColor bc =
                    img.sampler ? img.sampler->border_color
                                : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                if (bc == VK_BORDER_COLOR_INT_TRANSPARENT_BLACK ||
                    bc == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
                    bc == VK_BORDER_COLOR_INT_OPAQUE_WHITE) {
                    *error = "non-integer sampled images require a float "
                             "border colour (VK_BORDER_COLOR_FLOAT_*)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            const uint32_t tex = aurora::abi::texture_descriptor_offset(
                slot_off);
            if (static_cast<uint64_t>(tex) +
                    aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
                constants->size()) {
                *error = "TEX descriptor offset is outside the constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint64_t base =
                image->device_address +
                static_cast<uint64_t>(img.view->base_array_layer) *
                    image_layer_size(image);
            const uint32_t width = image->info.extent.width;
            const uint32_t height = image->info.extent.height;
            const uint32_t depth = image->info.extent.depth;
            const uint32_t row_pitch = static_cast<uint32_t>(image->row_pitch);
            const uint32_t filter = img.sampler &&
                                            img.sampler->filter ==
                                                VK_FILTER_LINEAR
                                        ? 1u
                                        : 0u;
            auto wrap_mode = [](VkSamplerAddressMode m) -> uint32_t {
                switch (m) {
                    case VK_SAMPLER_ADDRESS_MODE_REPEAT:
                        return aurora::abi::TEXTURE_ADDRESS_REPEAT;
                    case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
                        return aurora::abi::TEXTURE_ADDRESS_MIRROR;
                    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
                        return aurora::abi::TEXTURE_ADDRESS_BORDER;
                    default:
                        return aurora::abi::TEXTURE_ADDRESS_CLAMP;
                }
            };
            const uint32_t wrap_u =
                img.sampler ? wrap_mode(img.sampler->address_u)
                            : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            const uint32_t wrap_v =
                img.sampler ? wrap_mode(img.sampler->address_v)
                            : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            const uint32_t wrap_w =
                img.sampler ? wrap_mode(img.sampler->address_w)
                            : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            uint8_t* d = constants->data() + tex;
            std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
            std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &width, 4);
            std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch, 4);
            std::memcpy(d + aurora::abi::TEXTURE_FILTER, &filter, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_U, &wrap_u, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_V, &wrap_v, 4);
            uint32_t format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
            bool srgb = false;
            switch (image->info.format) {
                case VK_FORMAT_R8G8B8A8_UNORM:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
                    break;
                case VK_FORMAT_R8G8B8A8_SRGB:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_R8G8B8A8_UINT:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_UINT;
                    break;
                case VK_FORMAT_R8G8B8A8_SINT:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_SINT;
                    break;
                case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC1_UNORM;
                    break;
                case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC1_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC2_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC2_UNORM;
                    break;
                case VK_FORMAT_BC2_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC2_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC3_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC3_UNORM;
                    break;
                case VK_FORMAT_BC3_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC3_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC4_UNORM;
                    break;
                case VK_FORMAT_BC5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC5_UNORM;
                    break;
                case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_4X4_UNORM;
                    break;
                case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_4X4_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X8_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X4_UNORM;
                    break;
                case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X4_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X8_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X10_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X10_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X10_UNORM;
                    break;
                case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X10_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X12_UNORM;
                    break;
                case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X12_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_R8_UNORM:
                    format = aurora::abi::TEXTURE_FORMAT_R8_UNORM;
                    break;
                case VK_FORMAT_R16_UNORM:
                    format = aurora::abi::TEXTURE_FORMAT_R16_UNORM;
                    break;
                case VK_FORMAT_D16_UNORM:
                    format = aurora::abi::TEXTURE_FORMAT_D16_UNORM;
                    break;
                case VK_FORMAT_D32_SFLOAT:
                    format = aurora::abi::TEXTURE_FORMAT_D32_SFLOAT;
                    break;
                default:
                    *error =
                        "sampled image format has no TEX descriptor encoding";
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
            // The view's level range bounds sampling; the descriptor layout is
            // the image's packed ladder starting at mip 0.
            const uint32_t mip_count = img.view->mip_levels
                                           ? img.view->mip_levels
                                           : 1u;
            const uint32_t layer_count =
                (view_cube || view_arrayed) ? img.view->layer_count : 0u;
            const uint32_t high_word = view_volume ? depth : layer_count;
            const uint32_t mip_word =
                (mip_count & 0xFFFFu) | (high_word << 16);
            const uint32_t mip_stride = 0;  // packed ladder (ICD layout)
            std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word, 4);
            std::memcpy(d + aurora::abi::TEXTURE_MIP_STRIDE, &mip_stride, 4);
            uint32_t flags = 0;
            if (view_cube) flags |= aurora::abi::TEXTURE_FLAG_CUBE;
            if (view_arrayed) flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
            if (view_volume) {
                flags |= aurora::abi::TEXTURE_FLAG_VOLUME;
                flags |= wrap_w << aurora::abi::TEXTURE_ADDRESS_W_SHIFT;
            }
            if (srgb) flags |= aurora::abi::TEXTURE_FLAG_SRGB;
            if (img.sampler &&
                img.sampler->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
                flags |= aurora::abi::TEXTURE_FLAG_TRILINEAR;
            if (img.sampler && img.sampler->max_anisotropy > 1) {
                const uint32_t code =
                    img.sampler->max_anisotropy >= 8 ? 3u
                    : img.sampler->max_anisotropy >= 4 ? 2u
                                                        : 1u;
                flags |= code << aurora::abi::TEXTURE_ANISO_SHIFT;
            }
            if (compare_on) {
                flags |= aurora::abi::TEXTURE_FLAG_COMPARE;
                flags |= static_cast<uint32_t>(img.sampler->compare_op)
                         << aurora::abi::TEXTURE_COMPARE_OP_SHIFT;
            }
            if (wrap_u == aurora::abi::TEXTURE_ADDRESS_BORDER ||
                wrap_v == aurora::abi::TEXTURE_ADDRESS_BORDER) {
                uint32_t border = 0;
                if (img.sampler) {
                    switch (img.sampler->border_color) {
                        case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
                        case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
                            border = 1;
                            break;
                        case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
                        case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
                            border = 2;
                            break;
                        default:
                            border = 0;
                            break;
                    }
                }
                flags |= border << aurora::abi::TEXTURE_BORDER_SHIFT;
            }
            // G6.6f: the implicit LOD is computed by TEX.GRAD on the RTL from
            // the fragment UV derivatives.  The descriptor carries the Q4.4
            // mipLodBias plus the sampler [minLod, maxLod] clamp, quantized
            // to integer mip levels (15 saturates to mipCount-1, i.e.
            // VK_LOD_CLAMP_NONE).  Neither value is folded into the bias.
            float bias = img.sampler ? img.sampler->mip_lod_bias : 0.0f;
            if (!(bias >= -8.0f)) bias = -8.0f;  // also maps NaN to -8
            if (bias > 7.9375f) bias = 7.9375f;
            const int32_t bias_q44 = static_cast<int32_t>(std::lround(bias * 16.0f));
            flags |= static_cast<uint32_t>(bias_q44 & 0xff)
                     << aurora::abi::TEXTURE_LOD_BIAS_SHIFT;
            auto clamp_lod = [](float x, float fallback) -> uint32_t {
                if (!(x == x)) x = fallback;  // NaN
                if (x < 0.0f) x = 0.0f;
                if (x > 15.0f) x = 15.0f;
                return static_cast<uint32_t>(std::lround(x));
            };
            uint32_t min_lod = clamp_lod(
                img.sampler ? img.sampler->min_lod : 0.0f, 0.0f);
            uint32_t max_lod = clamp_lod(
                img.sampler ? img.sampler->max_lod : 15.0f, 15.0f);
            if (min_lod > max_lod) min_lod = max_lod;
            flags |= min_lod << aurora::abi::TEXTURE_MIN_LOD_SHIFT;
            flags |= max_lod << aurora::abi::TEXTURE_MAX_LOD_SHIFT;
            std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
            // Keep the descriptor-table slot populated with the whole image
            // range (base of layer 0, not the view's layer offset) too, so a
            // shader that loads the slot as a buffer address sees a valid (if
            // unused) range rather than a stale value.
            const uint64_t image_base = image->device_address;
            std::memcpy(constants->data() + slot_off, &image_base,
                        8);
            std::memcpy(constants->data() + slot_off + 8,
                        &image->size, 8);
            return VK_SUCCESS;
    };

    auto fill_storage_valid = [&](uint32_t slot_off,
                                  const aurora::BindingSlot& b,
                                  const AuroraImageDesc& img) -> VkResult {
            VkImage_T* image = img.view->image;
            if (img.view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                image->info.arrayLayers != 1) {
                *error = "storage image descriptor requires a non-arrayed 2D "
                         "view";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if ((image->info.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0) {
                *error = "image for descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " lacks VK_IMAGE_USAGE_STORAGE_BIT";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "storage image for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) + " is in layout " +
                         std::to_string(static_cast<int>(image->layout)) +
                         "; transition it to GENERAL before dispatch";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (img.layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "storage image descriptor for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) + " declares layout " +
                         std::to_string(static_cast<int>(img.layout)) +
                         "; update it with VK_IMAGE_LAYOUT_GENERAL";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkFormat expect_format = VK_FORMAT_R8G8B8A8_UNORM;
            uint32_t fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
            const char* expect_name = "RGBA8_UNORM";
            switch (b.storage_format) {
                case aurora::BindingSlot::StorageFormat::Rgba8Unorm:
                    expect_format = VK_FORMAT_R8G8B8A8_UNORM;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
                    expect_name = "RGBA8_UNORM";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Uint:
                    expect_format = VK_FORMAT_R32_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_UINT;
                    expect_name = "R32_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Sint:
                    expect_format = VK_FORMAT_R32_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SINT;
                    expect_name = "R32_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16f:
                    expect_format = VK_FORMAT_R16G16B16A16_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16F;
                    expect_name = "RGBA16F";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba8Uint:
                    expect_format = VK_FORMAT_R8G8B8A8_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UINT;
                    expect_name = "RGBA8_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba8Sint:
                    expect_format = VK_FORMAT_R8G8B8A8_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_SINT;
                    expect_name = "RGBA8_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Sfloat:
                    expect_format = VK_FORMAT_R32_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SFLOAT;
                    expect_name = "R32_SFLOAT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16Uint:
                    expect_format = VK_FORMAT_R16G16B16A16_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_UINT;
                    expect_name = "RGBA16_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16Sint:
                    expect_format = VK_FORMAT_R16G16B16A16_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_SINT;
                    expect_name = "RGBA16_SINT";
                    break;
                default:
                    *error = "unknown storage-image format metadata " +
                             std::to_string(
                                 static_cast<uint32_t>(b.storage_format));
                    return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->info.format != expect_format) {
                *error = std::string("storage image descriptor format "
                                     "mismatch: shader expects ") +
                         expect_name + " but the bound image is format " +
                         std::to_string(static_cast<int>(image->info.format));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->info.mipLevels != 1 ||
                image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                *error = "storage image must be 1x, mipLevels=1";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t desc = aurora::abi::storage_image_descriptor_offset(
                slot_off);
            if (static_cast<uint64_t>(desc) +
                    aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                constants->size()) {
                *error = "storage-image descriptor offset is outside the "
                         "constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint64_t base = image->device_address;
            const uint32_t width = image->info.extent.width;
            const uint32_t height = image->info.extent.height;
            const uint32_t row_pitch = static_cast<uint32_t>(image->row_pitch);
            const uint32_t zero = 0;
            uint8_t* d = constants->data() + desc;
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_BASE, &base, 8);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_WIDTH, &width, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_HEIGHT, &height, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_ROW_PITCH, &row_pitch,
                        4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FORMAT, &fmt, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS, &zero, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS + 4, &zero, 4);
            // Also publish the image range in the ordinary descriptor slot so
            // the address is visible if the shader ever loads it as a buffer.
            std::memcpy(constants->data() + slot_off, &base, 8);
            std::memcpy(constants->data() + slot_off + 8,
                        &image->size, 8);
            return VK_SUCCESS;
    };

    std::vector<VkImage_T*> storage_images_used;
    std::vector<VkImage_T*> read_images_used;
    for (const aurora::BindingSlot& b : p->used_bindings) {
        const uint32_t bc = b.count ? b.count : 1;
        uint32_t effective = bc;
        bool partially_bound = false;
        for (const BoundDescriptorSet& kv : cmd.sets) {
            if (kv.set != b.set) continue;
            VkDescriptorSet_T* ds = kv.descriptor_set;
            if (!ds || ds->h.magic != kMagic) continue;
            auto vit = ds->variable_counts.find(b.binding);
            if (vit != ds->variable_counts.end()) effective = vit->second;
            if (!ds->layout) continue;
            for (const LayoutBinding& lb : ds->layout->bindings)
                if (lb.binding == b.binding &&
                    (lb.flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
                    partially_bound = true;
        }
        auto allow_null_at = [&](uint32_t e) {
            return partially_bound || device->null_descriptor || e >= effective;
        };
        if (b.kind == aurora::BindingSlot::Kind::InputAttachment) {
            const VkRenderPass_T* rp = cmd.render_pass;
            if (!rp || cmd.subpass >= rp->subpasses.size()) {
                *error = "input attachment binding requires an active "
                         "render-pass subpass";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const VkRenderSubpassDesc& sub = rp->subpasses[cmd.subpass];
            if (b.input_attachment_index >= sub.inputs.size()) {
                *error = "shader input attachment index " +
                         std::to_string(b.input_attachment_index) +
                         " is outside the active subpass input attachments";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t att =
                sub.inputs[b.input_attachment_index].attachment;
            VkImageView_T* expect_view = nullptr;
            if (cmd.framebuffer && att < cmd.framebuffer->color_views.size())
                expect_view = cmd.framebuffer->color_views[att];
            if (expect_view &&
                (att == 0 && !cmd.framebuffer->color_view &&
                 !cmd.framebuffer->color_views.empty()))
                expect_view = cmd.framebuffer->color_views[0];
            if (!expect_view) {
                *error = "active framebuffer has no input attachment view for "
                         "attachment " + std::to_string(att);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "input-attachment descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool found =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img);
                const bool ok =
                    found && img.valid &&
                    img.type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
                    img.view == expect_view && img.view && img.view->image &&
                    img.view->image->bound &&
                    img.layout ==
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (!ok) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a matching SHADER_READ_ONLY_OPTIMAL "
                             "input attachment for subpass " +
                             std::to_string(cmd.subpass);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkImage_T* image = img.view->image;
                read_images_used.push_back(image);
                const uint32_t tex =
                    aurora::abi::texture_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(tex) +
                        aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "input-attachment TEX descriptor offset is "
                             "outside the constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                uint8_t* d = constants->data() + tex;
                std::memset(d, 0, aurora::abi::TEXTURE_DESCRIPTOR_BYTES);
                const uint64_t base = image->device_address;
                const uint32_t width = image->info.extent.width;
                const uint32_t height = image->info.extent.height;
                const uint32_t row_pitch =
                    static_cast<uint32_t>(image->row_pitch);
                const uint32_t format =
                    aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
                const uint32_t mip_word = 1u;  // one level, no layers
                const uint32_t flags = 0;      // nearest, clamp, no compare
                std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
                std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &width, 4);
                std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
                std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
                std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
                std::memcpy(constants->data() + slot_off, &base, 8);
                std::memcpy(constants->data() + slot_off + 8, &image->size,
                            8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::StorageImage) {
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "storage-image descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool ok =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img) &&
                    img.valid && img.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    img.view && img.view->image && img.view->image->bound;
                if (!ok) {
                    if (allow_null_at(e)) {
                        const uint32_t desc =
                            aurora::abi::storage_image_descriptor_offset(
                                slot_off);
                        if (static_cast<uint64_t>(desc) +
                                aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                            constants->size()) {
                            *error = "storage-image descriptor offset is "
                                     "outside the constant bank";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        std::memset(constants->data() + desc, 0,
                                    aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                        std::memcpy(constants->data() + slot_off, &zero, 8);
                        std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                        continue;
                    }
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound storage image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const VkResult r = fill_storage_valid(slot_off, b, img);
                if (r != VK_SUCCESS) return r;
                storage_images_used.push_back(img.view->image);
            }
            if (bc > 1) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    bc * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "storage-image null slot is outside the constant "
                             "bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t desc =
                    aurora::abi::storage_image_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(desc) +
                        aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "storage-image null descriptor offset is outside "
                             "the constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::memset(constants->data() + desc, 0,
                            aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                std::memcpy(constants->data() + slot_off, &zero, 8);
                std::memcpy(constants->data() + slot_off + 8, &zero, 8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::SampledImage) {
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "sampled-image descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool found =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img);
                if (!found || !img.valid) {
                    if (allow_null_at(e)) {
                        const uint32_t tex =
                            aurora::abi::texture_descriptor_offset(slot_off);
                        if (!fill_null_sampled_descriptor(device, b, tex,
                                                          constants, error))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        std::memcpy(constants->data() + slot_off, &zero, 8);
                        std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                        continue;
                    }
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound sampled image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                    img.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a sampled-image descriptor";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!img.view || !img.view->image ||
                    !img.view->image->bound) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound sampled image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const VkResult r = fill_sampled_valid(slot_off, b, img);
                if (r != VK_SUCCESS) return r;
                read_images_used.push_back(img.view->image);
            }
            if (bc > 1) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    bc * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "sampled-image null slot is outside the constant "
                             "bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t tex =
                    aurora::abi::texture_descriptor_offset(slot_off);
                if (!fill_null_sampled_descriptor(device, b, tex, constants,
                                                  error))
                    return VK_ERROR_INITIALIZATION_FAILED;
                std::memcpy(constants->data() + slot_off, &zero, 8);
                std::memcpy(constants->data() + slot_off + 8, &zero, 8);
            }
            continue;
        }
        // Storage/uniform buffers (possibly a descriptor array).
        for (uint32_t e = 0; e < bc; ++e) {
            const uint32_t slot_off =
                b.const_bank_offset + e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
            if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                constants->size()) {
                *error = "descriptor array slot is outside the constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ResolvedDescriptor d;
            bool dynamic = false;
            uint32_t dynamic_offset = 0;
            const bool present =
                e < effective &&
                resolve_descriptor(cmd, b.set, b.binding, e, &d, &dynamic,
                                   &dynamic_offset) &&
                d.valid;
            if (!present) {
                if (allow_null_at(e)) {
                    std::memcpy(constants->data() + slot_off, &zero, 8);
                    std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                    continue;
                }
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " element " + std::to_string(e) +
                         " is not bound/written before the command";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (dynamic) {
                if (d.base_offset > d.buffer_size ||
                    dynamic_offset > d.buffer_size - d.base_offset ||
                    d.range > d.buffer_size - d.base_offset - dynamic_offset) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " dynamic offset " +
                             std::to_string(dynamic_offset) +
                             " with descriptor offset " +
                             std::to_string(d.base_offset) + " range " +
                             std::to_string(d.range) + " exceeds the " +
                             std::to_string(d.buffer_size) +
                             "-byte buffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                d.address += dynamic_offset;
            }
            std::memcpy(constants->data() + slot_off, &d.address, 8);
            std::memcpy(constants->data() + slot_off + 8, &d.range, 8);
        }
    }
    // Bounded aliasing rule: an image may be bound by multiple storage-image
    // descriptors, but the same image may not be simultaneously used as a
    // storage image and as a sampled/combined/input-attachment image in one
    // dispatch (the storage path has no read/write hazard tracking).
    for (VkImage_T* s : storage_images_used) {
        for (VkImage_T* r : read_images_used) {
            if (s == r) {
                *error = "storage image aliases a sampled/input image in the "
                         "same dispatch; alias-free bindings are required";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }
    return VK_SUCCESS;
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

    VkResult fill = fill_pipeline_descriptors(device, cmd, p,
                                              &kernel.constants, error);
    if (fill != VK_SUCCESS) return fill;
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

// ---------------------------------------------------------------------------
// Indirect command arguments
// ---------------------------------------------------------------------------
//
// The Aurora device heap is host-visible UMA: the bytes the CP/RTL model sees
// and the bytes `Memory::read` returns are the same allocation image.  The ICD
// reads the argument block from that image at submit time (not record time),
// so the application may update it between recording and submission, and then
// feeds the parsed counts into the same execute_draw()/execute_dispatch()
// routine as the direct command.  On the RTL backend the actual raster/shade/
// ROP and AISA execution therefore still happens in the model; only the
// argument fetch is host glue, because the RTL CP has no indirect-argument
// fetch command.
VkResult read_indirect_block(VkDevice_T* device, VkBuffer_T* buffer,
                             uint64_t offset, void* dst, size_t bytes,
                             const char* what, std::string* error) {
    if (!buffer || !is_obj(&buffer->h, ObjType::Buffer)) {
        *error = std::string(what) + ": the indirect buffer is not a VkBuffer";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!buffer->bound) {
        *error = std::string(what) +
                 ": the indirect buffer is not bound to device memory";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!(buffer->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)) {
        *error = std::string(what) +
                 ": the buffer was not created with "
                 "VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (offset % 4 != 0) {
        *error = std::string(what) + ": offset " + std::to_string(offset) +
                 " is not 4-byte aligned";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (offset > buffer->size || bytes > buffer->size - offset) {
        *error = std::string(what) + ": argument range [" +
                 std::to_string(offset) + ", +" + std::to_string(bytes) +
                 ") is outside the " + std::to_string(buffer->size) +
                 "-byte buffer";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    if (!device->memory.read(buffer->device_address + offset, dst, bytes,
                             &err)) {
        *error = std::string(what) + ": " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

// Expands one recorded indirect draw into the direct-draw commands the backend
// already executes.  drawCount/maxDrawCount is bounded at record time; the
// count buffer (VK_KHR_draw_indirect_count) is read here and clamped to that
// bound.
VkResult expand_indirect_draws(VkDevice_T* device, const Cmd& cmd,
                               std::vector<Cmd>* draws, std::string* error) {
    draws->clear();
    uint32_t count = cmd.indirect_draw_count;
    if (cmd.indirect_count) {
        uint32_t device_count = 0;
        VkResult r = read_indirect_block(device, cmd.indirect_count_buffer,
                                         cmd.indirect_count_offset,
                                         &device_count, sizeof device_count,
                                         "vkCmdDraw*IndirectCount", error);
        if (r != VK_SUCCESS) return r;
        count = std::min(count, device_count);
    }
    const size_t struct_bytes =
        cmd.indexed ? sizeof(VkDrawIndexedIndirectCommand)
                    : sizeof(VkDrawIndirectCommand);
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t offset =
            cmd.indirect_offset + static_cast<uint64_t>(i) * cmd.indirect_stride;
        Cmd d = cmd;
        d.indirect = false;
        d.indirect_count = false;
        d.indirect_buffer = nullptr;
        d.indirect_count_buffer = nullptr;
        if (!cmd.indexed) {
            VkDrawIndirectCommand a{};
            VkResult r = read_indirect_block(
                device, cmd.indirect_buffer, offset, &a, struct_bytes,
                "vkCmdDrawIndirect", error);
            if (r != VK_SUCCESS) return r;
            if (a.instanceCount == 0) continue;
            if (a.instanceCount > kMaxInstanceCount) {
                *error = "vkCmdDrawIndirect: instanceCount=" +
                         std::to_string(a.instanceCount) + " exceeds the "
                         "backend limit of " +
                         std::to_string(kMaxInstanceCount) +
                         " instances per draw";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.firstInstance >
                0xFFFFFFFFu - (a.instanceCount - 1u)) {
                *error = "vkCmdDrawIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " + instanceCount=" +
                         std::to_string(a.instanceCount) +
                         " overflows the 32-bit instance index range";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.vertexCount == 0) continue;
            d.indexed = false;
            d.vertex_count = a.vertexCount;
            d.first_vertex = a.firstVertex;
            d.instance_count = a.instanceCount;
            d.first_instance = a.firstInstance;
        } else {
            VkDrawIndexedIndirectCommand a{};
            VkResult r = read_indirect_block(
                device, cmd.indirect_buffer, offset, &a, struct_bytes,
                "vkCmdDrawIndexedIndirect", error);
            if (r != VK_SUCCESS) return r;
            if (a.instanceCount == 0) continue;
            if (a.instanceCount > kMaxInstanceCount) {
                *error = "vkCmdDrawIndexedIndirect: instanceCount=" +
                         std::to_string(a.instanceCount) + " exceeds the "
                         "backend limit of " +
                         std::to_string(kMaxInstanceCount) +
                         " instances per draw";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.firstInstance >
                0xFFFFFFFFu - (a.instanceCount - 1u)) {
                *error = "vkCmdDrawIndexedIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " + instanceCount=" +
                         std::to_string(a.instanceCount) +
                         " overflows the 32-bit instance index range";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.indexCount == 0) continue;
            d.indexed = true;
            d.index_count = a.indexCount;
            d.first_index = a.firstIndex;
            d.vertex_offset = a.vertexOffset;
            d.instance_count = a.instanceCount;
            d.first_instance = a.firstInstance;
        }
        draws->push_back(std::move(d));
    }
    return VK_SUCCESS;
}

// Reads one VkDispatchIndirectCommand and applies the advertised workgroup
// limits.  A zero dimension is legal and means no work, like a direct
// dispatch with a zero count.
VkResult resolve_indirect_dispatch(VkDevice_T* device, const Cmd& cmd,
                                   Cmd* out, bool* has_work,
                                   std::string* error) {
    VkDispatchIndirectCommand a{};
    VkResult r = read_indirect_block(device, cmd.indirect_buffer,
                                     cmd.indirect_offset, &a, sizeof a,
                                     "vkCmdDispatchIndirect", error);
    if (r != VK_SUCCESS) return r;
    *out = cmd;
    out->indirect = false;
    out->indirect_count = false;
    out->indirect_buffer = nullptr;
    out->indirect_count_buffer = nullptr;
    *has_work = a.x != 0 && a.y != 0 && a.z != 0;
    if (!*has_work) return VK_SUCCESS;
    const VkPhysicalDeviceLimits& l = physical_device()->props.limits;
    if (a.x > l.maxComputeWorkGroupCount[0] ||
        a.y > l.maxComputeWorkGroupCount[1] ||
        a.z > l.maxComputeWorkGroupCount[2]) {
        *error = "vkCmdDispatchIndirect: groupCount (" + std::to_string(a.x) +
                 ", " + std::to_string(a.y) + ", " + std::to_string(a.z) +
                 ") exceeds maxComputeWorkGroupCount (" +
                 std::to_string(l.maxComputeWorkGroupCount[0]) + ", " +
                 std::to_string(l.maxComputeWorkGroupCount[1]) + ", " +
                 std::to_string(l.maxComputeWorkGroupCount[2]) + ")";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint64_t total_workgroups =
        static_cast<uint64_t>(a.x) * a.y * a.z;
    if (total_workgroups > aurora::kAisaMaxTotalWorkgroups) {
        *error = "vkCmdDispatchIndirect: total workgroup count " +
                 std::to_string(total_workgroups) +
                 " overflows the 32-bit workgroup index (max " +
                 std::to_string(aurora::kAisaMaxTotalWorkgroups) + ")";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    out->gx = a.x;
    out->gy = a.y;
    out->gz = a.z;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Graphics execution: staging, shader stages, rasterizer and ROP
// ---------------------------------------------------------------------------

struct ScratchAllocation {
    aurora::Memory* memory = nullptr;
    uint64_t base = 0;

    ~ScratchAllocation() {
        if (base && memory) {
            std::string err;
            memory->release(base, &err);
        }
    }
    bool alloc(aurora::Memory* m, size_t bytes, std::string* error,
               size_t alignment = 16) {
        memory = m;
        base = m->allocate(bytes, alignment, error);
        return base != 0;
    }
};

uint8_t* image_pixels(VkDevice_T* device, VkImage_T* image,
                      std::string* error) {
    return static_cast<uint8_t*>(device->memory.host_pointer(
        image->device_address, static_cast<size_t>(image->size), error));
}

uint32_t image_sample_count(const VkImage_T* image) {
    switch (image->info.samples) {
        case VK_SAMPLE_COUNT_8_BIT: return 8u;
        case VK_SAMPLE_COUNT_4_BIT: return 4u;
        default: return 1u;
    }
}

VkResult execute_clear_color(VkDevice_T* device, VkImage_T* image,
                             const VkClearColorValue& color,
                             std::string* error) {
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "vkCmdClearColorImage: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (!is_color_attachment_format(image->info.format)) {
        *error = "vkCmdClearColorImage: format " +
                 std::to_string(static_cast<int>(image->info.format)) +
                 " is not a ROP v2 colour attachment";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const uint32_t bpp = format_bytes_per_pixel(image->info.format);
    uint32_t w0 = 0, w1 = 0;
    pack_color_storage(image->info.format, color.float32, &w0, &w1);
    const uint32_t width = image->info.extent.width;
    const uint32_t height = image->info.extent.height;
    const uint32_t samples = image_sample_count(image);
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* row = pixels + static_cast<uint64_t>(y) * image->row_pitch;
        for (uint32_t x = 0; x < width; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                uint8_t* dst = row + static_cast<uint64_t>(x * samples + s) *
                                         bpp;
                std::memcpy(dst, &w0, 4);
                if (bpp == 8) std::memcpy(dst + 4, &w1, 4);
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_clear_depth(VkDevice_T* device, VkImage_T* image,
                             float depth, uint8_t stencil, bool clear_depth,
                             bool clear_stencil, std::string* error) {
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "depth clear: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t width = image->info.extent.width;
    const uint32_t height = image->info.extent.height;
    const uint32_t samples = image_sample_count(image);
    const VkFormat format = image->info.format;
    // Vulkan clamps depth clears to [0, 1] before conversion.
    float value = depth;
    if (!(value >= 0.0f)) value = 0.0f;  // also maps NaN to 0
    if (value > 1.0f) value = 1.0f;
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* row = pixels + static_cast<uint64_t>(y) * image->row_pitch;
        for (uint32_t x = 0; x < width; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                uint8_t* dst = row + static_cast<uint64_t>(x * samples + s) *
                                         format_bytes_per_pixel(format);
                if (format == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t old = 0;
                    std::memcpy(&old, dst, 4);
                    const uint32_t depth_bits =
                        clear_depth ? depth24_from_float(value) & 0xFFFFFFu
                                    : (old & 0xFFFFFFu);
                    const uint32_t stencil_byte =
                        clear_stencil ? static_cast<uint32_t>(stencil)
                                      : (old >> 24);
                    const uint32_t packed =
                        depth_bits | (stencil_byte << 24);
                    std::memcpy(dst, &packed, 4);
                } else if (format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                    if (clear_depth) std::memcpy(dst, &value, 4);
                    if (clear_stencil) dst[4] = stencil;
                } else if (clear_depth) {
                    std::memcpy(dst, &value, 4);
                }
            }
        }
    }
    return VK_SUCCESS;
}

// Resolves an Nx colour attachment into a 1x matching-format image.  Every
// resolved texel is the exact per-field average round((s0+...+sN-1)/N) in the
// format's stored representation: RGBA8/sRGB8_ALPHA8 average each stored 8-bit
// channel byte (sRGB stays encoded), RGB10A2 averages its 10:10:10:2 fields,
// and RGBA16 averages its four 16-bit fields.  Uncovered samples keep the
// clear/load value, so edges blend with the background without bleeding.
VkResult execute_resolve_color(VkDevice_T* device, VkImage_T* src,
                               VkImage_T* dst, std::string* error) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
        !is_obj(&dst->h, ObjType::Image)) {
        *error = "resolve: invalid source/destination image";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!src->bound || !dst->bound) {
        *error = "resolve: source/destination image is not bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t src_samples = image_sample_count(src);
    if ((src_samples != 4 && src_samples != 8) ||
        image_sample_count(dst) != 1) {
        *error = "resolve: source must be 4x or 8x and destination 1x";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!is_color_attachment_format(src->info.format) ||
        src->info.format != dst->info.format) {
        *error = "resolve: only matching ROP colour-attachment formats are "
                 "supported";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (src->info.extent.width != dst->info.extent.width ||
        src->info.extent.height != dst->info.extent.height) {
        *error = "resolve: source and destination extents differ";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t width = src->info.extent.width;
    const uint32_t height = src->info.extent.height;
    const VkFormat fmt = src->info.format;
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* srow =
            sp + static_cast<uint64_t>(y) * src->row_pitch;
        uint8_t* drow = dp + static_cast<uint64_t>(y) * dst->row_pitch;
        for (uint32_t x = 0; x < width; ++x) {
            if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
                uint32_t out[4] = {0, 0, 0, 0};
                for (int ch = 0; ch < 4; ++ch) {
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < src_samples; ++s) {
                        const uint8_t* p =
                            srow + (static_cast<uint64_t>(src_samples * x + s)) * 8;
                        uint32_t lo = 0, hi = 0;
                        std::memcpy(&lo, p, 4);
                        std::memcpy(&hi, p + 4, 4);
                        const uint32_t v = ch < 2 ? lo : hi;
                        sum += (v >> (16 * (ch & 1))) & 0xFFFFu;
                    }
                    out[ch] = ((sum + src_samples / 2) / src_samples) & 0xFFFFu;
                }
                uint32_t lo = out[0] | (out[1] << 16);
                uint32_t hi = out[2] | (out[3] << 16);
                std::memcpy(drow + 8ull * x, &lo, 4);
                std::memcpy(drow + 8ull * x + 4, &hi, 4);
                continue;
            }
            if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
                uint32_t out = 0;
                for (int f = 0; f < 4; ++f) {
                    const int off = f == 3 ? 30 : f * 10;
                    const uint32_t mask = f == 3 ? 0x3u : 0x3FFu;
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < src_samples; ++s) {
                        const uint8_t* p =
                            srow + (static_cast<uint64_t>(src_samples * x + s)) * bpp;
                        uint32_t w = 0;
                        std::memcpy(&w, p, 4);
                        sum += (w >> off) & mask;
                    }
                    out |= (((sum + src_samples / 2) / src_samples) & mask)
                           << off;
                }
                std::memcpy(drow + 4ull * x, &out, 4);
                continue;
            }
            for (int c = 0; c < 4; ++c) {
                uint32_t sum = 0;
                for (uint32_t s = 0; s < src_samples; ++s)
                    sum += static_cast<uint32_t>(
                        srow[static_cast<uint64_t>(src_samples * x + s) * 4 +
                             c]);
                drow[4ull * x + c] =
                    static_cast<uint8_t>((sum + src_samples / 2) /
                                         src_samples);
            }
        }
    }
    return VK_SUCCESS;
}

// Map a VkResolveModeFlagBits to the bounded ROP mode encoding: 0 NONE,
// 1 SAMPLE_ZERO, 2 AVERAGE (depth only), 3 MIN, 4 MAX.
bool resolve_mode_code(VkResolveModeFlagBits mode, bool stencil,
                       uint32_t* out) {
    switch (mode) {
        case VK_RESOLVE_MODE_NONE: *out = 0; return true;
        case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: *out = 1; return true;
        case VK_RESOLVE_MODE_AVERAGE_BIT:
            if (stencil) return false;
            *out = 2;
            return true;
        case VK_RESOLVE_MODE_MIN_BIT: *out = 3; return true;
        case VK_RESOLVE_MODE_MAX_BIT: *out = 4; return true;
        default: return false;
    }
}

// Depth/stencil resolve shared contract (host and RTL): every per-sample depth
// is quantised to 24 bits (D24/D24S8 low 24 bits; D32/D32S8 stored float via
// depth24_from_float) and the resolved 24-bit depth is re-encoded with
// depth_from_24 for D32/D32S8 outputs. Modes: SAMPLE_ZERO, AVERAGE
// round((sum+N/2)/N), MIN, MAX. Stencil is an 8-bit value (D24S8 top byte,
// D32S8 separate byte); supported modes are SAMPLE_ZERO, MIN and MAX (AVERAGE
// is rejected loudly).
void resolve_raw_depth_stencil(const VkImage_T* src, const uint8_t* sp,
                               uint32_t samples, uint32_t x, uint32_t y,
                               uint32_t depth_mode, uint32_t stencil_mode,
                               uint32_t* q_out, uint8_t* st_out) {
    uint32_t q[8] = {0};
    uint8_t st[8] = {0};
    const VkFormat fmt = src->info.format;
    for (uint32_t s = 0; s < samples; ++s) {
        const uint64_t idx = static_cast<uint64_t>(samples) * x + s;
        if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 4;
            uint32_t w = 0;
            std::memcpy(&w, p, 4);
            q[s] = w & 0xFFFFFFu;
            st[s] = static_cast<uint8_t>(w >> 24);
        } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 8;
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            q[s] = depth24_from_float(f);
            st[s] = p[4];
        } else {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 4;
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            q[s] = depth24_from_float(f);
        }
    }
    auto fold_u32 = [&](const uint32_t* v, uint32_t mode) -> uint32_t {
        if (mode == 1) return v[0];
        if (mode == 2) {
            uint64_t sum = 0;
            for (uint32_t s = 0; s < samples; ++s) sum += v[s];
            return static_cast<uint32_t>((sum + samples / 2) / samples);
        }
        if (mode == 3) {
            uint32_t m = v[0];
            for (uint32_t s = 1; s < samples; ++s) m = std::min(m, v[s]);
            return m;
        }
        if (mode == 4) {
            uint32_t m = v[0];
            for (uint32_t s = 1; s < samples; ++s) m = std::max(m, v[s]);
            return m;
        }
        return v[0];
    };
    *q_out = fold_u32(q, depth_mode) & 0xFFFFFFu;
    uint32_t s32[8] = {0};
    for (uint32_t s = 0; s < samples; ++s) s32[s] = st[s];
    *st_out = static_cast<uint8_t>(fold_u32(s32, stencil_mode));
}

void write_resolved_depth_stencil(const VkImage_T* dst, uint8_t* dp,
                                  uint32_t x, uint32_t y, uint32_t q,
                                  uint8_t st, bool apply_depth,
                                  bool apply_stencil) {
    const VkFormat fmt = dst->info.format;
    uint8_t* row = dp + static_cast<uint64_t>(y) * dst->row_pitch;
    if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        uint32_t old = 0;
        std::memcpy(&old, row + 4ull * x, 4);
        const uint32_t depth_bits =
            apply_depth ? (q & 0xFFFFFFu) : (old & 0xFFFFFFu);
        const uint32_t stencil_byte =
            apply_stencil ? static_cast<uint32_t>(st) : (old >> 24);
        const uint32_t w = depth_bits | (stencil_byte << 24);
        std::memcpy(row + 4ull * x, &w, 4);
    } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        uint8_t* p = row + 8ull * x;
        if (apply_depth) {
            const float f = depth_from_24(q);
            std::memcpy(p, &f, 4);
        }
        if (apply_stencil) p[4] = st;
        p[5] = 0;
        p[6] = 0;
        p[7] = 0;
    } else if (apply_depth) {
        const float f = depth_from_24(q);
        std::memcpy(row + 4ull * x, &f, 4);
    }
}

VkResult execute_resolve_depth_stencil_host(VkDevice_T* device,
                                            VkImage_T* src, VkImage_T* dst,
                                            uint32_t depth_mode,
                                            uint32_t stencil_mode,
                                            std::string* error) {
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "depth/stencil resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "depth/stencil resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t width = src->info.extent.width;
    const uint32_t height = src->info.extent.height;
    const uint32_t samples = image_sample_count(src);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t q = 0;
            uint8_t st = 0;
            resolve_raw_depth_stencil(src, sp, samples, x, y, depth_mode,
                                      stencil_mode, &q, &st);
            write_resolved_depth_stencil(dst, dp, x, y, q, st,
                                         depth_mode != 0,
                                         stencil_mode != 0);
        }
    }
    return VK_SUCCESS;
}

// RTL path: stage the N-sample depth/stencil attachment into the packed
// D24S8 layout consumed by the RTL ROP, run one resolve-only ROP job (zero
// fragments) with the bounded depth/stencil resolve modes, then write the 1x
// resolved outputs into the destination image. The ROP job itself performs
// the bounded per-sample min/max/average/sample-zero loop.
VkResult execute_resolve_depth_stencil_rtl(VkDevice_T* device, VkImage_T* src,
                                           VkImage_T* dst,
                                           uint32_t depth_mode,
                                           uint32_t stencil_mode,
                                           std::string* error) {
    const uint32_t width = src->info.extent.width;
    const uint32_t height = src->info.extent.height;
    const uint32_t samples = image_sample_count(src);
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t values = pixels * samples;
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "RTL depth/stencil resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    // Pack every sample as low24 depth quantization + top8 stencil.
    std::vector<uint32_t> packed(static_cast<size_t>(values));
    const VkFormat fmt = src->info.format;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const uint64_t idx =
                    (static_cast<uint64_t>(y) * width + x) * samples + s;
                const uint8_t* row = sp + static_cast<uint64_t>(y) * src->row_pitch;
                uint32_t q = 0;
                uint8_t st = 0;
                if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t w = 0;
                    std::memcpy(&w, row + (static_cast<uint64_t>(x) * samples + s) * 4, 4);
                    q = w & 0xFFFFFFu;
                    st = static_cast<uint8_t>(w >> 24);
                } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                    const uint8_t* p = row + (static_cast<uint64_t>(x) * samples + s) * 8;
                    float f = 0.0f;
                    std::memcpy(&f, p, 4);
                    q = depth24_from_float(f);
                    st = p[4];
                } else {
                    const uint8_t* p = row + (static_cast<uint64_t>(x) * samples + s) * 4;
                    float f = 0.0f;
                    std::memcpy(&f, p, 4);
                    q = depth24_from_float(f);
                }
                packed[static_cast<size_t>(idx)] =
                    (q & 0xFFFFFFu) | (static_cast<uint32_t>(st) << 24);
            }
        }
    }
    ScratchAllocation packed_alloc, frag_alloc, depth_out, stencil_out;
    if (!packed_alloc.alloc(&device->memory, packed.size() * 4, &err, 64) ||
        !frag_alloc.alloc(&device->memory, 192, &err, 64) ||
        !depth_out.alloc(&device->memory, pixels * 4, &err, 64) ||
        !stencil_out.alloc(&device->memory, pixels, &err, 64)) {
        *error = "RTL depth/stencil resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> zeros(192, 0);
    if (!device->memory.write(packed_alloc.base, packed.data(),
                              packed.size() * 4, &err) ||
        !device->memory.write(frag_alloc.base, zeros.data(), zeros.size(),
                              &err)) {
        *error = "RTL depth/stencil resolve staging write: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu : 0xFu;
    // Packed source is D24S8 (depth_format=1); no colour writes because the
    // fragment count is zero and colour resolve is not enabled.
    job.color_base = packed_alloc.base;
    job.depth_base = packed_alloc.base;
    job.depth_format = 1;
    job.color_count = 1;
    job.color_format = 0;
    job.fragment_base = frag_alloc.base;
    job.count_addr = frag_alloc.base + 128;
    job.resolve_depth_mode = depth_mode;
    job.resolve_stencil_mode = stencil_mode;
    job.resolve_depth_base = depth_out.base;
    job.resolve_stencil_base = stencil_out.base;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL depth/stencil resolve: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    std::vector<uint32_t> q_out(static_cast<size_t>(pixels));
    std::vector<uint8_t> st_out(static_cast<size_t>(pixels));
    if (!device->memory.read(depth_out.base, q_out.data(),
                             q_out.size() * 4, &err) ||
        !device->memory.read(stencil_out.base, st_out.data(), st_out.size(),
                             &err)) {
        *error = "RTL depth/stencil resolve readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "RTL depth/stencil resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x)
            write_resolved_depth_stencil(dst, dp, x, y,
                                         q_out[y * width + x],
                                         st_out[y * width + x],
                                         depth_mode != 0,
                                         stencil_mode != 0);
    return VK_SUCCESS;
}

// RTL path for a colour resolve with no draw in the pass (for example a
// clear-only render pass with resolve attachments): run the ROP resolve phase
// as a zero-fragment job over the source attachments.
VkResult execute_rtl_resolve_color_job(
    VkDevice_T* device, const std::vector<VkImage_T*>& colors,
    const std::vector<VkImage_T*>& resolves, uint32_t samples,
    std::string* error) {
    const uint32_t width = colors[0]->info.extent.width;
    const uint32_t height = colors[0]->info.extent.height;
    std::string err;
    ScratchAllocation frag_alloc;
    if (!frag_alloc.alloc(&device->memory, 192, &err, 64)) {
        *error = "RTL colour resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> zeros(192, 0);
    if (!device->memory.write(frag_alloc.base, zeros.data(), zeros.size(),
                              &err)) {
        *error = "RTL colour resolve staging write: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu : 0xFu;
    job.color_count = static_cast<uint32_t>(colors.size());
    job.fragment_base = frag_alloc.base;
    job.count_addr = frag_alloc.base + 128;
    uint32_t fmt0 = 0;
    if (!rtl_color_format(colors[0]->info.format, &fmt0)) {
        *error = "RTL colour resolve: unsupported format";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    job.color_base = colors[0]->device_address;
    job.color_format = fmt0;
    job.resolve_base = resolves[0]->device_address;
    if (colors.size() > 1) {
        job.color_base1 = colors[1]->device_address;
        uint32_t f = 0;
        rtl_color_format(colors[1]->info.format, &f);
        job.color_format1 = f;
        job.resolve_base1 = resolves[1]->device_address;
    }
    if (colors.size() > 2) {
        job.color_base2 = colors[2]->device_address;
        uint32_t f = 0;
        rtl_color_format(colors[2]->info.format, &f);
        job.color_format2 = f;
        job.resolve_base2 = resolves[2]->device_address;
    }
    if (colors.size() > 3) {
        job.color_base3 = colors[3]->device_address;
        uint32_t f = 0;
        rtl_color_format(colors[3]->info.format, &f);
        job.color_format3 = f;
        job.resolve_base3 = resolves[3]->device_address;
    }
    job.resolve_enable = true;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL colour resolve: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

VkResult execute_resolve_depth_stencil(VkDevice_T* device, VkImage_T* src,
                                       VkImage_T* dst, uint32_t depth_mode,
                                       uint32_t stencil_mode,
                                       std::string* error) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
        !is_obj(&dst->h, ObjType::Image)) {
        *error = "depth/stencil resolve: invalid source/destination image";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!src->bound || !dst->bound) {
        *error = "depth/stencil resolve: source/destination image is not bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t samples = image_sample_count(src);
    if ((samples != 4 && samples != 8) ||
        image_sample_count(dst) != 1) {
        *error = "depth/stencil resolve: source must be 4x or 8x and "
                 "destination 1x";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!is_depth_image_format(src->info.format) ||
        src->info.format != dst->info.format) {
        *error = "depth/stencil resolve: source and destination must be "
                 "matching D32_SFLOAT/D24S8/D32S8 images";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (src->info.extent.width != dst->info.extent.width ||
        src->info.extent.height != dst->info.extent.height) {
        *error = "depth/stencil resolve: source and destination extents differ";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool has_stencil = is_stencil_image_format(src->info.format);
    if (depth_mode > 4) {
        *error = "depth/stencil resolve: invalid depth resolve mode";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (stencil_mode > 4 || stencil_mode == 2 ||
        (!has_stencil && stencil_mode != 0)) {
        *error = "depth/stencil resolve: unsupported stencil resolve mode "
                 "(SAMPLE_ZERO/MIN/MAX only; depth-only formats need NONE)";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (depth_mode == 0 && stencil_mode == 0) {
        *error = "depth/stencil resolve: at least one aspect must have a "
                 "non-NONE resolve mode";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (device->backend->rtl_graphics())
        return execute_resolve_depth_stencil_rtl(device, src, dst, depth_mode,
                                                 stencil_mode, error);
    return execute_resolve_depth_stencil_host(device, src, dst, depth_mode,
                                              stencil_mode, error);
}

bool depth_compare(VkCompareOp op, float src, float dst) {
    // NaN never passes a depth comparison.
    if (!(src == src) || !(dst == dst)) return false;
    switch (op) {
        case VK_COMPARE_OP_NEVER:
            return false;
        case VK_COMPARE_OP_LESS:
            return src < dst;
        case VK_COMPARE_OP_EQUAL:
            return src == dst;
        case VK_COMPARE_OP_LESS_OR_EQUAL:
            return src <= dst;
        case VK_COMPARE_OP_GREATER:
            return src > dst;
        case VK_COMPARE_OP_NOT_EQUAL:
            return src != dst;
        case VK_COMPARE_OP_GREATER_OR_EQUAL:
            return src >= dst;
        case VK_COMPARE_OP_ALWAYS:
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Host reference ROP v2 (the RefBackend equivalent of ROP.scala). It mirrors
// the integer blend/stencil/depth rules byte for byte so a RefBackend image
// and a SimBackend/RTL image can be compared exactly.
// ---------------------------------------------------------------------------

bool host_stencil_pass(uint32_t func, uint32_t ref, uint32_t read_mask,
                       uint32_t value) {
    const uint32_t r = ref & read_mask;
    const uint32_t v = value & read_mask;
    switch (func) {
        case 0: return false;      // NEVER
        case 1: return r < v;      // LESS
        case 2: return r == v;     // EQUAL
        case 3: return r <= v;     // LEQUAL
        case 4: return r > v;      // GREATER
        case 5: return r != v;     // NOTEQUAL
        case 6: return r >= v;     // GEQUAL
        default: return true;      // ALWAYS
    }
}

uint8_t host_stencil_apply(uint32_t op, uint32_t ref, uint8_t value) {
    switch (op) {
        case 1: return 0;                       // ZERO
        case 2: return static_cast<uint8_t>(ref);  // REPLACE
        case 3: return value == 255 ? 255 : static_cast<uint8_t>(value + 1);
        case 4: return value == 0 ? 0 : static_cast<uint8_t>(value - 1);
        case 5: return static_cast<uint8_t>(~value);
        case 6: return static_cast<uint8_t>(value + 1);
        case 7: return static_cast<uint8_t>(value - 1);
        default: return value;                  // KEEP
    }
}

bool host_depth_pass(uint32_t func, uint32_t src, uint32_t dst) {
    switch (func) {
        case 0: return src < dst;
        case 1: return src <= dst;
        case 2: return true;
        case 3: return false;
        case 4: return src > dst;
        case 5: return src >= dst;
        case 6: return src == dst;
        case 7: return src != dst;
        default: return false;
    }
}

uint32_t host_blend_ch(uint32_t mode, uint32_t s, uint32_t d, uint32_t a,
                       uint32_t da, int maxv, int fmax, int w) {
    const uint64_t S = s, D = d, A = a, DA = da;
    const uint64_t FM = static_cast<uint64_t>(fmax);
    const uint64_t MX = static_cast<uint64_t>(maxv);
    auto div = [&](uint64_t x) {
        return static_cast<uint32_t>(((x + FM / 2) / FM) &
                                     ((1ull << w) - 1ull));
    };
    const uint64_t sum = S + D;
    const uint32_t add = sum > MX ? static_cast<uint32_t>(MX)
                                  : static_cast<uint32_t>(sum);
    switch (mode) {
        case 1: return div(S * A + D * (FM - A));
        case 2: return add;
        case 3: return s < d ? s : d;
        case 4: return s > d ? s : d;
        case 5: return d > s ? d - s : 0;
        case 6: return s > d ? s - d : 0;
        case 7: return div(S * (FM - DA) + D * DA);
        case 8: return div(S * (FM - A) + D * A);
        default: return s;
    }
}

uint32_t host_blend_word8(uint32_t src, uint32_t dst, uint32_t mode,
                          uint32_t mask, bool srgb) {
    const uint32_t sa = (src >> 24) & 0xFF, da = (dst >> 24) & 0xFF;
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const uint32_t s = (src >> (8 * c)) & 0xFF;
        const uint32_t d = (dst >> (8 * c)) & 0xFF;
        uint32_t blended;
        if (srgb) {
            const uint16_t* dec = srgb_decode16_table();
            const uint32_t s16 = s * 257;
            const uint32_t d16 = dec[d];
            const uint32_t b16 =
                host_blend_ch(mode, s16, d16, sa * 257, da * 257, 65535,
                              65535, 16);
            blended = srgb_encode16(static_cast<uint16_t>(b16));
        } else {
            blended = host_blend_ch(mode, s, d, sa, da, 255, 255, 8);
        }
        const uint32_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (8 * c);
    }
    const uint32_t alpha =
        ((mask >> 3) & 1u) ? host_blend_ch(mode, sa, da, sa, da, 255, 255, 8)
                           : da;
    return (alpha << 24) | out;
}

uint32_t host_blend_word10(uint32_t src, uint32_t dst, uint32_t mode,
                           uint32_t mask) {
    auto unpack = [](uint32_t w, int off) { return (w >> off) & 0x3FF; };
    const uint32_t src_a = (src >> 30) & 3u, dst_a = (dst >> 30) & 3u;
    const uint32_t a8 = src_a * 85u, da8 = dst_a * 85u;
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const uint32_t s = unpack(src, 10 * c);
        const uint32_t d = unpack(dst, 10 * c);
        const uint32_t blended =
            host_blend_ch(mode, s, d, a8, da8, 1023, 255, 10);
        const uint32_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (10 * c);
    }
    const uint32_t alpha =
        ((mask >> 3) & 1u) ? host_blend_ch(mode, src_a, dst_a, a8, da8, 3, 255,
                                           2)
                           : dst_a;
    return out | (alpha << 30);
}

void host_blend_words16(uint32_t s0, uint32_t s1, uint32_t d0, uint32_t d1,
                        uint32_t mode, uint32_t mask, uint32_t* o0,
                        uint32_t* o1) {
    const uint64_t src = (static_cast<uint64_t>(s1) << 32) | s0;
    const uint64_t dst = (static_cast<uint64_t>(d1) << 32) | d0;
    const uint32_t sa = (src >> 48) & 0xFFFF;
    const uint32_t da = (dst >> 48) & 0xFFFF;
    uint64_t out = 0;
    for (int c = 0; c < 4; ++c) {
        const uint32_t s = (src >> (16 * c)) & 0xFFFF;
        const uint32_t d = (dst >> (16 * c)) & 0xFFFF;
        const uint32_t blended =
            host_blend_ch(mode, s, d, sa, da, 65535, 65535, 16);
        const uint64_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (16 * c);
    }
    *o0 = static_cast<uint32_t>(out);
    *o1 = static_cast<uint32_t>(out >> 32);
}

// One 1x fragment through the reference ROP, writing every colour target from
// the same depth/stencil decision. `depth_ptr` is the depth attachment base;
// the format selects the storage (D32 float, packed D24S8, or D32 float +
// separate stencil byte). Color0/color1 are the packed source words per
// attachment (RGBA16 uses the pair, all other formats use color0).
bool host_rop_1x(const std::vector<VkImage_T*>& colors,
                 const std::vector<uint8_t*>& color_pixels,
                 const std::vector<uint32_t>& color_formats,
                 const std::vector<uint32_t>& blend_modes,
                 const std::vector<VkColorComponentFlags>& write_masks,
                 const std::vector<uint32_t>& color0,
                 const std::vector<uint32_t>& color1, VkImage_T* depth,
                 uint32_t depth_format, bool depth_enable, bool depth_write,
                 uint32_t depth_func, bool depth_bounds_enable,
                 uint32_t depth_bounds_min, uint32_t depth_bounds_max,
                 int32_t depth_bias, bool stencil_enable,
                 uint32_t stencil_func, uint32_t stencil_ref,
                 uint32_t stencil_read_mask, uint32_t stencil_write_mask,
                 uint32_t stencil_sfail, uint32_t stencil_zfail,
                 uint32_t stencil_zpass, uint32_t x, uint32_t y,
                 float frag_depth, uint8_t* depth_pixels) {
    uint32_t* depth32_ptr = nullptr;
    uint8_t* stencil_ptr = nullptr;
    if (depth) {
        if (depth_format == 0) {
            depth32_ptr = reinterpret_cast<uint32_t*>(
                depth_pixels + static_cast<uint64_t>(y) * depth->row_pitch +
                static_cast<uint64_t>(x) * 4);
        } else if (depth_format == 1) {
            depth32_ptr = reinterpret_cast<uint32_t*>(
                depth_pixels + static_cast<uint64_t>(y) * depth->row_pitch +
                static_cast<uint64_t>(x) * 4);
        } else {
            depth32_ptr = reinterpret_cast<uint32_t*>(
                depth_pixels + static_cast<uint64_t>(y) * depth->row_pitch +
                static_cast<uint64_t>(x) * 8);
            stencil_ptr = reinterpret_cast<uint8_t*>(depth32_ptr) + 4;
        }
    }

    uint32_t src_depth = 0, dst_depth = 0, stencil_val = 0;
    float dst_depth_float = 0.0f;
    bool has_depth = depth32_ptr != nullptr;
    if (has_depth) {
        if (depth_format == 0) {
            std::memcpy(&dst_depth_float, depth32_ptr, 4);
            src_depth = depth24_from_float(frag_depth);
            dst_depth = depth24_from_float(dst_depth_float);
        } else if (depth_format == 1) {
            const uint32_t packed = *depth32_ptr;
            src_depth = depth24_from_float(frag_depth);
            dst_depth = packed & 0xFFFFFFu;
            stencil_val = packed >> 24;
        } else {
            std::memcpy(&dst_depth_float, depth32_ptr, 4);
            src_depth = depth32_from_float(frag_depth);
            dst_depth = depth32_from_float(dst_depth_float);
            stencil_val = *stencil_ptr;
        }
    }

    if (has_depth) {
        const uint32_t raw_max =
            depth_format == 2 ? 0xFFFFFFFFu : 0xFFFFFFu;
        int64_t biased = static_cast<int64_t>(src_depth) + depth_bias;
        if (biased < 0) biased = 0;
        if (biased > static_cast<int64_t>(raw_max)) biased = raw_max;
        src_depth = static_cast<uint32_t>(biased);
    }
    const bool bounds_ok =
        !(depth_enable && depth_bounds_enable) ||
        ((src_depth >= depth_bounds_min) && (src_depth <= depth_bounds_max));
    const bool stencil_ok =
        !stencil_enable ||
        host_stencil_pass(stencil_func, stencil_ref, stencil_read_mask,
                          stencil_val);
    const bool depth_ok =
        !(depth_enable && has_depth) ||
        (bounds_ok && host_depth_pass(depth_func, src_depth, dst_depth));
    const bool pass = stencil_ok && depth_ok;

    if (has_depth && stencil_enable) {
        const uint32_t op = !stencil_ok
                                ? stencil_sfail
                                : (depth_ok ? stencil_zpass : stencil_zfail);
        const uint8_t raw = host_stencil_apply(op, stencil_ref,
                                               static_cast<uint8_t>(stencil_val));
        const uint8_t merged = static_cast<uint8_t>(
            (raw & stencil_write_mask) |
            (stencil_val & ~stencil_write_mask));
        if (depth_format == 1) {
            uint32_t packed = *depth32_ptr;
            packed = (packed & 0xFFFFFFu) |
                     (static_cast<uint32_t>(merged) << 24);
            *depth32_ptr = packed;
        } else if (depth_format == 2) {
            *stencil_ptr = merged;
        }
    }
    if (has_depth && depth_enable && depth_write && stencil_ok && depth_ok) {
        if (depth_format == 0) {
            const float d = depth_from_24(src_depth);
            std::memcpy(depth32_ptr, &d, 4);
        } else if (depth_format == 1) {
            const uint32_t packed = (*depth32_ptr & 0xFF000000u) |
                                    (src_depth & 0xFFFFFFu);
            *depth32_ptr = packed;
        } else {
            const float d = depth_from_32(src_depth);
            std::memcpy(depth32_ptr, &d, 4);
        }
    }

    if (!pass) return false;
    for (size_t t = 0; t < colors.size(); ++t) {
        VkImage_T* color = colors[t];
        const uint32_t color_format = color_formats[t];
        const uint32_t blend_mode = blend_modes[t];
        const uint32_t write_mask = write_masks[t];
        const uint32_t color_bpp = format_bytes_per_pixel(color->info.format);
        uint8_t* cp = color_pixels[t] +
                      static_cast<uint64_t>(y) * color->row_pitch +
                      static_cast<uint64_t>(x) * color_bpp;
        if (color_format == 3) {
            uint32_t d0 = 0, d1 = 0, o0 = 0, o1 = 0;
            std::memcpy(&d0, cp, 4);
            std::memcpy(&d1, cp + 4, 4);
            host_blend_words16(color0[t], color1[t], d0, d1, blend_mode,
                               write_mask, &o0, &o1);
            if (write_mask & 0x3u) std::memcpy(cp, &o0, 4);
            if (write_mask & 0xCu) std::memcpy(cp + 4, &o1, 4);
            continue;
        }
        uint32_t dst_word = 0;
        std::memcpy(&dst_word, cp, 4);
        uint32_t out = 0;
        if (color_format == 1) {
            out = host_blend_word10(color0[t], dst_word, blend_mode,
                                    write_mask);
            if (write_mask) std::memcpy(cp, &out, 4);
        } else {
            out = host_blend_word8(color0[t], dst_word, blend_mode,
                                   write_mask, color_format == 2);
            if (write_mask) std::memcpy(cp, &out, 4);
        }
    }
    return true;
}

VkResult launch_graphics_kernel(VkDevice_T* device, const Cmd& cmd,
                                const VkPipeline_T* pipeline,
                                const aurora::Kernel& src,
                                uint32_t invocations, uint64_t in_base,
                                uint32_t in_stride, uint64_t out_base,
                                uint32_t out_stride, const uint8_t* push,
                                uint32_t push_bytes, std::string* error,
                                uint32_t instance_index = 0) {
    if (invocations == 0) return VK_SUCCESS;
    aurora::Kernel kernel = src;
    const uint32_t block = kernel.launch.block[0] ? kernel.launch.block[0] : 64;
    kernel.launch.block[0] = block;
    kernel.launch.block[1] = 1;
    kernel.launch.block[2] = 1;
    kernel.launch.grid[0] = (invocations + block - 1) / block;
    kernel.launch.grid[1] = 1;
    kernel.launch.grid[2] = 1;
    kernel.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    auto put_u32 = [&](uint32_t off, uint32_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 4);
    };
    auto put_u64 = [&](uint32_t off, uint64_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 8);
    };
    put_u64(aurora::abi::GRAPHICS_IN_BASE, in_base);
    put_u32(aurora::abi::GRAPHICS_IN_STRIDE, in_stride);
    put_u64(aurora::abi::GRAPHICS_OUT_BASE, out_base);
    put_u32(aurora::abi::GRAPHICS_OUT_STRIDE, out_stride);
    put_u32(aurora::abi::GRAPHICS_INSTANCE_INDEX, instance_index);
    if (push && push_bytes) {
        if (push_bytes > aurora::abi::PUSH_CONSTANT_MAX_BYTES)
            push_bytes = aurora::abi::PUSH_CONSTANT_MAX_BYTES;
        std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, push,
                    push_bytes);
    }
    VkResult fill = fill_pipeline_descriptors(device, cmd, pipeline,
                                              &kernel.constants, error);
    if (fill != VK_SUCCESS) return fill;
    aurora::DispatchResult r =
        device->backend->dispatch(kernel, device->memory);
    if (!r.ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "graphics stage AISA %s at pc=0x%x (workgroup %u, warp "
                      "%u, lane %u): %s",
                      aurora::fault_name(r.fault.code), r.fault.pc,
                      r.fault.workgroup, r.fault.warp, r.fault.lane,
                      r.fault.message.c_str());
        *error = buf;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// RTL graphics path: the A20 fixed-function rasterizer and ROP driven by
// aurora_sim, with both shader stages lowered to AISA and executed on the RTL.
//
// Since G6.1 the RTL PrimitiveAssembler performs triangle-list assembly,
// near/far + guard-band clipping, Vulkan culling, the perspective divide and
// the fixed-point viewport transform. Since G6.2 the rasterizer applies the
// Vulkan top-left fill rule and the pipeline's scissor rectangle. The host
// keeps only the input attribute fetch, perspective-correct varying/depth
// interpolation (the A20 rasterizer forwards only v0; G6.2 owns RTL
// interpolation) and the float->RGBA8 packing. Coverage, fragment shading,
// depth test/write and the colour write mask all execute on the RTL.
// ---------------------------------------------------------------------------

// A bring-up limit, not an architectural one: the harness moves a 256 MiB
// image per stage and a fragment record is 64 bytes.
constexpr uint32_t kRtlMaxDimension = 128;
constexpr uint32_t kRtlFragStride = 64;
constexpr uint32_t kRtlRasterBlock = 32;

int32_t fixed16_16(double pixels) {
    if (!(pixels == pixels)) return 0;  // NaN
    const double scaled = std::floor(pixels * 65536.0 + 0.5);
    if (scaled >= 2147483647.0) return 2147483647;
    if (scaled <= -2147483648.0) return -2147483647 - 1;
    return static_cast<int32_t>(scaled);
}

uint32_t depth24_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;  // NaN
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 16777215.0 + 0.5));
}

float depth_from_24(uint32_t depth) {
    return static_cast<float>(static_cast<double>(depth & 0xFFFFFFu) /
                              16777215.0);
}

uint32_t depth32_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;  // NaN
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 4294967295.0 + 0.5));
}

float depth_from_32(uint32_t depth) {
    return static_cast<float>(static_cast<double>(depth) / 4294967295.0);
}

// Map a 24-bit rasterizer depth into the 32-bit ROP depth domain. The RTL
// rasterizer and its per-sample side record carry 24-bit depths; the host
// MSAA D32_S8 path uses the same quantisation so RefBackend and RTL agree
// byte for byte. Existing 1x paths keep their original conversion.
uint32_t depth24_to_32(uint32_t depth) {
    const uint64_t d = depth & 0xFFFFFFu;
    return static_cast<uint32_t>((d * 4294967295ull + 0x7FFFFFull) /
                                 0xFFFFFFull);
}

// Fixed-pattern sample positions in pixel space (top-left origin), matching
// the rasterizer, RTL and RefBackend.  The two patterns are the same standard
// 4x and 8x grids documented in docs/05-vulkan.md.
constexpr float kSamplePosX4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
constexpr float kSamplePosY4[4] = {0.125f, 0.375f, 0.625f, 0.875f};
constexpr float kSamplePosX8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                                   0.1875f, 0.0625f, 0.6875f, 0.9375f};
constexpr float kSamplePosY8[8] = {0.3125f, 0.6875f, 0.5625f, 0.1875f,
                                   0.8125f, 0.4375f, 0.9375f, 0.0625f};

bool sample_position(uint32_t samples, uint32_t sample_id, float* x,
                     float* y) {
    if (samples == 4 && sample_id < 4) {
        *x = kSamplePosX4[sample_id];
        *y = kSamplePosY4[sample_id];
        return true;
    }
    if (samples == 8 && sample_id < 8) {
        *x = kSamplePosX8[sample_id];
        *y = kSamplePosY8[sample_id];
        return true;
    }
    return false;
}

// G6.5i averaged centroid in Q16.16: round-to-nearest (ties toward +infinity)
// of the covered sample offsets.  Mirrors the RTL rasterizer and host
// rasterizer contract; a fully covered pixel averages to (0.5, 0.5).
void averaged_centroid_offset(uint32_t samples, uint32_t coverage, double* ox,
                              double* oy) {
    static constexpr int32_t kOffX4[4] = {0x6000, 0xE000, 0x2000, 0xA000};
    static constexpr int32_t kOffY4[4] = {0x2000, 0x6000, 0xA000, 0xE000};
    static constexpr int32_t kOffX8[8] = {0x9000, 0x7000, 0xD000, 0x5000,
                                          0x3000, 0x1000, 0xB000, 0xF000};
    static constexpr int32_t kOffY8[8] = {0x5000, 0xB000, 0x9000, 0x3000,
                                          0xD000, 0x7000, 0xF000, 0x1000};
    const uint32_t nsamples = samples == 8 ? 8u : 4u;
    uint64_t sx = 0, sy = 0;
    uint32_t count = 0;
    for (uint32_t s = 0; s < nsamples; ++s) {
        if ((coverage & (1u << s)) == 0) continue;
        sx += static_cast<uint32_t>(samples == 8 ? kOffX8[s] : kOffX4[s]);
        sy += static_cast<uint32_t>(samples == 8 ? kOffY8[s] : kOffY4[s]);
        ++count;
    }
    if (count == 0) {
        *ox = 0.5;
        *oy = 0.5;
        return;
    }
    *ox = static_cast<double>((sx + count / 2u) / count) / 65536.0;
    *oy = static_cast<double>((sy + count / 2u) / count) / 65536.0;
}

// Vulkan fractional sample shading: number of unique sample locations shaded
// per covered pixel is max(1, ceil(minSampleShading * rasterizationSamples)),
// capped at the sample count.  The RTL/host rasterizers deterministically
// select the lowest N covered sample ids and replicate the lowest selected
// sample's result to the remaining covered samples.
uint32_t shaded_sample_count(float min_sample_shading, uint32_t samples) {
    if (!(min_sample_shading > 0.0f)) return 1u;
    const double product = static_cast<double>(min_sample_shading) *
                           static_cast<double>(samples);
    long long n = static_cast<long long>(std::ceil(product));
    if (n < 1) n = 1;
    if (n > static_cast<long long>(samples)) n = samples;
    return static_cast<uint32_t>(n);
}

// Maps a Vulkan compare op to the RTL 2-bit depth function.
bool rtl_depth_function(VkCompareOp op, uint32_t* out) {
    // ROP v2 order: 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER, 4 GREATER,
    // 5 GEQUAL, 6 EQUAL, 7 NOTEQUAL.
    switch (op) {
        case VK_COMPARE_OP_NEVER:
            *out = 3;
            return true;
        case VK_COMPARE_OP_LESS:
            *out = 0;
            return true;
        case VK_COMPARE_OP_EQUAL:
            *out = 6;
            return true;
        case VK_COMPARE_OP_LESS_OR_EQUAL:
            *out = 1;
            return true;
        case VK_COMPARE_OP_GREATER:
            *out = 4;
            return true;
        case VK_COMPARE_OP_NOT_EQUAL:
            *out = 7;
            return true;
        case VK_COMPARE_OP_GREATER_OR_EQUAL:
            *out = 5;
            return true;
        case VK_COMPARE_OP_ALWAYS:
            *out = 2;
            return true;
        default:
            return false;
    }
}

// Map a Vulkan colour-blend attachment to the ROP v2 mode. The ROP applies
// the same factors/op to colour and alpha, so mixed colour/alpha state is
// rejected instead of silently changed.
bool rtl_blend_mode(const VkPipelineColorBlendAttachmentState& cba,
                    uint32_t* out) {
    if (cba.blendEnable == VK_FALSE) {
        *out = 0;
        return true;
    }
    if (cba.colorBlendOp != cba.alphaBlendOp) return false;
    if (cba.srcColorBlendFactor != cba.srcAlphaBlendFactor ||
        cba.dstColorBlendFactor != cba.dstAlphaBlendFactor)
        return false;
    const VkBlendFactor s = cba.srcColorBlendFactor;
    const VkBlendFactor d = cba.dstColorBlendFactor;
    switch (cba.colorBlendOp) {
        case VK_BLEND_OP_ADD:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ZERO) {
                *out = 0;
                return true;
            }
            if (s == VK_BLEND_FACTOR_SRC_ALPHA &&
                d == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
                *out = 1;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 2;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA &&
                d == VK_BLEND_FACTOR_DST_ALPHA) {
                *out = 7;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA &&
                d == VK_BLEND_FACTOR_SRC_ALPHA) {
                *out = 8;
                return true;
            }
            return false;
        case VK_BLEND_OP_SUBTRACT:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 6;  // max(src - dst, 0)
                return true;
            }
            return false;
        case VK_BLEND_OP_REVERSE_SUBTRACT:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 5;  // max(dst - src, 0)
                return true;
            }
            return false;
        case VK_BLEND_OP_MIN:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 3;
                return true;
            }
            return false;
        case VK_BLEND_OP_MAX:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 4;
                return true;
            }
            return false;
        default:
            return false;
    }
}

// G6.8 fast clear on the RTL ROP. Colour clears hit the attachment bytes
// directly; D24S8 is already in the packed ROP layout, D32 depth is staged
// through a u32 scratch (the ROP clears 24 or 32 bits) and D32+S8 also uses a
// separate u8 stencil scratch. On failure the caller keeps the error text.
VkResult execute_rtl_clear_color(VkDevice_T* device, VkImage_T* image,
                                 const VkClearColorValue& color,
                                 std::string* error) {
    uint32_t color_format = 0;
    if (!rtl_color_format(image->info.format, &color_format)) {
        *error = "RTL colour clear: unsupported format " +
                 std::to_string(static_cast<int>(image->info.format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const uint32_t samples = image_sample_count(image);
    uint32_t w0 = 0, w1 = 0;
    pack_color_storage(image->info.format, color.float32, &w0, &w1);
    aurora::RopJob job;
    job.width = image->info.extent.width;
    job.height = image->info.extent.height;
    job.color_base = image->device_address;
    job.color_format = color_format;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu
                     : (samples == 4 ? 0xFu : 0x1u);
    job.clear_mask = 1;
    job.clear_color0 = w0;
    job.clear_color1 = w1;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL colour clear: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

VkResult execute_rtl_clear_depth(VkDevice_T* device, VkImage_T* image,
                                 float depth, uint8_t stencil,
                                 bool clear_depth, bool clear_stencil,
                                 std::string* error) {
    uint32_t depth_format = 0;
    if (!rtl_depth_format(image->info.format, &depth_format)) {
        *error = "RTL depth clear: unsupported format " +
                 std::to_string(static_cast<int>(image->info.format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    float value = depth;
    if (!(value >= 0.0f)) value = 0.0f;
    if (value > 1.0f) value = 1.0f;
    const uint32_t width = image->info.extent.width;
    const uint32_t height = image->info.extent.height;
    const uint32_t samples = image_sample_count(image);
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t values = pixels * samples;
    std::string err;
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu
                     : (samples == 4 ? 0xFu : 0x1u);
    job.depth_format = depth_format;
    job.clear_stencil = stencil;
    job.clear_mask = (clear_depth ? 2u : 0u) | (clear_stencil ? 4u : 0u);

    if (depth_format == 1) {
        // Packed D24S8 (per-sample u32 words at 4x/8x): clear in place.
        job.depth_base = image->device_address;
        job.clear_depth = depth24_from_float(value);
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL depth/stencil clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        return VK_SUCCESS;
    }

    if (depth_format == 0) {
        ScratchAllocation scratch;
        if (!scratch.alloc(&device->memory, values * 4, &err, 64)) {
            *error = "RTL depth clear staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        std::vector<uint32_t> zeros(static_cast<size_t>(values), 0);
        if (!device->memory.write(scratch.base, zeros.data(),
                                  zeros.size() * 4, &err)) {
            *error = "RTL depth clear staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        job.depth_base = scratch.base;
        job.clear_depth = depth24_from_float(value);
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL depth clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        std::vector<uint32_t> d24(static_cast<size_t>(values));
        if (!device->memory.read(scratch.base, d24.data(),
                                 d24.size() * 4, &err)) {
            *error = "RTL depth clear readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        float* dst = reinterpret_cast<float*>(image_pixels(device, image,
                                                           &err));
        if (!dst) {
            *error = "RTL depth clear writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        for (size_t i = 0; i < d24.size(); ++i)
            dst[i] = depth_from_24(d24[i]);
        return VK_SUCCESS;
    }

    // D32_SFLOAT_S8_UINT: interleaved image (8 bytes/sample), separate u32
    // depth and u8 stencil scratch for the ROP. Preserve whichever aspect is
    // not cleared.
    ScratchAllocation depth_scratch, stencil_scratch;
    if (!depth_scratch.alloc(&device->memory, values * 4, &err, 64) ||
        !stencil_scratch.alloc(&device->memory, values, &err, 64)) {
        *error = "RTL D32S8 clear staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const uint8_t* src = image_pixels(device, image, &err);
    if (!src) {
        *error = "RTL D32S8 clear source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    std::vector<uint32_t> d32(static_cast<size_t>(values));
    std::vector<uint8_t> st(static_cast<size_t>(values));
    for (uint64_t i = 0; i < values; ++i) {
        float d = 0.0f;
        std::memcpy(&d, src + i * 8, 4);
        d32[static_cast<size_t>(i)] = depth32_from_float(d);
        st[static_cast<size_t>(i)] = src[i * 8 + 4];
    }
    if (!device->memory.write(depth_scratch.base, d32.data(),
                              d32.size() * 4, &err) ||
        !device->memory.write(stencil_scratch.base, st.data(), st.size(),
                              &err)) {
        *error = "RTL D32S8 clear staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    job.depth_base = depth_scratch.base;
    job.stencil_base = stencil_scratch.base;
    job.clear_depth = depth32_from_float(value);
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL D32S8 clear: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    if (!device->memory.read(depth_scratch.base, d32.data(),
                             d32.size() * 4, &err) ||
        !device->memory.read(stencil_scratch.base, st.data(), st.size(),
                             &err)) {
        *error = "RTL D32S8 clear readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dst = image_pixels(device, image, &err);
    if (!dst) {
        *error = "RTL D32S8 clear writeback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    for (uint64_t i = 0; i < values; ++i) {
        const float d = depth_from_32(d32[static_cast<size_t>(i)]);
        std::memcpy(dst + i * 8, &d, 4);
        dst[i * 8 + 4] = st[static_cast<size_t>(i)];
    }
    return VK_SUCCESS;
}

// Fixed-function input assembler shared by the host and RTL graphics paths:
// fetches every vertex's attributes into the canonical 16-byte-per-location
// staging record the vertex shader reads. `first_vertex` is the effective
// vertex index of staging record 0 (the draw's firstVertex for a non-indexed
// draw, or the minimum referenced index for an indexed draw).
VkResult fetch_vertex_input_range(VkDevice_T* device, VkPipeline_T* p,
                                  const Cmd& cmd, uint32_t first_vertex,
                                  uint32_t count, uint32_t vpadded,
                                  uint32_t in_stride, uint32_t instance_index,
                                  std::vector<uint8_t>* fetched,
                                  std::string* error) {
    fetched->clear();
    if (in_stride == 0) return VK_SUCCESS;
    fetched->assign(static_cast<size_t>(vpadded) * in_stride, 0);
    std::string err;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t vertex_index =
            static_cast<uint64_t>(first_vertex) + i;
        uint8_t* rec = fetched->data() + static_cast<size_t>(i) * in_stride;
        for (const VkVertexInputAttributeDescription& ad :
             p->graphics.attributes) {
            const VkVertexInputBindingDescription* bd = nullptr;
            for (const VkVertexInputBindingDescription& cand :
                 p->graphics.bindings)
                if (cand.binding == ad.binding) bd = &cand;
            if (!bd) {
                *error = "vkCmdDraw: attribute refers to an unbound "
                         "vertex binding";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            auto vit = cmd.vertex_buffers.find(ad.binding);
            if (vit == cmd.vertex_buffers.end()) {
                *error = "vkCmdDraw: vertex binding " +
                         std::to_string(ad.binding) +
                         " was not bound with vkCmdBindVertexBuffers";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkBuffer_T* buf = vit->second.first;
            const VkDeviceSize base_offset = vit->second.second;
            const uint32_t comps = vertex_format_components(ad.format);
            if (comps == 0) {
                *error = "vkCmdDraw: unsupported vertex attribute format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            uint32_t divisor = 0;
            auto dit = p->graphics.divisors.find(ad.binding);
            if (dit != p->graphics.divisors.end()) divisor = dit->second;
            // G6.10: divisor 0 fetches one element per vertex; divisor >= 1
            // advances once every `divisor` instances, as
            // floor(instanceIndex / divisor) * stride.
            const uint64_t element_index =
                divisor == 0
                    ? vertex_index
                    : static_cast<uint64_t>(instance_index) / divisor;
            const uint64_t element_offset =
                element_index * bd->stride + ad.offset;
            if (element_offset + comps * 4ull > buf->size) {
                *error = std::string("vkCmdDraw: ") +
                         (divisor == 0
                              ? "vertex " + std::to_string(vertex_index)
                              : "instance " +
                                    std::to_string(instance_index) +
                                    " (divisor " +
                                    std::to_string(divisor) + ")") +
                         " attribute " + std::to_string(ad.location) +
                         " is outside the bound vertex buffer";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const void* src = device->memory.host_pointer(
                buf->device_address + base_offset + element_offset,
                comps * 4ull, &err);
            if (!src) {
                *error = "vkCmdDraw: vertex fetch: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            std::memcpy(rec + 16ull * ad.location, src, comps * 4ull);
        }
    }
    return VK_SUCCESS;
}

// Number of primitives a draw produces for a supported topology.
uint32_t topology_primitive_count(VkPrimitiveTopology topology,
                                  uint32_t count) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
            return count / 3u;
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            return count;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            return count / 2u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            return count >= 2u ? count - 1u : 0u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            return count / 4u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            return count >= 4u ? count - 3u : 0u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            return count / 6u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return count >= 6u ? (count - 4u) / 2u : 0u;
        default:
            return count >= 3u ? count - 2u : 0u;
    }
}

// Topology position of component `k` of primitive `prim`. The caller always
// stores three positions per primitive. Points and line lists/strips duplicate
// their last vertex into the unused slot(s) so indices/restart/staging keep one
// uniform three-slot representation. Strips swap the first two vertices of
// every odd triangle so the winding matches the first triangle; fans always
// start at vertex 0. The last component is the provoking vertex for Vulkan's
// default LAST_VERTEX mode; a line's provoking vertex is its second vertex.
void topology_positions(VkPrimitiveTopology topology, uint32_t prim,
                        uint32_t p[3]) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
            p[0] = 3u * prim;
            p[1] = 3u * prim + 1u;
            p[2] = 3u * prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
            p[0] = prim + (prim & 1u);
            p[1] = prim + ((prim & 1u) ^ 1u);
            p[2] = prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            p[0] = prim;
            p[1] = prim;
            p[2] = prim;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            p[0] = 2u * prim;
            p[1] = 2u * prim + 1u;
            p[2] = 2u * prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            p[0] = prim;
            p[1] = prim + 1u;
            p[2] = prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            // Four vertices [adj, v0, v1, adj]; the main line is slots 1,2.
            p[0] = 4u * prim + 1u;
            p[1] = 4u * prim + 2u;
            p[2] = 4u * prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            // Segment-local window [j, j+1, j+2, j+3]; main line slots 1,2.
            p[0] = prim + 1u;
            p[1] = prim + 2u;
            p[2] = prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            // Six vertices [v0, a, v1, a, v2, a]; main triangle slots 0,2,4.
            p[0] = 6u * prim;
            p[1] = 6u * prim + 2u;
            p[2] = 6u * prim + 4u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: {
            // Window advances by two; Vulkan's p0,p2,p4 swaps the last two
            // main vertices on odd primitives so winding stays consistent.
            const uint32_t base = 2u * prim;
            p[0] = base;
            p[1] = (prim & 1u) ? base + 4u : base + 2u;
            p[2] = (prim & 1u) ? base + 2u : base + 4u;
            break;
        }
        default:
            p[0] = 0u;
            p[1] = prim + 1u;
            p[2] = prim + 2u;
            break;
    }
}

// Number of raw index/window positions fetched per primitive. Adjacency
// lines fetch four vertices and adjacency triangles fetch six so the host
// stages/validates the full window exactly like the RTL assembler.
uint32_t topology_fetch_count(VkPrimitiveTopology topology) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            return 1u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            return 2u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            return 4u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return 6u;
        default:
            return 3u;
    }
}

// Fetched index positions for one non-restarted primitive. For adjacency
// triangle strips this is the six consecutive slots starting at 2*prim;
// Vulkan's geometry-shader p_i ordering can also mention the neighbouring
// strip vertices, but without a geometry stage they are never consumed.
void topology_fetch_positions(VkPrimitiveTopology topology, uint32_t prim,
                              uint32_t p[6]) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            p[0] = prim;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            p[0] = 2u * prim;
            p[1] = 2u * prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            p[0] = prim;
            p[1] = prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 4; ++k) p[k] = 4u * prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 4; ++k) p[k] = prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 6; ++k) p[k] = 6u * prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 6; ++k) p[k] = 2u * prim + k;
            break;
        default:
            topology_positions(topology, prim, p);
            break;
    }
}

bool index_element_bytes(VkIndexType type, uint32_t* out) {
    switch (type) {
        case VK_INDEX_TYPE_UINT16:
            *out = 2;
            return true;
        case VK_INDEX_TYPE_UINT32:
            *out = 4;
            return true;
        default:
            return false;
    }
}

// Primitive-restart reset value for the supported index types.
bool index_restart_value(VkIndexType type, uint32_t* out) {
    switch (type) {
        case VK_INDEX_TYPE_UINT16:
            *out = 0xFFFFu;
            return true;
        case VK_INDEX_TYPE_UINT32:
            *out = 0xFFFFFFFFu;
            return true;
        default:
            return false;
    }
}

// Reads the draw's index values and validates the bound index buffer range.
VkResult read_draw_indices(VkDevice_T* device, const Cmd& cmd,
                           std::vector<uint32_t>* indices,
                           std::string* error) {
    indices->clear();
    uint32_t element = 0;
    if (!index_element_bytes(cmd.index_type, &element)) {
        *error = "vkCmdDrawIndexed: only UINT16 and UINT32 index buffers are "
                 "supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkBuffer_T* buf = cmd.index_buffer;
    if (!buf || !is_obj(&buf->h, ObjType::Buffer) || !buf->bound) {
        *error = "vkCmdDrawIndexed: no index buffer is bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint64_t begin =
        (static_cast<uint64_t>(cmd.first_index) * element);
    const uint64_t bytes =
        static_cast<uint64_t>(cmd.index_count) * element;
    if (cmd.index_offset > buf->size || begin > buf->size - cmd.index_offset ||
        bytes > buf->size - cmd.index_offset - begin) {
        *error = "vkCmdDrawIndexed: index range [" +
                 std::to_string(cmd.first_index) + ", +" +
                 std::to_string(cmd.index_count) +
                 ") is outside the bound index buffer (" +
                 std::to_string(buf->size) + " bytes)";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    const void* src = device->memory.host_pointer(
        buf->device_address + cmd.index_offset + begin, bytes ? bytes : 1u,
        &err);
    if (!src) {
        *error = "vkCmdDrawIndexed: index fetch: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    indices->resize(cmd.index_count);
    if (element == 2) {
        const uint16_t* p = static_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < cmd.index_count; ++i) (*indices)[i] = p[i];
    } else {
        const uint32_t* p = static_cast<const uint32_t*>(src);
        for (uint32_t i = 0; i < cmd.index_count; ++i) (*indices)[i] = p[i];
    }
    return VK_SUCCESS;
}

// Host-side draw preparation shared by both backends: reads the index buffer
// (if any), validates the effective vertex range and derives the primitive
// count. The RTL assembler receives the same topology/primitive/base-index
// values and refetches the indices itself.
struct DrawInputs {
    uint32_t fetch_first = 0;   // effective index of staging record 0
    uint32_t staged_count = 0;  // vertex records the host stages
    uint32_t base_vertex = 0;   // RTL vertexBaseIndex (indexed draws)
    uint32_t prim_count = 0;
    // Three topology positions per output primitive. A position indexes the
    // draw's index list (0 = firstIndex) for indexed draws, or the vertex
    // stream for non-indexed draws. Primitive restart makes this mapping
    // non-arithmetic, so both the RTL host glue and RefBackend consume it.
    std::vector<uint32_t> prim_slots;
    // Full fetched index window per primitive (stride topology_fetch_count).
    // For adjacency topologies this includes the non-rasterized vertices so
    // validation and staged vertex range cover everything the RTL fetches.
    uint32_t fetch_stride = 3;
    std::vector<uint32_t> fetch_slots;
    std::vector<uint32_t> indices;
};

// Expands the draw's index list into post-restart primitive topology
// positions. A reset value ends the current strip/fan; only windows fully
// inside one segment generate a primitive. The strip winding parity and the
// fan origin are segment-local.
void restart_primitive_slots(VkPrimitiveTopology topology,
                             const std::vector<uint32_t>& indices,
                             uint32_t reset, std::vector<uint32_t>* slots,
                             std::vector<uint32_t>* fetch_slots) {
    slots->clear();
    fetch_slots->clear();
    const uint32_t fstride = topology_fetch_count(topology);
    auto emit = [&](uint32_t a, uint32_t b, uint32_t c,
                    const uint32_t* fetch) {
        slots->push_back(a);
        slots->push_back(b);
        slots->push_back(c);
        fetch_slots->insert(fetch_slots->end(), fetch, fetch + fstride);
    };
    size_t begin = 0;
    for (size_t i = 0; i <= indices.size(); ++i) {
        if (i != indices.size() && indices[i] != reset) continue;
        const size_t len = i - begin;
        const uint32_t b = static_cast<uint32_t>(begin);
        if (topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) {
            for (uint32_t j = 0; j + 1 < len; ++j) {
                const uint32_t f[2] = {b + j, b + j + 1u};
                emit(b + j, b + j + 1u, b + j + 1u, f);
            }
        } else if (topology ==
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY) {
            for (uint32_t j = 0; j + 3 < len; ++j) {
                const uint32_t f[4] = {b + j, b + j + 1u, b + j + 2u,
                                       b + j + 3u};
                emit(b + j + 1u, b + j + 2u, b + j + 2u, f);
            }
        } else if (topology ==
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY) {
            const uint32_t n =
                len >= 4 ? static_cast<uint32_t>((len - 4) / 2) : 0u;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t base = b + 2u * j;
                const uint32_t f[6] = {base, base + 1u, base + 2u,
                                       base + 3u, base + 4u, base + 5u};
                if (j & 1u) {
                    emit(base, base + 4u, base + 2u, f);
                } else {
                    emit(base, base + 2u, base + 4u, f);
                }
            }
        } else if (len >= 3) {
            for (uint32_t j = 0; j + 2 < len; ++j) {
                uint32_t a, c2, d;
                if (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP) {
                    a = b + j + (j & 1u);
                    c2 = b + j + ((j & 1u) ^ 1u);
                    d = b + j + 2u;
                } else {
                    a = b;
                    c2 = b + j + 1u;
                    d = b + j + 2u;
                }
                const uint32_t f[3] = {a, c2, d};
                emit(a, c2, d, f);
            }
        }
        begin = i + 1;
    }
}

// Bring-up bound on the vertex range an indexed draw may touch. Sparse index
// buffers are staged as one contiguous range, so a huge spread is rejected
// loudly instead of allocating an unbounded record array.
constexpr uint32_t kMaxIndexedStagedVertices = 1u << 16;

VkResult prepare_draw_inputs(VkDevice_T* device, const Cmd& cmd,
                             VkPipeline_T* p, DrawInputs* out,
                             std::string* error) {
    *out = DrawInputs{};
    const VkPrimitiveTopology topology = p->graphics.topology;
    const bool restart =
        p->graphics.primitive_restart &&
        (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
         topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
         topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
         topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
         topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY);
    out->fetch_stride = topology_fetch_count(topology);
    if (!cmd.indexed) {
        out->fetch_first = cmd.first_vertex;
        out->staged_count = cmd.vertex_count;
        out->base_vertex = 0;
        out->prim_count = topology_primitive_count(topology,
                                                   cmd.vertex_count);
        out->prim_slots.reserve(3ull * out->prim_count);
        out->fetch_slots.reserve(
            static_cast<size_t>(out->fetch_stride) * out->prim_count);
        for (uint32_t t = 0; t < out->prim_count; ++t) {
            uint32_t pos[3];
            topology_positions(topology, t, pos);
            out->prim_slots.insert(out->prim_slots.end(), pos, pos + 3);
            uint32_t fp[6];
            topology_fetch_positions(topology, t, fp);
            out->fetch_slots.insert(out->fetch_slots.end(), fp,
                                    fp + out->fetch_stride);
        }
        return VK_SUCCESS;
    }
    VkResult vr = read_draw_indices(device, cmd, &out->indices, error);
    if (vr != VK_SUCCESS) return vr;
    uint32_t reset = 0;
    if (restart && !index_restart_value(cmd.index_type, &reset)) {
        *error = "vkCmdDrawIndexed: primitive restart needs a UINT16 or "
                 "UINT32 index buffer";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (restart) {
        restart_primitive_slots(topology, out->indices, reset,
                                &out->prim_slots, &out->fetch_slots);
        out->prim_count = static_cast<uint32_t>(out->prim_slots.size() / 3);
    } else {
        out->prim_count = topology_primitive_count(topology, cmd.index_count);
        out->prim_slots.reserve(3ull * out->prim_count);
        out->fetch_slots.reserve(
            static_cast<size_t>(out->fetch_stride) * out->prim_count);
        for (uint32_t t = 0; t < out->prim_count; ++t) {
            uint32_t pos[3];
            topology_positions(topology, t, pos);
            out->prim_slots.insert(out->prim_slots.end(), pos, pos + 3);
            uint32_t fp[6];
            topology_fetch_positions(topology, t, fp);
            out->fetch_slots.insert(out->fetch_slots.end(), fp,
                                    fp + out->fetch_stride);
        }
    }
    if (out->prim_count == 0) return VK_SUCCESS;
    int64_t min_eff = std::numeric_limits<int64_t>::max();
    int64_t max_eff = std::numeric_limits<int64_t>::min();
    for (uint32_t pos : out->fetch_slots) {
        const uint32_t raw = out->indices[pos];
        const int64_t eff =
            static_cast<int64_t>(cmd.vertex_offset) + raw;
        if (eff < 0 || eff > static_cast<int64_t>(0xFFFFFFFFu)) {
            *error = "vkCmdDrawIndexed: index " + std::to_string(raw) +
                     " with vertexOffset " +
                     std::to_string(cmd.vertex_offset) +
                     " is outside the 32-bit vertex index range";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        min_eff = std::min(min_eff, eff);
        max_eff = std::max(max_eff, eff);
    }
    // A draw with primitives references at least one fetched index slot; a
    // draw made entirely of reset values has prim_count 0 (handled above).
    const uint64_t staged =
        static_cast<uint64_t>(max_eff) - static_cast<uint64_t>(min_eff) + 1u;
    if (staged == 0 || staged > kMaxIndexedStagedVertices) {
        *error = "vkCmdDrawIndexed: the referenced vertex range spans " +
                 std::to_string(staged) +
                 " vertices; the RTL backend stages a contiguous range of "
                 "at most " + std::to_string(kMaxIndexedStagedVertices);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    out->fetch_first = static_cast<uint32_t>(min_eff);
    out->base_vertex = static_cast<uint32_t>(min_eff);
    out->staged_count = static_cast<uint32_t>(staged);
    return VK_SUCCESS;
}


// One draw target: either the render-pass framebuffer or the attachments of
// the active VkRenderingInfo.  Both feed the identical RTL/RefBackend path.
struct RenderTarget {
    std::vector<VkImage_T*> colors;  // 1..4 colour attachments
    VkImage_T* color = nullptr;      // alias of colors[0]
    VkImage_T* depth = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    bool has_depth = false;
};

bool resolve_render_target(const Cmd& cmd, RenderTarget* t,
                           std::string* error) {
    if (cmd.dynamic_rendering) {
        if (cmd.color_views.empty()) {
            *error = "vkCmdDraw: dynamic rendering has no colour attachment "
                     "views";
            return false;
        }
        t->colors.clear();
        for (size_t i = 0; i < cmd.color_views.size(); ++i) {
            VkImageView_T* v = cmd.color_views[i];
            if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
                !is_obj(&v->image->h, ObjType::Image)) {
                *error = "vkCmdDraw: dynamic rendering has no valid colour "
                         "attachment view " + std::to_string(i);
                return false;
            }
            if (!v->image->bound) {
                *error = "vkCmdDraw: dynamic colour attachment " +
                         std::to_string(i) + " image is not bound";
                return false;
            }
            if (!t->colors.empty() &&
                (v->image->info.extent.width !=
                     t->colors[0]->info.extent.width ||
                 v->image->info.extent.height !=
                     t->colors[0]->info.extent.height)) {
                *error = "vkCmdDraw: dynamic colour attachment " +
                         std::to_string(i) + " extent differs from attachment "
                         "0";
                return false;
            }
            t->colors.push_back(v->image);
        }
        t->color = t->colors[0];
        t->width = t->color->info.extent.width;
        t->height = t->color->info.extent.height;
        t->has_depth = cmd.has_depth;
        if (t->has_depth) {
            if (!cmd.depth_view ||
                !is_obj(&cmd.depth_view->h, ObjType::ImageView) ||
                !cmd.depth_view->image ||
                !is_obj(&cmd.depth_view->image->h, ObjType::Image)) {
                *error = "vkCmdDraw: dynamic rendering has no valid depth "
                         "attachment view";
                return false;
            }
            t->depth = cmd.depth_view->image;
            if (!t->depth->bound) {
                *error = "vkCmdDraw: dynamic depth attachment image is not "
                         "bound";
                return false;
            }
        }
        return true;
    }
    VkFramebuffer_T* fb = cmd.framebuffer;
    if (!fb || !is_obj(&fb->h, ObjType::Framebuffer)) {
        *error = "vkCmdDraw: invalid framebuffer";
        return false;
    }
    VkRenderPass_T* rp =
        cmd.render_pass ? cmd.render_pass
                        : (fb->render_pass ? fb->render_pass : nullptr);
    if (!rp || cmd.subpass >= rp->subpasses.size()) {
        *error = "vkCmdDraw: invalid render-pass subpass " +
                 std::to_string(cmd.subpass);
        return false;
    }
    const VkRenderSubpassDesc& sub = rp->subpasses[cmd.subpass];
    t->colors.clear();
    const std::vector<VkImageView_T*>& views =
        fb->color_views.empty()
            ? std::vector<VkImageView_T*>{fb->color_view}
            : fb->color_views;
    for (const VkAttachmentReference& ref : sub.colors) {
        if (ref.attachment >= views.size()) {
            *error = "vkCmdDraw: framebuffer has no attachment view for "
                     "colour attachment " +
                     std::to_string(ref.attachment);
            return false;
        }
        VkImageView_T* v = views[ref.attachment];
        if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
            !is_obj(&v->image->h, ObjType::Image) || !v->image->bound) {
            *error = "vkCmdDraw: framebuffer colour attachment image is not "
                     "bound";
            return false;
        }
        if (!t->colors.empty() &&
            (v->image->info.extent.width !=
                 t->colors[0]->info.extent.width ||
             v->image->info.extent.height !=
                 t->colors[0]->info.extent.height)) {
            *error = "vkCmdDraw: framebuffer colour attachment extents differ";
            return false;
        }
        t->colors.push_back(v->image);
    }
    if (t->colors.empty()) {
        *error = "vkCmdDraw: framebuffer has no colour attachment";
        return false;
    }
    t->color = t->colors[0];
    t->width = fb->width;
    t->height = fb->height;
    t->has_depth = sub.has_depth && rp->has_depth;
    if (t->has_depth) {
        t->depth = fb->depth_view ? fb->depth_view->image : nullptr;
        if (!t->depth || !is_obj(&t->depth->h, ObjType::Image) ||
            !t->depth->bound) {
            *error = "vkCmdDraw: framebuffer has no bound depth attachment";
            return false;
        }
    }
    return true;
}

// vkCmdDraw on the RTL: vertex shader on the RTL, rasterizer on the RTL,
// fragment shader on the RTL, ROP on the RTL.  The host moves data between the
// stages because the A20 rasterizer forwards only v0 (no interpolation);
// top-left coverage, scissor and every other pixel decision the hardware owns
// stay in the hardware.
VkResult execute_rtl_draw(VkDevice_T* device, const Cmd& cmd,
                          QueryExecuteState* qstate, std::string* error) {
    VkPipeline_T* p = cmd.pipeline;
    if (!p || p->kind != PipelineKind::Graphics) {
        *error = "vkCmdDraw without a bound graphics pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RenderTarget target;
    if (!resolve_render_target(cmd, &target, error))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkImage_T* image = target.color;
    const uint32_t color_count = static_cast<uint32_t>(target.colors.size());
    if (color_count < 1 || color_count > 4) {
        *error = "vkCmdDraw: the RTL graphics backend supports 1..4 colour "
                 "attachments";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (p->graphics.color_write_masks.size() < color_count) {
        *error = "vkCmdDraw: the pipeline declares " +
                 std::to_string(p->graphics.color_write_masks.size()) +
                 " colour blend attachment(s) but the render pass has " +
                 std::to_string(color_count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t width = target.width;
    const uint32_t height = target.height;
    if (width == 0 || height == 0 || width > kRtlMaxDimension ||
        height > kRtlMaxDimension) {
        *error = "vkCmdDraw: the RTL graphics backend is limited to " +
                 std::to_string(kRtlMaxDimension) + "x" +
                 std::to_string(kRtlMaxDimension) +
                 " framebuffers (got " + std::to_string(width) + "x" +
                 std::to_string(height) +
                 "); use AURORA_VK_BACKEND=ref for larger targets";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImage_T* depth_image = target.has_depth ? target.depth : nullptr;
    if ((p->graphics.depth_test_enable || p->graphics.depth_write_enable) &&
        !depth_image) {
        *error = "vkCmdDraw: the pipeline enables depth testing but the "
                 "active rendering has no depth attachment";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<uint32_t> color_formats(color_count, 0);
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImage_T* ci = target.colors[i];
        if (ci->info.extent.width != width ||
            ci->info.extent.height != height) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " extent differs from the framebuffer";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (image_sample_count(ci) != image_sample_count(image)) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " sample count differs from attachment 0";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!rtl_color_format(ci->info.format, &color_formats[i])) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " format " +
                     std::to_string(static_cast<int>(ci->info.format)) +
                     " is not a ROP v2 colour attachment";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const uint32_t color_format = color_formats[0];
    uint32_t depth_format = 0;
    if (depth_image &&
        !rtl_depth_format(depth_image->info.format, &depth_format)) {
        *error = "vkCmdDraw: depth format " +
                 std::to_string(static_cast<int>(depth_image->info.format)) +
                 " is not a ROP v2 depth attachment";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool stencil_used = p->graphics.stencil_test_enable;
    if (stencil_used &&
        !(depth_image && is_stencil_image_format(depth_image->info.format))) {
        *error = "vkCmdDraw: stencil testing needs a D24_UNORM_S8_UINT or "
                 "D32_SFLOAT_S8_UINT depth attachment";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t samples = image_sample_count(image);
    if (samples != 1 && samples != 4 && samples != 8) {
        *error = "vkCmdDraw: the RTL graphics backend supports 1x, 4x and "
                 "fixed-pattern 8x MSAA only";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (samples >= 4) {
        // G6.12/G6.5c: 1..4 colour attachments in any supported ROP v2
        // format share per-sample depth at 4x/8x (RGBA16 stays attachment 0
        // only because the fragment record has one 64-bit source pair).
        for (uint32_t i = 0; i < color_count; ++i) {
            if (!is_color_attachment_format(
                    target.colors[i]->info.format) ||
                (i > 0 && target.colors[i]->info.format ==
                              VK_FORMAT_R16G16B16A16_UNORM)) {
                *error = "vkCmdDraw: RTL MSAA colour attachment " +
                         std::to_string(i) + " format " +
                         std::to_string(static_cast<int>(
                             target.colors[i]->info.format)) +
                         " is unsupported";
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        if (depth_image &&
            ((depth_image->info.format != VK_FORMAT_D32_SFLOAT &&
              !is_stencil_image_format(depth_image->info.format)) ||
             image_sample_count(depth_image) != samples)) {
            *error = "vkCmdDraw: RTL MSAA requires a matching "
                     "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                     "attachment";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (p->graphics.sample_mask == 0) {
            *error = "vkCmdDraw: an MSAA pipeline with an empty sample mask is "
                     "not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (cmd.indexed ? cmd.index_count == 0 : cmd.vertex_count == 0)
        return VK_SUCCESS;
    if (cmd.instance_count == 0) return VK_SUCCESS;
    if (cmd.instance_count > kMaxInstanceCount) {
        *error = "vkCmdDraw: instanceCount " +
                 std::to_string(cmd.instance_count) + " exceeds the backend "
                 "limit of " + std::to_string(kMaxInstanceCount) +
                 " instances per draw";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const aurora::GraphicsInfo& vi = p->vertex_info;
    const aurora::GraphicsInfo& fi = p->fragment_info;
    if (vi.stage != aurora::GraphicsInfo::Vertex ||
        fi.stage != aurora::GraphicsInfo::Fragment) {
        *error = "vkCmdDraw: pipeline stage metadata is missing";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.input_stride < 16 || (fi.input_stride % 16) != 0 || !vi.has_position) {
        *error = "vkCmdDraw: the RTL graphics backend needs a vertex shader "
                 "writing gl_Position and a 16-byte-aligned fragment input "
                 "record";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    std::string err;
    DrawInputs din;
    VkResult vr = prepare_draw_inputs(device, cmd, p, &din, error);
    if (vr != VK_SUCCESS) return vr;
    const uint32_t vcount = din.staged_count;
    if (din.prim_count == 0) return VK_SUCCESS;
    const uint32_t instances = cmd.instance_count;
    const uint32_t total_input_tris = din.prim_count * instances;
    if ((din.prim_count != 0 &&
         total_input_tris / din.prim_count != instances) ||
        total_input_tris > (0xFFFFFFFFu / 8u)) {
        *error = "vkCmdDraw: instanceCount times the primitive count overflows "
                 "the triangle-record budget";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t vblock = p->vertex_kernel.launch.block[0]
                                ? p->vertex_kernel.launch.block[0]
                                : kRtlRasterBlock;
    const uint32_t vpadded = ((vcount + vblock - 1) / vblock) * vblock;
    const uint32_t in_stride = vi.input_stride;
    const uint32_t out_stride = vi.output_stride;
    if (static_cast<uint64_t>(instances) * vpadded >
        kMaxInstancedVertexRecords) {
        *error = "vkCmdDraw: " + std::to_string(instances) + " instances x " +
                 std::to_string(vpadded) + " staged vertices exceeds the " +
                 std::to_string(kMaxInstancedVertexRecords) +
                 "-record instancing staging limit";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    // ---- fixed-function input assembler + vertex stage, one launch per
    // instance. Each launch stages that instance's per-vertex and
    // per-instance (divisor) attributes and writes its VS records into a
    // contiguous per-instance block at vout.base + i * vpadded * out_stride.
    ScratchAllocation vin, vout;
    if (in_stride != 0) {
        const size_t vin_bytes =
            static_cast<size_t>(vpadded) * in_stride;
        if (!vin.alloc(&device->memory, vin_bytes, &err)) {
            *error = "RTL vertex input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    const size_t instance_vout_bytes =
        static_cast<size_t>(vpadded) * out_stride;
    const size_t vout_bytes = instance_vout_bytes * instances;
    if (!vout.alloc(&device->memory, vout_bytes, &err)) {
        *error = "RTL vertex output staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    aurora::DispatchResult vs_result;
    for (uint32_t inst = 0; inst < instances; ++inst) {
        std::vector<uint8_t> fetched;
        vr = fetch_vertex_input_range(device, p, cmd, din.fetch_first, vcount,
                                      vpadded, in_stride,
                                      cmd.first_instance + inst, &fetched,
                                      error);
        if (vr != VK_SUCCESS) return vr;
        if (in_stride != 0) {
            if (!device->memory.write(vin.base, fetched.data(),
                                      fetched.size(), &err)) {
                *error = "RTL vertex input staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        aurora::Kernel vkernel = p->vertex_kernel;
        vkernel.launch.block[0] = vblock;
        vkernel.launch.block[1] = 1;
        vkernel.launch.block[2] = 1;
        vr = launch_graphics_kernel(
            device, cmd, p, vkernel, vpadded, in_stride ? vin.base : 0,
            in_stride, vout.base + static_cast<uint64_t>(inst) *
                                       instance_vout_bytes,
            out_stride, cmd.push, p->layout ? p->layout->push_size : 0,
            error, cmd.first_instance + inst);
        if (vr != VK_SUCCESS) return vr;
    }
    std::vector<uint8_t> vdata(vout_bytes);
    if (!device->memory.read(vout.base, vdata.data(), vout_bytes, &err)) {
        *error = "RTL vertex output readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- primitive assembly on the RTL: near/far + guard-band clip, ------
    // culling, perspective divide and viewport transform all execute in the
    // PrimitiveAssembler. The host only validates the shader interface here.
    const VkViewport& vp = p->graphics.viewport;
    const VkRect2D& sc = p->graphics.scissor;
    const bool cull_front = (p->graphics.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
    const bool cull_back = (p->graphics.cull_mode & VK_CULL_MODE_BACK_BIT) != 0;
    const bool front_ccw =
        p->graphics.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
    const std::vector<uint32_t>& frag_locs = fi.input_locations;
    for (uint32_t loc : frag_locs) {
        if (std::find(vi.output_locations.begin(), vi.output_locations.end(),
                      loc) == vi.output_locations.end()) {
            *error = "vkCmdDraw: fragment input location " +
                     std::to_string(loc) +
                     " is not written by the vertex stage";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    const uint32_t input_tris = din.prim_count;
    // Sutherland-Hodgman against six planes can produce at most 3+6 vertices,
    // i.e. seven fan triangles, per input primitive.
    const uint32_t max_out_tris = total_input_tris * 8u;
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    uint64_t frag_cap = std::min<uint64_t>(
        1u << 20, static_cast<uint64_t>(max_out_tris ? max_out_tris : 1u) *
                      pixels);
    if (frag_cap == 0) frag_cap = 1;

    // G6.2e: up to four non-flat (smooth/noperspective) fragment inputs run
    // in the RTL rasterizer (blocks 0..3); flat locations keep the provoking
    // payload path. Blocks 0/1 live in fragment line 0 words 8..15, blocks
    // 2/3 in a final 64-byte extension line. Derivative lines remain bounded
    // to blocks 0/1 (the first two non-flat locations).
    auto is_flat = [&](uint32_t loc) {
        return std::find(fi.flat_input_locations.begin(),
                         fi.flat_input_locations.end(),
                         loc) != fi.flat_input_locations.end();
    };
    auto is_noperspective = [&](uint32_t loc) {
        return std::find(fi.noperspective_input_locations.begin(),
                         fi.noperspective_input_locations.end(),
                         loc) != fi.noperspective_input_locations.end();
    };
    auto is_centroid = [&](uint32_t loc) {
        return std::find(fi.centroid_input_locations.begin(),
                         fi.centroid_input_locations.end(),
                         loc) != fi.centroid_input_locations.end();
    };
    std::vector<uint32_t> rtl_locs;
    uint32_t flat_loc = 0;
    bool have_flat = false;
    for (uint32_t loc : frag_locs) {
        if (is_flat(loc)) {
            if (!have_flat) { flat_loc = loc; have_flat = true; }
        } else {
            rtl_locs.push_back(loc);
        }
    }
    if (rtl_locs.size() > 4) {
        *error = "vkCmdDraw: fragment shader has " +
                 std::to_string(rtl_locs.size()) +
                 " non-flat varying locations; at most four are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool rtl_interp = !rtl_locs.empty();
    const bool rtl_interp2 = rtl_locs.size() >= 2;
    const bool rtl_interp3 = rtl_locs.size() >= 3;
    const bool rtl_interp4 = rtl_locs.size() >= 4;
    const uint32_t rtl_tri_stride =
        rtl_interp3 ? 256u : (rtl_interp2 ? 192u : 128u);

    // 4x/8x MSAA line 1 carries coverage and the per-sample depths. G6.2d
    // derivatives use the next 64-byte line (offset 64 at 1x, 128 at 4x/8x).
    // G6.2e blocks 2/3 occupy a final 64-byte extension line; existing
    // <=2-block strides and the ROP prefix stay unchanged.
    const bool msaa = samples >= 4;
    const bool force_sample_shading =
        msaa && !fi.sample_input_locations.empty();
    const bool sample_shading =
        msaa && (p->graphics.sample_shading || force_sample_shading);
    const uint32_t shaded_samples =
        sample_shading
            ? (force_sample_shading
                   ? samples
                   : shaded_sample_count(p->graphics.min_sample_shading,
                                         samples))
            : 0u;
    // Fragment record layout: line 0 (64 bytes) + optional MSAA side line +
    // optional derivative line + optional G6.2e block2/3 extension line.
    // Existing <=2-block records keep their 64/128/192-byte strides.
    const uint32_t frag_stride =
        64u + (msaa ? 64u : 0u) + (fi.has_derivatives ? 64u : 0u) +
        (rtl_interp3 ? 64u : 0u);
    // The derivative line is consumed by the host glue below; the RTL ROP
    // keeps its existing record stride (64 bytes, or 128 at 4x/8x MSAA).
    const uint32_t rop_stride = msaa ? 128u : 64u;
    const uint64_t fs_slots = ((frag_cap + kRtlRasterBlock - 1) /
                               kRtlRasterBlock) * kRtlRasterBlock;
    const uint64_t fs_stride = fi.input_stride;
    const uint32_t fout_stride = fi.output_stride ? fi.output_stride : 16;
    const bool depth_test_used =
        p->graphics.depth_test_enable || p->graphics.depth_write_enable;
    const bool depth_used = depth_image != nullptr &&
                            (depth_test_used || stencil_used);
    uint32_t depth_func = 2;  // ALWAYS
    if (p->graphics.depth_test_enable &&
        !rtl_depth_function(p->graphics.depth_compare_op, &depth_func)) {
        *error = "vkCmdDraw: the RTL ROP supports all eight depth "
                 "comparisons; this one is not encodable";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    ScratchAllocation tri_buf, tv_buf, prim_count_buf, frag_buf, count_buf, fin,
        depth_scratch, stencil_scratch;
    const size_t tri_bytes = std::max<size_t>(
        static_cast<size_t>(max_out_tris) * rtl_tri_stride, rtl_tri_stride);
    // The assembler writes 64-byte lines with a half-line strobe, so the last
    // transformed-vertex record can touch the rest of its line.
    const size_t tv_bytes = std::max<size_t>(
        (static_cast<size_t>(vcount) * 32u + 63u) & ~size_t(63u), 64u);
    if (!tri_buf.alloc(&device->memory, tri_bytes, &err, 64) ||
        !tv_buf.alloc(&device->memory, tv_bytes, &err, 64) ||
        !prim_count_buf.alloc(&device->memory, 4, &err, 64) ||
        !frag_buf.alloc(&device->memory, frag_cap * frag_stride, &err, 64) ||
        !count_buf.alloc(&device->memory, 4, &err) ||
        !fin.alloc(&device->memory, fs_slots * fs_stride, &err)) {
        *error = "RTL graphics staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const uint32_t zero = 0;
    if (!device->memory.write(count_buf.base, &zero, 4, &err) ||
        !device->memory.write(prim_count_buf.base, &zero, 4, &err)) {
        *error = "RTL graphics count staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- primitive assembly + rasterization on the RTL ----
    aurora::RasterJob rj;
    rj.assemble = true;
    rj.vertex_base = vout.base;
    rj.vertex_count = vcount;
    rj.in_stride = out_stride;
    const VkPrimitiveTopology rtl_topology = p->graphics.topology;
    rj.topology =
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? 1u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN  ? 2u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST     ? 3u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST      ? 4u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP     ? 5u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ? 6u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ? 7u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY ? 8u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY ? 9u
                                                               : 0u;
    const bool rtl_line_topology =
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    rj.prim_kind = (rtl_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ? 1u
                   : rtl_line_topology ? 2u : 0u;
    // The AISA compiler subset has no PointSize output; point primitives use
    // the Vulkan default 1.0. The rasterizer itself supports 1..64 at 1/16
    // granularity (exercised by the assembler/rasterizer tests).
    rj.point_size = 65536u;
    rj.line_width = p->graphics.line_width_fixed;
    rj.prim_count = din.prim_count;
    rj.instance_count = instances;
    rj.instance_stride = static_cast<uint32_t>(instance_vout_bytes);
    rj.indexed = cmd.indexed;
    rj.vertex_base_index = din.base_vertex;
    rj.vertex_offset = cmd.vertex_offset;
    rj.index_first = cmd.first_index;
    rj.index_count = cmd.index_count;
    rj.index_format = cmd.index_type == VK_INDEX_TYPE_UINT32 ? 1u : 0u;
    rj.primitive_restart = p->graphics.primitive_restart;
    if (cmd.indexed) {
        rj.index_base = cmd.index_buffer->device_address + cmd.index_offset;
    }
    rj.triangle_base = tri_buf.base;
    rj.triangle_count_addr = prim_count_buf.base;
    rj.tv_base = tv_buf.base;
    rj.fragment_base = frag_buf.base;
    rj.count_addr = count_buf.base;
    rj.width = width;
    rj.height = height;
    rj.scissor_x = sc.offset.x;
    rj.scissor_y = sc.offset.y;
    rj.scissor_w = sc.extent.width;
    rj.scissor_h = sc.extent.height;
    rj.viewport_x = fixed16_16(vp.x);
    rj.viewport_y = fixed16_16(vp.y);
    rj.viewport_w = fixed16_16(vp.width);
    rj.viewport_h = fixed16_16(vp.height);
    rj.depth_min = fixed16_16(vp.minDepth);
    rj.depth_max = fixed16_16(vp.maxDepth);
    rj.depth_clamp = p->graphics.depth_clamp_enable;
    rj.cull_front = cull_front;
    rj.cull_back = cull_back;
    rj.front_ccw = front_ccw;
    rj.provoking_last = true;  // VK_PROVOKING_VERTEX_LAST_VERTEX (Vulkan default)
    rj.guard = 2;
    rj.payload_offset = 0;
    rj.payload_offset = have_flat ? 16u + 16u * flat_loc : 0u;
    rj.attr_offset = rtl_interp ? 16u + 16u * rtl_locs[0] : 0u;
    rj.attr2_offset = rtl_interp2 ? 16u + 16u * rtl_locs[1] : 0u;
    rj.attr3_offset = rtl_interp3 ? 16u + 16u * rtl_locs[2] : 0u;
    rj.attr4_offset = rtl_interp4 ? 16u + 16u * rtl_locs[3] : 0u;
    rj.interp_mode =
        (uint32_t)(rtl_interp && is_noperspective(rtl_locs[0])) |
        ((uint32_t)(rtl_interp2 && is_noperspective(rtl_locs[1])) << 1) |
        ((uint32_t)(rtl_interp && is_centroid(rtl_locs[0])) << 2) |
        ((uint32_t)(rtl_interp2 && is_centroid(rtl_locs[1])) << 3) |
        ((uint32_t)(rtl_interp3 && is_noperspective(rtl_locs[2])) << 4) |
        ((uint32_t)(rtl_interp4 && is_noperspective(rtl_locs[3])) << 5) |
        ((uint32_t)(rtl_interp3 && is_centroid(rtl_locs[2])) << 6) |
        ((uint32_t)(rtl_interp4 && is_centroid(rtl_locs[3])) << 7);
    rj.samples = samples;
    rj.sample_shading = sample_shading;
    rj.shaded_samples = shaded_samples;
    // G6.2d: derivative lines are bounded to the first two non-flat inputs
    // (blocks 0/1). Flat inputs, non-input expressions and the third/fourth
    // non-flat locations fail loudly instead of returning a fabricated
    // gradient.
    const uint32_t max_loc = frag_locs.empty() ? 0 : frag_locs.back();
    const uint32_t deriv_base = 32u + 16u * (frag_locs.empty() ? 0 : max_loc + 1);
    rj.derivatives = fi.has_derivatives;
    if (fi.has_derivatives) {
        // G6.5i: derivatives are supported at 1x and 4x/8x MSAA and for
        // centroid-qualified inputs (the unqualified interpolation plane).
        // The derivative line carries only the first two smooth/noperspective
        // inputs even when blocks 2/3 are interpolated by the extension line.
        for (uint32_t loc : fi.derivative_input_locations) {
            const auto it =
                std::find(rtl_locs.begin(), rtl_locs.end(), loc);
            const bool supported =
                !is_flat(loc) && it != rtl_locs.end() &&
                static_cast<size_t>(it - rtl_locs.begin()) < 2u;
            if (!supported) {
                *error = "vkCmdDraw: dFdx/dFdy/fwidth of fragment input "
                         "location " +
                         std::to_string(loc) +
                         " is not supported: only the first two "
                         "smooth/noperspective inputs carry derivatives "
                         "(the RTL interpolates up to four locations, but "
                         "the derivative line covers the first two)";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (fs_stride <
            deriv_base + 32u * (frag_locs.empty() ? 0 : max_loc + 1)) {
            *error = "vkCmdDraw: derivative staging does not fit the "
                     "fragment input record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (fi.has_sample_mask && fi.sample_mask_offset + 4u > fout_stride) {
        *error = "vkCmdDraw: sample mask output staging does not fit the "
                 "fragment output record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const aurora::DispatchResult raster_result =
        device->backend->rasterize(rj, device->memory);
    if (!raster_result.ok) {
        *error = "RTL primitive assembly/rasterizer: " +
                 raster_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    uint32_t assembled_tris = 0;
    if (!device->memory.read(prim_count_buf.base, &assembled_tris, 4, &err)) {
        *error = "RTL assembled triangle count readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (assembled_tris > max_out_tris) {
        *error = "RTL primitive assembler produced " +
                 std::to_string(assembled_tris) +
                 " triangles but the staging buffer holds " +
                 std::to_string(max_out_tris);
        return VK_ERROR_DEVICE_LOST;
    }
    uint32_t produced = 0;
    if (!device->memory.read(count_buf.base, &produced, 4, &err)) {
        *error = "RTL fragment count readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (produced > frag_cap) {
        *error = "RTL rasterizer produced " + std::to_string(produced) +
                 " fragments but the staging buffer holds " +
                 std::to_string(frag_cap);
        return VK_ERROR_DEVICE_LOST;
    }

    // D32 (and D32S8) compare and write full 32-bit depth words, but the RTL
    // rasterizer emits 24-bit depths. Scale each fragment record's depth word
    // (and each per-sample depth word in the 4x/8x side line) once before the
    // early-Z pass and the host glue/late ROP so both passes use the same
    // 32-bit domain as the staged depth attachment.
    if (depth_format == 2 && produced != 0) {
        const size_t bytes = static_cast<size_t>(produced) * frag_stride;
        std::vector<uint8_t> frecs(bytes);
        if (!device->memory.read(frag_buf.base, frecs.data(), bytes, &err)) {
            *error = "RTL D32 fragment depth staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        auto scale_depth24 = [&](uint8_t* rec, size_t off) {
            uint32_t d24 = 0;
            std::memcpy(&d24, rec + off, 4);
            const uint32_t d32 = depth24_to_32(d24);
            std::memcpy(rec + off, &d32, 4);
        };
        for (uint32_t i = 0; i < produced; ++i) {
            uint8_t* rec = frecs.data() + static_cast<size_t>(i) * frag_stride;
            if (samples >= 4) {
                for (uint32_t s = 0; s < samples; ++s)
                    scale_depth24(rec, 68 + 4 * s);
            } else {
                scale_depth24(rec, 8);
            }
        }
        if (!device->memory.write(frag_buf.base, frecs.data(), bytes, &err)) {
            *error = "RTL D32 fragment depth write: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    }

    // ---- RTL depth/stencil staging ----------------------------------------
    // D24S8 is already the packed ROP layout, so it is used in place. D32 is
    // compared as a 24-bit integer (legacy path) or as a full u32 with a
    // separate u8 stencil scratch (D32_SFLOAT_S8_UINT). Staging runs before
    // the early-Z pass, which reads the depth attachment.
    if (depth_used) {
        const size_t depth_values =
            static_cast<size_t>(pixels) * samples;
        if (depth_format == 0) {
            std::vector<uint32_t> d24(depth_values);
            const float* src = reinterpret_cast<const float*>(
                image_pixels(device, depth_image, &err));
            if (!src) {
                *error = "RTL depth staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            for (size_t i = 0; i < d24.size(); ++i)
                d24[i] = depth24_from_float(src[i]);
            if (!depth_scratch.alloc(&device->memory, d24.size() * 4, &err,
                                     64) ||
                !device->memory.write(depth_scratch.base, d24.data(),
                                      d24.size() * 4, &err)) {
                *error = "RTL depth staging: " + err;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        } else if (depth_format == 2) {
            const uint8_t* src = image_pixels(device, depth_image, &err);
            if (!src) {
                *error = "RTL D32S8 staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            std::vector<uint32_t> d32(depth_values);
            std::vector<uint8_t> st(depth_values);
            for (size_t i = 0; i < depth_values; ++i) {
                float d = 0.0f;
                std::memcpy(&d, src + i * 8, 4);
                d32[i] = depth32_from_float(d);
                st[i] = src[i * 8 + 4];
            }
            if (!depth_scratch.alloc(&device->memory, d32.size() * 4, &err,
                                     64) ||
                !stencil_scratch.alloc(&device->memory, st.size(), &err,
                                       64) ||
                !device->memory.write(depth_scratch.base, d32.data(),
                                      d32.size() * 4, &err) ||
                !device->memory.write(stencil_scratch.base, st.data(),
                                      st.size(), &err)) {
                *error = "RTL D32S8 staging: " + err;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        }
    }

    // G6.3b: bounds are Vulkan floats in [0,1] and the ROP compares raw
    // attachment units, so quantise once here for both backends. The constant
    // bias is one depth-storage unit per Vulkan r (the fixed-point ULP).
    const bool depth32 = depth_format == 2;
    auto depth_raw = [depth32](float v) -> uint32_t {
        if (!(v >= 0.0f)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        return depth32 ? depth32_from_float(v) : depth24_from_float(v);
    };
    const uint32_t depth_bounds_min_raw =
        depth_raw(p->graphics.depth_bounds_min);
    const uint32_t depth_bounds_max_raw =
        depth_raw(p->graphics.depth_bounds_max);
    const int32_t depth_bias_units =
        p->graphics.depth_bias_constant == 0.0f
            ? 0
            : static_cast<int32_t>(
                  std::llround(p->graphics.depth_bias_constant));

    // ---- early-Z: test-only pass before the fragment shader ---------------
    // The supported 1x/4x/8x paths run a test-only ROP pass over the rasterized
    // fragments. It compacts the survivors in place (survivor count in
    // count_buf) and never writes colour, depth or stencil, so the normal ROP
    // below still owns every write and the image is unchanged. G6.3f tests all
    // eight depth compares exactly per fragment/sample; NOTEQUAL with
    // same-draw depth writes defers loudly because an earlier passing write can
    // change a later fragment's equality result. Stencil-aware early-Z is
    // enabled when the stencil attachment is invariant across the pass (write
    // mask zero or every stencil op KEEP); with a mutating stencil state the
    // pass is deferred loudly to the late-Z ROP instead of dropping stencil
    // writes. Hi-Z is restricted to the four monotone depth compares (with
    // invariant stencil when present); other early-Z compares fall back loudly
    // to the exact per-fragment/sample path.
    const VkStencilOpState& ez_stencil = p->graphics.stencil;
    const bool stencil_ops_noop =
        ez_stencil.writeMask == 0 ||
        (ez_stencil.failOp == VK_STENCIL_OP_KEEP &&
         ez_stencil.depthFailOp == VK_STENCIL_OP_KEEP &&
         ez_stencil.passOp == VK_STENCIL_OP_KEEP);
    const bool stencil_early_z_safe = !stencil_used || stencil_ops_noop;
    // G6.3e: 4x/8x MSAA extends the test-only pass with per-sample coverage,
    // per-sample depth and (on D24S8/D32S8) per-sample stencil decisions.
    // Alpha-to-coverage/alpha-to-one pipelines (coverage derived after
    // shading) stay on the late-Z path loudly. Derivative-producing fragments
    // use a second line that is not an MSAA side record, so they also defer.
    const bool hz_monotone = depth_func == 0u || depth_func == 1u ||
                             depth_func == 2u || depth_func == 4u ||
                             depth_func == 5u;
    const bool noteq_depth_write_deferred =
        depth_func == 7u && p->graphics.depth_test_enable &&
        p->graphics.depth_write_enable;
    const bool alpha_early_z_unsafe =
        p->graphics.alpha_to_coverage || p->graphics.alpha_to_one;
    uint64_t ez_tested = 0, ez_rejected = 0, ez_shaded = 0, ez_cycles = 0;
    uint64_t ez_hz_tiles = 0, ez_hz_tiles_rejected = 0,
             ez_hz_frags_skipped = 0, ez_hz_cycles = 0;
    uint64_t ez_hz_l1_tiles = 0, ez_hz_l1_rejected = 0,
             ez_hz_l2_tiles = 0, ez_hz_l2_rejected = 0, ez_hz_levels = 0;
    bool early_z_used = false;
    // G6.2e: the early-Z ROP compacts 64-byte 1x or 128-byte MSAA prefixes;
    // fragment records with a final block 2/3 extension line (3/4 non-flat
    // varying locations) cannot be compacted at a different stride without
    // losing that extension, so they defer early-Z/Hi-Z loudly to late-Z.
    const bool ez_eligible =
        produced != 0 && (samples == 1 || msaa) && depth_image != nullptr &&
        (p->graphics.depth_test_enable || stencil_used) &&
        stencil_early_z_safe && !fi.has_derivatives && !rtl_interp3 &&
        !noteq_depth_write_deferred && !alpha_early_z_unsafe &&
        rtl_graphics_early_z();    if (ez_eligible) {
        aurora::RopJob ez;
        ez.early_z = true;
        ez.fragment_base = frag_buf.base;
        ez.count_addr = count_buf.base;
        ez.color_base = image->device_address;
        ez.width = width;
        ez.height = height;
        ez.depth_enable = p->graphics.depth_test_enable;
        ez.depth_write = false;
        ez.depth_func = depth_func;
        ez.depth_format = depth_format;
        ez.samples = samples;
        ez.sample_mask = p->graphics.sample_mask &
                         (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 0x1u));
        ez.depth_base = (depth_format == 1) ? depth_image->device_address
                                           : depth_scratch.base;
        ez.depth_bounds_enable = p->graphics.depth_bounds_enable;
        ez.depth_bounds_min = depth_bounds_min_raw;
        ez.depth_bounds_max = depth_bounds_max_raw;
        ez.depth_bias = depth_bias_units;
        if (stencil_used) {
            ez.stencil_enable = true;
            ez.stencil_func = static_cast<uint32_t>(ez_stencil.compareOp);
            ez.stencil_ref = ez_stencil.reference;
            ez.stencil_read_mask = ez_stencil.compareMask;
            ez.stencil_write_mask = ez_stencil.writeMask;
            ez.stencil_sfail = static_cast<uint32_t>(ez_stencil.failOp);
            ez.stencil_zfail = static_cast<uint32_t>(ez_stencil.depthFailOp);
            ez.stencil_zpass = static_cast<uint32_t>(ez_stencil.passOp);
            if (depth_format == 2)
                ez.stencil_base = stencil_scratch.base;
        }
        // Hi-Z covers the four monotone depth compares and, for invariant
        // stencil states, carries bounded per-tile masked stencil min/max so a
        // tile is rejected only when no covered sample can pass both tests.
        // Non-monotone depth compares stay on the exact early-Z path loudly.
        ez.hiz_enable = rtl_graphics_hiz() && hz_monotone;
        if (rtl_graphics_hiz() && !hz_monotone)
            std::fprintf(stderr,
                         "aurora-gfx-rtl: Hi-Z deferred for non-monotone "
                         "depth compare %u; using the exact per-fragment/"
                         "per-sample early-Z test\n", depth_func);
        const aurora::DispatchResult ez_result =
            device->backend->rop(ez, device->memory);
        if (!ez_result.ok) {
            *error = "RTL early-Z: " + ez_result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        ez_tested = ez_result.ez_tested;
        ez_rejected = ez_result.ez_rejected;
        ez_shaded = ez_result.ez_shaded;
        ez_cycles = ez_result.ez_cycles;
        ez_hz_tiles = ez_result.ez_hz_tiles;
        ez_hz_tiles_rejected = ez_result.ez_hz_tiles_rejected;
        ez_hz_frags_skipped = ez_result.ez_hz_frags_skipped;
        ez_hz_cycles = ez_result.ez_hz_cycles;
        ez_hz_l1_tiles = ez_result.ez_hz_l1_tiles;
        ez_hz_l1_rejected = ez_result.ez_hz_l1_tiles_rejected;
        ez_hz_l2_tiles = ez_result.ez_hz_l2_tiles;
        ez_hz_l2_rejected = ez_result.ez_hz_l2_tiles_rejected;
        ez_hz_levels = ez_result.ez_hz_levels;
        produced = static_cast<uint32_t>(ez_result.passed);
        early_z_used = true;
        if (produced > frag_cap) {
            *error = "RTL early-Z reported " + std::to_string(produced) +
                     " survivors but the staging buffer holds " +
                     std::to_string(frag_cap);
            return VK_ERROR_DEVICE_LOST;
        }
    } else if (produced != 0 &&
               (p->graphics.depth_test_enable || stencil_used) &&
               rtl_graphics_early_z()) {
        if (stencil_used && !stencil_early_z_safe) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for stencil write "
                         "operations (writeMask=0x%02x fail/depthFail/pass=%u/%u/%u); "
                         "shading every rasterized fragment\n",
                         ez_stencil.writeMask,
                         static_cast<unsigned>(ez_stencil.failOp),
                         static_cast<unsigned>(ez_stencil.depthFailOp),
                         static_cast<unsigned>(ez_stencil.passOp));
        } else if (fi.has_derivatives) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for derivative-"
                         "producing fragment records (two-line record); "
                         "shading every rasterized fragment\n");
        } else if (rtl_interp3) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for G6.2e "
                         "block2/3 varying extension records (3/4 locations); "
                         "shading every rasterized fragment\n");
        } else if (alpha_early_z_unsafe) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for alpha-to-"
                         "coverage/alpha-to-one at %ux MSAA; shading every "
                         "covered pixel\n", samples);
        } else if (noteq_depth_write_deferred) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for NOTEQUAL depth "
                         "compare with depth writes (same-draw ordering); "
                         "shading every rasterized fragment\n");
        }
    }

    if (produced == 0) {
        // A fully occluded draw (or one the rasterizer produced no fragments
        // for) launches no FS and runs no normal ROP.  It still happened, so
        // keep one draw line per raster: the stage accounting in
        // run_graphics_rtl.py and the early-Z counters depend on it.
        std::fprintf(stderr,
                     "aurora-gfx-rtl: draw %u vertices, %u/%u triangles, "
                     "0 fragments (0 passed), vs=%llu raster=%llu "
                     "fs=0 fs_invocations=0 rop=0 cycles, "
                     "early_z=%s tested=%llu rejected=%llu shaded=%llu "
                     "ez_cycles=%llu hiz_tiles=%llu hiz_rejected=%llu "
                     "hiz_skipped=%llu hiz_cycles=%llu "
                     "hiz_l1_tiles=%llu hiz_l1_rejected=%llu "
                     "hiz_l2_tiles=%llu hiz_l2_rejected=%llu "
                     "hiz_levels=%llu\n",
                     vcount, assembled_tris, total_input_tris,
                     static_cast<unsigned long long>(vs_result.cycles),
                     static_cast<unsigned long long>(raster_result.cycles),
                     early_z_used ? "on" : "off",
                     static_cast<unsigned long long>(ez_tested),
                     static_cast<unsigned long long>(ez_rejected),
                     static_cast<unsigned long long>(ez_shaded),
                     static_cast<unsigned long long>(ez_cycles),
                     static_cast<unsigned long long>(ez_hz_tiles),
                     static_cast<unsigned long long>(ez_hz_tiles_rejected),
                     static_cast<unsigned long long>(ez_hz_frags_skipped),
                     static_cast<unsigned long long>(ez_hz_cycles),
                     static_cast<unsigned long long>(ez_hz_l1_tiles),
                     static_cast<unsigned long long>(ez_hz_l1_rejected),
                     static_cast<unsigned long long>(ez_hz_l2_tiles),
                     static_cast<unsigned long long>(ez_hz_l2_rejected),
                     static_cast<unsigned long long>(ez_hz_levels));
        return VK_SUCCESS;
    }
    std::vector<uint8_t> frags(static_cast<size_t>(produced) * frag_stride);
    if (!device->memory.read(frag_buf.base, frags.data(), frags.size(), &err)) {
        *error = "RTL fragment readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- host glue: interpolated depth and varyings, compaction -----------
    std::vector<uint8_t> kept(static_cast<size_t>(produced) * rop_stride);
    std::vector<uint8_t> fin_data(static_cast<size_t>(fs_slots) * fs_stride, 0);
    uint32_t kept_count = 0;
    for (uint32_t i = 0; i < produced; ++i) {
        const uint8_t* rec = frags.data() + static_cast<size_t>(i) * frag_stride;
        uint32_t x = 0, y = 0, prim_index = 0;
        std::memcpy(&x, rec + 0, 4);
        std::memcpy(&y, rec + 4, 4);
        std::memcpy(&prim_index, rec + 28, 4);
        if (x >= width || y >= height) continue;
        if (prim_index >= total_input_tris) {
            *error = "RTL rasterizer emitted fragment with invalid primitive "
                     "index " +
                     std::to_string(prim_index);
            return VK_ERROR_DEVICE_LOST;
        }
        uint32_t rec_sample_id = 0;
        uint32_t rec_full_cov = 1;
        float rec_sx = 0.5f, rec_sy = 0.5f;
        if (msaa) {
            uint32_t covw = 0;
            std::memcpy(&covw, rec + 64, 4);
            rec_full_cov = covw & (samples == 8 ? 0xFFu : 0xFu);
        }
        if (sample_shading) {
            uint32_t sid = 0, full = 0;
            std::memcpy(&sid, rec + 100, 4);
            std::memcpy(&full, rec + 104, 4);
            rec_sample_id = sid & 7u;
            rec_full_cov = full & (samples == 8 ? 0xFFu : 0xFu);
            if (rec_sample_id >= samples ||
                (rec_full_cov & (1u << rec_sample_id)) == 0) {
                *error = "RTL rasterizer emitted an invalid sample-shaded "
                         "fragment (sample id " +
                         std::to_string(rec_sample_id) + ", coverage " +
                         std::to_string(rec_full_cov) + ")";
                return VK_ERROR_DEVICE_LOST;
            }
            if (!sample_position(samples, rec_sample_id, &rec_sx, &rec_sy)) {
                *error = "internal error: invalid sample position index";
                return VK_ERROR_DEVICE_LOST;
            }
        }
        const uint32_t frag_inst = prim_index / input_tris;
        const uint32_t local_prim = prim_index % input_tris;
        const uint32_t* prim_pos =
            din.prim_slots.data() + 3ull * local_prim;
        auto prim_slot = [&](int k) -> uint32_t {
            if (!cmd.indexed) return prim_pos[k];
            const int64_t eff =
                static_cast<int64_t>(cmd.vertex_offset) +
                din.indices[prim_pos[k]];
            return static_cast<uint32_t>(eff - din.base_vertex);
        };
        // The RTL rasterizer owns coverage and now also interpolates the
        // 24-bit viewport depth and up to four non-flat varying blocks (blocks
        // 0/1 in line 0, blocks 2/3 in the final extension line). The host
        // only rewrites flat provoking values from the original vertex data.
        double sx[3], sy[3], iw[3];
        for (int k = 0; k < 3; ++k) {
            const size_t vtx =
                static_cast<size_t>(frag_inst) * vpadded + prim_slot(k);
            float clip[4] = {0, 0, 0, 1};
            std::memcpy(clip, vdata.data() + vtx * out_stride, 16);
            const double w = clip[3];
            iw[k] = (std::fabs(w) >= 1e-12) ? 1.0 / w : 0.0;
            sx[k] = static_cast<double>(vp.x) +
                    (static_cast<double>(clip[0]) * iw[k] * 0.5 + 0.5) *
                        static_cast<double>(vp.width);
            sy[k] = static_cast<double>(vp.y) +
                    (static_cast<double>(clip[1]) * iw[k] * 0.5 + 0.5) *
                        static_cast<double>(vp.height);
        }
        const double px = static_cast<double>(x) + rec_sx;
        const double py = static_cast<double>(y) + rec_sy;
        auto edge = [](double ax, double ay, double bx, double by, double qx,
                       double qy) {
            return (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
        };
        const bool is_point = rj.prim_kind == 1;
        const bool is_line = rj.prim_kind == 2;
        double l0 = 0.0, l1 = 0.0, l2 = 0.0, denom = 0.0;
        double area2 = 0.0;
        bool front = true;
        if (is_point) {
            // A point's fragment carries the single vertex's data.
            l0 = 1.0;
            denom = iw[0];
        } else if (is_line) {
            // Strict-line projection of the fragment centre onto the segment;
            // the third slot duplicates the second endpoint.
            const double dx = sx[1] - sx[0];
            const double dy = sy[1] - sy[0];
            const double len2 = dx * dx + dy * dy;
            if (!(len2 > 0.0)) continue;
            const double t =
                ((px - sx[0]) * dx + (py - sy[0]) * dy) / len2;
            l0 = 1.0 - t;
            l1 = t;
            denom = l0 * iw[0] + l1 * iw[1];
            if (!(std::fabs(denom) >= 1e-12)) continue;
            front = true;
        } else {
            area2 = edge(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
            if (!(std::fabs(area2) >= 1e-12)) continue;
            front = front_ccw ? (area2 < 0.0) : (area2 > 0.0);
            l0 = edge(sx[1], sy[1], sx[2], sy[2], px, py) / area2;
            l1 = edge(sx[2], sy[2], sx[0], sy[0], px, py) / area2;
            l2 = 1.0 - l0 - l1;
            denom = l0 * iw[0] + l1 * iw[1] + l2 * iw[2];
            if (!(std::fabs(denom) >= 1e-12)) continue;
        }
        // Host-interpolated (third and later) centroid varyings evaluate at
        // the same shared averaged-centroid position as the RTL blocks: the
        // rounded Q16.16 average of the covered sample positions when MSAA is
        // active and sample shading is off; under sample shading the base
        // l/denom already point at the selected sample position, and at 1x
        // the pixel centre is the centroid.
        bool centroid_point = false;
        double cl0 = l0, cl1 = l1, cl2 = l2, cdenom = denom;
        if (msaa && !sample_shading && !is_point && !is_line &&
            !fi.centroid_input_locations.empty() &&
            std::fabs(area2) >= 1e-12 && rec_full_cov != 0) {
            double ox = 0.5, oy = 0.5;
            averaged_centroid_offset(samples, rec_full_cov, &ox, &oy);
            const double cx = static_cast<double>(x) + ox;
            const double cy = static_cast<double>(y) + oy;
            cl0 = edge(sx[1], sy[1], sx[2], sy[2], cx, cy) / area2;
            cl1 = edge(sx[2], sy[2], sx[0], sy[0], cx, cy) / area2;
            cl2 = 1.0 - cl0 - cl1;
            cdenom = cl0 * iw[0] + cl1 * iw[1] + cl2 * iw[2];
            centroid_point = std::fabs(cdenom) >= 1e-12;
        }

        uint32_t rtl_depth = 0;
        std::memcpy(&rtl_depth, rec + 8, 4);
        const uint32_t d24 = rtl_depth & 0xFFFFFFu;
        const bool depth_word_is_d32 = (depth_format == 2) && !msaa;

        uint8_t* out = kept.data() + static_cast<size_t>(kept_count) * rop_stride;
        std::memcpy(out, rec, rop_stride);
        std::memset(out + 24, 0, 16);  // fragment shader writes the colour
        uint8_t* fin_rec = fin_data.data() + static_cast<size_t>(kept_count) * fs_stride;
        std::memcpy(fin_rec + 0, &x, 4);
        std::memcpy(fin_rec + 4, &y, 4);
        const float frag_depth = depth_word_is_d32
                                     ? depth_from_32(rtl_depth)
                                     : depth_from_24(d24);
        std::memcpy(fin_rec + 8, &frag_depth, 4);
        uint32_t rtl_invw_q = 0;
        std::memcpy(&rtl_invw_q, rec + 20, 4);
        const float frag_w = rtl_interp
            ? static_cast<float>(rtl_invw_q / 65536.0)
            : static_cast<float>(denom);
        std::memcpy(fin_rec + 12, &frag_w, 4);
        const uint32_t facing = front ? 1u : 0u;
        std::memcpy(fin_rec + 16, &facing, 4);
        if (fi.sample_builtins_offset != 0) {
            if (fi.sample_builtins_offset + 16u > fs_stride) {
                *error = "vkCmdDraw: sample builtins staging does not fit "
                         "the fragment input record";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t off = fi.sample_builtins_offset;
            const uint32_t sid = sample_shading ? rec_sample_id : 0u;
            const float bsx = sample_shading ? rec_sx : 0.5f;
            const float bsy = sample_shading ? rec_sy : 0.5f;
            const uint32_t pmask =
                p->graphics.sample_mask &
                (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 1u));
            const uint32_t mask_in =
                (msaa ? rec_full_cov : 1u) & pmask;
            std::memcpy(fin_rec + off + 0, &sid, 4);
            std::memcpy(fin_rec + off + 4, &bsx, 4);
            std::memcpy(fin_rec + off + 8, &bsy, 4);
            std::memcpy(fin_rec + off + 12, &mask_in, 4);
        }
        // Blocks 0/1 are inline at bytes 32/48 of line 0; blocks 2/3 live
        // in the final 64-byte extension line after the MSAA/derivative side
        // lines. Its offset is fixed for the whole job.
        const size_t ext_rec_off =
            64u + (msaa ? 64u : 0u) + (fi.has_derivatives ? 64u : 0u);
        for (size_t li = 0; li < frag_locs.size(); ++li) {
            const uint32_t loc = frag_locs[li];
            bool rtl_matched = false;
            for (size_t bi = 0; bi < rtl_locs.size(); ++bi) {
                if (loc != rtl_locs[bi]) continue;
                const size_t blk_off = bi == 0
                    ? 32u
                    : bi == 1 ? 48u
                              : ext_rec_off + 16u * (bi - 2u);
                float value[4];
                for (int c = 0; c < 4; ++c) {
                    uint32_t q = 0;
                    std::memcpy(&q, rec + blk_off + 4 * c, 4);
                    value[c] = static_cast<float>(
                        static_cast<int32_t>(q) / 16777216.0);
                }
                std::memcpy(fin_rec + 32 + 16 * loc, value, 16);
                rtl_matched = true;
                break;
            }
            if (rtl_matched) continue;
            float v[3][4];
            for (int k = 0; k < 3; ++k) {
                const size_t vtx =
                    static_cast<size_t>(frag_inst) * vpadded + prim_slot(k);
                std::memcpy(v[k], vdata.data() + vtx * out_stride + 16 +
                                      16u * loc,
                            16);
            }
            float value[4];
            const bool flat = is_flat(loc);
            const bool centroid = !flat && is_centroid(loc);
            const bool noperspective = is_noperspective(loc);
            const double ql0 = centroid && centroid_point ? cl0 : l0;
            const double ql1 = centroid && centroid_point ? cl1 : l1;
            const double ql2 = centroid && centroid_point ? cl2 : l2;
            const double qdenom = centroid && centroid_point ? cdenom : denom;
            for (int c = 0; c < 4; ++c) {
                if (flat) {
                    // Vulkan default LAST_VERTEX: a line's provoking vertex
                    // is its second endpoint; points and the existing
                    // triangle path keep vertex 0.
                    value[c] = (is_line && rj.provoking_last) ? v[1][c]
                                                              : v[0][c];
                } else if (noperspective) {
                    const double a = ql0 * v[0][c];
                    const double b = ql1 * v[1][c];
                    const double d = ql2 * v[2][c];
                    value[c] = static_cast<float>(a + b + d);
                } else {
                    const double a = ql0 * iw[0] * v[0][c];
                    const double b = ql1 * iw[1] * v[1][c];
                    const double d = ql2 * iw[2] * v[2][c];
                    value[c] = static_cast<float>((a + b + d) / qdenom);
                }
            }
            std::memcpy(fin_rec + 32 + 16 * loc, value, 16);
        }
        if (fi.has_derivatives) {
            // G6.2d/G6.5i: the derivative line (byte 64 at 1x, byte 128 after
            // the MSAA side line at 4x/8x) carries ddx0/ddy0/ddx1/ddy1 in
            // Q8.24 for blocks 0/1 only; blocks 2/3 never have derivative
            // rows (draw validation rejects them before this point).
            const size_t deriv_rec_off = msaa ? 128u : 64u;
            const size_t deriv_blocks =
                std::min<size_t>(rtl_locs.size(), 2u);
            for (size_t bi = 0; bi < deriv_blocks; ++bi) {
                for (int dir = 0; dir < 2; ++dir) {
                    for (int c = 0; c < 4; ++c) {
                        uint32_t q = 0;
                        std::memcpy(
                            &q, rec + deriv_rec_off + 32 * bi +
                                    16 * dir + 4 * c, 4);
                        const float value = static_cast<float>(
                            static_cast<int32_t>(q) / 16777216.0);
                        std::memcpy(fin_rec + deriv_base +
                                        32 * rtl_locs[bi] + 16 * dir + 4 * c,
                                    &value, 4);
                    }
                }
            }
        }
        ++kept_count;
    }

    if (kept_count == 0) return VK_SUCCESS;
    // Compact the surviving fragment records so the ROP sees exactly them.
    if (!device->memory.write(frag_buf.base, kept.data(),
                              static_cast<size_t>(kept_count) * rop_stride,
                              &err) ||
        !device->memory.write(count_buf.base, &kept_count, 4, &err) ||
        !device->memory.write(fin.base, fin_data.data(), fin_data.size(),
                              &err)) {
        *error = "RTL fragment staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- fragment shader on the RTL ----
    const uint32_t invocations =
        ((kept_count + kRtlRasterBlock - 1) / kRtlRasterBlock) * kRtlRasterBlock;
    ScratchAllocation color_out;
    if (!color_out.alloc(&device->memory,
                         static_cast<size_t>(invocations) * fout_stride,
                         &err)) {
        *error = "RTL fragment colour staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // G6.6b: the fragment shader now receives the pipeline constant bank, so
    // the sampled-image descriptor (and push constants) reach the RTL TMU.
    // fill_pipeline_descriptors already rejects unsupported image/sampler
    // features loudly.
    std::vector<uint8_t> fconst(aurora::abi::CONST_BANK_BYTES, 0);
    VkResult desc_result =
        fill_pipeline_descriptors(device, cmd, p, &fconst, error);
    if (desc_result != VK_SUCCESS) return desc_result;
    const uint32_t fpush = p->layout ? p->layout->push_size : 0;
    if (fpush) {
        std::memcpy(fconst.data() + aurora::abi::PUSH_CONSTANT, cmd.push,
                    fpush > aurora::abi::PUSH_CONSTANT_MAX_BYTES
                        ? aurora::abi::PUSH_CONSTANT_MAX_BYTES
                        : fpush);
    }
    aurora::ShadeJob sj;
    sj.fragment = p->fragment_kernel;
    sj.fragment.constants = std::move(fconst);
    sj.in_base = fin.base;
    sj.in_stride = static_cast<uint32_t>(fs_stride);
    sj.out_base = color_out.base;
    sj.out_stride = fout_stride;
    sj.invocations = invocations;
    sj.block = kRtlRasterBlock;
    const aurora::DispatchResult shade_result =
        device->backend->shade(sj, device->memory);
    if (!shade_result.ok) {
        *error = "RTL fragment shader: " + shade_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- pack the float fragment colours into the ROP record --------------
    // Word 6 carries RGBA8 (linear for sRGB targets) or RGB10A2; RGBA16 uses
    // words 7/8 for the 64-bit source colour.
    std::vector<uint8_t> colors(static_cast<size_t>(invocations) *
                                fout_stride);
    if (!device->memory.read(color_out.base, colors.data(), colors.size(),
                             &err)) {
        *error = "RTL fragment colour readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    // OpKill leaves the fragment's discard status at byte 16.  Drop those
    // fragments before the ROP sees them, exactly like the host reference
    // ROP does.
    std::vector<uint8_t> visible;
    visible.reserve(static_cast<size_t>(kept_count) * rop_stride);
    uint32_t visible_count = 0;
    for (uint32_t i = 0; i < kept_count; ++i) {
        const uint8_t* crec = colors.data() + static_cast<size_t>(i) * fout_stride;
        if (fi.has_discard) {
            uint32_t discarded = 0;
            std::memcpy(&discarded, crec + fi.discard_offset, 4);
            if (discarded != 0) continue;
        }
        uint32_t shader_sample_mask = 0xFFFFFFFFu;
        if (fi.has_sample_mask) {
            std::memcpy(&shader_sample_mask, crec + fi.sample_mask_offset, 4);
        }
        const uint8_t* rec =
            kept.data() + static_cast<size_t>(i) * rop_stride;
        uint32_t masked_coverage = 0;
        if (fi.has_sample_mask) {
            if (msaa) {
                std::memcpy(&masked_coverage, rec + 64, 4);
                masked_coverage &= shader_sample_mask;
                if (masked_coverage == 0) continue;
            } else if ((shader_sample_mask & 1u) == 0) {
                continue;
            }
        }
        visible.resize(static_cast<size_t>(visible_count + 1) * rop_stride);
        uint8_t* dst_rec = visible.data() +
                           static_cast<size_t>(visible_count) * rop_stride;
        std::memcpy(dst_rec, rec, rop_stride);
        if (fi.has_sample_mask && msaa) {
            std::memcpy(dst_rec + 64, &masked_coverage, 4);
        }
        // G6.9 MRT source words: target 0 -> word 6 (byte 24), targets 1..3
        // -> words 9..11 (bytes 36/40/44). RGBA16 stays target-0 only and
        // keeps words 7/8 (bytes 28/32).
        for (uint32_t t = 0; t < color_count; ++t) {
            float color[4] = {0, 0, 0, 0};
            std::memcpy(color, crec + 16ull * t, 16);
            uint32_t word0 = 0, word1 = 0;
            pack_color_storage(target.colors[t]->info.format, color, &word0,
                               &word1);
            if (t == 0 && color_formats[0] == 3) {
                std::memcpy(dst_rec + 28, &word0, 4);
                std::memcpy(dst_rec + 32, &word1, 4);
            } else {
                static const uint32_t kMrtWordByte[4] = {24, 36, 40, 44};
                std::memcpy(dst_rec + kMrtWordByte[t], &word0, 4);
            }
        }
        ++visible_count;
    }
    if (visible_count == 0) {
        if (!device->memory.write(count_buf.base, &visible_count, 4, &err)) {
            *error = "RTL fragment colour staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    } else if (!device->memory.write(frag_buf.base, visible.data(),
                                     visible.size(), &err) ||
               !device->memory.write(count_buf.base, &visible_count, 4,
                                     &err)) {
        *error = "RTL fragment colour staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- ROP on the RTL: formats, blend, stencil, depth and write mask ----
    aurora::RopJob rj2;
    rj2.fragment_base = frag_buf.base;
    rj2.count_addr = count_buf.base;
    rj2.color_base = image->device_address;
    rj2.width = width;
    rj2.height = height;
    rj2.depth_enable = depth_test_used && depth_image != nullptr;
    rj2.depth_write = depth_test_used && depth_image != nullptr &&
                      p->graphics.depth_write_enable;
    rj2.depth_func = depth_func;
    rj2.blend_mode = p->graphics.blend_enable ? p->graphics.blend_mode : 0;
    rj2.write_mask = p->graphics.color_write_mask;
    rj2.color_format = color_format;
    rj2.color_count = color_count;
    const uint64_t mrt_bases[4] = {
        target.colors[0]->device_address,
        color_count > 1 ? target.colors[1]->device_address : 0,
        color_count > 2 ? target.colors[2]->device_address : 0,
        color_count > 3 ? target.colors[3]->device_address : 0};
    rj2.color_base1 = mrt_bases[1];
    rj2.color_base2 = mrt_bases[2];
    rj2.color_base3 = mrt_bases[3];
    rj2.color_format1 = color_count > 1 ? color_formats[1] : 0;
    rj2.color_format2 = color_count > 2 ? color_formats[2] : 0;
    rj2.color_format3 = color_count > 3 ? color_formats[3] : 0;
    auto gfx_mask = [&](uint32_t t) -> uint32_t {
        return t < p->graphics.color_write_masks.size()
                   ? p->graphics.color_write_masks[t]
                   : 0xF;
    };
    auto gfx_blend = [&](uint32_t t) -> uint32_t {
        if (t >= p->graphics.blend_enables.size()) return 0;
        return p->graphics.blend_enables[t] ? p->graphics.blend_modes[t] : 0;
    };
    rj2.write_mask1 = gfx_mask(1);
    rj2.write_mask2 = gfx_mask(2);
    rj2.write_mask3 = gfx_mask(3);
    rj2.blend_mode1 = gfx_blend(1);
    rj2.blend_mode2 = gfx_blend(2);
    rj2.blend_mode3 = gfx_blend(3);
    rj2.depth_format = depth_format;
    rj2.samples = samples;
    rj2.sample_mask = p->graphics.sample_mask &
                      (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 0x1u));
    rj2.alpha_to_coverage = p->graphics.alpha_to_coverage;
    rj2.alpha_to_one = p->graphics.alpha_to_one;
    rj2.depth_bounds_enable = p->graphics.depth_bounds_enable;
    rj2.depth_bounds_min = depth_bounds_min_raw;
    rj2.depth_bounds_max = depth_bounds_max_raw;
    rj2.depth_bias = depth_bias_units;
    // G6.9b: only the final (late) ROP job accumulates the active occlusion
    // query result counter; the early-Z pass above never receives it.
    rj2.query_addr = (qstate && qstate->active && qstate->pool &&
                      qstate->pool->type == VK_QUERY_TYPE_OCCLUSION)
                         ? qstate->result_addr
                         : 0;
    if (depth_image != nullptr) {
        if (depth_format == 1) {
            // Packed D24S8 is the ROP's native layout: operate in place.
            rj2.depth_base = depth_image->device_address;
        } else if (depth_format == 2) {
            rj2.depth_base = depth_scratch.base;
            rj2.stencil_base = stencil_scratch.base;
        } else {
            rj2.depth_base = depth_scratch.base;
        }
    }
    if (stencil_used) {
        const VkStencilOpState& st = p->graphics.stencil;
        rj2.stencil_enable = true;
        rj2.stencil_func = static_cast<uint32_t>(st.compareOp);
        rj2.stencil_ref = st.reference;
        rj2.stencil_read_mask = st.compareMask;
        rj2.stencil_write_mask = st.writeMask;
        rj2.stencil_sfail = static_cast<uint32_t>(st.failOp);
        rj2.stencil_zfail = static_cast<uint32_t>(st.depthFailOp);
        rj2.stencil_zpass = static_cast<uint32_t>(st.passOp);
    }
    // The render-pass resolve attachment(s) are produced by the RTL ROP from
    // each target's per-sample colour storage (the host duplicates the same
    // exact average for vkCmdResolveImage only). With per-attachment resolves
    // every active target writes its own resolve base in the same batched job.
    const std::vector<VkImageView_T*>* resolve_views = nullptr;
    if (msaa) {
        if (!cmd.dynamic_rendering && cmd.framebuffer &&
            cmd.framebuffer->render_pass &&
            cmd.framebuffer->render_pass->has_resolve) {
            resolve_views = &cmd.framebuffer->resolve_views;
        } else if (cmd.dynamic_rendering &&
                   !cmd.color_resolve_views.empty()) {
            resolve_views = &cmd.color_resolve_views;
        }
    }
    if (resolve_views && resolve_views->size() == color_count) {
        const std::vector<VkImageView_T*>& rvs = *resolve_views;
        const uint64_t resolve_bases[4] = {
            rvs[0] && rvs[0]->image
                ? rvs[0]->image->device_address
                : 0,
            color_count > 1 && rvs[1] && rvs[1]->image
                ? rvs[1]->image->device_address
                : 0,
            color_count > 2 && rvs[2] && rvs[2]->image
                ? rvs[2]->image->device_address
                : 0,
            color_count > 3 && rvs[3] && rvs[3]->image
                ? rvs[3]->image->device_address
                : 0};
        rj2.resolve_base = resolve_bases[0];
        rj2.resolve_base1 = resolve_bases[1];
        rj2.resolve_base2 = resolve_bases[2];
        rj2.resolve_base3 = resolve_bases[3];
        rj2.resolve_enable = true;
    }
    const aurora::DispatchResult rop_result =
        device->backend->rop(rj2, device->memory);
    if (!rop_result.ok) {
        *error = "RTL ROP: " + rop_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- dequantise the RTL depth/stencil buffers back into the image ------
    if (depth_used && p->graphics.depth_write_enable && depth_format == 0) {
        std::vector<uint32_t> d24(static_cast<size_t>(pixels) * samples);
        if (!device->memory.read(depth_scratch.base, d24.data(),
                                 d24.size() * 4, &err)) {
            *error = "RTL depth readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        float* dst =
            reinterpret_cast<float*>(image_pixels(device, depth_image, &err));
        if (!dst) {
            *error = "RTL depth writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        for (size_t i = 0; i < d24.size(); ++i)
            dst[i] = depth_from_24(d24[i]);
    } else if (depth_used && depth_format == 2) {
        const size_t depth_values = static_cast<size_t>(pixels) * samples;
        std::vector<uint32_t> d32(depth_values);
        std::vector<uint8_t> st(depth_values);
        if (!device->memory.read(depth_scratch.base, d32.data(),
                                 d32.size() * 4, &err) ||
            !device->memory.read(stencil_scratch.base, st.data(), st.size(),
                                 &err)) {
            *error = "RTL D32S8 readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        uint8_t* dst = image_pixels(device, depth_image, &err);
        if (!dst) {
            *error = "RTL D32S8 writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        const bool write_depth =
            p->graphics.depth_write_enable && depth_test_used;
        for (size_t i = 0; i < depth_values; ++i) {
            if (write_depth) {
                const float d = depth_from_32(d32[i]);
                std::memcpy(dst + i * 8, &d, 4);
            }
            dst[i * 8 + 4] = st[i];
        }
    }

    std::fprintf(stderr,
                 "aurora-gfx-rtl: draw %u vertices, %u/%u triangles, "
                 "%u fragments (%llu passed), vs=%llu raster=%llu "
                 "fs=%llu fs_invocations=%u rop=%llu cycles, "
                 "early_z=%s tested=%llu rejected=%llu shaded=%llu "
                 "ez_cycles=%llu hiz_tiles=%llu hiz_rejected=%llu "
                 "hiz_skipped=%llu hiz_cycles=%llu "
                 "hiz_l1_tiles=%llu hiz_l1_rejected=%llu "
                 "hiz_l2_tiles=%llu hiz_l2_rejected=%llu "
                 "hiz_levels=%llu\n",
                 vcount, assembled_tris, total_input_tris, kept_count,
                 static_cast<unsigned long long>(rop_result.passed),
                 static_cast<unsigned long long>(vs_result.cycles),
                 static_cast<unsigned long long>(raster_result.cycles),
                 static_cast<unsigned long long>(shade_result.cycles),
                 invocations,
                 static_cast<unsigned long long>(rop_result.cycles),
                 early_z_used ? "on" : "off",
                 static_cast<unsigned long long>(ez_tested),
                 static_cast<unsigned long long>(ez_rejected),
                 static_cast<unsigned long long>(ez_shaded),
                 static_cast<unsigned long long>(ez_cycles),
                 static_cast<unsigned long long>(ez_hz_tiles),
                 static_cast<unsigned long long>(ez_hz_tiles_rejected),
                 static_cast<unsigned long long>(ez_hz_frags_skipped),
                 static_cast<unsigned long long>(ez_hz_cycles),
                 static_cast<unsigned long long>(ez_hz_l1_tiles),
                 static_cast<unsigned long long>(ez_hz_l1_rejected),
                 static_cast<unsigned long long>(ez_hz_l2_tiles),
                 static_cast<unsigned long long>(ez_hz_l2_rejected),
                 static_cast<unsigned long long>(ez_hz_levels));
    return VK_SUCCESS;
}

VkResult execute_copy_image_region(VkDevice_T* device, VkImage_T* image,
                                   VkBuffer_T* buffer,
                                   const VkBufferImageCopy& r,
                                   bool image_to_buffer, std::string* error) {
    if (image_sample_count(image) != 1) {
        *error = "image copy: multisampled images can only be read through a "
                 "resolve, not vkCmdCopyImageToBuffer/vkCmdCopyBufferToImage";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "image copy: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t width = r.imageExtent.width;
    const uint32_t height = r.imageExtent.height;
    const uint32_t mip = r.imageSubresource.mipLevel;
    const uint32_t base_layer = r.imageSubresource.baseArrayLayer;
    const uint32_t layer_count = r.imageSubresource.layerCount;
    const uint64_t mip_pitch = image_mip_pitch(image, mip);
    const bool compressed = is_compressed_image_format(image->info.format);
    const uint32_t bpp = format_bytes_per_pixel(image->info.format);
    const uint32_t block_bytes =
        compressed ? compressed_block_bytes(image->info.format) : 0;
    uint32_t block_w = 4, block_h = 4;
    if (compressed)
        compressed_block_dims(image->info.format, &block_w, &block_h);
    const uint64_t row_bytes =
        compressed ? format_row_bytes(image->info.format, width)
                   : static_cast<uint64_t>(width) * bpp;
    const uint64_t rows =
        compressed ? format_row_count(image->info.format, height) : height;
    // BC1..BC5 and ASTC share the bounded compressed-copy contract: the
    // optional bufferRowLength/bufferImageHeight are in image texels, must be
    // block-aligned, and stride the buffer in whole blocks (8/16 bytes for
    // BC1/BC4 or BC2/BC3/BC5, 16 bytes for ASTC).
    const uint64_t buffer_row_bytes =
        compressed
            ? (r.bufferRowLength != 0
                   ? static_cast<uint64_t>(r.bufferRowLength / block_w) *
                         block_bytes
                   : row_bytes)
            : static_cast<uint64_t>(r.bufferRowLength ? r.bufferRowLength
                                                      : width) *
                  bpp;
    const uint64_t slice_stride =
        compressed
            ? buffer_row_bytes *
                  (r.bufferImageHeight != 0
                       ? static_cast<uint64_t>(r.bufferImageHeight / block_h)
                       : rows)
            : buffer_row_bytes *
                  static_cast<uint64_t>(r.bufferImageHeight
                                            ? r.bufferImageHeight
                                            : height);
    const uint64_t image_slice_bytes = image_mip_slice_size(image, mip);
    const uint32_t depth_count = r.imageExtent.depth;
    const uint32_t z_offset = r.imageOffset.z;
    for (uint32_t layer = 0; layer < layer_count; ++layer) {
        const uint64_t mip_base =
            image_subresource_offset(image, base_layer + layer, mip);
        for (uint32_t z = 0; z < depth_count; ++z) {
            const uint64_t slice_base =
                mip_base + static_cast<uint64_t>(z_offset + z) *
                               image_slice_bytes;
            const uint64_t slice_buf =
                r.bufferOffset +
                static_cast<uint64_t>(layer * depth_count + z) * slice_stride;
            for (uint64_t y = 0; y < rows; ++y) {
                const uint64_t img_off =
                    slice_base +
                    (compressed
                         ? (static_cast<uint64_t>(r.imageOffset.y / block_h) +
                            y) *
                                   mip_pitch +
                               static_cast<uint64_t>(r.imageOffset.x /
                                                     block_w) *
                                   block_bytes
                         : static_cast<uint64_t>(r.imageOffset.y + y) *
                                   mip_pitch +
                               static_cast<uint64_t>(r.imageOffset.x) * bpp);
                const uint64_t buf_off = slice_buf + y * buffer_row_bytes;
                if (image_to_buffer) {
                    if (!device->memory.write(
                            buffer->device_address + buf_off,
                            pixels + img_off, row_bytes, &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                } else {
                    if (!device->memory.read(
                            buffer->device_address + buf_off,
                            pixels + img_off, row_bytes, &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                }
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_copy_image_region2(VkDevice_T* device, VkImage_T* src,
                                    VkImage_T* dst, const ImageCopyRegion& r,
                                    std::string* error) {
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "image copy source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "image copy destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const VkFormat fmt = src->info.format;
    const bool compressed = is_compressed_image_format(fmt);
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    const uint32_t src_mip = r.src_subresource.mipLevel;
    const uint32_t dst_mip = r.dst_subresource.mipLevel;
    const uint32_t layers = r.src_subresource.layerCount;
    if (compressed) {
        uint32_t block_w = 4, block_h = 4;
        compressed_block_dims(fmt, &block_w, &block_h);
        const uint32_t block_bytes = compressed_block_bytes(fmt);
        const uint64_t src_pitch = image_mip_pitch(src, src_mip);
        const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
        const uint64_t src_slice = image_mip_slice_size(src, src_mip);
        const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
        const uint32_t row_blocks =
            (r.extent.width + block_w - 1) / block_w;
        const uint32_t rows = (r.extent.height + block_h - 1) / block_h;
        const uint64_t row_bytes =
            static_cast<uint64_t>(row_blocks) * block_bytes;
        const uint32_t sx = r.src_offset.x / block_w;
        const uint32_t sy = r.src_offset.y / block_h;
        const uint32_t dx = r.dst_offset.x / block_w;
        const uint32_t dy = r.dst_offset.y / block_h;
        const uint32_t depth = r.extent.depth;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint64_t src_base = image_subresource_offset(
                src, r.src_subresource.baseArrayLayer + layer, src_mip);
            const uint64_t dst_base = image_subresource_offset(
                dst, r.dst_subresource.baseArrayLayer + layer, dst_mip);
            for (uint32_t z = 0; z < depth; ++z) {
                const uint64_t src_slice_base =
                    src_base +
                    static_cast<uint64_t>(r.src_offset.z + z) * src_slice;
                const uint64_t dst_slice_base =
                    dst_base +
                    static_cast<uint64_t>(r.dst_offset.z + z) * dst_slice;
                for (uint32_t by = 0; by < rows; ++by) {
                    const uint64_t src_off =
                        src_slice_base +
                        static_cast<uint64_t>(sy + by) * src_pitch +
                        static_cast<uint64_t>(sx) * block_bytes;
                    const uint64_t dst_off =
                        dst_slice_base +
                        static_cast<uint64_t>(dy + by) * dst_pitch +
                        static_cast<uint64_t>(dx) * block_bytes;
                    std::memmove(dp + dst_off, sp + src_off,
                                 static_cast<size_t>(row_bytes));
                }
            }
        }
        return VK_SUCCESS;
    }
    const uint64_t src_pitch = image_mip_pitch(src, src_mip);
    const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
    const uint64_t src_slice = image_mip_slice_size(src, src_mip);
    const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
    const uint32_t width = r.extent.width;
    const uint32_t height = r.extent.height;
    const uint32_t depth = r.extent.depth;
    const uint64_t row_bytes = static_cast<uint64_t>(width) * bpp;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const uint64_t src_base = image_subresource_offset(
            src, r.src_subresource.baseArrayLayer + layer, src_mip);
        const uint64_t dst_base = image_subresource_offset(
            dst, r.dst_subresource.baseArrayLayer + layer, dst_mip);
        for (uint32_t z = 0; z < depth; ++z) {
            for (uint32_t y = 0; y < height; ++y) {
                const uint64_t src_off =
                    src_base +
                    static_cast<uint64_t>(r.src_offset.z + z) * src_slice +
                    static_cast<uint64_t>(r.src_offset.y + y) * src_pitch +
                    static_cast<uint64_t>(r.src_offset.x) * bpp;
                const uint64_t dst_off =
                    dst_base +
                    static_cast<uint64_t>(r.dst_offset.z + z) * dst_slice +
                    static_cast<uint64_t>(r.dst_offset.y + y) * dst_pitch +
                    static_cast<uint64_t>(r.dst_offset.x) * bpp;
                std::memmove(dp + dst_off, sp + src_off,
                             static_cast<size_t>(row_bytes));
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_blit_image_region(VkDevice_T* device, VkImage_T* src,
                                   VkImage_T* dst, const ImageBlitRegion& r,
                                   VkFilter filter, std::string* error) {
    std::string err;
    const uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "blit source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "blit destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t src_mip = r.src_subresource.mipLevel;
    const uint32_t dst_mip = r.dst_subresource.mipLevel;
    const uint64_t src_pitch = image_mip_pitch(src, src_mip);
    const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
    const uint32_t sx0 = static_cast<uint32_t>(r.src_offsets[0].x);
    const uint32_t sy0 = static_cast<uint32_t>(r.src_offsets[0].y);
    const uint32_t sw = static_cast<uint32_t>(r.src_offsets[1].x -
                                             r.src_offsets[0].x);
    const uint32_t sh = static_cast<uint32_t>(r.src_offsets[1].y -
                                             r.src_offsets[0].y);
    const uint32_t dx0 = static_cast<uint32_t>(r.dst_offsets[0].x);
    const uint32_t dy0 = static_cast<uint32_t>(r.dst_offsets[0].y);
    const uint32_t dw = static_cast<uint32_t>(r.dst_offsets[1].x -
                                             r.dst_offsets[0].x);
    const uint32_t dh = static_cast<uint32_t>(r.dst_offsets[1].y -
                                             r.dst_offsets[0].y);
    const uint32_t layers = r.src_subresource.layerCount;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const uint64_t src_base = image_subresource_offset(
            src, r.src_subresource.baseArrayLayer + layer, src_mip);
        const uint64_t dst_base = image_subresource_offset(
            dst, r.dst_subresource.baseArrayLayer + layer, dst_mip);
        for (uint32_t y = 0; y < dh; ++y) {
            for (uint32_t x = 0; x < dw; ++x) {
                uint8_t out[4] = {0, 0, 0, 0};
                if (filter == VK_FILTER_NEAREST) {
                    const uint32_t sx =
                        sx0 + static_cast<uint32_t>(
                                  (static_cast<uint64_t>(2 * x + 1) * sw) /
                                  (2ull * dw));
                    const uint32_t sy =
                        sy0 + static_cast<uint32_t>(
                                  (static_cast<uint64_t>(2 * y + 1) * sh) /
                                  (2ull * dh));
                    const uint64_t off =
                        src_base + static_cast<uint64_t>(sy) * src_pitch +
                        static_cast<uint64_t>(sx) * 4;
                    std::memcpy(out, sp + off, 4);
                } else {
                    // Bounded linear blit for RGBA8_UNORM: Q16.16
                    // destination-centre sampling with CLAMP_TO_EDGE and
                    // rounded 32-bit-weighted bilinear filtering.
                    const int64_t ux_raw =
                        (static_cast<int64_t>(2 * x + 1) * sw * 32768) / dw -
                        32768;
                    const int64_t uy_raw =
                        (static_cast<int64_t>(2 * y + 1) * sh * 32768) / dh -
                        32768;
                    const int64_t max_x =
                        static_cast<int64_t>(sw - 1) * 65536;
                    const int64_t max_y =
                        static_cast<int64_t>(sh - 1) * 65536;
                    const int64_t ux = std::max<int64_t>(
                        0, std::min<int64_t>(ux_raw, max_x));
                    const int64_t uy = std::max<int64_t>(
                        0, std::min<int64_t>(uy_raw, max_y));
                    const uint32_t ix0 = static_cast<uint32_t>(ux / 65536);
                    const uint32_t iy0 = static_cast<uint32_t>(uy / 65536);
                    const uint32_t ix1 =
                        std::min<uint32_t>(ix0 + 1, sw - 1);
                    const uint32_t iy1 =
                        std::min<uint32_t>(iy0 + 1, sh - 1);
                    const uint32_t fx = static_cast<uint32_t>(ux - ix0 * 65536);
                    const uint32_t fy = static_cast<uint32_t>(uy - iy0 * 65536);
                    const uint64_t w00 =
                        static_cast<uint64_t>(65536 - fx) * (65536 - fy);
                    const uint64_t w10 =
                        static_cast<uint64_t>(fx) * (65536 - fy);
                    const uint64_t w01 =
                        static_cast<uint64_t>(65536 - fx) * fy;
                    const uint64_t w11 = static_cast<uint64_t>(fx) * fy;
                    const uint8_t* p00 = sp + src_base +
                                         static_cast<uint64_t>(sy0 + iy0) *
                                             src_pitch +
                                         static_cast<uint64_t>(sx0 + ix0) * 4;
                    const uint8_t* p10 = sp + src_base +
                                         static_cast<uint64_t>(sy0 + iy0) *
                                             src_pitch +
                                         static_cast<uint64_t>(sx0 + ix1) * 4;
                    const uint8_t* p01 = sp + src_base +
                                         static_cast<uint64_t>(sy0 + iy1) *
                                             src_pitch +
                                         static_cast<uint64_t>(sx0 + ix0) * 4;
                    const uint8_t* p11 = sp + src_base +
                                         static_cast<uint64_t>(sy0 + iy1) *
                                             src_pitch +
                                         static_cast<uint64_t>(sx0 + ix1) * 4;
                    for (int c = 0; c < 4; ++c) {
                        const uint64_t sum =
                            static_cast<uint64_t>(p00[c]) * w00 +
                            static_cast<uint64_t>(p10[c]) * w10 +
                            static_cast<uint64_t>(p01[c]) * w01 +
                            static_cast<uint64_t>(p11[c]) * w11;
                        out[c] = static_cast<uint8_t>(
                            (sum + (1ull << 31)) >> 32);
                    }
                }
                const uint64_t dst_off =
                    dst_base +
                    static_cast<uint64_t>(dy0 + y) * dst_pitch +
                    static_cast<uint64_t>(dx0 + x) * 4;
                std::memcpy(dp + dst_off, out, 4);
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_draw(VkDevice_T* device, const Cmd& cmd,
                      QueryExecuteState* qstate, std::string* error) {
    // The RTL backend drives the same vkCmdDraw through the A20 rasterizer and
    // ROP; there is no silent fallback to the host rasterizer.
    if (device->backend->rtl_graphics())
        return execute_rtl_draw(device, cmd, qstate, error);
    const bool query_active =
        qstate && qstate->active && qstate->pool &&
        qstate->pool->type == VK_QUERY_TYPE_OCCLUSION;
    uint64_t query_count = 0;
    VkPipeline_T* p = cmd.pipeline;
    if (!p || p->kind != PipelineKind::Graphics) {
        *error = "vkCmdDraw without a bound graphics pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    RenderTarget target;
    if (!resolve_render_target(cmd, &target, error))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkImage_T* image = target.color;
    VkImage_T* depth_image = target.has_depth ? target.depth : nullptr;
    const uint32_t color_count = static_cast<uint32_t>(target.colors.size());
    if (color_count < 1 || color_count > 4) {
        *error = "vkCmdDraw: 1..4 colour attachments are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (p->graphics.color_write_masks.size() < color_count) {
        *error = "vkCmdDraw: the pipeline declares " +
                 std::to_string(p->graphics.color_write_masks.size()) +
                 " colour blend attachment(s) but the render pass has " +
                 std::to_string(color_count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((p->graphics.depth_test_enable || p->graphics.depth_write_enable) &&
        !depth_image) {
        *error = "vkCmdDraw: the pipeline enables depth testing but the "
                 "active rendering has no depth attachment";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<uint32_t> color_formats(color_count, 0);
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImage_T* ci = target.colors[i];
        if (ci->info.extent.width != image->info.extent.width ||
            ci->info.extent.height != image->info.extent.height) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " extent differs from the framebuffer";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (image_sample_count(ci) != image_sample_count(image)) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " sample count differs from attachment 0";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!rtl_color_format(ci->info.format, &color_formats[i])) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " format " +
                     std::to_string(static_cast<int>(ci->info.format)) +
                     " is not a ROP v2 colour attachment";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    uint32_t depth_format = 0;
    if (depth_image &&
        !rtl_depth_format(depth_image->info.format, &depth_format)) {
        *error = "vkCmdDraw: depth format " +
                 std::to_string(static_cast<int>(depth_image->info.format)) +
                 " is not a ROP v2 depth attachment";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (p->graphics.stencil_test_enable &&
        !(depth_image && is_stencil_image_format(depth_image->info.format))) {
        *error = "vkCmdDraw: stencil testing needs a D24_UNORM_S8_UINT or "
                 "D32_SFLOAT_S8_UINT depth attachment";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t depth_func = 2;  // ALWAYS
    if (p->graphics.depth_test_enable &&
        !rtl_depth_function(p->graphics.depth_compare_op, &depth_func)) {
        *error = "vkCmdDraw: depth comparison is not encodable by the ROP";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t samples_early = image_sample_count(image);
    if (samples_early != 1 && samples_early != 4 && samples_early != 8) {
        *error = "vkCmdDraw: 1x, 4x and fixed-pattern 8x MSAA only";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (samples_early >= 4) {
        for (uint32_t i = 0; i < color_count; ++i) {
            if (!is_color_attachment_format(
                    target.colors[i]->info.format) ||
                (i > 0 && target.colors[i]->info.format ==
                              VK_FORMAT_R16G16B16A16_UNORM)) {
                *error = "vkCmdDraw: MSAA colour attachment " +
                         std::to_string(i) + " format " +
                         std::to_string(static_cast<int>(
                             target.colors[i]->info.format)) +
                         " is unsupported";
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        if (depth_image &&
            ((depth_image->info.format != VK_FORMAT_D32_SFLOAT &&
              !is_stencil_image_format(depth_image->info.format)) ||
             image_sample_count(depth_image) != samples_early)) {
            *error = "vkCmdDraw: MSAA requires a matching "
                     "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                     "attachment";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (p->graphics.sample_mask == 0) {
            *error = "vkCmdDraw: an MSAA pipeline with an empty sample mask is "
                     "not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (cmd.indexed ? cmd.index_count == 0 : cmd.vertex_count == 0)
        return VK_SUCCESS;
    if (cmd.instance_count == 0) return VK_SUCCESS;
    if (cmd.instance_count > kMaxInstanceCount) {
        *error = "vkCmdDraw: instanceCount " +
                 std::to_string(cmd.instance_count) + " exceeds the backend "
                 "limit of " + std::to_string(kMaxInstanceCount) +
                 " instances per draw";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const aurora::GraphicsInfo& vi = p->vertex_info;
    const aurora::GraphicsInfo& fi = p->fragment_info;
    if (vi.stage != aurora::GraphicsInfo::Vertex ||
        fi.stage != aurora::GraphicsInfo::Fragment) {
        *error = "vkCmdDraw: pipeline stage metadata is missing";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    DrawInputs din;
    VkResult prep = prepare_draw_inputs(device, cmd, p, &din, error);
    if (prep != VK_SUCCESS) return prep;
    if (din.prim_count == 0) return VK_SUCCESS;
    const uint32_t vcount = din.staged_count;
    const uint32_t instances = cmd.instance_count;
    const uint32_t vblock = p->vertex_kernel.launch.block[0]
                                ? p->vertex_kernel.launch.block[0]
                                : 64;
    const uint32_t vpadded = ((vcount + vblock - 1) / vblock) * vblock;
    const uint32_t in_stride = vi.input_stride;
    const uint32_t out_stride = vi.output_stride;
    if (static_cast<uint64_t>(instances) * vpadded >
        kMaxInstancedVertexRecords) {
        *error = "vkCmdDraw: " + std::to_string(instances) + " instances x " +
                 std::to_string(vpadded) + " staged vertices exceeds the " +
                 std::to_string(kMaxInstancedVertexRecords) +
                 "-record instancing staging limit";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    // ---- fixed-function input assembler + vertex stage: one launch per
    // instance, with per-instance (divisor) attribute fetch and gl_InstanceIndex.
    ScratchAllocation vin, vout;
    if (in_stride != 0) {
        const size_t vin_bytes =
            static_cast<size_t>(vpadded) * in_stride;
        if (!vin.alloc(&device->memory, vin_bytes, &err)) {
            *error = "vertex input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    const size_t instance_vout_bytes =
        static_cast<size_t>(vpadded) * out_stride;
    const size_t vout_bytes = instance_vout_bytes * instances;
    if (!vout.alloc(&device->memory, vout_bytes, &err)) {
        *error = "vertex output staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkResult vr = VK_SUCCESS;
    for (uint32_t inst = 0; inst < instances; ++inst) {
        std::vector<uint8_t> fetched;
        VkResult fetch_result = fetch_vertex_input_range(
            device, p, cmd, din.fetch_first, vcount, vpadded, in_stride,
            cmd.first_instance + inst, &fetched, error);
        if (fetch_result != VK_SUCCESS) return fetch_result;
        if (in_stride != 0) {
            if (!device->memory.write(vin.base, fetched.data(),
                                      fetched.size(), &err)) {
                *error = "vertex input staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        vr = launch_graphics_kernel(
            device, cmd, p, p->vertex_kernel, vpadded,
            in_stride ? vin.base : 0, in_stride,
            vout.base + static_cast<uint64_t>(inst) * instance_vout_bytes,
            out_stride, cmd.push, p->layout ? p->layout->push_size : 0, error,
            cmd.first_instance + inst);
        if (vr != VK_SUCCESS) return vr;
    }
    std::vector<uint8_t> vdata(vout_bytes);
    if (!device->memory.read(vout.base, vdata.data(), vout_bytes, &err)) {
        *error = "vertex output readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- primitive assembly: expand the topology into a triangle list and
    // gather the interpolated inputs per fragment ----
    const std::vector<uint32_t>& frag_locs = fi.input_locations;
    size_t host_nonflat = 0;
    for (uint32_t loc : frag_locs) {
        if (std::find(fi.flat_input_locations.begin(),
                      fi.flat_input_locations.end(),
                      loc) == fi.flat_input_locations.end())
            ++host_nonflat;
    }
    if (host_nonflat > 4) {
        *error = "vkCmdDraw: fragment shader has " +
                 std::to_string(host_nonflat) +
                 " non-flat varying locations; at most four are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto prim_slot = [&](uint32_t prim, uint32_t k) -> uint32_t {
        const uint32_t pos = din.prim_slots[3ull * prim + k];
        if (!cmd.indexed) return pos;
        const int64_t eff =
            static_cast<int64_t>(cmd.vertex_offset) + din.indices[pos];
        return static_cast<uint32_t>(eff - din.base_vertex);
    };
    std::vector<aurora::RasterVertex> rverts(
        3ull * din.prim_count * instances);
    for (uint32_t inst = 0; inst < instances; ++inst) {
        for (uint32_t t = 0; t < din.prim_count; ++t) {
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t slot = prim_slot(t, k);
                if (slot >= vcount) {
                    *error = "vkCmdDrawIndexed: assembled vertex index " +
                             std::to_string(slot) +
                             " is outside the staged vertex range";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                aurora::RasterVertex& rv =
                    rverts[3ull * (static_cast<size_t>(inst) *
                                       din.prim_count + t) +
                           k];
                const uint8_t* rec =
                    vdata.data() +
                    (static_cast<size_t>(inst) * vpadded + slot) * out_stride;
                std::memcpy(rv.clip, rec, 16);
                rv.vary.assign(4ull * frag_locs.size(), 0.0f);
                for (size_t li = 0; li < frag_locs.size(); ++li) {
                    const uint32_t loc = frag_locs[li];
                    const bool produced =
                        std::find(vi.output_locations.begin(),
                                  vi.output_locations.end(),
                                  loc) != vi.output_locations.end();
                    if (!produced) {
                        *error = "vkCmdDraw: fragment input location " +
                                 std::to_string(loc) +
                                 " is not written by the vertex stage";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    std::memcpy(rv.vary.data() + 4ull * li,
                                rec + 16ull + 16ull * loc, 16);
                }
            }
        }
    }

    // ---- software rasterizer ----
    const VkViewport& vp = p->graphics.viewport;
    const VkRect2D& sc = p->graphics.scissor;
    aurora::RasterConfig cfg;
    cfg.target_width = image->info.extent.width;
    cfg.target_height = image->info.extent.height;
    int64_t sx0 = std::max<int64_t>(sc.offset.x, 0);
    int64_t sy0 = std::max<int64_t>(sc.offset.y, 0);
    int64_t sx1 = std::min<int64_t>(
        static_cast<int64_t>(sc.offset.x) + sc.extent.width, target.width);
    int64_t sy1 = std::min<int64_t>(
        static_cast<int64_t>(sc.offset.y) + sc.extent.height, target.height);
    cfg.scissor_x = static_cast<int32_t>(sx0);
    cfg.scissor_y = static_cast<int32_t>(sy0);
    cfg.scissor_width = static_cast<uint32_t>(std::max<int64_t>(0, sx1 - sx0));
    cfg.scissor_height = static_cast<uint32_t>(std::max<int64_t>(0, sy1 - sy0));
    cfg.viewport = {vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth};
    cfg.front_face_ccw = p->graphics.front_face ==
                         VK_FRONT_FACE_COUNTER_CLOCKWISE;
    cfg.cull_front = (p->graphics.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
    cfg.cull_back = (p->graphics.cull_mode & VK_CULL_MODE_BACK_BIT) != 0;
    cfg.max_fragments = 1u << 20;
    cfg.samples = image_sample_count(image);
    const bool host_msaa = cfg.samples >= 4;
    const bool host_force_sample =
        host_msaa && !fi.sample_input_locations.empty();
    const bool host_sample_shading =
        host_msaa && (p->graphics.sample_shading || host_force_sample);
    cfg.sample_shading = host_sample_shading;
    cfg.shaded_samples =
        host_sample_shading
            ? (host_force_sample
                   ? cfg.samples
                   : shaded_sample_count(p->graphics.min_sample_shading,
                                         cfg.samples))
            : 0u;
    cfg.sample_mask = p->graphics.sample_mask;
    cfg.sample_builtins_offset = fi.sample_builtins_offset;
    cfg.prim_kind =
        p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ? 1u
        : (p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
           p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
           p->graphics.topology ==
               VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
           p->graphics.topology ==
               VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY)
            ? 2u
            : 0u;
    // No PointSize in the compiler subset: the default 1.0.
    cfg.point_size = 1.0f;
    cfg.line_width = p->graphics.line_width;
    cfg.provoking_last = true;  // VK_PROVOKING_VERTEX_LAST_VERTEX
    std::vector<uint32_t> varying_offsets;
    varying_offsets.reserve(frag_locs.size());
    for (uint32_t loc : frag_locs) varying_offsets.push_back(32u + 16u * loc);
    auto host_is_flat = [&](uint32_t loc) {
        return std::find(fi.flat_input_locations.begin(),
                         fi.flat_input_locations.end(),
                         loc) != fi.flat_input_locations.end();
    };
    auto host_is_centroid = [&](uint32_t loc) {
        return std::find(fi.centroid_input_locations.begin(),
                         fi.centroid_input_locations.end(),
                         loc) != fi.centroid_input_locations.end();
    };
    cfg.varying_mode.reserve(frag_locs.size());
    cfg.varying_centroid.reserve(frag_locs.size());
    for (uint32_t loc : frag_locs) {
        const bool flat = host_is_flat(loc);
        if (flat)
            cfg.varying_mode.push_back(1);
        else if (std::find(fi.noperspective_input_locations.begin(),
                           fi.noperspective_input_locations.end(),
                           loc) != fi.noperspective_input_locations.end())
            cfg.varying_mode.push_back(2);
        else
            cfg.varying_mode.push_back(0);
        cfg.varying_centroid.push_back(
            (!flat && host_is_centroid(loc)) ? 1u : 0u);
    }
    const uint32_t frag_stride = fi.input_stride;
    // G6.2d: the host rasterizer consumes the same derivative offsets the RTL
    // rasterizer emits. The supported set is the first two non-flat inputs,
    // matching the RTL staging ABI; anything else fails loudly.
    const uint32_t max_loc = frag_locs.empty() ? 0 : frag_locs.back();
    const uint32_t deriv_base = 32u + 16u * (frag_locs.empty() ? 0 : max_loc + 1);
    cfg.varying_deriv_offsets.assign(frag_locs.size(), 0u);
    if (fi.has_derivatives) {
        // G6.5i: derivatives are supported at 1x and 4x/8x MSAA and for
        // centroid-qualified inputs (the unqualified interpolation plane).
        std::vector<uint32_t> deriv_locs;
        for (uint32_t loc : frag_locs) {
            if (std::find(fi.flat_input_locations.begin(),
                          fi.flat_input_locations.end(),
                          loc) == fi.flat_input_locations.end() &&
                deriv_locs.size() < 2)
                deriv_locs.push_back(loc);
        }
        for (uint32_t loc : fi.derivative_input_locations) {
            if (std::find(deriv_locs.begin(), deriv_locs.end(), loc) ==
                deriv_locs.end()) {
                *error = "vkCmdDraw: dFdx/dFdy/fwidth of fragment input "
                         "location " +
                         std::to_string(loc) +
                         " is not supported: only the first two "
                         "smooth/noperspective inputs carry derivatives "
                         "(the host interpolates up to four locations)";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (frag_stride <
            deriv_base + 32u * (frag_locs.empty() ? 0 : max_loc + 1)) {
            *error = "vkCmdDraw: derivative staging does not fit the "
                     "fragment input record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (size_t li = 0; li < frag_locs.size(); ++li) {
            if (std::find(fi.derivative_input_locations.begin(),
                          fi.derivative_input_locations.end(),
                          frag_locs[li]) !=
                fi.derivative_input_locations.end())
                cfg.varying_deriv_offsets[li] = deriv_base + 32 * frag_locs[li];
        }
    }
    std::vector<uint8_t> fragments;
    std::vector<aurora::RasterSampleInfo> sample_info;
    sample_info.reserve(cfg.samples >= 4 ? 4096u : 0u);
    aurora::RasterStats stats;
    if (!aurora::rasterize_triangle_list(rverts, static_cast<uint32_t>(
                                                     rverts.size()),
                                         varying_offsets, cfg,
                                         frag_stride, &fragments,
                                         cfg.samples >= 4 ? &sample_info
                                                          : nullptr,
                                         &stats, &err)) {
        *error = "rasterizer: " + err;
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    // ---- fragment stage on RefBackend ----
    if (stats.fragments != 0) {
        const uint32_t fblock = p->fragment_kernel.launch.block[0]
                                    ? p->fragment_kernel.launch.block[0]
                                    : 64;
        const uint32_t fpad =
            ((stats.fragments + fblock - 1) / fblock) * fblock;
        std::vector<uint8_t> fin(static_cast<size_t>(fpad) * frag_stride, 0);
        std::memcpy(fin.data(), fragments.data(), fragments.size());
        ScratchAllocation fstaging, color_out;
        if (!fstaging.alloc(&device->memory, fin.size(), &err)) {
            *error = "fragment input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        if (!device->memory.write(fstaging.base, fin.data(), fin.size(), &err)) {
            *error = "fragment input staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        const uint32_t frag_out_stride = fi.output_stride ? fi.output_stride
                                                          : 16;
        const size_t color_bytes =
            static_cast<size_t>(fpad) * frag_out_stride;
        if (!color_out.alloc(&device->memory, color_bytes, &err)) {
            *error = "fragment output staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        vr = launch_graphics_kernel(device, cmd, p, p->fragment_kernel, fpad,
                                    fstaging.base, frag_stride, color_out.base,
                                    frag_out_stride, cmd.push,
                                    p->layout ? p->layout->push_size : 0,
                                    error);
        if (vr != VK_SUCCESS) return vr;
        std::vector<uint8_t> colors(color_bytes);
        if (!device->memory.read(color_out.base, colors.data(), color_bytes,
                                 &err)) {
            *error = "fragment output readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        // ---- ROP: per-target blend/mask into the attachments ----------------
        const uint32_t width = image->info.extent.width;
        const uint32_t height = image->info.extent.height;
        const uint32_t samples = image_sample_count(image);
        float* depth_pixels = nullptr;
        if (depth_image) {
            depth_pixels = reinterpret_cast<float*>(image_pixels(
                device, depth_image, &err));
            if (!depth_pixels) {
                *error = "depth attachment: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        const bool host_depth32 = depth_format == 2;
        auto host_depth_raw = [host_depth32](float v) -> uint32_t {
            if (!(v >= 0.0f)) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            return host_depth32 ? depth32_from_float(v)
                                : depth24_from_float(v);
        };
        const uint32_t depth_bounds_min_raw =
            host_depth_raw(p->graphics.depth_bounds_min);
        const uint32_t depth_bounds_max_raw =
            host_depth_raw(p->graphics.depth_bounds_max);
        const int32_t depth_bias_units =
            p->graphics.depth_bias_constant == 0.0f
                ? 0
                : static_cast<int32_t>(
                      std::llround(p->graphics.depth_bias_constant));
        for (uint32_t i = 0; i < stats.fragments; ++i) {
            const uint8_t* rec =
                fragments.data() + static_cast<size_t>(i) * frag_stride;
            uint32_t x = 0, y = 0;
            std::memcpy(&x, rec + 0, 4);
            std::memcpy(&y, rec + 4, 4);
            if (x >= width || y >= height) continue;
            const uint8_t* out_rec =
                colors.data() + static_cast<size_t>(i) * frag_out_stride;
            if (fi.has_discard) {
                uint32_t discarded = 0;
                std::memcpy(&discarded, out_rec + fi.discard_offset, 4);
                if (discarded != 0) continue;
            }
            uint32_t shader_sample_mask = 0xFFFFFFFFu;
            if (fi.has_sample_mask) {
                std::memcpy(&shader_sample_mask,
                            out_rec + fi.sample_mask_offset, 4);
            }
            if (samples == 1) {
                if (fi.has_sample_mask && (shader_sample_mask & 1u) == 0)
                    continue;
                float depth = 0.0f;
                std::memcpy(&depth, rec + 8, 4);
                if (p->graphics.depth_clamp_enable) {
                    if (depth < 0.0f) depth = 0.0f;
                    if (depth > 1.0f) depth = 1.0f;
                } else if (depth < 0.0f || depth > 1.0f) {
                    continue;
                }
                std::vector<uint8_t*> color_ptrs;
                std::vector<uint32_t> word0s(color_count, 0);
                std::vector<uint32_t> word1s(color_count, 0);
                std::vector<uint32_t> bmodes(color_count, 0);
                std::vector<VkColorComponentFlags> masks(color_count, 0xF);
                for (uint32_t t = 0; t < color_count; ++t) {
                    color_ptrs.push_back(
                        image_pixels(device, target.colors[t], &err));
                    if (!color_ptrs.back()) {
                        *error = "ROP: colour attachment " + std::to_string(t) +
                                 ": " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    float c[4] = {0, 0, 0, 0};
                    std::memcpy(c, out_rec + 16ull * t, 16);
                    pack_color_storage(target.colors[t]->info.format, c,
                                       &word0s[t], &word1s[t]);
                    bmodes[t] = t < p->graphics.blend_enables.size() &&
                                        p->graphics.blend_enables[t]
                                    ? p->graphics.blend_modes[t]
                                    : 0;
                    if (t < p->graphics.color_write_masks.size())
                        masks[t] = p->graphics.color_write_masks[t];
                }
                const VkStencilOpState& st = p->graphics.stencil;
                const bool passed = host_rop_1x(
                    target.colors, color_ptrs, color_formats, bmodes, masks,
                    word0s, word1s, depth_image, depth_format,
                    p->graphics.depth_test_enable,
                    p->graphics.depth_write_enable, depth_func,
                    p->graphics.depth_bounds_enable,
                    depth_bounds_min_raw, depth_bounds_max_raw,
                    depth_bias_units, p->graphics.stencil_test_enable,
                    static_cast<uint32_t>(st.compareOp), st.reference,
                    st.compareMask, st.writeMask,
                    static_cast<uint32_t>(st.failOp),
                    static_cast<uint32_t>(st.depthFailOp),
                    static_cast<uint32_t>(st.passOp), x, y, depth,
                    reinterpret_cast<uint8_t*>(depth_pixels));
                if (passed) ++query_count;
            } else {
                if (i >= sample_info.size()) {
                    *error = "ROP: missing per-sample coverage for fragment " +
                             std::to_string(i);
                    return VK_ERROR_DEVICE_LOST;
                }
                const aurora::RasterSampleInfo& info = sample_info[i];
                uint32_t coverage =
                    info.coverage_mask & p->graphics.sample_mask;
                if (fi.has_sample_mask)
                    coverage &= shader_sample_mask;
                if (p->graphics.alpha_to_coverage) {
                    // Target 0's source alpha (in its storage format) drives
                    // coverage for every active target; target-1..3 alpha is
                    // not consulted.
                    float c0[4] = {0, 0, 0, 0};
                    std::memcpy(c0, out_rec, 16);
                    uint32_t aw0 = 0, aw1 = 0;
                    pack_color_storage(target.colors[0]->info.format, c0,
                                       &aw0, &aw1);
                    coverage &= alpha_to_coverage_mask(
                        aw0, aw1, color_formats[0], samples);
                }
                if (coverage == 0) continue;
                // Precompute every target's source word, blend and mask once
                // per fragment; the same depth decision applies to all
                // targets and each sample is blended independently.
                std::vector<uint8_t*> sample_color_ptrs(color_count, nullptr);
                std::vector<uint32_t> src_words(color_count, 0);
                std::vector<uint32_t> src_word1s(color_count, 0);
                std::vector<uint32_t> bmodes(color_count, 0);
                std::vector<VkColorComponentFlags> masks(color_count, 0xF);
                for (uint32_t t = 0; t < color_count; ++t) {
                    uint8_t* cp = image_pixels(device, target.colors[t], &err);
                    if (!cp) {
                        *error = "ROP: colour attachment " +
                                 std::to_string(t) + ": " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    sample_color_ptrs[t] = cp;
                    float c[4] = {0, 0, 0, 0};
                    std::memcpy(c, out_rec + 16ull * t, 16);
                    uint32_t w0 = 0, w1 = 0;
                    pack_color_storage(target.colors[t]->info.format, c, &w0,
                                       &w1);
                    if (p->graphics.alpha_to_one)
                        apply_alpha_to_one(color_formats[t], &w0, &w1);
                    src_words[t] = w0;
                    src_word1s[t] = w1;
                    bmodes[t] = t < p->graphics.blend_enables.size() &&
                                        p->graphics.blend_enables[t]
                                    ? p->graphics.blend_modes[t]
                                    : 0;
                    if (t < p->graphics.color_write_masks.size())
                        masks[t] = p->graphics.color_write_masks[t];
                }
                const bool depth_active =
                    depth_pixels &&
                    (p->graphics.depth_test_enable ||
                     p->graphics.depth_write_enable);
                const bool stencil_active =
                    depth_pixels && p->graphics.stencil_test_enable;
                uint8_t* const depth_bytes =
                    reinterpret_cast<uint8_t*>(depth_pixels);
                const VkStencilOpState& st_state = p->graphics.stencil;
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((coverage & (1u << s)) == 0) continue;
                    float depth = info.depth[s];
                    bool depth_ok = true;
                    bool stencil_ok = true;
                    uint32_t src_raw = 0, dst_raw = 0, packed_word = 0;
                    uint8_t stencil_val = 0;
                    size_t sample_byte = 0;
                    if (depth_pixels && (depth_active || stencil_active)) {
                        const size_t sample_bpp =
                            depth_format == 2 ? 8 : 4;
                        sample_byte =
                            static_cast<size_t>(y) * depth_image->row_pitch +
                            (static_cast<size_t>(x) * samples + s) *
                                sample_bpp;
                        if (depth_format == 0) {
                            float dst_float = 0.0f;
                            std::memcpy(&dst_float,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = depth24_from_float(dst_float);
                        } else if (depth_format == 1) {
                            std::memcpy(&packed_word,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = packed_word & 0xFFFFFFu;
                            stencil_val = static_cast<uint8_t>(
                                packed_word >> 24);
                        } else {
                            float dst_float = 0.0f;
                            std::memcpy(&dst_float,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = depth32_from_float(dst_float);
                            stencil_val = depth_bytes[sample_byte + 4];
                        }
                    }
                    if (depth_active) {
                        // The same far-plane/clamp rule applies per sample.
                        if (p->graphics.depth_clamp_enable) {
                            if (depth < 0.0f) depth = 0.0f;
                            if (depth > 1.0f) depth = 1.0f;
                        } else if (depth < 0.0f || depth > 1.0f) {
                            continue;
                        }
                        if (depth_format == 2) {
                            src_raw = depth24_to_32(
                                depth24_from_float(depth));
                        } else {
                            src_raw = depth24_from_float(depth);
                        }
                        const uint32_t raw_max =
                            depth_format == 2 ? 0xFFFFFFFFu : 0xFFFFFFu;
                        int64_t biased = static_cast<int64_t>(src_raw) +
                                         depth_bias_units;
                        if (biased < 0) biased = 0;
                        if (biased > static_cast<int64_t>(raw_max))
                            biased = raw_max;
                        src_raw = static_cast<uint32_t>(biased);
                        if (p->graphics.depth_bounds_enable &&
                            (src_raw < depth_bounds_min_raw ||
                             src_raw > depth_bounds_max_raw))
                            depth_ok = false;
                        if (p->graphics.depth_test_enable &&
                            !host_depth_pass(depth_func, src_raw, dst_raw))
                            depth_ok = false;
                    }
                    if (stencil_active) {
                        stencil_ok = host_stencil_pass(
                            static_cast<uint32_t>(st_state.compareOp),
                            st_state.reference, st_state.compareMask,
                            stencil_val);
                        const uint32_t op =
                            !stencil_ok ? static_cast<uint32_t>(st_state.failOp)
                            : (depth_ok
                                   ? static_cast<uint32_t>(st_state.passOp)
                                   : static_cast<uint32_t>(
                                         st_state.depthFailOp));
                        const uint8_t raw = host_stencil_apply(
                            op, st_state.reference, stencil_val);
                        const uint8_t merged = static_cast<uint8_t>(
                            (raw & st_state.writeMask) |
                            (stencil_val & ~st_state.writeMask));
                        if (depth_format == 1) {
                            packed_word = (packed_word & 0xFFFFFFu) |
                                          (static_cast<uint32_t>(merged)
                                           << 24);
                            std::memcpy(depth_bytes + sample_byte,
                                        &packed_word, 4);
                        } else if (depth_format == 2) {
                            depth_bytes[sample_byte + 4] = merged;
                        }
                    }
                    if (!(depth_ok && stencil_ok)) continue;
                    if (depth_pixels && depth_active &&
                        p->graphics.depth_write_enable) {
                        if (depth_format == 0) {
                            const float out_depth = depth_from_24(src_raw);
                            std::memcpy(depth_bytes + sample_byte,
                                        &out_depth, 4);
                        } else if (depth_format == 1) {
                            packed_word = (packed_word & 0xFF000000u) |
                                          (src_raw & 0xFFFFFFu);
                            std::memcpy(depth_bytes + sample_byte,
                                        &packed_word, 4);
                        } else {
                            const float out_depth = depth_from_32(src_raw);
                            std::memcpy(depth_bytes + sample_byte,
                                        &out_depth, 4);
                        }
                    }
                    // Occlusion query counts each covered sample that passes
                    // the depth/stencil test (MSAA 4x/8x).
                    ++query_count;
                    for (uint32_t t = 0; t < color_count; ++t) {
                        VkImage_T* ci = target.colors[t];
                        const uint64_t bpp =
                            format_bytes_per_pixel(ci->info.format);
                        uint8_t* cp = sample_color_ptrs[t] +
                                      static_cast<uint64_t>(y) * ci->row_pitch +
                                      (static_cast<uint64_t>(x) * samples + s) *
                                          bpp;
                        if (!masks[t]) continue;
                        if (color_formats[t] == 3) {
                            uint32_t d0 = 0, d1 = 0, o0 = 0, o1 = 0;
                            std::memcpy(&d0, cp, 4);
                            std::memcpy(&d1, cp + 4, 4);
                            host_blend_words16(src_words[t], src_word1s[t],
                                               d0, d1, bmodes[t], masks[t],
                                               &o0, &o1);
                            std::memcpy(cp, &o0, 4);
                            std::memcpy(cp + 4, &o1, 4);
                        } else if (color_formats[t] == 1) {
                            uint32_t dst_word = 0;
                            std::memcpy(&dst_word, cp, 4);
                            const uint32_t out = host_blend_word10(
                                src_words[t], dst_word, bmodes[t], masks[t]);
                            std::memcpy(cp, &out, 4);
                        } else {
                            uint32_t dst_word = 0;
                            std::memcpy(&dst_word, cp, 4);
                            const uint32_t out = host_blend_word8(
                                src_words[t], dst_word, bmodes[t], masks[t],
                                color_formats[t] == 2);
                            std::memcpy(cp, &out, 4);
                        }
                    }
                }
            }
        }
    }
    if (query_active && query_count != 0) {
        uint64_t value = 0;
        std::string qerr;
        bool ok = device->memory.read(qstate->result_addr, &value,
                                      sizeof value, &qerr);
        if (ok) {
            value += query_count;
            ok = device->memory.write(qstate->result_addr, &value,
                                      sizeof value, &qerr);
        }
        if (!ok) {
            *error = "occlusion query counter update: " + qerr;
            return VK_ERROR_DEVICE_LOST;
        }
    }
    return VK_SUCCESS;
}

VkResult execute_command_buffer(VkDevice_T* device, VkCommandBuffer_T* cb,
                                std::string* error) {
    // Device-timeline spans (pid 2).  Recorded around the synchronous backend
    // call so the trace shows real GPU busy time, not just API call overhead.
    auto gpu_start = []() -> uint64_t {
        return aurora::trace::enabled() ? aurora::trace::now_ns() : 0;
    };
    auto gpu_event = [](const char* name, uint64_t start,
                        const aurora::trace::Args& args) {
        if (!aurora::trace::enabled()) return;
        aurora::trace::event(name, "gpu", start,
                             aurora::trace::now_ns() - start,
                             aurora::trace::kGpuPid, aurora::trace::kGpuTid,
                             args);
    };
    QueryExecuteState qstate;
    bool cond_active = false;
    bool cond_skip = false;
    VkRenderPass_T* exec_render_pass = nullptr;
    VkFramebuffer_T* exec_framebuffer = nullptr;
    uint32_t exec_subpass = 0;
    bool exec_render_pass_drew = false;
    bool exec_dynamic_rendering = false;
    auto run_draw_cmd = [&](const Cmd& dc) -> VkResult {
        const uint64_t start = gpu_start();
        if (dc.indirect) {
            std::vector<Cmd> draws;
            VkResult r = expand_indirect_draws(device, dc, &draws, error);
            if (r != VK_SUCCESS) return r;
            for (const Cmd& d : draws) {
                VkResult dr = execute_draw(device, d, &qstate, error);
                aurora::trace::Args args;
                args.num("vertexCount",
                         d.indexed ? d.index_count : d.vertex_count);
                args.str("kernel",
                         d.pipeline && !d.pipeline->kernel.name.empty()
                             ? d.pipeline->kernel.name.c_str()
                             : "graphics");
                if (d.pipeline)
                    args.u64("pipeline",
                             reinterpret_cast<uintptr_t>(d.pipeline));
                args.num("indirect", 1);
                gpu_event("DrawIndirect", start, args);
                if (dr != VK_SUCCESS) return dr;
            }
            return VK_SUCCESS;
        }
        VkResult r = execute_draw(device, dc, &qstate, error);
        aurora::trace::Args args;
        args.num("vertexCount", dc.vertex_count);
        args.str("kernel",
                 dc.pipeline && !dc.pipeline->kernel.name.empty()
                     ? dc.pipeline->kernel.name.c_str()
                     : "graphics");
        if (dc.pipeline)
            args.u64("pipeline",
                     reinterpret_cast<uintptr_t>(dc.pipeline));
        gpu_event("Draw", start, args);
        return r;
    };
    for (const Cmd& c : cb->cmds) {
        switch (c.kind) {
            case Cmd::Kind::Barrier:
                // RefBackend execution is sequential, but issue a real host
                // fence so the barrier has observable memory-barrier semantics.
                std::atomic_thread_fence(std::memory_order_seq_cst);
                {
                    const uint64_t start = gpu_start();
                    gpu_event("Barrier", start, aurora::trace::Args());
                }
                break;
            case Cmd::Kind::Dispatch: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
                Cmd effective;
                const Cmd* run = &c;
                if (c.indirect) {
                    bool has_work = false;
                    VkResult r = resolve_indirect_dispatch(device, c, &effective,
                                                           &has_work, error);
                    if (r != VK_SUCCESS) return r;
                    if (!has_work) {
                        gpu_event("DispatchIndirect", start,
                                  aurora::trace::Args().num("workgroups", 0));
                        break;
                    }
                    run = &effective;
                }
                VkResult r = execute_dispatch(device, *run, error);
                aurora::trace::Args args;
                args.str("kernel", run->pipeline && !run->pipeline->kernel.name.empty()
                                       ? run->pipeline->kernel.name.c_str()
                                       : "unknown");
                args.num("gridX", run->gx).num("gridY", run->gy).num("gridZ", run->gz);
                if (run->pipeline) {
                    args.num("blockX", run->pipeline->local_size[0])
                        .num("blockY", run->pipeline->local_size[1])
                        .num("blockZ", run->pipeline->local_size[2])
                        .u64("pipeline",
                             reinterpret_cast<uintptr_t>(run->pipeline));
                }
                args.num("workgroups",
                         static_cast<int64_t>(run->gx) * run->gy * run->gz);
                if (c.indirect) args.num("indirect", 1);
                gpu_event(c.indirect ? "DispatchIndirect" : "Dispatch", start,
                          args);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::CopyBuffer: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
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
                gpu_event("CopyBuffer", start,
                          aurora::trace::Args().u64("size", c.size));
                break;
            }
            case Cmd::Kind::FillBuffer: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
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
                gpu_event("FillBuffer", start,
                          aurora::trace::Args().u64("size", c.size));
                break;
            }
            case Cmd::Kind::UpdateBuffer: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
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
                gpu_event("UpdateBuffer", start,
                          aurora::trace::Args().u64("size",
                                                    c.update_data.size()));
                break;
            }
            case Cmd::Kind::ClearColorImage: {
                if (cond_skip) break;
                if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                    !c.image->bound) {
                    *error = "vkCmdClearColorImage: image is not bound";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!is_color_attachment_format(c.image->info.format)) {
                    *error = "vkCmdClearColorImage: image is not a ROP v2 "
                             "colour attachment";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkResult r;
                if (device->backend->rtl_graphics()) {
                    r = execute_rtl_clear_color(device, c.image, c.clear_color,
                                                error);
                } else {
                    r = execute_clear_color(device, c.image, c.clear_color,
                                            error);
                }
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ClearDepthStencilImage: {
                if (cond_skip) break;
                if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                    !c.image->bound) {
                    *error = "vkCmdClearDepthStencilImage: image is not bound";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!is_depth_image_format(c.image->info.format)) {
                    *error = "vkCmdClearDepthStencilImage: image is not a "
                             "depth image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // The recorded range only names the depth aspect, so the
                // stencil byte is preserved; D24S8/D32S8 clears keep it.
                VkResult r;
                if (device->backend->rtl_graphics()) {
                    r = execute_rtl_clear_depth(
                        device, c.image, c.depth_clear.depthStencil.depth,
                        c.depth_clear.depthStencil.stencil, true, false, error);
                } else {
                    r = execute_clear_depth(
                        device, c.image, c.depth_clear.depthStencil.depth,
                        c.depth_clear.depthStencil.stencil, true, false, error);
                }
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::BeginRenderPass: {
                if (!c.framebuffer ||
                    !is_obj(&c.framebuffer->h, ObjType::Framebuffer) ||
                    !c.render_pass ||
                    !is_obj(&c.render_pass->h, ObjType::RenderPass)) {
                    *error = "vkCmdBeginRenderPass: invalid render pass or "
                             "framebuffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // G6.9g.4: VK_SUBPASS_EXTERNAL source dependencies order the
                // render pass after prior submission work.  The synchronous
                // backends execute commands in order; issue the same host
                // fence used for subpass transitions so the dependency has
                // observable barrier semantics.
                for (const VkSubpassDependency& dep :
                     c.render_pass->dependencies) {
                    if (dep.srcSubpass == VK_SUBPASS_EXTERNAL) {
                        std::atomic_thread_fence(
                            std::memory_order_seq_cst);
                        break;
                    }
                }
                const std::vector<VkImageView_T*>& fb_colors =
                    c.framebuffer->color_views.empty()
                        ? std::vector<VkImageView_T*>{
                              c.framebuffer->color_view}
                        : c.framebuffer->color_views;
                const uint32_t color_count = static_cast<uint32_t>(
                    c.render_pass->color_formats.size());
                for (uint32_t i = 0; i < color_count; ++i) {
                    VkImage_T* img = i < fb_colors.size() && fb_colors[i]
                                         ? fb_colors[i]->image
                                         : nullptr;
                    if (!img || !is_obj(&img->h, ObjType::Image) ||
                        !img->bound) {
                        *error = "vkCmdBeginRenderPass: colour attachment " +
                                 std::to_string(i) + " image is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (c.render_pass->color_load_ops[i] ==
                        VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        const VkClearColorValue clear =
                            i < c.clear_values.size()
                                ? c.clear_values[i].color
                                : c.clear_value.color;
                        VkResult r;
                        if (device->backend->rtl_graphics()) {
                            r = execute_rtl_clear_color(device, img, clear,
                                                        error);
                        } else {
                            r = execute_clear_color(device, img, clear, error);
                        }
                        if (r != VK_SUCCESS) return r;
                    }
                    img->layout = c.render_pass->color_initial_layouts[i];
                }
                if (c.render_pass->has_resolve &&
                    c.framebuffer->resolve_views.size() == color_count) {
                    for (uint32_t i = 0; i < color_count; ++i) {
                        VkImageView_T* rv = c.framebuffer->resolve_views[i];
                        if (rv && rv->image &&
                            i < c.render_pass->resolve_initial_layouts.size())
                            rv->image->layout =
                                c.render_pass->resolve_initial_layouts[i];
                    }
                }
                if (c.render_pass->has_ds_resolve &&
                    c.framebuffer->ds_resolve_view &&
                    c.framebuffer->ds_resolve_view->image) {
                    c.framebuffer->ds_resolve_view->image->layout =
                        c.render_pass->ds_resolve_initial_layout;
                }
                if (c.render_pass->has_depth) {
                    VkImage_T* depth_img =
                        c.framebuffer->depth_view
                            ? c.framebuffer->depth_view->image
                            : nullptr;
                    if (!depth_img || !is_obj(&depth_img->h, ObjType::Image) ||
                        !depth_img->bound) {
                        *error = "vkCmdBeginRenderPass: depth attachment "
                                 "image is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const bool clear_depth =
                        c.render_pass->depth_load_op ==
                        VK_ATTACHMENT_LOAD_OP_CLEAR;
                    const bool clear_stencil =
                        c.render_pass->stencil_load_op ==
                        VK_ATTACHMENT_LOAD_OP_CLEAR;
                    if (clear_depth || clear_stencil) {
                        const float depth =
                            c.depth_clear.depthStencil.depth;
                        const uint8_t stencil = static_cast<uint8_t>(
                            c.depth_clear.depthStencil.stencil);
                        VkResult r;
                        if (device->backend->rtl_graphics()) {
                            r = execute_rtl_clear_depth(
                                device, depth_img, depth, stencil, clear_depth,
                                clear_stencil, error);
                        } else {
                            r = execute_clear_depth(
                                device, depth_img, depth, stencil, clear_depth,
                                clear_stencil, error);
                        }
                        if (r != VK_SUCCESS) return r;
                    }
                    depth_img->layout = c.render_pass->depth_initial_layout;
                }
                exec_render_pass = c.render_pass;
                exec_framebuffer = c.framebuffer;
                exec_subpass = 0;
                exec_render_pass_drew = false;
                break;
            }
            case Cmd::Kind::NextSubpass: {
                if (!exec_render_pass || !exec_framebuffer ||
                    c.render_pass != exec_render_pass ||
                    c.framebuffer != exec_framebuffer) {
                    *error = "vkCmdNextSubpass: no matching active render "
                             "pass at execution time";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (c.next_subpass != exec_subpass + 1 ||
                    c.next_subpass >= exec_render_pass->subpasses.size()) {
                    *error = "vkCmdNextSubpass: invalid subpass transition";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // Synchronous backends are already coherent between stages;
                // issue a real host fence so the subpass dependency has
                // observable barrier semantics.  Input attachments expose
                // their subpass SHADER_READ_ONLY_OPTIMAL layout state.
                const uint64_t start = gpu_start();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                const std::vector<VkImageView_T*>& fb_colors =
                    exec_framebuffer->color_views.empty()
                        ? std::vector<VkImageView_T*>{
                              exec_framebuffer->color_view}
                        : exec_framebuffer->color_views;
                const VkRenderSubpassDesc& next =
                    exec_render_pass->subpasses[c.next_subpass];
                for (const VkAttachmentReference& ref : next.inputs) {
                    if (ref.attachment < fb_colors.size() && fb_colors[ref.attachment] &&
                        fb_colors[ref.attachment]->image)
                        fb_colors[ref.attachment]->image->layout = ref.layout;
                }
                for (const VkAttachmentReference& ref : next.colors) {
                    if (ref.attachment < fb_colors.size() && fb_colors[ref.attachment] &&
                        fb_colors[ref.attachment]->image)
                        fb_colors[ref.attachment]->image->layout = ref.layout;
                }
                exec_subpass = c.next_subpass;
                gpu_event("NextSubpass", start,
                          aurora::trace::Args().num("subpass",
                                                    exec_subpass));
                break;
            }
            case Cmd::Kind::EndRenderPass: {
                if (c.framebuffer && c.render_pass &&
                    c.render_pass->has_resolve) {
                    const std::vector<VkImageView_T*>& fb_colors =
                        c.framebuffer->color_views.empty()
                            ? std::vector<VkImageView_T*>{
                                  c.framebuffer->color_view}
                            : c.framebuffer->color_views;
                    const VkRenderSubpassDesc& last =
                        c.render_pass->subpasses.back();
                    const uint32_t resolve_count = static_cast<uint32_t>(
                        c.render_pass->resolve_formats.size());
                    const uint32_t color_count = static_cast<uint32_t>(
                        c.render_pass->color_formats.size());
                    if (resolve_count != color_count ||
                        c.framebuffer->resolve_views.size() != resolve_count ||
                        fb_colors.size() < resolve_count ||
                        last.resolves.size() != last.colors.size()) {
                        *error = "vkCmdEndRenderPass: invalid resolve "
                                 "attachments";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    for (size_t i = 0; i < last.colors.size(); ++i) {
                        const uint32_t j = last.colors[i].attachment;
                        if (j >= resolve_count || j >= fb_colors.size()) {
                            *error = "vkCmdEndRenderPass: invalid resolve "
                                     "attachment mapping";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        VkImageView_T* rv = c.framebuffer->resolve_views[j];
                        VkImage_T* color_img =
                            fb_colors[j] ? fb_colors[j]->image : nullptr;
                        VkImage_T* resolve_img = rv ? rv->image : nullptr;
                        if (!color_img ||
                            !is_obj(&color_img->h, ObjType::Image) ||
                            !resolve_img ||
                            !is_obj(&resolve_img->h, ObjType::Image)) {
                            *error = "vkCmdEndRenderPass: invalid resolve "
                                     "attachment " +
                                     std::to_string(j);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        // On the RTL backend the ROP has already written each
                        // target's exact per-sample average into its own
                        // resolve attachment as part of the draw job. A
                        // clear-only pass (no draw) runs the same ROP resolve
                        // phase once over all colour targets here.
                        if (!device->backend->rtl_graphics()) {
                            VkResult r = execute_resolve_color(
                                device, color_img, resolve_img, error);
                            if (r != VK_SUCCESS) return r;
                        }
                        resolve_img->layout =
                            c.render_pass->resolve_final_layouts[j];
                    }
                }
                if (device->backend->rtl_graphics() && c.framebuffer &&
                    c.render_pass && c.render_pass->has_resolve &&
                    !(c.render_pass_drew || exec_render_pass_drew)) {
                    const std::vector<VkImageView_T*>& fb_colors =
                        c.framebuffer->color_views.empty()
                            ? std::vector<VkImageView_T*>{
                                  c.framebuffer->color_view}
                            : c.framebuffer->color_views;
                    const VkRenderSubpassDesc& last =
                        c.render_pass->subpasses.back();
                    const uint32_t rc = static_cast<uint32_t>(
                        c.render_pass->resolve_formats.size());
                    if ((rc != 0 && rc != fb_colors.size()) ||
                        c.framebuffer->resolve_views.size() != rc ||
                        last.resolves.size() != last.colors.size()) {
                        *error = "vkCmdEndRenderPass: invalid resolve "
                                 "attachments";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    std::vector<VkImage_T*> srcs, dsts;
                    for (size_t i = 0; i < last.colors.size(); ++i) {
                        const uint32_t j = last.colors[i].attachment;
                        if (j >= rc || !fb_colors[j] || !fb_colors[j]->image ||
                            !c.framebuffer->resolve_views[j] ||
                            !c.framebuffer->resolve_views[j]->image) {
                            *error = "vkCmdEndRenderPass: invalid resolve "
                                     "attachment " + std::to_string(j);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        srcs.push_back(fb_colors[j]->image);
                        dsts.push_back(
                            c.framebuffer->resolve_views[j]->image);
                    }
                    if (!srcs.empty()) {
                        const uint32_t msaa_samples =
                            image_sample_count(srcs[0]);
                        VkResult r = execute_rtl_resolve_color_job(
                            device, srcs, dsts, msaa_samples, error);
                        if (r != VK_SUCCESS) return r;
                    }
                }
                if (c.framebuffer && c.render_pass &&
                    c.render_pass->has_ds_resolve) {
                    VkImageView_T* dsrc = c.framebuffer->depth_view;
                    VkImageView_T* ddst =
                        c.framebuffer->ds_resolve_view;
                    if (!dsrc || !dsrc->image || !ddst || !ddst->image ||
                        !is_obj(&dsrc->image->h, ObjType::Image) ||
                        !is_obj(&ddst->image->h, ObjType::Image)) {
                        *error = "vkCmdEndRenderPass: invalid depth/stencil "
                                 "resolve attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkResult r = execute_resolve_depth_stencil(
                        device, dsrc->image, ddst->image,
                        c.render_pass->depth_resolve_mode,
                        c.render_pass->stencil_resolve_mode, error);
                    if (r != VK_SUCCESS) return r;
                    ddst->image->layout =
                        c.render_pass->ds_resolve_final_layout;
                }
                if (c.framebuffer && c.render_pass) {
                    const std::vector<VkImageView_T*>& fb_colors =
                        c.framebuffer->color_views.empty()
                            ? std::vector<VkImageView_T*>{
                                  c.framebuffer->color_view}
                            : c.framebuffer->color_views;
                    for (size_t i = 0; i < fb_colors.size() &&
                                       i < c.render_pass->color_final_layouts
                                               .size();
                         ++i) {
                        VkImage_T* img =
                            fb_colors[i] ? fb_colors[i]->image : nullptr;
                        if (img && is_obj(&img->h, ObjType::Image))
                            img->layout =
                                c.render_pass->color_final_layouts[i];
                    }
                }
                if (c.framebuffer && c.framebuffer->depth_view &&
                    c.framebuffer->depth_view->image && c.render_pass) {
                    VkImage_T* dimg = c.framebuffer->depth_view->image;
                    if (is_obj(&dimg->h, ObjType::Image))
                        dimg->layout = c.render_pass->depth_final_layout;
                }
                // G6.9g.4: VK_SUBPASS_EXTERNAL destination dependencies order
                // later submission work after the pass (including resolves).
                if (c.render_pass) {
                    for (const VkSubpassDependency& dep :
                         c.render_pass->dependencies) {
                        if (dep.dstSubpass == VK_SUBPASS_EXTERNAL) {
                            std::atomic_thread_fence(
                                std::memory_order_seq_cst);
                            break;
                        }
                    }
                }
                exec_render_pass = nullptr;
                exec_framebuffer = nullptr;
                exec_subpass = 0;
                exec_render_pass_drew = false;
                break;
            }
            case Cmd::Kind::BeginRendering: {
                if (c.color_views.empty()) {
                    *error = "vkCmdBeginRendering: no colour attachments";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                for (size_t i = 0; i < c.color_views.size(); ++i) {
                    VkImageView_T* view = c.color_views[i];
                    if (!view ||
                        !is_obj(&view->h, ObjType::ImageView) ||
                        !view->image ||
                        !is_obj(&view->image->h, ObjType::Image)) {
                        *error = "vkCmdBeginRendering: invalid colour "
                                 "attachment " + std::to_string(i) + " view";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* img = view->image;
                    if (!img->bound) {
                        *error = "vkCmdBeginRendering: colour attachment " +
                                 std::to_string(i) + " image is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (i < c.color_load_ops.size() &&
                        c.color_load_ops[i] == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        const VkClearColorValue clear =
                            i < c.clear_values.size()
                                ? c.clear_values[i].color
                                : c.clear_value.color;
                        VkResult r;
                        if (device->backend->rtl_graphics()) {
                            r = execute_rtl_clear_color(device, img, clear,
                                                        error);
                        } else {
                            r = execute_clear_color(device, img, clear,
                                                    error);
                        }
                        if (r != VK_SUCCESS) return r;
                    }
                    img->layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
                if (c.has_depth) {
                    if (!c.depth_view ||
                        !is_obj(&c.depth_view->h, ObjType::ImageView) ||
                        !c.depth_view->image ||
                        !is_obj(&c.depth_view->image->h, ObjType::Image)) {
                        *error = "vkCmdBeginRendering: invalid depth attachment "
                                 "view";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* depth_img = c.depth_view->image;
                    if (!depth_img->bound) {
                        *error = "vkCmdBeginRendering: depth attachment image "
                                 "is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (c.has_stencil) {
                        if (!c.stencil_view ||
                            !is_obj(&c.stencil_view->h, ObjType::ImageView) ||
                            c.stencil_view->image != depth_img) {
                            *error = "vkCmdBeginRendering: stencil attachment "
                                     "must share the depth image view";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                    }
                    const bool clear_depth =
                        c.depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
                    const bool clear_stencil =
                        c.has_stencil &&
                        c.stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
                    if (clear_depth || clear_stencil) {
                        const float depth = c.depth_clear.depthStencil.depth;
                        const uint8_t stencil = static_cast<uint8_t>(
                            c.stencil_clear.depthStencil.stencil);
                        VkResult r;
                        if (device->backend->rtl_graphics()) {
                            r = execute_rtl_clear_depth(
                                device, depth_img, depth, stencil, clear_depth,
                                clear_stencil, error);
                        } else {
                            r = execute_clear_depth(device, depth_img, depth,
                                                    stencil, clear_depth,
                                                    clear_stencil, error);
                        }
                        if (r != VK_SUCCESS) return r;
                    }
                    depth_img->layout =
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                } else if (c.has_stencil) {
                    *error = "vkCmdBeginRendering: stencil attachment requires "
                             "a depth attachment";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                exec_dynamic_rendering = true;
                break;
            }
            case Cmd::Kind::EndRendering: {
                if (!c.color_resolve_views.empty()) {
                    if (c.color_resolve_views.size() != c.color_views.size() ||
                        c.color_resolve_layouts.size() !=
                            c.color_resolve_views.size()) {
                        *error = "vkCmdEndRendering: invalid dynamic colour "
                                 "resolve attachments";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    std::vector<VkImage_T*> srcs, dsts;
                    srcs.reserve(c.color_views.size());
                    dsts.reserve(c.color_views.size());
                    for (size_t i = 0; i < c.color_views.size(); ++i) {
                        VkImageView_T* cv = c.color_views[i];
                        VkImageView_T* rv = c.color_resolve_views[i];
                        if (!cv || !is_obj(&cv->h, ObjType::ImageView) ||
                            !cv->image ||
                            !is_obj(&cv->image->h, ObjType::Image) ||
                            !cv->image->bound || !rv ||
                            !is_obj(&rv->h, ObjType::ImageView) ||
                            !rv->image ||
                            !is_obj(&rv->image->h, ObjType::Image) ||
                            !rv->image->bound) {
                            *error = "vkCmdEndRendering: invalid dynamic "
                                     "colour resolve attachment " +
                                     std::to_string(i);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        srcs.push_back(cv->image);
                        dsts.push_back(rv->image);
                    }
                    if (device->backend->rtl_graphics()) {
                        const uint32_t msaa_samples =
                            image_sample_count(srcs[0]);
                        VkResult r = execute_rtl_resolve_color_job(
                            device, srcs, dsts, msaa_samples, error);
                        if (r != VK_SUCCESS) return r;
                    } else {
                        for (size_t i = 0; i < srcs.size(); ++i) {
                            VkResult r = execute_resolve_color(
                                device, srcs[i], dsts[i], error);
                            if (r != VK_SUCCESS) return r;
                        }
                    }
                    for (size_t i = 0; i < c.color_resolve_views.size(); ++i)
                        c.color_resolve_views[i]->image->layout =
                            c.color_resolve_layouts[i];
                }
                if (c.depth_resolve_mode != 0 ||
                    c.stencil_resolve_mode != 0) {
                    VkImageView_T* rview = c.depth_resolve_mode != 0
                                               ? c.depth_resolve_view
                                               : c.stencil_resolve_view;
                    VkImageLayout rlayout = c.depth_resolve_mode != 0
                                                ? c.depth_resolve_layout
                                                : c.stencil_resolve_layout;
                    VkImage_T* dsrc = c.depth_view ? c.depth_view->image
                                                   : nullptr;
                    VkImage_T* ddst = rview ? rview->image : nullptr;
                    if (c.depth_resolve_mode != 0 &&
                        c.stencil_resolve_mode != 0 &&
                        (c.depth_resolve_view != c.stencil_resolve_view ||
                         c.depth_resolve_layout !=
                             c.stencil_resolve_layout)) {
                        *error = "vkCmdEndRendering: depth and stencil resolve "
                                 "must share one resolve attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (!dsrc || !ddst ||
                        !is_obj(&dsrc->h, ObjType::Image) ||
                        !ddst->bound ||
                        !is_obj(&ddst->h, ObjType::Image)) {
                        *error = "vkCmdEndRendering: invalid dynamic "
                                 "depth/stencil resolve attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkResult r = execute_resolve_depth_stencil(
                        device, dsrc, ddst, c.depth_resolve_mode,
                        c.stencil_resolve_mode, error);
                    if (r != VK_SUCCESS) return r;
                    ddst->layout = rlayout;
                }
                for (VkImageView_T* view : c.color_views) {
                    if (view && is_obj(&view->h, ObjType::ImageView) &&
                        view->image &&
                        is_obj(&view->image->h, ObjType::Image)) {
                        view->image->layout =
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    }
                }
                if (c.has_depth && c.depth_view &&
                    is_obj(&c.depth_view->h, ObjType::ImageView) &&
                    c.depth_view->image &&
                    is_obj(&c.depth_view->image->h, ObjType::Image)) {
                    c.depth_view->image->layout =
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                }
                exec_dynamic_rendering = false;
                break;
            }
            case Cmd::Kind::CopyImage: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
                VkImage_T* src = c.copy_src_image;
                VkImage_T* dst = c.copy_dst_image;
                if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                    !is_obj(&dst->h, ObjType::Image)) {
                    *error = "copy image: invalid source/destination image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                for (const ImageCopyRegion& r : c.image_copy_regions) {
                    VkResult rv =
                        execute_copy_image_region2(device, src, dst, r, error);
                    if (rv != VK_SUCCESS) return rv;
                }
                gpu_event("CopyImage", start,
                          aurora::trace::Args().num(
                              "regions",
                              static_cast<int64_t>(c.image_copy_regions.size())));
                break;
            }
            case Cmd::Kind::BlitImage: {
                if (cond_skip) break;
                const uint64_t start = gpu_start();
                VkImage_T* src = c.copy_src_image;
                VkImage_T* dst = c.copy_dst_image;
                if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                    !is_obj(&dst->h, ObjType::Image)) {
                    *error = "blit image: invalid source/destination image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                for (const ImageBlitRegion& r : c.blit_regions) {
                    VkResult rv = execute_blit_image_region(
                        device, src, dst, r, c.blit_filter, error);
                    if (rv != VK_SUCCESS) return rv;
                }
                gpu_event("BlitImage", start,
                          aurora::trace::Args()
                              .num("regions",
                                   static_cast<int64_t>(c.blit_regions.size()))
                              .num("filter", static_cast<int64_t>(
                                                 c.blit_filter)));
                break;
            }
            case Cmd::Kind::ResolveImage: {
                if (cond_skip) break;
                VkImage_T* src = c.resolve_src;
                VkImage_T* dst = c.resolve_dst;
                if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                    !is_obj(&dst->h, ObjType::Image)) {
                    *error = "vkCmdResolveImage: invalid source/destination "
                             "image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkResult r;
                if (device->backend->rtl_graphics()) {
                    // Explicit resolve runs the same RTL ROP resolve phase as
                    // the render-pass resolve attachment (exact per-format
                    // average), not the host implementation.
                    std::vector<VkImage_T*> srcs{src};
                    std::vector<VkImage_T*> dsts{dst};
                    r = execute_rtl_resolve_color_job(
                        device, srcs, dsts, image_sample_count(src), error);
                } else {
                    r = execute_resolve_color(device, src, dst, error);
                }
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::WriteTimestamp: {
                const uint64_t start = gpu_start();
                VkQueryPool_T* q = c.query_pool;
                if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
                    q->device != device) {
                    *error = "vkCmdWriteTimestamp: the query pool was destroyed "
                             "before submission";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (q->type != VK_QUERY_TYPE_TIMESTAMP) {
                    *error = "vkCmdWriteTimestamp: the pool is not a timestamp "
                             "pool";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (c.query_index >= q->count) {
                    *error = "vkCmdWriteTimestamp: query index is outside the "
                             "pool";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::string ts_err;
                if (!device->backend->write_timestamp(
                        device->memory,
                        q->base + static_cast<uint64_t>(c.query_index) * 8,
                        &ts_err)) {
                    *error = "vkCmdWriteTimestamp: " + ts_err;
                    return VK_ERROR_DEVICE_LOST;
                }
                q->available[c.query_index] = 1;
                gpu_event("WriteTimestamp", start,
                          aurora::trace::Args()
                              .num("query", c.query_index)
                              .num("stage", static_cast<int>(c.timestamp_stage)));
                break;
            }
            case Cmd::Kind::BeginConditionalRendering: {
                const uint64_t start = gpu_start();
                VkBuffer_T* b = c.cond_buffer;
                if (!b || !is_obj(&b->h, ObjType::Buffer) || !b->bound) {
                    *error = "vkCmdBeginConditionalRenderingEXT: predicate "
                             "buffer is not bound to device memory";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                bool run = false;
                std::string cerr;
                if (!device->backend->conditional_begin(
                        device->memory, b->device_address + c.cond_offset,
                        c.cond_inverted, &run, &cerr)) {
                    *error = "vkCmdBeginConditionalRenderingEXT: " + cerr;
                    return VK_ERROR_DEVICE_LOST;
                }
                cond_active = true;
                cond_skip = !run;
                gpu_event("BeginConditionalRendering", start,
                          aurora::trace::Args()
                              .num("run", run ? 1 : 0)
                              .num("inverted", c.cond_inverted ? 1 : 0));
                break;
            }
            case Cmd::Kind::EndConditionalRendering: {
                const uint64_t start = gpu_start();
                std::string cerr;
                if (!device->backend->conditional_end(device->memory, &cerr)) {
                    *error = "vkCmdEndConditionalRenderingEXT: " + cerr;
                    return VK_ERROR_DEVICE_LOST;
                }
                cond_active = false;
                cond_skip = false;
                gpu_event("EndConditionalRendering", start,
                          aurora::trace::Args());
                break;
            }
            case Cmd::Kind::CopyQueryPoolResults: {
                VkQueryPool_T* q = c.query_pool;
                VkBuffer_T* dst = c.query_dst;
                if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
                    q->device != device) {
                    *error = "vkCmdCopyQueryPoolResults: the query pool was "
                             "destroyed before submission";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!dst || !is_obj(&dst->h, ObjType::Buffer) ||
                    !dst->bound) {
                    *error = "vkCmdCopyQueryPoolResults: destination buffer is "
                             "not bound to device memory";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (c.query_index > q->count ||
                    c.query_count > q->count - c.query_index) {
                    *error = "vkCmdCopyQueryPoolResults: range is outside the "
                             "query pool";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const bool with_avail =
                    (c.query_result_flags &
                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
                const bool wide =
                    (c.query_result_flags & VK_QUERY_RESULT_64_BIT) != 0;
                const uint64_t value_bytes = wide ? 8u : 4u;
                const uint64_t elem_bytes =
                    value_bytes + (with_avail ? 4u : 0u);
                for (uint32_t i = 0; i < c.query_count; ++i) {
                    const uint32_t index = c.query_index + i;
                    const bool avail = q->available[index] != 0;
                    uint64_t value = 0;
                    if (avail) {
                        std::string qerr;
                        if (!device->memory.read(
                                q->base + static_cast<uint64_t>(index) * 8,
                                &value, sizeof value, &qerr)) {
                            *error = "vkCmdCopyQueryPoolResults: " + qerr;
                            return VK_ERROR_DEVICE_LOST;
                        }
                    }
                    std::vector<uint8_t> elem(
                        static_cast<size_t>(elem_bytes), 0);
                    if (wide) {
                        std::memcpy(elem.data(), &value, 8);
                    } else {
                        const uint32_t lo = static_cast<uint32_t>(value);
                        std::memcpy(elem.data(), &lo, 4);
                    }
                    if (with_avail) {
                        const uint32_t a = avail ? 1u : 0u;
                        std::memcpy(elem.data() + value_bytes, &a, 4);
                    }
                    const uint64_t at = dst->device_address +
                                        c.query_dst_offset +
                                        static_cast<uint64_t>(i) *
                                            c.query_stride;
                    std::string derr;
                    if (!device->memory.write(at, elem.data(), elem.size(),
                                              &derr)) {
                        *error = "vkCmdCopyQueryPoolResults: " + derr;
                        return VK_ERROR_DEVICE_LOST;
                    }
                }
                break;
            }
            case Cmd::Kind::BeginQuery: {
                const uint64_t start = gpu_start();
                VkQueryPool_T* q = c.query_pool;
                if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
                    q->device != device) {
                    *error = "vkCmdBeginQuery: the query pool was destroyed "
                             "before submission";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (q->type != VK_QUERY_TYPE_OCCLUSION ||
                    c.query_index >= q->count) {
                    *error = "vkCmdBeginQuery: invalid occlusion query";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (qstate.active) {
                    *error = "vkCmdBeginQuery: another occlusion query is "
                             "already active";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint64_t addr =
                    q->base + static_cast<uint64_t>(c.query_index) * 8;
                std::string qerr;
                if (!device->backend->query_begin(device->memory, addr,
                                                  &qerr)) {
                    *error = "vkCmdBeginQuery: " + qerr;
                    return VK_ERROR_DEVICE_LOST;
                }
                q->available[c.query_index] = 0;
                qstate.active = true;
                qstate.pool = q;
                qstate.index = c.query_index;
                qstate.result_addr = addr;
                qstate.flags = c.query_flags;
                gpu_event("BeginQuery", start,
                          aurora::trace::Args().num("query", c.query_index));
                break;
            }
            case Cmd::Kind::EndQuery: {
                const uint64_t start = gpu_start();
                VkQueryPool_T* q = c.query_pool;
                if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
                    q->device != device) {
                    *error = "vkCmdEndQuery: the query pool was destroyed "
                             "before submission";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (q->type != VK_QUERY_TYPE_OCCLUSION ||
                    c.query_index >= q->count) {
                    *error = "vkCmdEndQuery: invalid occlusion query";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!qstate.active || qstate.pool != q ||
                    qstate.index != c.query_index) {
                    *error = "vkCmdEndQuery: no matching active occlusion "
                             "query";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::string qerr;
                if (!device->backend->query_end(device->memory,
                                                qstate.result_addr, &qerr)) {
                    *error = "vkCmdEndQuery: " + qerr;
                    return VK_ERROR_DEVICE_LOST;
                }
                q->available[c.query_index] = 1;
                qstate.active = false;
                qstate.pool = nullptr;
                qstate.index = 0;
                qstate.result_addr = 0;
                gpu_event("EndQuery", start,
                          aurora::trace::Args().num("query", c.query_index));
                break;
            }
            case Cmd::Kind::ResetQueryPool: {
                VkQueryPool_T* q = c.query_pool;
                if (q && is_obj(&q->h, ObjType::QueryPool) &&
                    qstate.active && qstate.pool == q) {
                    *error = "vkCmdResetQueryPool: cannot reset a pool while "
                             "a query from it is active";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
                    q->device != device) {
                    *error = "vkCmdResetQueryPool: the query pool was destroyed "
                             "before submission";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t first = c.query_index;
                const uint32_t count = c.query_count;
                if (first > q->count || count > q->count - first) {
                    *error = "vkCmdResetQueryPool: range is outside the pool";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::string err;
                if (count) {
                    std::vector<uint64_t> zero(count, 0);
                    if (!device->memory.write(q->base + first * 8ull,
                                              zero.data(),
                                              zero.size() * sizeof(uint64_t),
                                              &err)) {
                        *error = "vkCmdResetQueryPool: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                }
                for (uint32_t i = 0; i < count; ++i)
                    q->available[first + i] = 0;
                break;
            }
            case Cmd::Kind::Draw: {
                if (cond_skip) break;
                VkResult r = run_draw_cmd(c);
                if (r != VK_SUCCESS) return r;
                if (c.render_pass) exec_render_pass_drew = true;
                break;
            }
            case Cmd::Kind::ExecuteCommands: {
                if (cond_skip) break;
                if (c.dynamic_rendering) {
                    if (!exec_dynamic_rendering) {
                        *error = "vkCmdExecuteCommands: no active dynamic "
                                 "rendering at execution time";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (c.color_views.empty() || !c.color_views[0] ||
                        !c.color_views[0]->image ||
                        !is_obj(&c.color_views[0]->image->h,
                                ObjType::Image)) {
                        *error = "vkCmdExecuteCommands: invalid dynamic "
                                 "rendering colour attachment at execution";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const VkSampleCountFlagBits active_samples =
                        c.color_views[0]->image->info.samples;
                    const VkFormat want_depth =
                        c.has_depth ? c.depth_format : VK_FORMAT_UNDEFINED;
                    const VkFormat want_stencil =
                        c.has_stencil ? c.depth_format : VK_FORMAT_UNDEFINED;
                    // Validate the entire list (and every recorded draw)
                    // before executing any command, so a destroyed or
                    // re-recorded secondary cannot leave partial output.
                    for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                        if (!sec ||
                            !is_obj(&sec->h, ObjType::CommandBuffer) ||
                            !sec->is_secondary || sec->recording ||
                            !sec->executable) {
                            *error = "vkCmdExecuteCommands: a secondary "
                                     "command buffer was destroyed or "
                                     "re-recorded before submission";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (sec->device != device) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer belongs to a different device";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (!sec->inherited_dynamic_rendering ||
                            sec->inherited_render_pass != nullptr ||
                            sec->inherited_framebuffer != nullptr ||
                            sec->inherited_rendering_flags != 0 ||
                            sec->inherited_view_mask != 0) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer dynamic-rendering inheritance "
                                     "does not match the active rendering";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (sec->inherited_color_formats !=
                                c.color_formats ||
                            sec->inherited_depth_format != want_depth ||
                            sec->inherited_stencil_format != want_stencil ||
                            sec->inherited_samples != active_samples) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer inherited attachment formats or "
                                     "sample count do not match the active "
                                     "dynamic rendering";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        for (const Cmd& sc : sec->cmds) {
                            if (sc.kind != Cmd::Kind::Draw ||
                                !sc.dynamic_rendering ||
                                sc.render_pass != nullptr ||
                                sc.framebuffer != nullptr ||
                                sc.subpass != 0) {
                                *error = "vkCmdExecuteCommands: dynamic "
                                         "rendering secondary contains an "
                                         "unsupported command";
                                return VK_ERROR_INITIALIZATION_FAILED;
                            }
                            if (!sc.pipeline ||
                                !is_obj(&sc.pipeline->h,
                                        ObjType::Pipeline) ||
                                !sc.pipeline->dynamic_rendering ||
                                sc.pipeline->device != device ||
                                sc.pipeline->dynamic_color_formats !=
                                    c.color_formats ||
                                sc.pipeline->dynamic_depth_format !=
                                    want_depth ||
                                sc.pipeline->dynamic_stencil_format !=
                                    want_stencil ||
                                sc.pipeline->dynamic_samples !=
                                    active_samples) {
                                *error = "vkCmdExecuteCommands: dynamic "
                                         "rendering secondary draw pipeline "
                                         "is invalid or incompatible";
                                return VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                    for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                        for (const Cmd& sc : sec->cmds) {
                            Cmd eff = sc;
                            eff.dynamic_rendering = true;
                            eff.render_pass = nullptr;
                            eff.framebuffer = nullptr;
                            eff.subpass = 0;
                            eff.color_views = c.color_views;
                            eff.color_formats = c.color_formats;
                            eff.color_resolve_views = c.color_resolve_views;
                            eff.color_resolve_layouts =
                                c.color_resolve_layouts;
                            eff.depth_view = c.depth_view;
                            eff.has_depth = c.has_depth;
                            eff.stencil_view = c.stencil_view;
                            eff.has_stencil = c.has_stencil;
                            eff.depth_format = c.depth_format;
                            VkResult r = run_draw_cmd(eff);
                            if (r != VK_SUCCESS) return r;
                        }
                    }
                    break;
                }
                if (!exec_render_pass || !exec_framebuffer) {
                    *error = "vkCmdExecuteCommands: no active render pass at "
                             "execution time";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                    if (!sec ||
                        !is_obj(&sec->h, ObjType::CommandBuffer) ||
                        !sec->is_secondary || sec->recording ||
                        !sec->executable) {
                        *error = "vkCmdExecuteCommands: a secondary command "
                                 "buffer was destroyed or re-recorded before "
                                 "submission";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_render_pass != exec_render_pass) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer inheritance does not match the "
                                 "active render pass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_framebuffer &&
                        sec->inherited_framebuffer != exec_framebuffer) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer framebuffer does not match the "
                                 "active framebuffer";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_subpass != exec_subpass) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer subpass does not match the active "
                                 "subpass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    for (const Cmd& sc : sec->cmds) {
                        if (sc.kind != Cmd::Kind::Draw) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer contains an unsupported command";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        Cmd eff = sc;
                        if (!eff.framebuffer) eff.framebuffer = exec_framebuffer;
                        if (eff.render_pass != exec_render_pass ||
                            eff.framebuffer != exec_framebuffer ||
                            eff.subpass != exec_subpass) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer draw target does not match the "
                                     "active render pass/subpass/framebuffer";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        VkResult r = run_draw_cmd(eff);
                        if (r != VK_SUCCESS) return r;
                        exec_render_pass_drew = true;
                    }
                }
                break;
            }
            case Cmd::Kind::CopyImageToBuffer:
            case Cmd::Kind::CopyBufferToImage: {
                if (cond_skip) break;
                if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                    !c.image->bound || !c.image_buffer ||
                    !is_obj(&c.image_buffer->h, ObjType::Buffer) ||
                    !c.image_buffer->bound) {
                    *error = "image copy: invalid or unbound image/buffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const bool to_buffer =
                    c.kind == Cmd::Kind::CopyImageToBuffer;
                for (const VkBufferImageCopy& region : c.regions) {
                    VkResult r = execute_copy_image_region(
                        device, c.image, c.image_buffer, region, to_buffer,
                        error);
                    if (r != VK_SUCCESS) return r;
                }
                break;
            }
        }
    }
    if (qstate.active) {
        *error = "occlusion query was not ended before the command buffer "
                 "completed";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cond_active) {
        *error = "conditional rendering was not ended before the command "
                 "buffer completed";
        return VK_ERROR_INITIALIZATION_FAILED;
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
    aurora::trace::Span trace_span(
        "vkCreateInstance",
        aurora::trace::Args()
            .num("extensionCount",
                 pCreateInfo ? pCreateInfo->enabledExtensionCount : 0)
            .num("layerCount",
                 pCreateInfo ? pCreateInfo->enabledLayerCount : 0));
    (void)pAllocator;
    if (!pCreateInfo || !pInstance) {
        trace_span.arg(aurora::trace::Args().str("result", "invalid-args"));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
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
    trace_span.arg(aurora::trace::Args()
                       .u64("instance", reinterpret_cast<uintptr_t>(inst))
                       .num("apiVersion", requested));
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
    if (!pFormatProperties) return;
    std::memset(pFormatProperties, 0, sizeof *pFormatProperties);
    if (!is_supported_image_format(format)) return;
    if (is_storage_only_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if (format == VK_FORMAT_R32_UINT ||
            format == VK_FORMAT_R32_SINT)
            pFormatProperties->linearTilingFeatures |=
                VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
        return;
    }
    if (is_shadow_sample_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            (is_depth_image_format(format)
                 ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
                 : 0);
    } else if (is_depth_image_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else if (is_compressed_image_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    } else if (is_integer_sampled_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    } else if (is_numeric_color_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    } else if (is_srgb_image_format(format)) {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    } else {
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    pFormatProperties->optimalTilingFeatures = 0;
    pFormatProperties->bufferFeatures = 0;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
    VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags,
    VkImageFormatProperties* pImageFormatProperties) {
    (void)physicalDevice;
    if (!pImageFormatProperties) return VK_ERROR_INITIALIZATION_FAILED;
    std::memset(pImageFormatProperties, 0, sizeof *pImageFormatProperties);
    const VkImageCreateFlags allowed_flags =
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    const bool volume_query = type == VK_IMAGE_TYPE_3D;
    if (!is_supported_image_format(format) ||
        (type != VK_IMAGE_TYPE_2D && type != VK_IMAGE_TYPE_3D) ||
        tiling != VK_IMAGE_TILING_LINEAR ||
        !is_supported_image_usage(format, usage) ||
        (flags & ~allowed_flags) != 0) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: format %d / "
                 "tiling %d / usage 0x%x is outside the graphics subset",
                 static_cast<int>(format), static_cast<int>(tiling),
                 static_cast<unsigned>(usage));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (volume_query) {
        const VkImageUsageFlags volume_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!is_volume_image_format(format) || flags != 0 ||
            (usage & ~volume_usage) != 0) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: 3D query "
                     "for format %d / usage 0x%x is outside the bounded "
                     "sampled/transfer volume subset",
                     static_cast<int>(format), static_cast<unsigned>(usage));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        pImageFormatProperties->maxExtent = {
            4096, 4096, static_cast<uint32_t>(aurora::abi::TEXTURE_MAX_DEPTH)};
        pImageFormatProperties->maxMipLevels =
            is_integer_sampled_format(format)
                ? 1u
                : max_mip_levels_for(4096, 4096,
                                     aurora::abi::TEXTURE_MAX_DEPTH);
        pImageFormatProperties->maxArrayLayers = 1;
        pImageFormatProperties->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
        pImageFormatProperties->maxResourceSize =
            image_byte_size(4096, 4096) * 8;
        return VK_SUCCESS;
    }
    pImageFormatProperties->maxExtent = {4096, 4096, 1};
    pImageFormatProperties->maxMipLevels =
        ((usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
         is_integer_sampled_format(format) ||
         is_storage_only_format(format))
            ? 1u
            : max_mip_levels_for(4096, 4096);
    // 2D array/cube-compatible images are sampled/transfer-only (up to 64
    // layers, or 60 face layers for cubes); attachment and storage usages
    // stay single-layer.
    const bool array_capable =
        (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT)) == 0 &&
        !is_numeric_color_format(format);
    const bool cube_query =
        (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
    if (cube_query) {
        const VkImageUsageFlags cube_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!array_capable || (usage & ~cube_usage) != 0) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: cube query "
                     "for format %d / usage 0x%x is not sampled/transfer-only",
                     static_cast<int>(format), static_cast<unsigned>(usage));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    pImageFormatProperties->maxArrayLayers =
        cube_query ? 60u : (array_capable ? 64u : 1u);
    // 4x/8x images exist only as render-pass attachments: transfer/copy and
    // sampling paths are single-sample.
    const bool attachment_only =
        usage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT ||
        usage == VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    pImageFormatProperties->sampleCounts =
        attachment_only ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                           VK_SAMPLE_COUNT_8_BIT)
                        : VK_SAMPLE_COUNT_1_BIT;
    pImageFormatProperties->maxResourceSize = image_byte_size(4096, 4096) * 8;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    if (!pFeatures) return;
    pFeatures->features = g_physical.features;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pFeatures->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
                f->storageBuffer16BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer16BitAccess = VK_TRUE;
                f->storagePushConstant16 = VK_FALSE;
                f->storageInputOutput16 = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                f->timelineSemaphore = VK_TRUE;
                f->shaderFloat16 = VK_TRUE;
                f->shaderInt8 = VK_TRUE;
                f->storageBuffer8BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer8BitAccess = VK_TRUE;
                f->storagePushConstant8 = VK_FALSE;
                // Descriptor arrays are implemented for storage buffers;
                // sampled/storage image arrays and runtime arrays are not.
                f->descriptorIndexing = VK_TRUE;
                f->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                f->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingPartiallyBound = VK_TRUE;
                f->descriptorBindingVariableDescriptorCount = VK_TRUE;
                f->runtimeDescriptorArray = VK_TRUE;
                // G5.xb: bounded PhysicalStorageBuffer execution is available
                // on both the host RefBackend and the RTL SimBackend
                // (capture replay/multi-device stay unadvertised).
                f->bufferDeviceAddress = VK_TRUE;
                // OpGroupNonUniformBroadcast/Shuffle accept a non-constant
                // per-lane source id through the AISA SHFL register form.
                f->subgroupBroadcastDynamicId = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                f->synchronization2 = VK_TRUE;
                f->shaderIntegerDotProduct = VK_TRUE;
                f->dynamicRendering = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderFloat16Int8Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                f->shaderFloat16 = VK_TRUE;
                f->shaderInt8 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
                f->storageBuffer16BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer16BitAccess = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevice8BitStorageFeatures*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
                f->storageBuffer8BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer8BitAccess = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderIntegerDotProductFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
                f->shaderIntegerDotProduct = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceTimelineSemaphoreFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
                f->timelineSemaphore = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceSynchronization2Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
                f->synchronization2 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDynamicRenderingFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
                f->dynamicRendering = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
                // The lowering is emulated on the AISA ALU, and every global
                // access is bounds-checked by the RefBackend, so robust
                // buffer access is honest too.
                f->cooperativeMatrix = VK_TRUE;
                f->cooperativeMatrixRobustBufferAccess = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
                f->vertexAttributeInstanceRateDivisor = VK_TRUE;
                f->vertexAttributeInstanceRateZeroDivisor = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
                // The implemented slice is storage-buffer descriptor arrays
                // (fixed or variable count) with update-after-bind and
                // partial binding.  Image arrays and runtime arrays stay off.
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDescriptorIndexingFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
                f->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                // G5.4 image arrays: dynamic sampled images are warp-uniform
                // (non-uniform stays false); storage-image arrays select
                // per lane; partial/variable/update-after-bind extend to both.
                f->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingPartiallyBound = VK_TRUE;
                f->descriptorBindingVariableDescriptorCount = VK_TRUE;
                f->runtimeDescriptorArray = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceBufferDeviceAddressFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
                f->bufferDeviceAddress = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceRobustness2FeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
                f->nullDescriptor = VK_TRUE;
                f->robustBufferAccess2 = VK_FALSE;
                f->robustImageAccess2 = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
                f->conditionalRendering = VK_TRUE;
                f->inheritedConditionalRendering = VK_FALSE;
                break;
            }
            default:
                break;  // unknown chains are left untouched
        }
        s->pNext = next;  // memset() above may have cleared it
        s = next;
    }
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    if (!pProperties) return;
    pProperties->properties = g_physical.props;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pProperties->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(s);
                std::memset(p->deviceUUID, 0, VK_UUID_SIZE);
                std::memset(p->driverUUID, 0, VK_UUID_SIZE);
                std::memset(p->deviceLUID, 0, VK_LUID_SIZE);
                p->deviceNodeMask = 0;
                p->deviceLUIDValid = VK_FALSE;
                p->subgroupSize = 32;
                p->subgroupSupportedStages = kSubgroupStages;
                p->subgroupSupportedOperations = kSubgroupOperations;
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
                p->maxTimelineSemaphoreValueDifference =
                    std::numeric_limits<uint64_t>::max();
                p->supportedDepthResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_AVERAGE_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->supportedStencilResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->independentResolveNone = VK_TRUE;
                p->independentResolve = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceDepthStencilResolveProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES;
                p->supportedDepthResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_AVERAGE_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->supportedStencilResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->independentResolveNone = VK_TRUE;
                p->independentResolve = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT;
                p->maxVertexAttribDivisor = kMaxVertexAttribDivisor;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR;
                p->maxVertexAttribDivisor = kMaxVertexAttribDivisor;
                p->supportsNonZeroFirstInstance = VK_TRUE;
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
                p->supportedStages = kSubgroupStages;
                p->supportedOperations = kSubgroupOperations;
                p->quadOperationsInAllStages = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceDescriptorIndexingProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
                p->maxUpdateAfterBindDescriptorsInAllPools = 4096;
                p->maxPerStageDescriptorUpdateAfterBindStorageBuffers =
                    g_physical.props.limits.maxPerStageDescriptorStorageBuffers;
                p->maxDescriptorSetUpdateAfterBindStorageBuffers =
                    g_physical.props.limits.maxDescriptorSetStorageBuffers;
                p->maxPerStageDescriptorUpdateAfterBindSampledImages =
                    g_physical.props.limits.maxPerStageDescriptorSampledImages;
                p->maxPerStageDescriptorUpdateAfterBindStorageImages =
                    g_physical.props.limits.maxPerStageDescriptorStorageImages;
                p->maxDescriptorSetUpdateAfterBindSampledImages =
                    g_physical.props.limits.maxDescriptorSetSampledImages;
                p->maxDescriptorSetUpdateAfterBindStorageImages =
                    g_physical.props.limits.maxDescriptorSetStorageImages;
                p->maxPerStageUpdateAfterBindResources =
                    g_physical.props.limits.maxPerStageResources;
                p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
                    g_physical.props.limits.maxDescriptorSetStorageBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
                    g_physical.props.limits.maxDescriptorSetUniformBuffersDynamic;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceRobustness2PropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT;
                p->robustStorageBufferAccessSizeAlignment = 1;
                p->robustUniformBufferAccessSizeAlignment = 1;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceIDProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceFloatControlsProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
                // The RefBackend uses the host's IEEE-754 float operations.
                p->denormBehaviorIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->roundingModeIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->shaderRoundingModeRTEFloat16 = VK_TRUE;
                p->shaderRoundingModeRTEFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat16 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceShaderIntegerDotProductProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
                // Dot products are emulated with ALU instructions, not
                // hardware-accelerated: no *_accelerated flag is raised.
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceTimelineSemaphoreProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES;
                p->maxTimelineSemaphoreValueDifference =
                    std::numeric_limits<uint64_t>::max();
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
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceCooperativeMatrixPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                // The lowering is compute-only.
                p->cooperativeMatrixSupportedStages =
                    VK_SHADER_STAGE_COMPUTE_BIT;
                break;
            }
            default:
                break;
        }
        s->pNext = next;  // memset() above may have cleared it
        s = next;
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
    vkGetPhysicalDeviceFormatProperties(physicalDevice, format,
                                        &pProps->formatProperties);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    if (!pImageFormatInfo || !pImageFormatProperties)
        return VK_ERROR_INITIALIZATION_FAILED;
    return vkGetPhysicalDeviceImageFormatProperties(
        physicalDevice, pImageFormatInfo->format, pImageFormatInfo->type,
        pImageFormatInfo->tiling, pImageFormatInfo->usage,
        pImageFormatInfo->flags, &pImageFormatProperties->imageFormatProperties);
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

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceCooperativeMatrixFeaturesKHR(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR* pFeatures) {
    (void)physicalDevice;
    if (!pFeatures) return;
    pFeatures->cooperativeMatrix = VK_TRUE;
    pFeatures->cooperativeMatrixRobustBufferAccess = VK_TRUE;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    VkPhysicalDevice physicalDevice, uint32_t* pPropertyCount,
    VkCooperativeMatrixPropertiesKHR* pProperties) {
    (void)physicalDevice;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t count =
        sizeof(kCoopMatProperties) / sizeof(kCoopMatProperties[0]);
    if (!pProperties) {
        *pPropertyCount = count;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < count) {
        *pPropertyCount = count;
        return VK_INCOMPLETE;
    }
    for (uint32_t i = 0; i < count; ++i) {
        std::memset(&pProperties[i], 0, sizeof pProperties[i]);
        pProperties[i].sType =
            VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        pProperties[i].MSize = kCoopMatProperties[i].m;
        pProperties[i].NSize = kCoopMatProperties[i].n;
        pProperties[i].KSize = kCoopMatProperties[i].k;
        pProperties[i].AType = kCoopMatProperties[i].a;
        pProperties[i].BType = kCoopMatProperties[i].b;
        pProperties[i].CType = kCoopMatProperties[i].c;
        pProperties[i].ResultType = kCoopMatProperties[i].r;
        pProperties[i].saturatingAccumulation =
            kCoopMatProperties[i].saturating;
        pProperties[i].scope = kCoopMatProperties[i].scope;
    }
    *pPropertyCount = count;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                     const char* pLayerName,
                                     uint32_t* pPropertyCount,
                                     VkExtensionProperties* pProperties) {
    (void)physicalDevice;
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t count =
        sizeof(kDeviceExtensions) / sizeof(kDeviceExtensions[0]);
    if (!pProperties) {
        *pPropertyCount = count;
        return VK_SUCCESS;
    }
    if (*pPropertyCount < count) {
        *pPropertyCount = count;
        return VK_INCOMPLETE;
    }
    for (uint32_t i = 0; i < count; ++i) {
        std::memset(&pProperties[i], 0, sizeof pProperties[i]);
        std::snprintf(pProperties[i].extensionName,
                      sizeof pProperties[i].extensionName, "%s",
                      kDeviceExtensions[i].name);
        pProperties[i].specVersion = kDeviceExtensions[i].spec_version;
    }
    *pPropertyCount = count;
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
    aurora::trace::Span trace_span(
        "vkCreateDevice",
        aurora::trace::Args()
            .num("extensionCount",
                 pCreateInfo ? pCreateInfo->enabledExtensionCount : 0)
            .num("queueCreateInfoCount",
                 pCreateInfo ? pCreateInfo->queueCreateInfoCount : 0));
    (void)pAllocator;
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || !pDevice) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char* name = pCreateInfo->ppEnabledExtensionNames[i];
        if (!find_device_extension(name)) {
            ICD_ERROR("vkCreateDevice: device extension '%s' is not supported",
                      name);
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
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
    bool robust_requested = false;
    bool null_requested = false;
    bool bda_requested = false;
    if (pCreateInfo->pEnabledFeatures) {
        VkPhysicalDeviceFeatures f = *pCreateInfo->pEnabledFeatures;
        robust_requested = f.robustBufferAccess == VK_TRUE;
        // The optional core features that are executed: dynamic indexing of
        // buffer/image descriptor arrays, robust buffer access and precise
        // occlusion queries.
        f.robustBufferAccess = VK_FALSE;
        f.shaderStorageBufferArrayDynamicIndexing = VK_FALSE;
        f.shaderSampledImageArrayDynamicIndexing = VK_FALSE;
        f.shaderStorageImageArrayDynamicIndexing = VK_FALSE;
        f.occlusionQueryPrecise = VK_FALSE;
        f.sampleRateShading = VK_FALSE;
        f.shaderInt64 = VK_FALSE;
        f.shaderInt16 = VK_FALSE;
        f.shaderStorageImageExtendedFormats = VK_FALSE;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(&f);
        for (size_t i = 0; i < sizeof f; ++i) {
            if (p[i] != 0) {
                ICD_ERROR("vkCreateDevice: an optional VkPhysicalDeviceFeature "
                          "outside robustBufferAccess/descriptor-array "
                          "dynamic indexing/occlusionQueryPrecise is not "
                          "supported by the Aurora Vulkan ICD");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    auto nonzero = [](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i)
            if (b[i] != 0) return true;
        return false;
    };
    bool timeline_enabled = false;
    bool conditional_enabled = false;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
                const VkPhysicalDeviceFeatures2* f2 =
                    reinterpret_cast<const VkPhysicalDeviceFeatures2*>(s);
                VkPhysicalDeviceFeatures allowed_features = f2->features;
                robust_requested =
                    allowed_features.robustBufferAccess == VK_TRUE;
                allowed_features.robustBufferAccess = VK_FALSE;
                allowed_features.shaderStorageBufferArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.shaderSampledImageArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.shaderStorageImageArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.occlusionQueryPrecise = VK_FALSE;
                allowed_features.sampleRateShading = VK_FALSE;
                allowed_features.shaderInt64 = VK_FALSE;
                allowed_features.shaderInt16 = VK_FALSE;
                allowed_features.shaderStorageImageExtendedFormats = VK_FALSE;
                if (nonzero(&allowed_features,
                            sizeof allowed_features)) {
                    ICD_ERROR("vkCreateDevice: requested optional core "
                              "features are not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan11Features*>(s);
                VkPhysicalDeviceVulkan11Features allowed{};
                allowed.storageBuffer16BitAccess = VK_TRUE;
                allowed.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                const auto* want =
                    reinterpret_cast<const VkBool32*>(&f->storageBuffer16BitAccess);
                const auto* ok =
                    reinterpret_cast<const VkBool32*>(&allowed.storageBuffer16BitAccess);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceVulkan11Features,
                                          storageBuffer16BitAccess);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a Vulkan 1.1 feature in the "
                                  "chain is not supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan12Features*>(s);
                VkPhysicalDeviceVulkan12Features allowed{};
                allowed.timelineSemaphore = VK_TRUE;
                if (f->timelineSemaphore) timeline_enabled = true;
                allowed.shaderFloat16 = VK_TRUE;
                allowed.shaderInt8 = VK_TRUE;
                allowed.storageBuffer8BitAccess = VK_TRUE;
                allowed.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                allowed.descriptorIndexing = VK_TRUE;
                allowed.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                allowed.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingPartiallyBound = VK_TRUE;
                allowed.descriptorBindingVariableDescriptorCount = VK_TRUE;
                allowed.runtimeDescriptorArray = VK_TRUE;
                allowed.bufferDeviceAddress = VK_TRUE;
                if (f->bufferDeviceAddress) bda_requested = true;
                allowed.subgroupBroadcastDynamicId = VK_TRUE;
                const auto* want = reinterpret_cast<const VkBool32*>(
                    &f->samplerMirrorClampToEdge);  // first feature field
                const auto* ok = reinterpret_cast<const VkBool32*>(
                    &allowed.samplerMirrorClampToEdge);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceVulkan12Features,
                                          samplerMirrorClampToEdge);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a Vulkan 1.2 feature in the "
                                  "chain is not supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan13Features*>(s);
                VkPhysicalDeviceVulkan13Features allowed{};
                allowed.synchronization2 = VK_TRUE;
                allowed.shaderIntegerDotProduct = VK_TRUE;
                allowed.dynamicRendering = VK_TRUE;
                const auto* want = reinterpret_cast<const VkBool32*>(
                    &f->robustImageAccess);
                const auto* ok = reinterpret_cast<const VkBool32*>(
                    &allowed.robustImageAccess);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceVulkan13Features,
                                          robustImageAccess);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a Vulkan 1.3 feature in the "
                                  "chain is not supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderFloat16Int8Features*>(s);
                if (f->shaderFloat16 || f->shaderInt8) {
                    // Both are advertised and lowered; nothing to reject.
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevice16BitStorageFeatures*>(s);
                if (f->storagePushConstant16 || f->storageInputOutput16) {
                    ICD_ERROR("vkCreateDevice: storagePushConstant16 and "
                              "storageInputOutput16 are not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevice8BitStorageFeatures*>(s);
                if (f->storagePushConstant8) {
                    ICD_ERROR("vkCreateDevice: storagePushConstant8 is not "
                              "supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
                // Exactly one supported flag; any true value is the
                // advertised dynamicRendering feature.
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
                // Exactly one supported flag in each of these structs; any
                // non-zero value is the advertised feature.
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceTimelineSemaphoreFeatures*>(s);
                if (f->timelineSemaphore) timeline_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(s);
                if (f->cooperativeMatrixRobustBufferAccess &&
                    !f->cooperativeMatrix) {
                    ICD_ERROR("vkCreateDevice: "
                              "cooperativeMatrixRobustBufferAccess requires "
                              "cooperativeMatrix");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->cooperativeMatrix) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_KHR_cooperative_matrix") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: cooperativeMatrix requires "
                                  "the VK_KHR_cooperative_matrix extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDescriptorIndexingFeatures*>(s);
                VkPhysicalDeviceDescriptorIndexingFeatures allowed{};
                allowed.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                allowed.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingPartiallyBound = VK_TRUE;
                allowed.descriptorBindingVariableDescriptorCount = VK_TRUE;
                allowed.runtimeDescriptorArray = VK_TRUE;
                const auto* want = reinterpret_cast<const VkBool32*>(
                    &f->shaderInputAttachmentArrayDynamicIndexing);
                const auto* ok = reinterpret_cast<const VkBool32*>(
                    &allowed.shaderInputAttachmentArrayDynamicIndexing);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceDescriptorIndexingFeatures,
                                          shaderInputAttachmentArrayDynamicIndexing);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a descriptor-indexing "
                                  "feature in the chain is not supported "
                                  "(only storage-buffer arrays, runtime "
                                  "arrays, partial binding, update-after-bind "
                                  "and variable descriptor count)");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceBufferDeviceAddressFeatures*>(s);
                if (f->bufferDeviceAddressCaptureReplay ||
                    f->bufferDeviceAddressMultiDevice) {
                    ICD_ERROR("vkCreateDevice: bufferDeviceAddress capture "
                              "replay and multi-device are not implemented");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->bufferDeviceAddress) bda_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceRobustness2FeaturesEXT*>(s);
                if (f->robustBufferAccess2 || f->robustImageAccess2) {
                    ICD_ERROR("vkCreateDevice: robustness2 "
                              "robustBufferAccess2/robustImageAccess2 are not "
                              "implemented (core robustBufferAccess and "
                              "nullDescriptor are the supported slice)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->nullDescriptor) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_robustness2") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: nullDescriptor requires the "
                                  "VK_EXT_robustness2 extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    null_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(s);
                if (f->inheritedConditionalRendering) {
                    ICD_ERROR("vkCreateDevice: "
                              "inheritedConditionalRendering is not supported "
                              "(secondary command buffers are outside the "
                              "subset)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->conditionalRendering) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_conditional_rendering") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: conditionalRendering "
                                  "requires the VK_EXT_conditional_rendering "
                                  "extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    conditional_enabled = true;
                }
                break;
            }
            default:
                break;
        }
    }

    VkDevice_T* dev = new_obj<VkDevice_T>();
    dev->h.type = ObjType::Device;
    dev->instance = nullptr;
    dev->phys = physical_device();
    dev->props = g_physical.props;
    dev->timeline_semaphore = timeline_enabled;
    dev->conditional_rendering = conditional_enabled;
    dev->robust_buffer_access = robust_requested;
    dev->null_descriptor = null_requested;
    dev->buffer_device_address = bda_requested;
    const char* backend = backend_env();
    if (!backend || backend[0] == '\0' || std::strcmp(backend, "ref") == 0) {
        dev->backend = aurora::make_ref_backend();
    } else if (std::strcmp(backend, "sim") == 0) {
        std::string error;
        dev->backend = aurora::make_sim_backend(&error);
        if (!dev->backend) {
            ICD_ERROR("vkCreateDevice: AURORA_VK_BACKEND=sim: %s",
                      error.c_str());
            free_obj(dev);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        ICD_INFO("using the Verilator RTL simulator backend");
    } else {
        ICD_ERROR("vkCreateDevice: unknown AURORA_VK_BACKEND '%s' (expected "
                  "'ref' or 'sim')",
                  backend);
        free_obj(dev);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (dev->backend && dev->backend->requires_narrow_addresses() &&
        dev->buffer_device_address) {
        // G5.xb: give allocations deterministic 64-bit image addresses so
        // vkGetBufferDeviceAddress values are directly usable by the RTL
        // physical-storage-buffer path without rewriting pointer graphs.
        dev->memory.use_image_address_space(aurora::abi::SIM_IMAGE_BUFFER_BASE,
                                            aurora::abi::SIM_IMAGE_BYTES);
    }
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
        dev->enabled_extensions.insert(
            pCreateInfo->ppEnabledExtensionNames[i]);
    set_loader_magic_value(&dev->queue);
    dev->queue.h.magic = kMagic;
    dev->queue.h.type = ObjType::Queue;
    dev->queue.device = dev;
    *pDevice = reinterpret_cast<VkDevice>(dev);
    trace_span.arg(aurora::trace::Args()
                       .u64("device", reinterpret_cast<uintptr_t>(dev))
                       .str("backend", dev->backend->name()));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device)) return;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    std::string scratch_err;
    if (d->robust_load_addr)
        d->memory.release(d->robust_load_addr, &scratch_err);
    if (d->robust_store_addr)
        d->memory.release(d->robust_store_addr, &scratch_err);
    if (d->zero_texel_addr)
        d->memory.release(d->zero_texel_addr, &scratch_err);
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

namespace {
// Timeline semaphore helpers.  Queue submission is synchronous, so a wait
// normally returns immediately; a host signal from another thread wakes it.
// The cap makes a queue-side wait on a value that no submission can produce
// fail with VK_ERROR_DEVICE_LOST instead of hanging the process forever.
constexpr auto kTimelineWaitLimit = std::chrono::seconds(10);

bool timeline_wait(VkSemaphore_T* s, uint64_t value) {
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) return true;
    std::unique_lock<std::mutex> lock(s->mutex);
    if (s->value >= value) return true;
    const auto deadline = std::chrono::steady_clock::now() + kTimelineWaitLimit;
    while (s->value < value) {
        if (s->cv.wait_until(lock, deadline) == std::cv_status::timeout)
            return s->value >= value;
    }
    return true;
}

// Applies an already-validated signal.  A concurrent host signal can raise the
// counter between validation and application; the counter never decreases and
// the submission is still considered retired.
void timeline_signal(VkSemaphore_T* s, uint64_t value) {
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        if (value > s->value) s->value = value;
    }
    s->cv.notify_all();
}

const VkTimelineSemaphoreSubmitInfo* timeline_submit_info(const void* pnext) {
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pnext);
         b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
            return reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(b);
    }
    return nullptr;
}

VkResult check_semaphore(const VkSemaphore& sem, VkDevice_T* device,
                         VkSemaphore_T** out, const char* what) {
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(sem);
    if (!is_obj(&s->h, ObjType::Semaphore)) {
        ICD_ERROR("%s: invalid semaphore", what);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (s->device != device) {
        ICD_ERROR("%s: semaphore belongs to a different device", what);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out = s;
    return VK_SUCCESS;
}

// Applies one queue-submission signal.  On the RTL SimBackend a timeline
// signal is committed through a real CP FENCE command before the host counter
// advances; if that device-side signal fails, the submit fails and the host
// value is not published.
bool queue_signal(VkDevice_T* d, VkSemaphore_T* s, uint64_t value,
                  const char* what) {
    if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
        std::string error;
        if (d->backend && !d->backend->signal_timeline(value, &error)) {
            ICD_ERROR("%s: device timeline signal %llu failed: %s", what,
                      static_cast<unsigned long long>(value),
                      error.c_str());
            d->lost = true;
            return false;
        }
        timeline_signal(s, value);
    } else {
        std::lock_guard<std::mutex> lock(s->mutex);
        s->binary_signaled = true;
    }
    return true;
}
}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit(VkQueue queue, uint32_t submitCount,
              const VkSubmitInfo* pSubmits, VkFence fence) {
    aurora::trace::Span trace_span(
        "vkQueueSubmit",
        aurora::trace::Args()
            .num("submitCount", submitCount)
            .u64("fence", reinterpret_cast<uintptr_t>(fence)));
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueSubmit: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && !pSubmits) return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* fence_obj = nullptr;
    if (fence) {
        fence_obj = reinterpret_cast<VkFence_T*>(fence);
        if (!is_obj(&fence_obj->h, ObjType::Fence) ||
            fence_obj->device != d) {
            ICD_ERROR("vkQueueSubmit: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }

    uint64_t batch_commands = 0;
    uint32_t batch_wait_semaphores = 0, batch_signal_semaphores = 0;
    for (uint32_t i = 0; i < submitCount; ++i) {
        batch_commands += pSubmits[i].commandBufferCount;
        batch_wait_semaphores += pSubmits[i].waitSemaphoreCount;
        batch_signal_semaphores += pSubmits[i].signalSemaphoreCount;
    }
    trace_span.arg(aurora::trace::Args()
                       .num("batchSize",
                            static_cast<int64_t>(batch_commands))
                       .num("waitSemaphoreCount", batch_wait_semaphores)
                       .num("signalSemaphoreCount", batch_signal_semaphores));

    // Validate the whole call before touching the device.  In particular, a
    // rejected timeline signal value must not run command buffers or signal
    // any other semaphore.  `staged` carries the highest value a submission
    // in this call has already promised to the same semaphore, so signalling
    // 5 then 4 in one vkQueueSubmit is rejected as non-monotonic.
    std::map<VkSemaphore_T*, uint64_t> staged;
    auto stage_signal = [&](VkSemaphore_T* semp, uint64_t value) {
        auto it = staged.find(semp);
        if (it == staged.end()) {
            uint64_t current = 0;
            {
                std::lock_guard<std::mutex> lock(semp->mutex);
                current = semp->value;
            }
            it = staged.emplace(semp, current).first;
        }
        if (value <= it->second) {
            ICD_ERROR("vkQueueSubmit: timeline signal value %llu for "
                      "semaphore %p is not greater than the current/queued "
                      "value %llu",
                      static_cast<unsigned long long>(value), (void*)semp,
                      static_cast<unsigned long long>(it->second));
            return false;
        }
        it->second = value;
        return true;
    };
    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo& s = pSubmits[i];
        if (s.waitSemaphoreCount > 0 && !s.pWaitSemaphores) {
            ICD_ERROR("vkQueueSubmit: pWaitSemaphores is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.signalSemaphoreCount > 0 && !s.pSignalSemaphores) {
            ICD_ERROR("vkQueueSubmit: pSignalSemaphores is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.commandBufferCount > 0 && !s.pCommandBuffers) {
            ICD_ERROR("vkQueueSubmit: pCommandBuffers is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const VkTimelineSemaphoreSubmitInfo* tsi =
            timeline_submit_info(s.pNext);
        if (tsi) {
            if (tsi->waitSemaphoreValueCount != s.waitSemaphoreCount ||
                tsi->signalSemaphoreValueCount != s.signalSemaphoreCount ||
                (s.waitSemaphoreCount > 0 &&
                 !tsi->pWaitSemaphoreValues) ||
                (s.signalSemaphoreCount > 0 &&
                 !tsi->pSignalSemaphoreValues)) {
                ICD_ERROR("vkQueueSubmit: VkTimelineSemaphoreSubmitInfo value "
                          "counts (%u/%u) do not match the semaphore counts "
                          "(%u/%u)",
                          tsi->waitSemaphoreValueCount,
                          tsi->signalSemaphoreValueCount,
                          s.waitSemaphoreCount, s.signalSemaphoreCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        for (uint32_t w = 0; w < s.waitSemaphoreCount; ++w) {
            VkSemaphore_T* semp = nullptr;
            VkResult sr = check_semaphore(s.pWaitSemaphores[w], d, &semp,
                                          "vkQueueSubmit");
            if (sr != VK_SUCCESS) return sr;
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE && !tsi) {
                ICD_ERROR("vkQueueSubmit: a timeline wait requires "
                          "VkTimelineSemaphoreSubmitInfo with a value for "
                          "every wait semaphore");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        std::set<VkSemaphore_T*> signals;
        for (uint32_t sn = 0; sn < s.signalSemaphoreCount; ++sn) {
            VkSemaphore_T* semp = nullptr;
            VkResult sr = check_semaphore(s.pSignalSemaphores[sn], d, &semp,
                                          "vkQueueSubmit");
            if (sr != VK_SUCCESS) return sr;
            if (!signals.insert(semp).second) {
                ICD_ERROR("vkQueueSubmit: semaphore %p is signalled more than "
                          "once in one submission", (void*)semp);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
                if (!tsi) {
                    ICD_ERROR("vkQueueSubmit: a timeline signal requires "
                              "VkTimelineSemaphoreSubmitInfo with a value for "
                              "every signal semaphore");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!stage_signal(semp, tsi->pSignalSemaphoreValues[sn]))
                    return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        for (uint32_t c = 0; c < s.commandBufferCount; ++c) {
            VkCommandBuffer cb = s.pCommandBuffers[c];
            if (!is_obj(reinterpret_cast<ObjHeader*>(cb),
                        ObjType::CommandBuffer)) {
                ICD_ERROR("vkQueueSubmit: invalid command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(cb);
            if (cmd->device != d) {
                ICD_ERROR("vkQueueSubmit: command buffer belongs to a "
                          "different device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->is_secondary) {
                ICD_ERROR("vkQueueSubmit: secondary command buffers cannot be "
                          "submitted directly; execute them from a primary "
                          "command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!cmd->executable) {
                ICD_ERROR("vkQueueSubmit: command buffer was not ended");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }

    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo& s = pSubmits[i];
        aurora::trace::Span batch_span(
            "vkQueueSubmit.batch",
            aurora::trace::Args()
                .num("submitIndex", i)
                .num("commandBufferCount", s.commandBufferCount)
                .num("waitSemaphoreCount", s.waitSemaphoreCount)
                .num("signalSemaphoreCount", s.signalSemaphoreCount));
        const VkTimelineSemaphoreSubmitInfo* tsi =
            timeline_submit_info(s.pNext);
        for (uint32_t w = 0; w < s.waitSemaphoreCount; ++w) {
            VkSemaphore_T* semp = nullptr;
            VkResult sr = check_semaphore(s.pWaitSemaphores[w], d, &semp,
                                          "vkQueueSubmit");
            if (sr != VK_SUCCESS) return sr;
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
                const uint64_t wait_value =
                    tsi->pWaitSemaphoreValues[w];
                if (!timeline_wait(semp, wait_value)) {
                    ICD_ERROR("vkQueueSubmit: timeline wait for value %llu "
                              "timed out; the value cannot be reached",
                              static_cast<unsigned long long>(wait_value));
                    if (fence_obj) fence_obj->signaled = true;
                    return VK_ERROR_DEVICE_LOST;
                }
            }
        }
        for (uint32_t c = 0; c < s.commandBufferCount; ++c) {
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(
                s.pCommandBuffers[c]);
            std::string error;
            VkResult r = execute_command_buffer(d, cmd, &error);
            if (r != VK_SUCCESS) {
                ICD_ERROR("%s", error.c_str());
                d->lost = true;
                if (fence_obj) fence_obj->signaled = true;
                return r;
            }
        }
        // Only a fully successful submission publishes its signals.  Earlier
        // submissions in the same call have already retired, so their signals
        // stay visible (and can satisfy a later wait in this batch).
        for (uint32_t sn = 0; sn < s.signalSemaphoreCount; ++sn) {
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                s.pSignalSemaphores[sn]);
            const uint64_t value =
                (tsi && semp->type == VK_SEMAPHORE_TYPE_TIMELINE)
                    ? tsi->pSignalSemaphoreValues[sn]
                    : 0;
            if (!queue_signal(d, semp, value, "vkQueueSubmit")) {
                if (fence_obj) fence_obj->signaled = true;
                return VK_ERROR_DEVICE_LOST;
            }
        }
    }
    if (fence_obj) fence_obj->signaled = true;
    trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
               const VkSubmitInfo2* pSubmits, VkFence fence) {
    aurora::trace::Span trace_span(
        "vkQueueSubmit2",
        aurora::trace::Args()
            .num("submitCount", submitCount)
            .u64("fence", reinterpret_cast<uintptr_t>(fence)));
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueSubmit2: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && !pSubmits) return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* fence_obj = nullptr;
    if (fence) {
        fence_obj = reinterpret_cast<VkFence_T*>(fence);
        if (!is_obj(&fence_obj->h, ObjType::Fence) ||
            fence_obj->device != d) {
            ICD_ERROR("vkQueueSubmit2: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }

    uint64_t batch_commands = 0;
    for (uint32_t i = 0; i < submitCount; ++i)
        batch_commands += pSubmits[i].commandBufferInfoCount;
    trace_span.arg(aurora::trace::Args().num(
        "batchSize", static_cast<int64_t>(batch_commands)));

    std::map<VkSemaphore_T*, uint64_t> staged;
    auto stage_signal = [&](VkSemaphore_T* semp, uint64_t value) {
        auto it = staged.find(semp);
        if (it == staged.end()) {
            uint64_t current = 0;
            {
                std::lock_guard<std::mutex> lock(semp->mutex);
                current = semp->value;
            }
            it = staged.emplace(semp, current).first;
        }
        if (value <= it->second) {
            ICD_ERROR("vkQueueSubmit2: timeline signal value %llu for "
                      "semaphore %p is not greater than the current/queued "
                      "value %llu",
                      static_cast<unsigned long long>(value), (void*)semp,
                      static_cast<unsigned long long>(it->second));
            return false;
        }
        it->second = value;
        return true;
    };
    // A sync2 binary semaphore uses an implicit value and must pass 0.
    // Timeline waits/signals may not name the host pipeline stage.
    auto validate_info = [&](const VkSemaphoreSubmitInfo& info,
                             bool wait) -> VkResult {
        VkSemaphore_T* semp = nullptr;
        VkResult sr = check_semaphore(info.semaphore, d, &semp,
                                      "vkQueueSubmit2");
        if (sr != VK_SUCCESS) return sr;
        if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            if (info.stageMask & VK_PIPELINE_STAGE_2_HOST_BIT) {
                ICD_ERROR("vkQueueSubmit2: a timeline semaphore %s may not "
                          "use VK_PIPELINE_STAGE_2_HOST_BIT",
                          wait ? "wait" : "signal");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else if (info.value != 0) {
            ICD_ERROR("vkQueueSubmit2: binary semaphore %s has implicit value "
                      "0 but %llu was supplied",
                      wait ? "wait" : "signal",
                      static_cast<unsigned long long>(info.value));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        return VK_SUCCESS;
    };

    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo2& s = pSubmits[i];
        if (s.waitSemaphoreInfoCount > 0 && !s.pWaitSemaphoreInfos) {
            ICD_ERROR("vkQueueSubmit2: pWaitSemaphoreInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.signalSemaphoreInfoCount > 0 && !s.pSignalSemaphoreInfos) {
            ICD_ERROR("vkQueueSubmit2: pSignalSemaphoreInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.commandBufferInfoCount > 0 && !s.pCommandBufferInfos) {
            ICD_ERROR("vkQueueSubmit2: pCommandBufferInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t w = 0; w < s.waitSemaphoreInfoCount; ++w) {
            VkResult sr = validate_info(s.pWaitSemaphoreInfos[w], true);
            if (sr != VK_SUCCESS) return sr;
        }
        std::set<VkSemaphore_T*> signals;
        for (uint32_t sn = 0; sn < s.signalSemaphoreInfoCount; ++sn) {
            const VkSemaphoreSubmitInfo& info = s.pSignalSemaphoreInfos[sn];
            VkResult sr = validate_info(info, false);
            if (sr != VK_SUCCESS) return sr;
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                info.semaphore);
            if (!signals.insert(semp).second) {
                ICD_ERROR("vkQueueSubmit2: semaphore %p is signalled more than "
                          "once in one submission", (void*)semp);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE &&
                !stage_signal(semp, info.value))
                return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t c = 0; c < s.commandBufferInfoCount; ++c) {
            VkCommandBuffer cb = reinterpret_cast<VkCommandBuffer>(
                s.pCommandBufferInfos[c].commandBuffer);
            if (!is_obj(reinterpret_cast<ObjHeader*>(cb),
                        ObjType::CommandBuffer)) {
                ICD_ERROR("vkQueueSubmit2: invalid command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(cb);
            if (cmd->device != d) {
                ICD_ERROR("vkQueueSubmit2: command buffer belongs to a "
                          "different device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->is_secondary) {
                ICD_ERROR("vkQueueSubmit2: secondary command buffers cannot be "
                          "submitted directly; execute them from a primary "
                          "command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!cmd->executable) {
                ICD_ERROR("vkQueueSubmit2: command buffer was not ended");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }

    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo2& s = pSubmits[i];
        aurora::trace::Span batch_span(
            "vkQueueSubmit2.batch",
            aurora::trace::Args()
                .num("submitIndex", i)
                .num("commandBufferCount", s.commandBufferInfoCount)
                .num("waitSemaphoreCount", s.waitSemaphoreInfoCount)
                .num("signalSemaphoreCount", s.signalSemaphoreInfoCount));
        for (uint32_t w = 0; w < s.waitSemaphoreInfoCount; ++w) {
            const VkSemaphoreSubmitInfo& info = s.pWaitSemaphoreInfos[w];
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                info.semaphore);
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE &&
                !timeline_wait(semp, info.value)) {
                ICD_ERROR("vkQueueSubmit2: timeline wait for value %llu timed "
                          "out",
                          static_cast<unsigned long long>(info.value));
                if (fence_obj) fence_obj->signaled = true;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        for (uint32_t c = 0; c < s.commandBufferInfoCount; ++c) {
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(
                s.pCommandBufferInfos[c].commandBuffer);
            std::string error;
            VkResult r = execute_command_buffer(d, cmd, &error);
            if (r != VK_SUCCESS) {
                ICD_ERROR("%s", error.c_str());
                d->lost = true;
                if (fence_obj) fence_obj->signaled = true;
                return r;
            }
        }
        for (uint32_t sn = 0; sn < s.signalSemaphoreInfoCount; ++sn) {
            const VkSemaphoreSubmitInfo& info = s.pSignalSemaphoreInfos[sn];
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                info.semaphore);
            const uint64_t value =
                semp->type == VK_SEMAPHORE_TYPE_TIMELINE ? info.value : 0;
            if (!queue_signal(d, semp, value, "vkQueueSubmit2")) {
                if (fence_obj) fence_obj->signaled = true;
                return VK_ERROR_DEVICE_LOST;
            }
        }
    }
    if (fence_obj) fence_obj->signaled = true;
    trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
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
    aurora::trace::Span trace_span(
        "vkCreateBuffer",
        aurora::trace::Args()
            .u64("requestedSize", pCreateInfo ? pCreateInfo->size : 0)
            .u64("usage", pCreateInfo ? pCreateInfo->usage : 0));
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
    trace_span.arg(aurora::trace::Args()
                       .u64("buffer", reinterpret_cast<uintptr_t>(b))
                       .u64("size", b->size));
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

// VK_KHR_buffer_device_address / Vulkan 1.2 core.  Device memory is host
// memory whose address is the device virtual address, so the query is direct.
// Buffers must have been created with
// VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; the returned address is 16-byte
// aligned (the device-address alignment advertised by the implementation).
extern "C" VKAPI_ATTR VkDeviceAddress VKAPI_CALL
vkGetBufferDeviceAddress(VkDevice device,
                         const VkBufferDeviceAddressInfo* pInfo) {
    if (!valid_device(device) || !pInfo || !pInfo->buffer) {
        ICD_ERROR("vkGetBufferDeviceAddress: invalid buffer info");
        return 0;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (!dev->buffer_device_address) {
        ICD_ERROR("vkGetBufferDeviceAddress: the bufferDeviceAddress feature "
                  "was not enabled on this device");
        return 0;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pInfo->buffer);
    if (!is_obj(&b->h, ObjType::Buffer)) {
        ICD_ERROR("vkGetBufferDeviceAddress: invalid buffer handle");
        return 0;
    }
    if (!(b->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        ICD_ERROR("vkGetBufferDeviceAddress: buffer was not created with "
                  "VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT");
        return 0;
    }
    if (!b->bound) {
        ICD_ERROR("vkGetBufferDeviceAddress: buffer is not bound to memory");
        return 0;
    }
    return static_cast<VkDeviceAddress>(b->device_address);
}

extern "C" VKAPI_ATTR VkDeviceAddress VKAPI_CALL
vkGetBufferDeviceAddressKHR(VkDevice device,
                            const VkBufferDeviceAddressInfo* pInfo) {
    return vkGetBufferDeviceAddress(device, pInfo);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    aurora::trace::Span trace_span(
        "vkCreateImage",
        aurora::trace::Args()
            .num("width",
                 pCreateInfo ? static_cast<int64_t>(pCreateInfo->extent.width)
                             : 0)
            .num("height",
                 pCreateInfo ? static_cast<int64_t>(pCreateInfo->extent.height)
                             : 0)
            .num("format", pCreateInfo ? static_cast<int>(pCreateInfo->format)
                                       : 0));
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pImage)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO) {
        ICD_ERROR("vkCreateImage: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((pCreateInfo->format == VK_FORMAT_R8_UNORM ||
         pCreateInfo->format == VK_FORMAT_R16_UNORM ||
         pCreateInfo->format == VK_FORMAT_D16_UNORM) &&
        (pCreateInfo->usage &
         ~(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
           VK_IMAGE_USAGE_TRANSFER_DST_BIT)) != 0) {
        ICD_ERROR("vkCreateImage: R8/R16/D16_UNORM are shadow-sampled formats "
                  "only (no depth-attachment usage)");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (!is_supported_image_format(pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: format %d is not supported (RGBA8 UNORM/"
                  "UINT/SINT, A2B10G10R10_UNORM_PACK32, R8G8B8A8_SRGB, "
                  "R16G16B16A16_UNORM/SFLOAT/UINT/SINT, R32_UINT/SINT/SFLOAT, "
                  "BC1/BC2/BC3 RGBA and BC4/BC5, ASTC LDR 2D footprints "
                  "(4x4..12x12 UNORM/SRGB), D32_SFLOAT, D24_UNORM_S8_UINT or "
                  "D32_SFLOAT_S8_UINT); ASTC HDR, RGBA32F/RGBA32UI, "
                  "RGBA8_SNORM and R8/RG8 integer formats are rejected",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool volume_image = pCreateInfo->imageType == VK_IMAGE_TYPE_3D;
    if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D && !volume_image) {
        ICD_ERROR("vkCreateImage: only VK_IMAGE_TYPE_2D and VK_IMAGE_TYPE_3D "
                  "are supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (volume_image && !is_volume_image_format(pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: 3D images support only uncompressed "
                  "RGBA8 UNORM/SRGB/UINT/SINT, R8/R16/D16/D32 shadow formats "
                  "and bounded 2D-slice ASTC standard 2D footprints "
                  "(4x4..12x12 UNORM/SRGB); format %d rejected: BC/numeric/"
                  "non-standard ASTC/HDR or other formats are not supported "
                  "as volumes",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const uint32_t max_depth = aurora::abi::TEXTURE_MAX_DEPTH;
    if (pCreateInfo->extent.width == 0 || pCreateInfo->extent.height == 0 ||
        pCreateInfo->extent.width > 4096 || pCreateInfo->extent.height > 4096 ||
        (volume_image
             ? (pCreateInfo->extent.depth == 0 ||
                pCreateInfo->extent.depth > max_depth)
             : pCreateInfo->extent.depth != 1)) {
        ICD_ERROR("vkCreateImage: extent %ux%ux%u is outside the %s subset",
                  pCreateInfo->extent.width, pCreateInfo->extent.height,
                  pCreateInfo->extent.depth,
                  volume_image ? "3D 1..4096 x 1..4096 x 1..256" : "2D 1..4096");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t array_layers = pCreateInfo->arrayLayers;
    if (volume_image) {
        if (array_layers != 1) {
            ICD_ERROR("vkCreateImage: 3D images require arrayLayers=1 "
                      "(got %u; 3D array textures are not supported)",
                      array_layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else if (array_layers == 0 || array_layers > 64) {
        ICD_ERROR("vkCreateImage: arrayLayers %u is outside 1..64",
                  array_layers);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t max_mips = max_mip_levels_for(
        pCreateInfo->extent.width, pCreateInfo->extent.height,
        volume_image ? pCreateInfo->extent.depth : 1);
    if (pCreateInfo->mipLevels == 0 || pCreateInfo->mipLevels > max_mips) {
        ICD_ERROR("vkCreateImage: mipLevels %u is outside 1..%u for a %ux%u "
                  "image",
                  pCreateInfo->mipLevels, max_mips,
                  pCreateInfo->extent.width, pCreateInfo->extent.height);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->mipLevels != 1 &&
        (is_numeric_color_format(pCreateInfo->format) ||
         is_depth_image_format(pCreateInfo->format) ||
         is_integer_sampled_format(pCreateInfo->format))) {
        ICD_ERROR("vkCreateImage: %d mip levels are not supported for "
                  "numeric colour / depth / integer sampled images "
                  "(mipLevels must be 1)",
                  pCreateInfo->mipLevels);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool multisampled =
        pCreateInfo->samples == VK_SAMPLE_COUNT_4_BIT ||
        pCreateInfo->samples == VK_SAMPLE_COUNT_8_BIT;
    if (multisampled && pCreateInfo->mipLevels != 1) {
        ICD_ERROR("vkCreateImage: multisampled images cannot have mip levels");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT && !multisampled) {
        ICD_ERROR("vkCreateImage: sample count %d is not supported (only 1x, "
                  "fixed-pattern 4x and 8x attachments)",
                  static_cast<int>(pCreateInfo->samples));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR) {
        ICD_ERROR("vkCreateImage: only VK_IMAGE_TILING_LINEAR is supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!is_supported_image_usage(pCreateInfo->format, pCreateInfo->usage)) {
        ICD_ERROR("vkCreateImage: format %d with usage 0x%x is outside the "
                  "supported subset (colour: "
                  "RGBA8 UNORM/UINT/SINT: COLOR_ATTACHMENT(opaque only)/"
                  "TRANSFER_SRC|DST/SAMPLED/STORAGE; sRGB: "
                  "+COLOR_ATTACHMENT; RGB10A2/RGBA16: COLOR_ATTACHMENT "
                  "only; R32_UINT/SINT/SFLOAT, RGBA16F/UINT/SINT: "
                  "STORAGE|TRANSFER_SRC|TRANSFER_DST with STORAGE required; "
                  "depth: DEPTH_STENCIL_ATTACHMENT only)",
                  static_cast<int>(pCreateInfo->format),
                  static_cast<unsigned>(pCreateInfo->usage));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (volume_image) {
        const VkImageUsageFlags volume_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if ((pCreateInfo->usage & ~volume_usage) != 0) {
            ICD_ERROR("vkCreateImage: 3D images support only "
                      "SAMPLED/TRANSFER_SRC/TRANSFER_DST usage (no colour/"
                      "depth attachment or storage usage; usage 0x%x)",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT || multisampled) {
            ICD_ERROR("vkCreateImage: 3D images must be single-sampled "
                      "(samples=%d; MSAA volumes are not supported)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->flags != 0) {
            ICD_ERROR("vkCreateImage: 3D images require flags=0 (cube flags, "
                      "2D_ARRAY_COMPATIBLE and other create flags are "
                      "rejected; got 0x%x)",
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if ((pCreateInfo->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        // Storage images are single-layer, single-level, single-sample 2D
        // images over the bounded nine-format matrix (RGBA8 UNORM dual-use,
        // RGBA8 UINT/SINT dual-use, R32 UINT/SINT/SFLOAT, RGBA16F/UINT/SINT).
        // The shader addresses mip 0/layer 0 with the row-pitch descriptor.
        const bool storage_format_ok =
            is_storage_image_format(pCreateInfo->format);
        if (!storage_format_ok ||
            pCreateInfo->mipLevels != 1 || multisampled ||
            array_layers != 1) {
            ICD_ERROR("vkCreateImage: STORAGE usage requires a 1x, mipLevels=1, "
                      "arrayLayers=1 RGBA8_UNORM, RGBA8_UINT/SINT, "
                      "R32_UINT/SINT/SFLOAT, RGBA16F or RGBA16_UINT/SINT "
                      "2D image (format %d, %u mips, layers %u, 4x=%d)",
                      static_cast<int>(pCreateInfo->format),
                      pCreateInfo->mipLevels, array_layers,
                      multisampled ? 1 : 0);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    if (multisampled) {
        const bool msaa_color = is_color_attachment_format(pCreateInfo->format);
        const bool msaa_depth =
            pCreateInfo->format == VK_FORMAT_D32_SFLOAT ||
            is_stencil_image_format(pCreateInfo->format);
        if (!msaa_color && !msaa_depth) {
            ICD_ERROR("vkCreateImage: multisample MSAA is implemented only "
                      "for RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 colour and "
                      "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                      "(format %d)",
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const VkImageUsageFlags attachment_usage =
            is_depth_image_format(pCreateInfo->format)
                ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (pCreateInfo->usage != attachment_usage) {
            ICD_ERROR("vkCreateImage: 4x/8x images are render-pass "
                      "attachments only (usage 0x%x; no transfer or sampled "
                      "usage)",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (array_layers > 1) {
        if (multisampled) {
            ICD_ERROR("vkCreateImage: multisampled array images are not "
                      "supported (arrayLayers=%u, samples=%d)",
                      array_layers, static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkImageUsageFlags array_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if ((pCreateInfo->usage & ~array_usage) != 0) {
            ICD_ERROR("vkCreateImage: 2D array images support only "
                      "SAMPLED/TRANSFER_SRC/TRANSFER_DST usage (no colour/"
                      "depth attachment or storage usage)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->mipLevels != 1 &&
            (is_numeric_color_format(pCreateInfo->format) ||
             is_depth_image_format(pCreateInfo->format) ||
             is_integer_sampled_format(pCreateInfo->format))) {
            ICD_ERROR("vkCreateImage: arrayed %d images do not support mip "
                      "levels (mipLevels must be 1)",
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (!volume_image && pCreateInfo->flags != 0) {
        if (pCreateInfo->flags != VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) {
            if ((pCreateInfo->flags &
                 VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0) {
                ICD_ERROR("vkCreateImage: "
                          "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT is only "
                          "meaningful for 3D images, which are not supported; "
                          "create a 2D image with arrayLayers > 1 for a 2D "
                          "array");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            ICD_ERROR("vkCreateImage: image create flags 0x%x are not "
                      "supported (only VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT "
                      "alone is accepted)",
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // G6.6k: cube-compatible images are 2D images with a face layer count
        // that is a non-zero multiple of 6 up to the bounded 60-layer limit.
        if (array_layers < 6 || array_layers > 60 ||
            (array_layers % 6) != 0) {
            ICD_ERROR("vkCreateImage: cube-compatible arrayLayers %u must be "
                      "6..60 and a multiple of 6",
                      array_layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->extent.width != pCreateInfo->extent.height) {
            ICD_ERROR("vkCreateImage: cube-compatible images require square "
                      "faces (got %ux%u)",
                      pCreateInfo->extent.width, pCreateInfo->extent.height);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (multisampled) {
            ICD_ERROR("vkCreateImage: cube-compatible images cannot be "
                      "multisampled (samples=%d)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkImageUsageFlags cube_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if ((pCreateInfo->usage & ~cube_usage) != 0) {
            ICD_ERROR("vkCreateImage: cube-compatible images support only "
                      "SAMPLED/TRANSFER_SRC/TRANSFER_DST usage (no colour/"
                      "depth attachment or storage usage)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const bool depth_format = is_depth_image_format(pCreateInfo->format);
    const bool storage_only_format = is_storage_only_format(pCreateInfo->format);
    if (storage_only_format) {
        if (!is_storage_image_layout(pCreateInfo->initialLayout)) {
            ICD_ERROR("vkCreateImage: storage-only format %d initialLayout %d "
                      "is not supported (UNDEFINED/GENERAL/TRANSFER_SRC/"
                      "TRANSFER_DST only)",
                      static_cast<int>(pCreateInfo->format),
                      static_cast<int>(pCreateInfo->initialLayout));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    } else if (depth_format
            ? !is_supported_depth_layout(pCreateInfo->initialLayout)
            : !is_supported_color_layout(pCreateInfo->initialLayout)) {
        ICD_ERROR("vkCreateImage: initialLayout %d is not supported",
                  static_cast<int>(pCreateInfo->initialLayout));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->sharingMode != VK_SHARING_MODE_EXCLUSIVE) {
        ICD_ERROR("vkCreateImage: only VK_SHARING_MODE_EXCLUSIVE is supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImage_T* img = new_obj<VkImage_T>();
    img->h.type = ObjType::Image;
    img->device = reinterpret_cast<VkDevice_T*>(device);
    img->info = *pCreateInfo;
    img->info.pNext = nullptr;  // do not retain caller-owned chain storage
    img->info.pQueueFamilyIndices = nullptr;
    const uint32_t samples = multisampled
        ? static_cast<uint32_t>(pCreateInfo->samples)
        : 1u;
    const bool compressed_format =
        is_compressed_image_format(pCreateInfo->format);
    img->row_pitch = compressed_format
        ? static_cast<VkDeviceSize>(format_row_bytes(
              pCreateInfo->format, pCreateInfo->extent.width))
        : static_cast<VkDeviceSize>(pCreateInfo->extent.width) *
              format_bytes_per_pixel(pCreateInfo->format) * samples;
    img->size = image_layer_size(img) * array_layers;
    img->layout = pCreateInfo->initialLayout;
    *pImage = reinterpret_cast<VkImage>(img);
    trace_span.arg(aurora::trace::Args()
                       .u64("image", reinterpret_cast<uintptr_t>(img))
                       .u64("size", img->size));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImage(VkDevice device, VkImage image,
               const VkAllocationCallbacks* pAllocator) {
    if (!valid_device(device) || !image) return;
    (void)pAllocator;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (is_obj(&img->h, ObjType::Image)) free_obj(img);
}

static VkDeviceSize image_bind_alignment(const VkImage_T* img) {
    const uint32_t samples = image_sample_count(img);
    if (samples == 4 || samples == 8) {
        if (!is_depth_image_format(img->info.format)) {
            // The ROP addresses MSAA colour tables directly from the image
            // base; every pixel's N samples must stay inside one 64-byte line.
            return static_cast<VkDeviceSize>(samples) *
                   format_bytes_per_pixel(img->info.format);
        }
        if (img->info.format == VK_FORMAT_D24_UNORM_S8_UINT) {
            return static_cast<VkDeviceSize>(samples) * 4;
        }
    }
    return 16;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(
    VkDevice device, VkImage image, VkMemoryRequirements* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(pMemoryRequirements, 0, sizeof *pMemoryRequirements);
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image)) return;
    pMemoryRequirements->size = img->size;
    pMemoryRequirements->alignment = image_bind_alignment(img);
    pMemoryRequirements->memoryTypeBits = 1;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                  VkDeviceSize memoryOffset) {
    if (!valid_device(device) || !image || !memory)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&img->h, ObjType::Image) ||
        !is_obj(&m->h, ObjType::DeviceMemory))
        return VK_ERROR_INITIALIZATION_FAILED;
    const VkDeviceSize required_alignment = image_bind_alignment(img);
    if (memoryOffset % required_alignment != 0) {
        ICD_ERROR("vkBindImageMemory: offset must be %llu-byte aligned for "
                  "this image format/sample count",
                  static_cast<unsigned long long>(required_alignment));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (memoryOffset > m->size || img->size > m->size - memoryOffset) {
        ICD_ERROR("vkBindImageMemory: image does not fit in the memory");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    img->bound = true;
    img->memory = m;
    img->memory_offset = memoryOffset;
    img->device_address = m->base + memoryOffset;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
                  const VkAllocationCallbacks* pAllocator,
                  VkImageView* pView) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pView)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(pCreateInfo->image);
    if (!is_obj(&img->h, ObjType::Image)) {
        ICD_ERROR("vkCreateImageView: invalid image");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_CUBE &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_3D) {
        ICD_ERROR("vkCreateImageView: only 2D, 2D_ARRAY, CUBE, CUBE_ARRAY and "
                  "3D views are supported (got %d; 1D rejected)",
                  static_cast<int>(pCreateInfo->viewType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->format != img->info.format) {
        ICD_ERROR("vkCreateImageView: format %d does not match image format %d",
                  static_cast<int>(pCreateInfo->format),
                  static_cast<int>(img->info.format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const VkImageSubresourceRange& r = pCreateInfo->subresourceRange;
    const VkImageAspectFlags expected_aspect =
        is_depth_image_format(img->info.format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                : VK_IMAGE_ASPECT_COLOR_BIT;
    const uint32_t image_mips =
        img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t image_layers = image_array_layers(img);
    const bool volume_image = img->info.imageType == VK_IMAGE_TYPE_3D;
    const bool volume_view = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_3D;
    const bool cube_view = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE;
    const bool cube_array_view =
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    const bool array_view =
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
        cube_view || cube_array_view;
    if (volume_view != volume_image) {
        ICD_ERROR("vkCreateImageView: 3D views require a VK_IMAGE_TYPE_3D "
                  "image and 3D images require VK_IMAGE_VIEW_TYPE_3D "
                  "(2D/2D_ARRAY/CUBE compatibility views are not supported)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (r.aspectMask != expected_aspect || r.baseMipLevel != 0 ||
        r.levelCount == 0 || r.levelCount > image_mips ||
        r.baseArrayLayer >= image_layers || r.layerCount == 0 ||
        r.layerCount > image_layers - r.baseArrayLayer ||
        (array_view && r.levelCount != image_mips) ||
        (!array_view && r.layerCount != 1) ||
        (volume_view && (r.baseArrayLayer != 0 || r.layerCount != 1))) {
        ICD_ERROR("vkCreateImageView: unsupported %s subresource (base mip 0, "
                  "levels 1..%u, layers %u..%u of %u; 2D views select one "
                  "layer; 2D_ARRAY/CUBE/CUBE_ARRAY views need the full mip "
                  "range; 3D views select layer 0 only)",
                  expected_aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? "depth"
                                                               : "colour",
                  image_mips, r.baseArrayLayer,
                  static_cast<unsigned>(r.layerCount), image_layers);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (cube_view || cube_array_view) {
        const bool cube_image =
            (img->info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        if (!cube_image) {
            ICD_ERROR("vkCreateImageView: CUBE/CUBE_ARRAY views require an "
                      "image created with "
                      "VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((r.baseArrayLayer % 6) != 0 ||
            (cube_view && r.layerCount != 6) ||
            (cube_array_view && (r.layerCount % 6) != 0)) {
            ICD_ERROR("vkCreateImageView: cube view baseArrayLayer %u must be "
                      "a multiple of 6; CUBE layerCount must be 6 and "
                      "CUBE_ARRAY layerCount a multiple of 6 (got %u)",
                      r.baseArrayLayer, static_cast<unsigned>(r.layerCount));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const VkComponentMapping& cm = pCreateInfo->components;
    if (cm.r != VK_COMPONENT_SWIZZLE_IDENTITY ||
        cm.g != VK_COMPONENT_SWIZZLE_IDENTITY ||
        cm.b != VK_COMPONENT_SWIZZLE_IDENTITY ||
        cm.a != VK_COMPONENT_SWIZZLE_IDENTITY) {
        ICD_ERROR("vkCreateImageView: component swizzles are not supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImageView_T* v = new_obj<VkImageView_T>();
    v->h.type = ObjType::ImageView;
    v->device = reinterpret_cast<VkDevice_T*>(device);
    v->image = img;
    v->format = pCreateInfo->format;
    v->view_type = pCreateInfo->viewType;
    v->mip_levels = r.levelCount ? r.levelCount : 1;
    v->base_array_layer = r.baseArrayLayer;
    v->layer_count = r.layerCount ? r.layerCount : 1;
    *pView = reinterpret_cast<VkImageView>(v);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImageView(VkDevice device, VkImageView imageView,
                   const VkAllocationCallbacks* pAllocator) {
    if (!valid_device(device) || !imageView) return;
    (void)pAllocator;
    VkImageView_T* v = reinterpret_cast<VkImageView_T*>(imageView);
    if (is_obj(&v->h, ObjType::ImageView)) free_obj(v);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout(
    VkDevice device, VkImage image, const VkImageSubresource* pSubresource,
    VkSubresourceLayout* pLayout) {
    if (!valid_device(device) || !pLayout) return;
    std::memset(pLayout, 0, sizeof *pLayout);
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !pSubresource) return;
    const VkImageAspectFlags expected_aspect =
        is_depth_image_format(img->info.format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                : VK_IMAGE_ASPECT_COLOR_BIT;
    const uint32_t mips = img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(img);
    if (pSubresource->aspectMask != expected_aspect ||
        pSubresource->mipLevel >= mips ||
        pSubresource->arrayLayer >= layers) {
        ICD_ERROR("vkGetImageSubresourceLayout: mip level must be 0..%u and "
                  "layer 0..%u of the image's aspect",
                  mips - 1, layers - 1);
        return;
    }
    const uint32_t mip = pSubresource->mipLevel;
    const uint64_t off = image_subresource_offset(img,
                                                  pSubresource->arrayLayer,
                                                  mip);
    pLayout->offset = off;
    pLayout->rowPitch = image_mip_pitch(img, mip);
    if (img->info.imageType == VK_IMAGE_TYPE_3D) {
        // Volume contract: each mip packs its depth_i z-slices tightly; a
        // slice is rowPitch * blockRows bytes and depthPitch is that stride.
        // arrayPitch is unused for 3D images (0).
        pLayout->size = image_mip_size(img, mip);
        pLayout->arrayPitch = 0;
        pLayout->depthPitch = image_mip_slice_size(img, mip);
    } else {
        pLayout->size = image_mip_slice_size(img, mip);
        pLayout->arrayPitch = image_layer_size(img);
        pLayout->depthPitch = image_layer_size(img);
    }
}

// ---------------------------------------------------------------------------
// Render passes / framebuffers
// ---------------------------------------------------------------------------

static VkResult create_render_pass_impl(
    VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
    const VkSubpassDescriptionDepthStencilResolve* ds_resolve_from_rp2,
    VkRenderPass* pRenderPass) {
    if (!valid_device(device) || !pCreateInfo || !pRenderPass)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO) {
        ICD_ERROR("vkCreateRenderPass: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pNext) {
        ICD_ERROR("vkCreateRenderPass: render-pass pNext chains are not "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->attachmentCount < 1 ||
        pCreateInfo->attachmentCount > 10) {
        ICD_ERROR("vkCreateRenderPass: 1..4 colour attachments, an optional "
                  "depth attachment, up to four per-attachment 1x colour "
                  "resolve attachments and an optional depth/stencil resolve "
                  "attachment are supported (got %u)",
                  pCreateInfo->attachmentCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->subpassCount < 1 || pCreateInfo->subpassCount > 4) {
        ICD_ERROR("vkCreateRenderPass: 1..4 subpasses are supported (got %u)",
                  pCreateInfo->subpassCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pCreateInfo->pAttachments || !pCreateInfo->pSubpasses)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->dependencyCount > 0 && !pCreateInfo->pDependencies) {
        ICD_ERROR("vkCreateRenderPass: null pDependencies with dependencyCount "
                  "%u", pCreateInfo->dependencyCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t subpass_count = pCreateInfo->subpassCount;
    // Validate the basic shape of every subpass and determine the canonical
    // colour attachment count (highest referenced colour index + 1).
    uint32_t color_count = 0;
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const VkSubpassDescription& sp = pCreateInfo->pSubpasses[s];
        if (sp.pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
            ICD_ERROR("vkCreateRenderPass: subpass %u is not a graphics "
                      "subpass", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (sp.colorAttachmentCount < 1 || sp.colorAttachmentCount > 4 ||
            !sp.pColorAttachments) {
            ICD_ERROR("vkCreateRenderPass: subpass %u needs 1..4 colour "
                      "attachment references (got %u)", s,
                      sp.colorAttachmentCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i) {
            const VkAttachmentReference& r = sp.pColorAttachments[i];
            if (r.attachment >= 16) {
                ICD_ERROR("vkCreateRenderPass: subpass %u colour reference %u "
                          "attachment %u is out of range", s, i,
                          r.attachment);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            color_count = std::max(color_count, r.attachment + 1);
        }
        if (s + 1 < subpass_count && sp.pResolveAttachments) {
            ICD_ERROR("vkCreateRenderPass: resolve attachments are only "
                      "supported on the last subpass (subpass %u)", s);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (sp.inputAttachmentCount > 4 ||
            (sp.inputAttachmentCount > 0 && !sp.pInputAttachments) ||
            (sp.preserveAttachmentCount > 0 && !sp.pPreserveAttachments)) {
            ICD_ERROR("vkCreateRenderPass: subpass %u has malformed input/"
                      "preserve attachment arrays (inputs=%u, preserve=%u)",
                      s, sp.inputAttachmentCount, sp.preserveAttachmentCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (color_count < 1 || color_count > 4) {
        ICD_ERROR("vkCreateRenderPass: 1..4 colour attachments are supported "
                  "(got %u)", color_count);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkSubpassDescription& last_sp =
        pCreateInfo->pSubpasses[subpass_count - 1];
    const bool has_resolve = last_sp.pResolveAttachments != nullptr;
    const VkSubpassDescriptionDepthStencilResolve* ds_resolve =
        ds_resolve_from_rp2;
    if (ds_resolve && !ds_resolve->pDepthStencilResolveAttachment) {
        ICD_ERROR("vkCreateRenderPass: VkSubpassDescriptionDepthStencilResolve "
                  "has a null pDepthStencilResolveAttachment");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool has_ds_resolve = ds_resolve != nullptr;
    // Canonical attachment order: colour 0..C-1, then an optional depth
    // attachment at index C, then optional per-colour 1x resolve attachments,
    // then the optional depth/stencil resolve attachment.
    const uint32_t depth_index = color_count;
    const bool has_depth =
        pCreateInfo->attachmentCount > color_count &&
        is_depth_image_format(pCreateInfo->pAttachments[color_count].format);
    const uint32_t expected_attachments =
        color_count + (has_depth ? 1u : 0u) +
        (has_resolve ? color_count : 0u) + (has_ds_resolve ? 1u : 0u);
    if (pCreateInfo->attachmentCount != expected_attachments) {
        if (!has_depth && !has_resolve &&
            pCreateInfo->attachmentCount > color_count) {
            ICD_ERROR("vkCreateRenderPass: attachment %u must be a depth "
                      "attachment",
                      depth_index);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        ICD_ERROR("vkCreateRenderPass: %u attachment(s) are present but the "
                  "subpasses resolve to %u (colour%s%s%s)",
                  pCreateInfo->attachmentCount, expected_attachments,
                  has_depth ? " + depth" : "",
                  has_resolve ? " + resolve" : "",
                  has_ds_resolve ? " + depth/stencil resolve" : "");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t resolve_index =
        color_count + (has_depth ? 1u : 0u);
    const VkAttachmentDescription& a = pCreateInfo->pAttachments[0];
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkAttachmentDescription& ca = pCreateInfo->pAttachments[i];
        if (!is_color_attachment_format(ca.format)) {
            ICD_ERROR("vkCreateRenderPass: colour attachment %u format %d is "
                      "not supported (RGBA8_UNORM, "
                      "A2B10G10R10_UNORM_PACK32, R8G8B8A8_SRGB, "
                      "R16G16B16A16_UNORM)",
                      i, static_cast<int>(ca.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((ca.samples != VK_SAMPLE_COUNT_1_BIT &&
             ca.samples != VK_SAMPLE_COUNT_4_BIT &&
             ca.samples != VK_SAMPLE_COUNT_8_BIT) ||
            ca.flags != 0 || ca.samples != a.samples) {
            ICD_ERROR("vkCreateRenderPass: colour attachment %u sample count "
                      "%d is not supported (1x, fixed-pattern 4x/8x), flags "
                      "must be zero, and all colour attachments must share "
                      "the sample count",
                      i, static_cast<int>(ca.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ca.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
            ca.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
            ca.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: unsupported loadOp %d on colour "
                      "attachment %u",
                      static_cast<int>(ca.loadOp), i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (ca.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
            ca.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: unsupported storeOp %d on colour "
                      "attachment %u",
                      static_cast<int>(ca.storeOp), i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (ca.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
            ca.stencilStoreOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: colour attachment %u has no "
                      "stencil aspect; stencil ops must be DONT_CARE", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!is_supported_color_layout(ca.initialLayout) ||
            !is_supported_color_layout(ca.finalLayout)) {
            ICD_ERROR("vkCreateRenderPass: colour attachment %u layouts %d -> "
                      "%d are outside the graphics subset",
                      i, static_cast<int>(ca.initialLayout),
                      static_cast<int>(ca.finalLayout));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // G6.9 MRT keeps RGBA16 at attachment 0 because the batched ROP
        // fragment record carries one 64-bit source pair; reject a secondary
        // RGBA16 target loudly at creation time.
        if (i > 0 && ca.format == VK_FORMAT_R16G16B16A16_UNORM) {
            ICD_ERROR("vkCreateRenderPass: RGBA16 colour attachment %u is "
                      "not supported (the batched ROP keeps RGBA16 at "
                      "attachment 0 only)", i);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const VkAttachmentDescription* depth_att = nullptr;
    if (has_depth) {
        depth_att = &pCreateInfo->pAttachments[depth_index];
        if (depth_att->format != VK_FORMAT_D32_SFLOAT &&
            !is_stencil_image_format(depth_att->format)) {
            ICD_ERROR("vkCreateRenderPass: depth attachment format %d is not "
                      "supported (D32_SFLOAT, D24_UNORM_S8_UINT, "
                      "D32_SFLOAT_S8_UINT)",
                      static_cast<int>(depth_att->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (depth_att->samples != a.samples || depth_att->flags != 0) {
            ICD_ERROR("vkCreateRenderPass: depth sample count %d must match "
                      "the colour sample count %d, and attachment flags must "
                      "be zero",
                      static_cast<int>(depth_att->samples),
                      static_cast<int>(a.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (depth_att->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
            depth_att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
            depth_att->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: unsupported depth loadOp %d",
                      static_cast<int>(depth_att->loadOp));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (depth_att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
            depth_att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: unsupported depth storeOp %d",
                      static_cast<int>(depth_att->storeOp));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (is_stencil_image_format(depth_att->format)) {
            if (depth_att->stencilLoadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
                depth_att->stencilLoadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
                depth_att->stencilLoadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                ICD_ERROR("vkCreateRenderPass: unsupported stencil loadOp %d",
                          static_cast<int>(depth_att->stencilLoadOp));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (depth_att->stencilStoreOp !=
                    VK_ATTACHMENT_STORE_OP_STORE &&
                depth_att->stencilStoreOp !=
                    VK_ATTACHMENT_STORE_OP_DONT_CARE) {
                ICD_ERROR("vkCreateRenderPass: unsupported stencil storeOp %d",
                          static_cast<int>(depth_att->stencilStoreOp));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else if (depth_att->stencilLoadOp !=
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
                   depth_att->stencilStoreOp !=
                       VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCreateRenderPass: the depth attachment has no "
                      "stencil aspect; stencil ops must be DONT_CARE");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!is_supported_depth_layout(depth_att->initialLayout) ||
            !is_supported_depth_layout(depth_att->finalLayout)) {
            ICD_ERROR("vkCreateRenderPass: depth attachment layouts %d -> %d "
                      "are outside the graphics subset (UNDEFINED, GENERAL, "
                      "DEPTH_STENCIL_ATTACHMENT_OPTIMAL)",
                      static_cast<int>(depth_att->initialLayout),
                      static_cast<int>(depth_att->finalLayout));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const uint32_t ds_resolve_index =
        resolve_index + (has_resolve ? color_count : 0u);
    uint32_t rp_depth_mode_tmp = 0, rp_stencil_mode_tmp = 0;
    if (has_ds_resolve) {
        if (!has_depth || !depth_att) {
            ICD_ERROR("vkCreateRenderPass: a depth/stencil resolve attachment "
                      "requires a depth attachment");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (a.samples != VK_SAMPLE_COUNT_4_BIT &&
            a.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCreateRenderPass: a depth/stencil resolve attachment "
                      "requires a 4x or 8x depth attachment");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkAttachmentReference2* dref =
            ds_resolve->pDepthStencilResolveAttachment;
        if (dref->attachment != ds_resolve_index ||
            dref->layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil resolve reference "
                      "must point at attachment %u with "
                      "DEPTH_STENCIL_ATTACHMENT_OPTIMAL layout (got %u/%d)",
                      ds_resolve_index, dref->attachment,
                      static_cast<int>(dref->layout));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool src_has_stencil =
            is_stencil_image_format(depth_att->format);
        if (!resolve_mode_code(ds_resolve->depthResolveMode, false,
                               &rp_depth_mode_tmp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported depthResolveMode 0x%x",
                      static_cast<unsigned>(ds_resolve->depthResolveMode));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!resolve_mode_code(ds_resolve->stencilResolveMode, true,
                               &rp_stencil_mode_tmp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported stencilResolveMode "
                      "0x%x (stencil supports SAMPLE_ZERO/MIN/MAX; AVERAGE "
                      "is rejected loudly)",
                      static_cast<unsigned>(ds_resolve->stencilResolveMode));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (rp_depth_mode_tmp == 0 && rp_stencil_mode_tmp == 0) {
            ICD_ERROR("vkCreateRenderPass: depthResolveMode and "
                      "stencilResolveMode must not both be NONE");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!src_has_stencil && rp_stencil_mode_tmp != 0) {
            ICD_ERROR("vkCreateRenderPass: stencilResolveMode must be NONE "
                      "for a depth-only attachment format");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkAttachmentDescription& dr =
            pCreateInfo->pAttachments[ds_resolve_index];
        if (dr.format != depth_att->format ||
            dr.samples != VK_SAMPLE_COUNT_1_BIT || dr.flags != 0) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil resolve attachment %u "
                      "must be 1x with the matching depth format and no flags "
                      "(format %d vs %d, samples %d)",
                      ds_resolve_index, static_cast<int>(dr.format),
                      static_cast<int>(depth_att->format),
                      static_cast<int>(dr.samples));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((dr.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
             dr.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
             dr.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD) ||
            (dr.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
             dr.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE)) {
            ICD_ERROR("vkCreateRenderPass: unsupported depth/stencil resolve "
                      "attachment load/store ops");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!is_supported_depth_layout(dr.initialLayout) ||
            !is_supported_depth_layout(dr.finalLayout)) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil resolve attachment "
                      "layouts %d -> %d are outside the graphics subset",
                      static_cast<int>(dr.initialLayout),
                      static_cast<int>(dr.finalLayout));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (has_resolve) {
        if (a.samples != VK_SAMPLE_COUNT_4_BIT &&
            a.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCreateRenderPass: a resolve attachment requires a 4x "
                      "or 8x colour attachment (colour is 1x)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (uint32_t j = 0; j < color_count; ++j) {
            const uint32_t ri = resolve_index + j;
            const VkAttachmentDescription& r =
                pCreateInfo->pAttachments[ri];
            if (r.format != pCreateInfo->pAttachments[j].format ||
                r.samples != VK_SAMPLE_COUNT_1_BIT || r.flags != 0) {
                ICD_ERROR("vkCreateRenderPass: resolve attachment %u must be "
                          "1x with the matching colour format and no flags "
                          "(format %d, samples %d)",
                          j, static_cast<int>(r.format),
                          static_cast<int>(r.samples));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (r.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
                r.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
                r.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                ICD_ERROR("vkCreateRenderPass: unsupported loadOp %d on "
                          "resolve attachment %u",
                          static_cast<int>(r.loadOp), j);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (r.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
                r.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
                ICD_ERROR("vkCreateRenderPass: unsupported storeOp %d on "
                          "resolve attachment %u",
                          static_cast<int>(r.storeOp), j);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!is_supported_color_layout(r.initialLayout) ||
                !is_supported_color_layout(r.finalLayout)) {
                ICD_ERROR("vkCreateRenderPass: resolve attachment %u layouts "
                          "%d -> %d are outside the graphics subset", j,
                          static_cast<int>(r.initialLayout),
                          static_cast<int>(r.finalLayout));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }

    // Per-subpass validation (colour/depth/resolve/input/preserve).
    std::vector<VkRenderSubpassDesc> subpasses;
    subpasses.reserve(subpass_count);
    std::vector<uint8_t> written_as_color(color_count, 0);
    bool any_depth_ref = false;
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const VkSubpassDescription& sp = pCreateInfo->pSubpasses[s];
        VkRenderSubpassDesc sub;
        std::vector<uint8_t> used_att(pCreateInfo->attachmentCount, 0);
        std::vector<uint8_t> used_color(color_count, 0);
        for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i) {
            const VkAttachmentReference& r = sp.pColorAttachments[i];
            if (r.attachment >= color_count ||
                r.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                ICD_ERROR("vkCreateRenderPass: subpass %u colour reference %u "
                          "must point at colour attachment 0..%u with "
                          "COLOR_ATTACHMENT_OPTIMAL layout (got %u/%d)",
                          s, i, color_count - 1, r.attachment,
                          static_cast<int>(r.layout));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (used_color[r.attachment]) {
                ICD_ERROR("vkCreateRenderPass: subpass %u references colour "
                          "attachment %u more than once", s, r.attachment);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            used_color[r.attachment] = 1;
            used_att[r.attachment] = 1;
            sub.colors.push_back(r);
        }
        if (sp.pDepthStencilAttachment) {
            const VkAttachmentReference& dr = *sp.pDepthStencilAttachment;
            if (!has_depth) {
                ICD_ERROR("vkCreateRenderPass: subpass %u references a depth "
                          "attachment but the render pass has none", s);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (dr.attachment != depth_index ||
                dr.layout !=
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                ICD_ERROR("vkCreateRenderPass: subpass %u depth reference must "
                          "use attachment index %u with "
                          "DEPTH_STENCIL_ATTACHMENT_OPTIMAL layout (got %u/%d)",
                          s, depth_index, dr.attachment,
                          static_cast<int>(dr.layout));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            sub.has_depth = true;
            sub.depth = dr;
            used_att[depth_index] = 1;
            any_depth_ref = true;
        }
        if (sp.pResolveAttachments) {
            if (s + 1 != subpass_count || !has_resolve) {
                ICD_ERROR("vkCreateRenderPass: resolve attachments are only "
                          "supported on the last subpass");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i) {
                const VkAttachmentReference& rr = sp.pResolveAttachments[i];
                const uint32_t want =
                    resolve_index + sp.pColorAttachments[i].attachment;
                if (rr.attachment != want ||
                    rr.layout !=
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "reference %u must point at attachment %u with "
                              "COLOR_ATTACHMENT_OPTIMAL layout (got %u/%d)",
                              s, i, want, rr.attachment,
                              static_cast<int>(rr.layout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rr.attachment >= pCreateInfo->attachmentCount ||
                    used_att[rr.attachment]) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u has a duplicate "
                              "or out-of-range resolve attachment %u", s,
                              rr.attachment);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                used_att[rr.attachment] = 1;
                sub.resolves.push_back(rr);
            }
        }
        for (uint32_t i = 0; i < sp.inputAttachmentCount; ++i) {
            const VkAttachmentReference& ir = sp.pInputAttachments[i];
            if (ir.attachment >= color_count) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "must reference colour attachment 0..%u (got %u)",
                          s, i, color_count - 1, ir.attachment);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (ir.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "must use SHADER_READ_ONLY_OPTIMAL layout",
                          s, i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (used_color[ir.attachment] || used_att[ir.attachment]) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "overlaps a colour/depth/resolve reference of the "
                          "same subpass", s, i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            for (const VkAttachmentReference& prev : sub.inputs) {
                if (prev.attachment == ir.attachment) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u lists input "
                              "attachment %u twice", s, ir.attachment);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            const VkAttachmentDescription& ia =
                pCreateInfo->pAttachments[ir.attachment];
            if (ia.format != VK_FORMAT_R8G8B8A8_UNORM ||
                ia.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "must be a 1x RGBA8_UNORM colour attachment "
                          "(format %d, samples %d)",
                          s, i, static_cast<int>(ia.format),
                          static_cast<int>(ia.samples));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!written_as_color[ir.attachment]) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "(attachment %u) must be written as a colour "
                          "attachment by an earlier subpass", s, i,
                          ir.attachment);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            used_att[ir.attachment] = 1;
            sub.inputs.push_back(ir);
        }
        for (uint32_t i = 0; i < sp.preserveAttachmentCount; ++i) {
            const uint32_t pa = sp.pPreserveAttachments[i];
            if (pa >= pCreateInfo->attachmentCount) {
                ICD_ERROR("vkCreateRenderPass: subpass %u preserve attachment "
                          "%u is outside the render pass", s, pa);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (used_att[pa]) {
                ICD_ERROR("vkCreateRenderPass: subpass %u preserve attachment "
                          "%u is also used by the subpass", s, pa);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            for (uint32_t prev : sub.preserves) {
                if (prev == pa) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u lists preserve "
                              "attachment %u twice", s, pa);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            sub.preserves.push_back(pa);
        }
        for (uint32_t i = 0; i < color_count; ++i)
            if (used_color[i]) written_as_color[i] = 1;
        subpasses.push_back(sub);
    }
    if (has_depth && !any_depth_ref) {
        ICD_ERROR("vkCreateRenderPass: depth attachment %u is described but "
                  "no subpass has a pDepthStencilAttachment", depth_index);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // G6.9g.4 bounded subpass dependency chain: ordered edges (internal
    // src <= dst, self-dependencies with the BY_REGION/framebuffer rule),
    // VK_SUBPASS_EXTERNAL source/destination validation, bounded stage/access
    // masks and only NONE/BY_REGION dependency flags.
    for (uint32_t i = 0; i < pCreateInfo->dependencyCount; ++i) {
        const VkSubpassDependency& d = pCreateInfo->pDependencies[i];
        std::string derr;
        if (!validate_subpass_dependency(d, subpass_count, i,
                                         "vkCreateRenderPass", &derr)) {
            ICD_ERROR("%s", derr.c_str());
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    VkRenderPass_T* rp = new_obj<VkRenderPass_T>();
    rp->h.type = ObjType::RenderPass;
    rp->device = reinterpret_cast<VkDevice_T*>(device);
    rp->subpasses = std::move(subpasses);
    if (pCreateInfo->dependencyCount)
        rp->dependencies.assign(
            pCreateInfo->pDependencies,
            pCreateInfo->pDependencies + pCreateInfo->dependencyCount);
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkAttachmentDescription& ca = pCreateInfo->pAttachments[i];
        rp->color_formats.push_back(ca.format);
        rp->color_load_ops.push_back(ca.loadOp);
        rp->color_store_ops.push_back(ca.storeOp);
        rp->color_initial_layouts.push_back(ca.initialLayout);
        rp->color_final_layouts.push_back(ca.finalLayout);
    }
    rp->format = a.format;
    rp->samples = a.samples;
    rp->load_op = a.loadOp;
    rp->store_op = a.storeOp;
    rp->initial_layout = a.initialLayout;
    rp->final_layout = a.finalLayout;
    rp->has_depth = has_depth;
    rp->has_resolve = has_resolve;
    if (has_resolve) {
        for (uint32_t i = 0; i < color_count; ++i) {
            const VkAttachmentDescription& r =
                pCreateInfo->pAttachments[resolve_index + i];
            rp->resolve_formats.push_back(r.format);
            rp->resolve_initial_layouts.push_back(r.initialLayout);
            rp->resolve_final_layouts.push_back(r.finalLayout);
        }
    }
    if (has_depth) {
        rp->depth_format = depth_att->format;
        rp->depth_load_op = depth_att->loadOp;
        rp->depth_store_op = depth_att->storeOp;
        rp->stencil_load_op = depth_att->stencilLoadOp;
        rp->stencil_store_op = depth_att->stencilStoreOp;
        rp->depth_initial_layout = depth_att->initialLayout;
        rp->depth_final_layout = depth_att->finalLayout;
    }
    if (has_ds_resolve) {
        const VkAttachmentDescription& dr =
            pCreateInfo->pAttachments[ds_resolve_index];
        rp->has_ds_resolve = true;
        rp->ds_resolve_format = dr.format;
        rp->ds_resolve_initial_layout = dr.initialLayout;
        rp->ds_resolve_final_layout = dr.finalLayout;
        rp->depth_resolve_mode = rp_depth_mode_tmp;
        rp->stencil_resolve_mode = rp_stencil_mode_tmp;
    }
    *pRenderPass = reinterpret_cast<VkRenderPass>(rp);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    (void)pAllocator;
    if (!pCreateInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO) {
        ICD_ERROR("vkCreateRenderPass: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return create_render_pass_impl(device, pCreateInfo, nullptr, pRenderPass);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2(
    VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pRenderPass)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2) {
        ICD_ERROR("vkCreateRenderPass2: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pNext) {
        ICD_ERROR("vkCreateRenderPass2: render-pass pNext chains are not "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->attachmentCount < 1 ||
        pCreateInfo->attachmentCount > 10) {
        ICD_ERROR("vkCreateRenderPass2: 1..10 attachments are supported "
                  "(got %u)", pCreateInfo->attachmentCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->subpassCount < 1 || pCreateInfo->subpassCount > 4) {
        ICD_ERROR("vkCreateRenderPass2: 1..4 subpasses are supported "
                  "(got %u)", pCreateInfo->subpassCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pCreateInfo->pAttachments || !pCreateInfo->pSubpasses)
        return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < pCreateInfo->correlatedViewMaskCount; ++i) {
        if (pCreateInfo->pCorrelatedViewMasks &&
            pCreateInfo->pCorrelatedViewMasks[i] != 0) {
            ICD_ERROR("vkCreateRenderPass2: multiview correlated view masks "
                      "are not supported");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    std::vector<VkAttachmentDescription> atts(pCreateInfo->attachmentCount);
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
        const VkAttachmentDescription2& a = pCreateInfo->pAttachments[i];
        if (a.sType != VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2) {
            ICD_ERROR("vkCreateRenderPass2: attachment %u has a bad sType",
                      i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (a.pNext) {
            ICD_ERROR("vkCreateRenderPass2: attachment %u pNext chains are "
                      "not supported", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        atts[i].flags = a.flags;
        atts[i].format = a.format;
        atts[i].samples = a.samples;
        atts[i].loadOp = a.loadOp;
        atts[i].storeOp = a.storeOp;
        atts[i].stencilLoadOp = a.stencilLoadOp;
        atts[i].stencilStoreOp = a.stencilStoreOp;
        atts[i].initialLayout = a.initialLayout;
        atts[i].finalLayout = a.finalLayout;
    }
    const uint32_t subpass_count = pCreateInfo->subpassCount;
    std::vector<VkSubpassDescription> subs(subpass_count);
    std::vector<std::vector<VkAttachmentReference>> color_storage(
        subpass_count);
    std::vector<std::vector<VkAttachmentReference>> resolve_storage(
        subpass_count);
    std::vector<std::vector<VkAttachmentReference>> input_storage(
        subpass_count);
    std::vector<std::vector<uint32_t>> preserve_storage(subpass_count);
    std::vector<VkAttachmentReference> depth_storage(subpass_count);
    const VkSubpassDescriptionDepthStencilResolve* ds_resolve = nullptr;
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const VkSubpassDescription2& sp2 = pCreateInfo->pSubpasses[s];
        if (sp2.sType != VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u has a bad sType", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (sp2.viewMask != 0) {
            ICD_ERROR("vkCreateRenderPass2: multiview subpass %u viewMask "
                      "0x%x is not supported", s, sp2.viewMask);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (sp2.flags != 0) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u flags 0x%x are not "
                      "supported", s, static_cast<unsigned>(sp2.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(sp2.pNext);
             b; b = b->pNext) {
            if (b->sType ==
                VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) {
                if (s + 1 != subpass_count) {
                    ICD_ERROR("vkCreateRenderPass2: depth/stencil resolve is "
                              "only supported on the last subpass");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (ds_resolve) {
                    ICD_ERROR("vkCreateRenderPass2: duplicate "
                              "VkSubpassDescriptionDepthStencilResolve in "
                              "subpass %u pNext", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                ds_resolve = reinterpret_cast<
                    const VkSubpassDescriptionDepthStencilResolve*>(b);
            } else if (b->sType !=
                       VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) {
                ICD_ERROR("vkCreateRenderPass2: unsupported subpass pNext "
                          "structure type %u",
                          static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (sp2.colorAttachmentCount > 0 && !sp2.pColorAttachments) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u has null colour "
                      "references", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        color_storage[s].resize(sp2.colorAttachmentCount);
        for (uint32_t i = 0; i < sp2.colorAttachmentCount; ++i) {
            const VkAttachmentReference2& r = sp2.pColorAttachments[i];
            color_storage[s][i] = {r.attachment, r.layout};
        }
        if (sp2.pResolveAttachments) {
            resolve_storage[s].resize(sp2.colorAttachmentCount);
            for (uint32_t i = 0; i < sp2.colorAttachmentCount; ++i) {
                const VkAttachmentReference2& r = sp2.pResolveAttachments[i];
                resolve_storage[s][i] = {r.attachment, r.layout};
            }
        }
        if (sp2.inputAttachmentCount > 0) {
            if (!sp2.pInputAttachments) {
                ICD_ERROR("vkCreateRenderPass2: subpass %u has null input "
                          "references", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            input_storage[s].resize(sp2.inputAttachmentCount);
            for (uint32_t i = 0; i < sp2.inputAttachmentCount; ++i) {
                const VkAttachmentReference2& r = sp2.pInputAttachments[i];
                input_storage[s][i] = {r.attachment, r.layout};
            }
        }
        if (sp2.preserveAttachmentCount > 0) {
            if (!sp2.pPreserveAttachments) {
                ICD_ERROR("vkCreateRenderPass2: subpass %u has null preserve "
                          "attachments", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            preserve_storage[s].assign(sp2.pPreserveAttachments,
                                       sp2.pPreserveAttachments +
                                           sp2.preserveAttachmentCount);
        }
        if (sp2.pDepthStencilAttachment) {
            depth_storage[s] = {sp2.pDepthStencilAttachment->attachment,
                                sp2.pDepthStencilAttachment->layout};
        }
        VkSubpassDescription& sub = subs[s];
        sub.flags = sp2.flags;
        sub.pipelineBindPoint = sp2.pipelineBindPoint;
        sub.inputAttachmentCount = sp2.inputAttachmentCount;
        sub.colorAttachmentCount = sp2.colorAttachmentCount;
        sub.pColorAttachments = color_storage[s].empty()
                                    ? nullptr
                                    : color_storage[s].data();
        sub.pResolveAttachments = resolve_storage[s].empty()
                                      ? nullptr
                                      : resolve_storage[s].data();
        sub.pDepthStencilAttachment =
            sp2.pDepthStencilAttachment ? &depth_storage[s] : nullptr;
        sub.pInputAttachments = input_storage[s].empty()
                                    ? nullptr
                                    : input_storage[s].data();
        sub.preserveAttachmentCount = sp2.preserveAttachmentCount;
        sub.pPreserveAttachments = preserve_storage[s].empty()
                                       ? nullptr
                                       : preserve_storage[s].data();
    }
    if (ds_resolve && !ds_resolve->pDepthStencilResolveAttachment) {
        ICD_ERROR("vkCreateRenderPass2: VkSubpassDescriptionDepthStencilResolve "
                  "has a null pDepthStencilResolveAttachment");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<VkSubpassDependency> deps;
    if (pCreateInfo->dependencyCount && !pCreateInfo->pDependencies) {
        ICD_ERROR("vkCreateRenderPass2: null pDependencies with "
                  "dependencyCount %u", pCreateInfo->dependencyCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->dependencyCount && pCreateInfo->pDependencies) {
        deps.resize(pCreateInfo->dependencyCount);
        for (uint32_t i = 0; i < pCreateInfo->dependencyCount; ++i) {
            const VkSubpassDependency2& d =
                pCreateInfo->pDependencies[i];
            if (d.sType != VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2) {
                ICD_ERROR("vkCreateRenderPass2: subpass dependency %u has a "
                          "bad sType", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (d.pNext) {
                ICD_ERROR("vkCreateRenderPass2: subpass dependency pNext is "
                          "not supported");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            deps[i].srcSubpass = d.srcSubpass;
            deps[i].dstSubpass = d.dstSubpass;
            deps[i].srcStageMask = d.srcStageMask;
            deps[i].dstStageMask = d.dstStageMask;
            deps[i].srcAccessMask = d.srcAccessMask;
            deps[i].dstAccessMask = d.dstAccessMask;
            deps[i].dependencyFlags = d.dependencyFlags;
        }
    }
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = static_cast<uint32_t>(atts.size());
    rpi.pAttachments = atts.data();
    rpi.subpassCount = subpass_count;
    rpi.pSubpasses = subs.data();
    rpi.dependencyCount = static_cast<uint32_t>(deps.size());
    rpi.pDependencies = deps.empty() ? nullptr : deps.data();
    return create_render_pass_impl(device, &rpi, ds_resolve, pRenderPass);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(
    VkDevice device, VkRenderPass renderPass,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !renderPass) return;
    VkRenderPass_T* rp = reinterpret_cast<VkRenderPass_T*>(renderPass);
    if (is_obj(&rp->h, ObjType::RenderPass)) free_obj(rp);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pFramebuffer)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkRenderPass_T* rp =
        reinterpret_cast<VkRenderPass_T*>(pCreateInfo->renderPass);
    if (!is_obj(&rp->h, ObjType::RenderPass)) {
        ICD_ERROR("vkCreateFramebuffer: invalid render pass");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t color_count = static_cast<uint32_t>(rp->color_formats.size());
    const uint32_t expected_attachments =
        color_count + (rp->has_depth ? 1u : 0u) +
        (rp->has_resolve ? color_count : 0u) +
        (rp->has_ds_resolve ? 1u : 0u);
    if (pCreateInfo->attachmentCount != expected_attachments ||
        !pCreateInfo->pAttachments) {
        ICD_ERROR("vkCreateFramebuffer: the render pass expects %u "
                  "attachment(s) (%u colour%s), got %u",
                  expected_attachments, color_count,
                  rp->has_depth ? " + depth" : "",
                  pCreateInfo->attachmentCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImageView_T* view = nullptr;
    std::vector<VkImageView_T*> color_views;
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImageView_T* cv = reinterpret_cast<VkImageView_T*>(
            pCreateInfo->pAttachments[i]);
        if (!is_obj(&cv->h, ObjType::ImageView) || !cv->image ||
            !is_obj(&cv->image->h, ObjType::Image)) {
            ICD_ERROR("vkCreateFramebuffer: invalid colour attachment %u "
                      "image view", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!cv->image->bound) {
            ICD_ERROR("vkCreateFramebuffer: colour attachment %u image is "
                      "not bound to memory", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!(cv->image->info.usage &
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCreateFramebuffer: colour attachment %u image was "
                      "not created with COLOR_ATTACHMENT usage", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (cv->view_type != VK_IMAGE_VIEW_TYPE_2D ||
            cv->image->info.arrayLayers != 1) {
            ICD_ERROR("vkCreateFramebuffer: colour attachment %u must be a "
                      "non-arrayed 2D view", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (cv->format != rp->color_formats[i]) {
            ICD_ERROR("vkCreateFramebuffer: colour view %u format %d does not "
                      "match the render pass colour format %d", i,
                      static_cast<int>(cv->format),
                      static_cast<int>(rp->color_formats[i]));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (cv->image->info.samples != rp->samples) {
            ICD_ERROR("vkCreateFramebuffer: colour attachment %u is %dx but "
                      "the render pass expects %dx", i,
                      static_cast<int>(cv->image->info.samples),
                      static_cast<int>(rp->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!color_views.empty() &&
            (cv->image->info.extent.width !=
                 color_views[0]->image->info.extent.width ||
             cv->image->info.extent.height !=
                 color_views[0]->image->info.extent.height)) {
            ICD_ERROR("vkCreateFramebuffer: colour attachment %u extent does "
                      "not match attachment 0", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        color_views.push_back(cv);
    }
    view = color_views[0];
    VkImageView_T* depth_view = nullptr;
    if (rp->has_depth) {
        depth_view = reinterpret_cast<VkImageView_T*>(
            pCreateInfo->pAttachments[color_count]);
        if (!is_obj(&depth_view->h, ObjType::ImageView) ||
            !depth_view->image ||
            !is_obj(&depth_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCreateFramebuffer: invalid depth attachment image "
                      "view");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!depth_view->image->bound) {
            ICD_ERROR("vkCreateFramebuffer: depth attachment image is not "
                      "bound to memory");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!(depth_view->image->info.usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCreateFramebuffer: depth attachment image was not "
                      "created with DEPTH_STENCIL_ATTACHMENT usage");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (depth_view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
            depth_view->image->info.arrayLayers != 1) {
            ICD_ERROR("vkCreateFramebuffer: depth attachment must be a "
                      "non-arrayed 2D view");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (depth_view->format != rp->depth_format) {
            ICD_ERROR("vkCreateFramebuffer: depth view format %d does not "
                      "match the render pass depth format %d",
                      static_cast<int>(depth_view->format),
                      static_cast<int>(rp->depth_format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (depth_view->image->info.samples != rp->samples) {
            ICD_ERROR("vkCreateFramebuffer: depth attachment is %dx but the "
                      "render pass expects %dx",
                      static_cast<int>(depth_view->image->info.samples),
                      static_cast<int>(rp->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (depth_view->image->info.extent.width !=
                view->image->info.extent.width ||
            depth_view->image->info.extent.height !=
                view->image->info.extent.height) {
            ICD_ERROR("vkCreateFramebuffer: depth attachment extent does not "
                      "match the colour attachment");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    std::vector<VkImageView_T*> resolve_views;
    if (rp->has_resolve) {
        const uint32_t resolve_index =
            color_count + (rp->has_depth ? 1u : 0u);
        for (uint32_t i = 0; i < color_count; ++i) {
            VkImageView_T* resolve_view =
                reinterpret_cast<VkImageView_T*>(
                    pCreateInfo->pAttachments[resolve_index + i]);
            if (!is_obj(&resolve_view->h, ObjType::ImageView) ||
                !resolve_view->image ||
                !is_obj(&resolve_view->image->h, ObjType::Image)) {
                ICD_ERROR("vkCreateFramebuffer: invalid resolve attachment %u "
                          "image view", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!resolve_view->image->bound) {
                ICD_ERROR("vkCreateFramebuffer: resolve attachment %u image "
                          "is not bound to memory", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!(resolve_view->image->info.usage &
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCreateFramebuffer: resolve attachment %u image "
                          "was not created with COLOR_ATTACHMENT usage", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (resolve_view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                resolve_view->image->info.arrayLayers != 1) {
                ICD_ERROR("vkCreateFramebuffer: resolve attachment %u must be "
                          "a non-arrayed 2D view", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (resolve_view->format != rp->resolve_formats[i]) {
                ICD_ERROR("vkCreateFramebuffer: resolve view %u format %d does "
                          "not match the render pass resolve format %d", i,
                          static_cast<int>(resolve_view->format),
                          static_cast<int>(rp->resolve_formats[i]));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (resolve_view->image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCreateFramebuffer: resolve attachment %u must be "
                          "1x", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (resolve_view->image->info.extent.width !=
                    view->image->info.extent.width ||
                resolve_view->image->info.extent.height !=
                    view->image->info.extent.height) {
                ICD_ERROR("vkCreateFramebuffer: resolve attachment %u extent "
                          "does not match the colour attachment", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            resolve_views.push_back(resolve_view);
        }
    }
    VkImageView_T* ds_resolve_view = nullptr;
    if (rp->has_ds_resolve) {
        const uint32_t ds_index =
            color_count + (rp->has_depth ? 1u : 0u) +
            (rp->has_resolve ? color_count : 0u);
        ds_resolve_view = reinterpret_cast<VkImageView_T*>(
            pCreateInfo->pAttachments[ds_index]);
        if (!is_obj(&ds_resolve_view->h, ObjType::ImageView) ||
            !ds_resolve_view->image ||
            !is_obj(&ds_resolve_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCreateFramebuffer: invalid depth/stencil resolve "
                      "attachment image view");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!ds_resolve_view->image->bound) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve attachment "
                      "image is not bound to memory");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!(ds_resolve_view->image->info.usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve attachment "
                      "image was not created with DEPTH_STENCIL_ATTACHMENT "
                      "usage");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ds_resolve_view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
            ds_resolve_view->image->info.arrayLayers != 1) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve attachment "
                      "must be a non-arrayed 2D view");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ds_resolve_view->format != rp->ds_resolve_format) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve view format "
                      "%d does not match the render pass resolve format %d",
                      static_cast<int>(ds_resolve_view->format),
                      static_cast<int>(rp->ds_resolve_format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (ds_resolve_view->image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve attachment "
                      "must be 1x");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ds_resolve_view->image->info.extent.width !=
                view->image->info.extent.width ||
            ds_resolve_view->image->info.extent.height !=
                view->image->info.extent.height) {
            ICD_ERROR("vkCreateFramebuffer: depth/stencil resolve attachment "
                      "extent does not match the colour attachment");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (pCreateInfo->layers != 1) {
        ICD_ERROR("vkCreateFramebuffer: layers must be 1");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->width != view->image->info.extent.width ||
        pCreateInfo->height != view->image->info.extent.height) {
        ICD_ERROR("vkCreateFramebuffer: extent %ux%u does not match the "
                  "attachment %ux%u",
                  pCreateInfo->width, pCreateInfo->height,
                  view->image->info.extent.width,
                  view->image->info.extent.height);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // G6.9g.4: the bounded render-pass/framebuffer path does not support
    // aliased attachment storage.  Reject any two attachment slots backed by
    // the same image (even through distinct views) loudly at creation time.
    {
        struct Slot {
            VkImageView_T* view;
            const char* role;
            uint32_t index;
        };
        std::vector<Slot> slots;
        for (uint32_t i = 0; i < color_views.size(); ++i)
            slots.push_back({color_views[i], "colour", i});
        if (depth_view) slots.push_back({depth_view, "depth/stencil", 0});
        for (uint32_t i = 0; i < resolve_views.size(); ++i)
            slots.push_back({resolve_views[i], "resolve", i});
        if (ds_resolve_view)
            slots.push_back({ds_resolve_view, "depth/stencil resolve", 0});
        for (size_t a = 0; a < slots.size(); ++a) {
            for (size_t b = a + 1; b < slots.size(); ++b) {
                if (slots[a].view->image == slots[b].view->image) {
                    ICD_ERROR("vkCreateFramebuffer: attachment storage alias "
                              "is not supported (%s %u and %s %u share an "
                              "image)", slots[a].role, slots[a].index,
                              slots[b].role, slots[b].index);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }
    }
    VkFramebuffer_T* fb = new_obj<VkFramebuffer_T>();
    fb->h.type = ObjType::Framebuffer;
    fb->device = reinterpret_cast<VkDevice_T*>(device);
    fb->render_pass = rp;
    fb->color_views = color_views;
    fb->color_view = view;
    fb->depth_view = depth_view;
    fb->resolve_views = resolve_views;
    fb->resolve_view = resolve_views.empty() ? nullptr : resolve_views[0];
    fb->ds_resolve_view = ds_resolve_view;
    fb->width = pCreateInfo->width;
    fb->height = pCreateInfo->height;
    *pFramebuffer = reinterpret_cast<VkFramebuffer>(fb);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(
    VkDevice device, VkFramebuffer framebuffer,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !framebuffer) return;
    VkFramebuffer_T* fb = reinterpret_cast<VkFramebuffer_T*>(framebuffer);
    if (is_obj(&fb->h, ObjType::Framebuffer)) free_obj(fb);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSampler(VkDevice device, const VkSamplerCreateInfo* pCreateInfo,
                const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pSampler)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO) {
        ICD_ERROR("vkCreateSampler: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkFilter mag = pCreateInfo->magFilter;
    const VkFilter min = pCreateInfo->minFilter;
    if ((mag != VK_FILTER_NEAREST && mag != VK_FILTER_LINEAR) ||
        (min != VK_FILTER_NEAREST && min != VK_FILTER_LINEAR)) {
        ICD_ERROR("vkCreateSampler: filter %d/%d is not NEAREST/LINEAR",
                  static_cast<int>(mag), static_cast<int>(min));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (mag != min) {
        ICD_ERROR("vkCreateSampler: magFilter and minFilter must match (the "
                  "TEX unit has one filter mode per descriptor)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto address_ok = [](VkSamplerAddressMode m) {
        return m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
               m == VK_SAMPLER_ADDRESS_MODE_REPEAT ||
               m == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ||
               m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    };
    if (!address_ok(pCreateInfo->addressModeU) ||
        !address_ok(pCreateInfo->addressModeV) ||
        !address_ok(pCreateInfo->addressModeW)) {
        ICD_ERROR("vkCreateSampler: only CLAMP_TO_EDGE, REPEAT, "
                  "MIRRORED_REPEAT and CLAMP_TO_BORDER address modes are "
                  "supported (got U=%d V=%d W=%d)",
                  static_cast<int>(pCreateInfo->addressModeU),
                  static_cast<int>(pCreateInfo->addressModeV),
                  static_cast<int>(pCreateInfo->addressModeW));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto border_ok = [](VkBorderColor c) {
        return c == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK ||
               c == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ||
               c == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ||
               c == VK_BORDER_COLOR_INT_TRANSPARENT_BLACK ||
               c == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
               c == VK_BORDER_COLOR_INT_OPAQUE_WHITE;
    };
    if ((pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
         pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
         pCreateInfo->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) &&
        !border_ok(pCreateInfo->borderColor)) {
        ICD_ERROR("vkCreateSampler: CLAMP_TO_BORDER supports transparent "
                  "black, opaque black and opaque white border colours only "
                  "(got %d)",
                  static_cast<int>(pCreateInfo->borderColor));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->mipmapMode != VK_SAMPLER_MIPMAP_MODE_NEAREST &&
        pCreateInfo->mipmapMode != VK_SAMPLER_MIPMAP_MODE_LINEAR) {
        ICD_ERROR("vkCreateSampler: invalid mipmapMode %d",
                  static_cast<int>(pCreateInfo->mipmapMode));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->unnormalizedCoordinates != VK_FALSE) {
        ICD_ERROR("vkCreateSampler: unnormalized coordinates are not "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t max_aniso = 1;
    if (pCreateInfo->anisotropyEnable != VK_FALSE) {
        const float a = pCreateInfo->maxAnisotropy;
        // Reject NaN/inf and ratios outside the advertised [1, 8] bound, then
        // quantize to the bounded 1/2/4/8 sampler maximum encoded in descriptor
        // flags bits 4..5 (TEX.GRAD selects an eigen-ratio tap count <= this).
        if (!(a >= 1.0f && a <= 8.0f)) {
            ICD_ERROR("vkCreateSampler: maxAnisotropy %.3f is outside the "
                      "[1, 8] bound",
                      static_cast<double>(a));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        max_aniso = a >= 8.0f ? 8u : (a >= 4.0f ? 4u : (a >= 2.0f ? 2u : 1u));
    }
    if (pCreateInfo->compareEnable != VK_FALSE &&
        (pCreateInfo->compareOp < VK_COMPARE_OP_NEVER ||
         pCreateInfo->compareOp > VK_COMPARE_OP_ALWAYS)) {
        ICD_ERROR("vkCreateSampler: invalid compareOp %d",
                  static_cast<int>(pCreateInfo->compareOp));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!(pCreateInfo->maxLod >= pCreateInfo->minLod)) {
        ICD_ERROR("vkCreateSampler: maxLod must be >= minLod");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!(pCreateInfo->mipLodBias >= -8.0f) ||
        pCreateInfo->mipLodBias > 8.0f) {
        ICD_ERROR("vkCreateSampler: mipLodBias %.3f is outside the bounded "
                  "[-8, 8] range",
                  static_cast<double>(pCreateInfo->mipLodBias));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkSampler_T* s = new_obj<VkSampler_T>();
    s->h.type = ObjType::Sampler;
    s->device = reinterpret_cast<VkDevice_T*>(device);
    s->filter = mag;
    s->address_u = pCreateInfo->addressModeU;
    s->address_v = pCreateInfo->addressModeV;
    s->address_w = pCreateInfo->addressModeW;
    s->mipmap_mode = pCreateInfo->mipmapMode;
    s->border_color = pCreateInfo->borderColor;
    s->min_lod = pCreateInfo->minLod;
    s->max_lod = pCreateInfo->maxLod;
    s->mip_lod_bias = pCreateInfo->mipLodBias;
    s->compare_enable = pCreateInfo->compareEnable != VK_FALSE;
    s->compare_op = pCreateInfo->compareOp;
    s->max_anisotropy = max_aniso;
    *pSampler = reinterpret_cast<VkSampler>(s);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroySampler(VkDevice device, VkSampler sampler,
                 const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !sampler) return;
    VkSampler_T* s = reinterpret_cast<VkSampler_T*>(sampler);
    if (is_obj(&s->h, ObjType::Sampler)) free_obj(s);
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
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* flags_info = nullptr;
    for (const VkBaseInStructure* s = reinterpret_cast<const VkBaseInStructure*>(
             pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
            flags_info = reinterpret_cast<
                const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(s);
        }
    }
    if (flags_info && flags_info->bindingCount != 0 &&
        flags_info->bindingCount != pCreateInfo->bindingCount) {
        ICD_ERROR("vkCreateDescriptorSetLayout: bindingFlags count %u does "
                  "not match bindingCount %u", flags_info->bindingCount,
                  pCreateInfo->bindingCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorSetLayout_T* l = new_obj<VkDescriptorSetLayout_T>();
    l->h.type = ObjType::DescriptorSetLayout;
    l->device = reinterpret_cast<VkDevice_T*>(device);
    uint32_t highest_binding = 0;
    for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i)
        highest_binding = std::max(highest_binding, pCreateInfo->pBindings[i].binding);
    for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
        const VkDescriptorSetLayoutBinding& b =
            pCreateInfo->pBindings[i];
        const bool buffer_type =
            b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        const bool dynamic_buffer =
            b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        const bool image_array_type =
            b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        const bool array_type = buffer_type || image_array_type;
        if (b.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptor type %d is not "
                      "supported (storage/uniform buffer, dynamic storage/"
                      "uniform buffer, combined/sampled/storage image, "
                      "input attachment and sampler)",
                      static_cast<int>(b.descriptorType));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (b.descriptorCount == 0) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptorCount must be "
                      "at least 1");
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (b.descriptorCount > 1 && !array_type) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptorCount %u for "
                      "descriptor type %d is not supported (arrays are "
                      "implemented for storage/uniform buffers and sampled/"
                      "storage images; separate sampler arrays are not)",
                      b.descriptorCount, static_cast<int>(b.descriptorType));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (b.descriptorCount > 32) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptorCount %u "
                      "exceeds the 32-element descriptor-array limit",
                      b.descriptorCount);
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        LayoutBinding lb;
        lb.binding = b.binding;
        lb.type = b.descriptorType;
        lb.count = b.descriptorCount;
        lb.stages = b.stageFlags;
        if (flags_info) {
            lb.flags = flags_info->pBindingFlags[i];
            if (lb.flags & ~(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                             VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)) {
                ICD_ERROR("vkCreateDescriptorSetLayout: unsupported descriptor "
                          "binding flags 0x%x", lb.flags);
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if ((lb.flags & (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                             VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)) &&
                !array_type) {
                ICD_ERROR("vkCreateDescriptorSetLayout: partially-bound and "
                          "update-after-bind descriptors are implemented for "
                          "buffers and combined/sampled/storage images only");
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            lb.variable_count =
                (lb.flags &
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
            if (lb.variable_count) {
                if (b.binding != highest_binding) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: a variable-count "
                              "binding must be the highest binding");
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!array_type) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: variable "
                              "descriptor count is implemented for buffers "
                              "and combined/sampled/storage images only");
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dynamic_buffer) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: variable "
                              "descriptor count with dynamic buffer bindings "
                              "is not supported (dynamic offsets apply to "
                              "fixed-count dynamic buffers only)");
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }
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
    p->flags = pCreateInfo->flags;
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
    const VkDescriptorSetVariableDescriptorCountAllocateInfo* var_info =
        nullptr;
    for (const VkBaseInStructure* b = reinterpret_cast<const VkBaseInStructure*>(
             pAllocateInfo->pNext);
         b; b = b->pNext) {
        if (b->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO)
            var_info = reinterpret_cast<
                const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(b);
    }
    if (var_info && var_info->descriptorSetCount != 0 &&
        var_info->descriptorSetCount != pAllocateInfo->descriptorSetCount) {
        ICD_ERROR("vkAllocateDescriptorSets: variable descriptor count arrays "
                  "do not match descriptorSetCount");
        return VK_ERROR_INITIALIZATION_FAILED;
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
        // Record the effective count for every variable-count binding.
        for (const LayoutBinding& lb : layout->bindings) {
            if (!lb.variable_count) continue;
            uint32_t n = lb.count;
            if (var_info && var_info->pDescriptorCounts) {
                const uint32_t requested = var_info->pDescriptorCounts[i];
                if (requested == 0 || requested > lb.count) {
                    ICD_ERROR("vkAllocateDescriptorSets: variable descriptor "
                              "count %u is outside 1..%u", requested,
                              lb.count);
                    free_obj(s);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                n = requested;
            }
            s->variable_counts[lb.binding] = n;
        }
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
        const bool buffer_type =
            w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        const bool image_type =
            w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER;
        if (!buffer_type && !image_type) {
            ICD_ERROR("vkUpdateDescriptorSets: unsupported descriptor type %d",
                      static_cast<int>(w.descriptorType));
            continue;
        }
        VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
        const LayoutBinding* lb = nullptr;
        if (set->layout) {
            for (const LayoutBinding& candidate : set->layout->bindings)
                if (candidate.binding == w.dstBinding) lb = &candidate;
        }
        if (!lb) {
            ICD_ERROR("vkUpdateDescriptorSets: binding %u is not declared by "
                      "the descriptor set layout", w.dstBinding);
            continue;
        }
        if (lb->type != w.descriptorType) {
            ICD_ERROR("vkUpdateDescriptorSets: binding %u has layout type %d "
                      "but is updated as type %d", w.dstBinding,
                      static_cast<int>(lb->type),
                      static_cast<int>(w.descriptorType));
            continue;
        }
        uint32_t max_count = lb->count;
        auto vit = set->variable_counts.find(w.dstBinding);
        if (vit != set->variable_counts.end()) max_count = vit->second;
        const bool allow_null =
            (lb->flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT) != 0 ||
            (dev && dev->null_descriptor);
        if (w.dstArrayElement > max_count ||
            w.descriptorCount > max_count - w.dstArrayElement) {
            ICD_ERROR("vkUpdateDescriptorSets: binding %u update range "
                      "[%u, +%u) exceeds descriptor count %u",
                      w.dstBinding, w.dstArrayElement, w.descriptorCount,
                      max_count);
            continue;
        }
        if (image_type) {
            if (w.descriptorCount == 0 || !w.pImageInfo) {
                ICD_ERROR("vkUpdateDescriptorSets: image descriptorCount "
                          "must be nonzero and pImageInfo must be present");
                continue;
            }
            if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER &&
                w.descriptorCount != 1) {
                ICD_ERROR("vkUpdateDescriptorSets: SAMPLER binding %u must "
                          "be updated with descriptorCount 1", w.dstBinding);
                continue;
            }
            for (uint32_t e = 0; e < w.descriptorCount; ++e) {
                const uint32_t elem = w.dstArrayElement + e;
                const uint64_t key =
                    (static_cast<uint64_t>(w.dstBinding) << 32) | elem;
                const VkDescriptorImageInfo& ii = w.pImageInfo[e];
                AuroraImageDesc d;
                d.type = w.descriptorType;
                d.layout = ii.imageLayout;
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                    VkSampler_T* s =
                        reinterpret_cast<VkSampler_T*>(ii.sampler);
                    if (ii.imageView != VK_NULL_HANDLE ||
                        !is_obj(&s->h, ObjType::Sampler)) {
                        ICD_ERROR("vkUpdateDescriptorSets: SAMPLER binding %u "
                                  "needs a valid sampler and no image view",
                                  w.dstBinding);
                        set->images.erase(key);
                        continue;
                    }
                    d.sampler = s;
                    d.valid = true;
                    set->images[key] = d;
                    continue;
                }
                const bool view_null = ii.imageView == VK_NULL_HANDLE;
                const bool sampler_null = ii.sampler == VK_NULL_HANDLE;
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    !sampler_null) {
                    ICD_ERROR("vkUpdateDescriptorSets: STORAGE_IMAGE binding "
                              "%u element %u must not carry a sampler",
                              w.dstBinding, e);
                    set->images.erase(key);
                    continue;
                }
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                    !sampler_null) {
                    ICD_ERROR("vkUpdateDescriptorSets: SAMPLED_IMAGE binding "
                              "%u element %u must not carry a sampler",
                              w.dstBinding, e);
                    set->images.erase(key);
                    continue;
                }
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
                    !sampler_null) {
                    ICD_ERROR("vkUpdateDescriptorSets: INPUT_ATTACHMENT "
                              "binding %u element %u must not carry a sampler",
                              w.dstBinding, e);
                    set->images.erase(key);
                    continue;
                }
                const bool null_desc =
                    view_null ||
                    (w.descriptorType ==
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                     sampler_null);
                if (null_desc) {
                    if (!allow_null) {
                        ICD_ERROR("vkUpdateDescriptorSets: null image "
                                  "descriptor for binding %u element %u "
                                  "requires PARTIALLY_BOUND or the "
                                  "nullDescriptor feature",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    d.valid = false;
                    set->images[key] = d;
                    continue;
                }
                VkImageView_T* v =
                    reinterpret_cast<VkImageView_T*>(ii.imageView);
                if (!is_obj(&v->h, ObjType::ImageView) || !v->image ||
                    !v->image->bound) {
                    ICD_ERROR("vkUpdateDescriptorSets: image view for binding "
                              "%u element %u is invalid or not bound to memory",
                              w.dstBinding, e);
                    set->images.erase(key);
                    continue;
                }
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                    // No sampled-image shortcut: a storage image must carry
                    // STORAGE usage, a sampler is forbidden, and only the
                    // bounded storage format matrix is representable.
                    if (!(v->image->info.usage &
                          VK_IMAGE_USAGE_STORAGE_BIT)) {
                        ICD_ERROR("vkUpdateDescriptorSets: image for "
                                  "STORAGE_IMAGE binding %u element %u was not "
                                  "created with VK_IMAGE_USAGE_STORAGE_BIT",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    const bool storage_fmt_ok =
                        is_storage_image_format(v->image->info.format);
                    if (!storage_fmt_ok ||
                        v->image->info.mipLevels != 1 ||
                        v->image->info.samples != VK_SAMPLE_COUNT_1_BIT ||
                        v->image->info.arrayLayers != 1 ||
                        v->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                        v->mip_levels != 1 || v->layer_count != 1 ||
                        v->base_array_layer != 0) {
                        ICD_ERROR("vkUpdateDescriptorSets: STORAGE_IMAGE "
                                  "binding %u element %u requires a 1x, "
                                  "mipLevels=1, arrayLayers=1 2D view of an "
                                  "RGBA8_UNORM/UINT/SINT, R32_UINT/SINT/"
                                  "SFLOAT, RGBA16F or RGBA16_UINT/SINT image",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    if (ii.imageLayout != VK_IMAGE_LAYOUT_GENERAL) {
                        ICD_ERROR("vkUpdateDescriptorSets: STORAGE_IMAGE "
                                  "binding %u element %u requires "
                                  "VK_IMAGE_LAYOUT_GENERAL (got %d)",
                                  w.dstBinding, e,
                                  static_cast<int>(ii.imageLayout));
                        set->images.erase(key);
                        continue;
                    }
                    d.view = v;
                    d.valid = true;
                    // A storage-image descriptor is only bound in GENERAL;
                    // the dispatch-time check below still validates the live
                    // image layout (including layout transitions after the
                    // descriptor update).
                    set->images[key] = d;
                    continue;
                }
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                    // G6.9g.2: bounded input attachments are 1x RGBA8_UNORM
                    // colour attachment images read in
                    // SHADER_READ_ONLY_OPTIMAL layout.
                    if (v->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                        v->image->info.arrayLayers != 1 ||
                        v->image->info.format != VK_FORMAT_R8G8B8A8_UNORM ||
                        v->image->info.mipLevels != 1 ||
                        v->image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                        ICD_ERROR("vkUpdateDescriptorSets: INPUT_ATTACHMENT "
                                  "binding %u element %u requires a 1x, "
                                  "mipLevels=1 RGBA8_UNORM 2D colour "
                                  "attachment image",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    if (!(v->image->info.usage &
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
                        ICD_ERROR("vkUpdateDescriptorSets: image for "
                                  "INPUT_ATTACHMENT binding %u element %u "
                                  "was not created with "
                                  "COLOR_ATTACHMENT usage",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    if (ii.imageLayout !=
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                        ICD_ERROR("vkUpdateDescriptorSets: INPUT_ATTACHMENT "
                                  "binding %u element %u requires "
                                  "SHADER_READ_ONLY_OPTIMAL layout",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    d.view = v;
                    d.valid = true;
                    set->images[key] = d;
                    continue;
                }
                if (!(v->image->info.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
                    ICD_ERROR("vkUpdateDescriptorSets: image for binding %u "
                              "element %u was not created with "
                              "VK_IMAGE_USAGE_SAMPLED_BIT",
                              w.dstBinding, e);
                    set->images.erase(key);
                    continue;
                }
                if (w.descriptorType ==
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                    VkSampler_T* s =
                        reinterpret_cast<VkSampler_T*>(ii.sampler);
                    if (!is_obj(&s->h, ObjType::Sampler)) {
                        ICD_ERROR("vkUpdateDescriptorSets: "
                                  "COMBINED_IMAGE_SAMPLER binding %u element "
                                  "%u needs a sampler",
                                  w.dstBinding, e);
                        set->images.erase(key);
                        continue;
                    }
                    d.sampler = s;
                }
                d.view = v;
                d.valid = true;
                set->images[key] = d;
            }
            continue;
        }
        if (w.descriptorCount == 0 || !w.pBufferInfo) {
            ICD_ERROR("vkUpdateDescriptorSets: buffer descriptorCount must be "
                      "nonzero and pBufferInfo must be set");
            continue;
        }
        for (uint32_t e = 0; e < w.descriptorCount; ++e) {
            const uint32_t elem = w.dstArrayElement + e;
            const uint64_t key =
                (static_cast<uint64_t>(w.dstBinding) << 32) | elem;
            const VkDescriptorBufferInfo& bi = w.pBufferInfo[e];
            if (bi.buffer == VK_NULL_HANDLE) {
                if (allow_null) {
                    AuroraBufferDesc nd;
                    set->buffers[key] = nd;  // explicit valid=false null
                    continue;
                }
                ICD_ERROR("vkUpdateDescriptorSets: binding %u element %u has "
                          "a null buffer but is not partially bound and "
                          "nullDescriptor is disabled",
                          w.dstBinding, e);
                continue;
            }
            VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(bi.buffer);
            if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
                ICD_ERROR("vkUpdateDescriptorSets: buffer is not bound to "
                          "memory");
                set->buffers.erase(key);
                continue;
            }
            if (bi.offset > b->size) {
                ICD_ERROR("vkUpdateDescriptorSets: descriptor offset out of "
                          "range");
                continue;
            }
            uint64_t range = bi.range;
            if (range == VK_WHOLE_SIZE) range = b->size - bi.offset;
            if (range > b->size - bi.offset) {
                ICD_ERROR("vkUpdateDescriptorSets: descriptor range out of "
                          "bounds");
                continue;
            }
            AuroraBufferDesc d;
            d.address = b->device_address + bi.offset;
            d.range = range;
            d.buffer_size = b->size;
            d.base_offset = bi.offset;
            d.valid = true;
            set->buffers[key] = d;
        }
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
    aurora::trace::Span trace_span(
        "vkCreateComputePipelines",
        aurora::trace::Args().num("createInfoCount", createInfoCount));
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
        collect_binding_counts(layout, &opts);
        opts.robust_buffer_access =
            d->robust_buffer_access || d->null_descriptor;
        // Keep the simulator's narrow-address compile mode; compile
        // storage-buffer addressing with 32-bit adds when that backend is
        // active.
        opts.narrow_addresses = d->backend->requires_narrow_addresses();
        aurora::CompileResult cr = compile_shader(
            reinterpret_cast<const uint8_t*>(module->code.data()),
            module->code.size() * 4, opts);
        if (!cr.ok) {
            ICD_ERROR("compute pipeline for '%s' rejected: %s",
                      stage.pName, cr.error.c_str());
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (cr.uses_bda && !d->buffer_device_address) {
            ICD_ERROR("compute pipeline for '%s' rejected: "
                      "PhysicalStorageBuffer requires the bufferDeviceAddress "
                      "feature to be enabled at device creation",
                      stage.pName);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const uint64_t local_invocations =
            static_cast<uint64_t>(cr.local_size[0]) * cr.local_size[1] *
            cr.local_size[2];
        if (cr.local_size[0] == 0 || cr.local_size[0] > aurora::kAisaMaxWorkgroupSizeAxis ||
            cr.local_size[1] == 0 || cr.local_size[1] > aurora::kAisaMaxWorkgroupSizeAxis ||
            cr.local_size[2] == 0 || cr.local_size[2] > aurora::kAisaMaxWorkgroupSizeAxis ||
            local_invocations == 0 ||
            local_invocations > aurora::kAisaMaxWorkgroupInvocations) {
            ICD_ERROR("compute pipeline for '%s' rejected: local size "
                      "%ux%ux%u exceeds maxComputeWorkGroupSize 128 per axis "
                      "/ maxComputeWorkGroupInvocations 128",
                      stage.pName, cr.local_size[0], cr.local_size[1],
                      cr.local_size[2]);
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        std::string binding_error;
        if (!validate_used_binding_kinds(layout, cr.bindings,
                                         &binding_error)) {
            ICD_ERROR("compute pipeline for '%s' rejected: %s",
                      stage.pName, binding_error.c_str());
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
        if (i == 0)
            trace_span.arg(aurora::trace::Args()
                               .u64("pipeline", reinterpret_cast<uintptr_t>(p))
                               .str("kernel", p->kernel.name.c_str()));
    }
    return overall;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    (void)pipelineCache;
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfos || !pPipelines)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->backend->supports_graphics()) {
        ICD_ERROR("vkCreateGraphicsPipelines: the %s backend has no "
                  "rasterizer; the RTL simulator only supports compute",
                  d->backend->name());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        pPipelines[i] = VK_NULL_HANDLE;
        const VkGraphicsPipelineCreateInfo& ci = pCreateInfos[i];
        if (ci.sType != VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO) {
            ICD_ERROR("vkCreateGraphicsPipelines: bad sType");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (ci.stageCount != 2 || !ci.pStages) {
            ICD_ERROR("vkCreateGraphicsPipelines: exactly a vertex and a "
                      "fragment stage are required (got %u)",
                      ci.stageCount);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        VkRenderPass_T* rp = reinterpret_cast<VkRenderPass_T*>(ci.renderPass);
        VkPipelineLayout_T* layout =
            reinterpret_cast<VkPipelineLayout_T*>(ci.layout);
        const bool dynamic_pipeline = ci.renderPass == VK_NULL_HANDLE;
        uint32_t pipeline_subpass = 0;
        if (dynamic_pipeline) {
            if (ci.subpass != 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic-rendering "
                          "pipelines require subpass 0 (got %u)", ci.subpass);
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
        } else {
            if (!rp || !is_obj(&rp->h, ObjType::RenderPass)) {
                ICD_ERROR("vkCreateGraphicsPipelines: null or invalid render "
                          "pass");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (ci.subpass >= rp->subpasses.size()) {
                ICD_ERROR("vkCreateGraphicsPipelines: subpass %u is outside "
                          "the render pass (%zu subpass(es))", ci.subpass,
                          rp->subpasses.size());
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            pipeline_subpass = ci.subpass;
        }
        std::vector<VkFormat> pipeline_color_formats;
        VkFormat pipeline_depth_format = VK_FORMAT_UNDEFINED;
        VkFormat pipeline_stencil_format = VK_FORMAT_UNDEFINED;
        bool pipeline_has_depth = false;
        if (dynamic_pipeline) {
            const VkPipelineRenderingCreateInfo* ri = nullptr;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ci.pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO)
                    ri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(
                        b);
            }
            if (!ri) {
                ICD_ERROR("vkCreateGraphicsPipelines: a pipeline with no "
                          "render pass requires VkPipelineRenderingCreateInfo "
                          "in pNext");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (ri->viewMask != 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic rendering does "
                          "not support multiview (viewMask 0x%x)",
                          ri->viewMask);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (ri->colorAttachmentCount < 1 ||
                ri->colorAttachmentCount > 4 ||
                !ri->pColorAttachmentFormats) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic rendering "
                          "supports 1..4 colour attachments (got %u)",
                          ri->colorAttachmentCount);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            bool formats_ok = true;
            for (uint32_t c = 0; c < ri->colorAttachmentCount; ++c) {
                const VkFormat f = ri->pColorAttachmentFormats[c];
                if (!is_color_attachment_format(f)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dynamic colour "
                              "format %d (attachment %u) is not a ROP v2 "
                              "colour attachment",
                              static_cast<int>(f), c);
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    formats_ok = false;
                    break;
                }
                if (c > 0 && f == VK_FORMAT_R16G16B16A16_UNORM) {
                    ICD_ERROR("vkCreateGraphicsPipelines: RGBA16 dynamic "
                              "colour attachment %u is not supported (the "
                              "batched ROP keeps RGBA16 at attachment 0 only)",
                              c);
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    formats_ok = false;
                    break;
                }
                pipeline_color_formats.push_back(f);
            }
            if (!formats_ok) continue;
            if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED) {
                if (!is_depth_image_format(ri->depthAttachmentFormat)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dynamic depth format "
                              "%d is not supported (D32_SFLOAT, "
                              "D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT)",
                              static_cast<int>(ri->depthAttachmentFormat));
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    continue;
                }
                pipeline_depth_format = ri->depthAttachmentFormat;
                pipeline_has_depth = true;
            }
            // Dynamic rendering's combined depth/stencil formats require the
            // same explicit format on both pipeline aspects; depth-only D32
            // keeps stencilAttachmentFormat UNDEFINED.
            if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED &&
                is_stencil_image_format(ri->depthAttachmentFormat)) {
                if (ri->stencilAttachmentFormat !=
                    ri->depthAttachmentFormat) {
                    ICD_ERROR("vkCreateGraphicsPipelines: combined dynamic "
                              "depth/stencil format %d requires "
                              "stencilAttachmentFormat to match (got %d)",
                              static_cast<int>(ri->depthAttachmentFormat),
                              static_cast<int>(ri->stencilAttachmentFormat));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
            } else if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic "
                          "stencilAttachmentFormat %d requires a matching "
                          "combined depth/stencil depthAttachmentFormat",
                          static_cast<int>(ri->stencilAttachmentFormat));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            pipeline_stencil_format = ri->stencilAttachmentFormat;
        } else {
            bool has_rendering_info = false;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ci.pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO)
                    has_rendering_info = true;
            }
            if (has_rendering_info) {
                ICD_ERROR("vkCreateGraphicsPipelines: "
                          "VkPipelineRenderingCreateInfo must not be chained "
                          "when the pipeline names a render pass");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (!is_obj(&rp->h, ObjType::RenderPass)) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid render pass");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            pipeline_color_formats = rp->color_formats;
            pipeline_depth_format = rp->depth_format;
            pipeline_has_depth = rp->has_depth;
            if (rp->has_depth && is_stencil_image_format(rp->depth_format))
                pipeline_stencil_format = rp->depth_format;
        }
        if (!is_obj(&layout->h, ObjType::PipelineLayout)) {
            ICD_ERROR("vkCreateGraphicsPipelines: invalid pipeline layout");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        const VkPipelineShaderStageCreateInfo* vs = nullptr;
        const VkPipelineShaderStageCreateInfo* fs = nullptr;
        bool bad_stage = false;
        for (uint32_t s = 0; s < ci.stageCount; ++s) {
            const VkPipelineShaderStageCreateInfo& st = ci.pStages[s];
            if (st.pSpecializationInfo &&
                st.pSpecializationInfo->mapEntryCount > 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: specialization constants "
                          "are not supported");
                bad_stage = true;
                break;
            }
            if (st.stage == VK_SHADER_STAGE_VERTEX_BIT)
                vs = &st;
            else if (st.stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                fs = &st;
            else {
                ICD_ERROR("vkCreateGraphicsPipelines: stage 0x%x is not part "
                          "of the Aurora graphics subset",
                          static_cast<unsigned>(st.stage));
                bad_stage = true;
                break;
            }
        }
        if (bad_stage) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!vs || !fs) {
            ICD_ERROR("vkCreateGraphicsPipelines: a vertex and a fragment "
                      "stage are required");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        auto module_ok = [&](const VkPipelineShaderStageCreateInfo* st) {
            VkShaderModule_T* m =
                reinterpret_cast<VkShaderModule_T*>(st->module);
            if (!is_obj(&m->h, ObjType::ShaderModule)) return false;
            if (!st->pName || st->pName[0] == '\0') return false;
            return true;
        };
        if (!module_ok(vs) || !module_ok(fs)) {
            ICD_ERROR("vkCreateGraphicsPipelines: invalid shader module or "
                      "missing entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }

        // Fixed-function state accepted by the software rasterizer.
        if (!ci.pVertexInputState || !ci.pInputAssemblyState ||
            !ci.pViewportState || !ci.pRasterizationState ||
            !ci.pMultisampleState || !ci.pColorBlendState) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex input, input "
                      "assembly, viewport, rasterization, multisample and "
                      "colour blend state are required");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (ci.pTessellationState != nullptr) {
            ICD_ERROR("vkCreateGraphicsPipelines: tessellation is not "
                      "supported");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (ci.pDynamicState && ci.pDynamicState->dynamicStateCount != 0) {
            ICD_ERROR("vkCreateGraphicsPipelines: dynamic state is not "
                      "supported; bake viewport/scissor into the pipeline");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineVertexInputStateCreateInfo& vis =
            *ci.pVertexInputState;
        bool vertex_state_ok = true;
        std::map<uint32_t, uint32_t> binding_divisors;
        std::set<uint32_t> explicit_divisors;
        for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b)
            if (vis.pVertexBindingDescriptions)
                binding_divisors[vis.pVertexBindingDescriptions[b].binding] = 0;
        // G6.10: VkPipelineVertexInputDivisorStateCreateInfo{EXT,KHR} in the
        // vertex-input pNext chain. Only the KHR/EXT numeric sType exists;
        // the structs share it, so one case covers both spellings.
        for (const VkBaseInStructure* s =
                 reinterpret_cast<const VkBaseInStructure*>(vis.pNext);
             s; s = s->pNext) {
            if (s->sType !=
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT)
                continue;
            const auto* ds = reinterpret_cast<
                const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(s);
            if (ds->vertexBindingDivisorCount &&
                !ds->pVertexBindingDivisors) {
                ICD_ERROR("vkCreateGraphicsPipelines: vertex divisor state "
                          "has a null array");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                vertex_state_ok = false;
                break;
            }
            for (uint32_t d = 0; d < ds->vertexBindingDivisorCount; ++d) {
                const VkVertexInputBindingDivisorDescriptionEXT& bd =
                    ds->pVertexBindingDivisors[d];
                if (binding_divisors.find(bd.binding) ==
                    binding_divisors.end()) {
                    ICD_ERROR("vkCreateGraphicsPipelines: divisor refers to "
                              "missing binding %u", bd.binding);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    vertex_state_ok = false;
                    break;
                }
                if (bd.divisor > kMaxVertexAttribDivisor) {
                    ICD_ERROR("vkCreateGraphicsPipelines: binding %u divisor "
                              "%u exceeds maxVertexAttribDivisor %u",
                              bd.binding, bd.divisor,
                              kMaxVertexAttribDivisor);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    vertex_state_ok = false;
                    break;
                }
                binding_divisors[bd.binding] = bd.divisor;
                explicit_divisors.insert(bd.binding);
            }
            if (!vertex_state_ok) break;
        }
        if (!vertex_state_ok) continue;
        if (vis.vertexBindingDescriptionCount > 4 ||
            vis.vertexAttributeDescriptionCount > 16 ||
            (vis.vertexBindingDescriptionCount &&
             !vis.pVertexBindingDescriptions) ||
            (vis.vertexAttributeDescriptionCount &&
             !vis.pVertexAttributeDescriptions)) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex input description "
                      "limits exceeded or null arrays");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b) {
            const VkVertexInputBindingDescription& bd =
                vis.pVertexBindingDescriptions[b];
            if ((bd.inputRate != VK_VERTEX_INPUT_RATE_VERTEX &&
                 bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE) ||
                bd.stride == 0 || bd.stride > 2048) {
                ICD_ERROR("vkCreateGraphicsPipelines: binding %u must have "
                          "VERTEX or INSTANCE input rate and a stride in "
                          "1..2048", bd.binding);
                vertex_state_ok = false;
                break;
            }
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) {
                // Vulkan's divisor default is 1 for an instance-rate binding;
                // an explicit divisor 0 has DIFFERENT semantics that this
                // backend does not implement, so it is rejected loudly.
                if (explicit_divisors.count(bd.binding) == 0)
                    binding_divisors[bd.binding] = 1;
                else if (binding_divisors[bd.binding] == 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: binding %u is "
                              "instance-rate with divisor 0; use divisor >= 1",
                              bd.binding);
                    vertex_state_ok = false;
                    break;
                }
            } else if (binding_divisors[bd.binding] != 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: binding %u is "
                          "vertex-rate but declares divisor %u",
                          bd.binding, binding_divisors[bd.binding]);
                vertex_state_ok = false;
                break;
            }
        }
        for (uint32_t a = 0; vertex_state_ok &&
                             a < vis.vertexAttributeDescriptionCount; ++a) {
            const VkVertexInputAttributeDescription& ad =
                vis.pVertexAttributeDescriptions[a];
            if (ad.location >= 16) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u is "
                          "outside the 0..15 subset",
                          ad.location);
                vertex_state_ok = false;
                break;
            }
            for (uint32_t prev = 0; prev < a; ++prev) {
                if (vis.pVertexAttributeDescriptions[prev].location ==
                    ad.location) {
                    ICD_ERROR("vkCreateGraphicsPipelines: duplicate vertex "
                              "attribute location %u",
                              ad.location);
                    vertex_state_ok = false;
                    break;
                }
            }
            if (!vertex_state_ok) break;
            uint32_t comps = vertex_format_components(ad.format);
            const VkVertexInputBindingDescription* bd = nullptr;
            for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b)
                if (vis.pVertexBindingDescriptions[b].binding == ad.binding)
                    bd = &vis.pVertexBindingDescriptions[b];
            if (!bd) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u "
                          "refers to missing binding %u",
                          ad.location, ad.binding);
                vertex_state_ok = false;
                break;
            }
            if (comps == 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u "
                          "format %d is not supported (float 32-bit formats "
                          "only)",
                          ad.location, static_cast<int>(ad.format));
                vertex_state_ok = false;
                break;
            }
            if (static_cast<uint64_t>(ad.offset) + comps * 4ull > bd->stride) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u "
                          "overruns binding %u stride",
                          ad.location, ad.binding);
                vertex_state_ok = false;
                break;
            }
        }
        if (!vertex_state_ok) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineInputAssemblyStateCreateInfo& ias =
            *ci.pInputAssemblyState;
        if (ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_POINT_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_LINE_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_LINE_STRIP &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY) {
            ICD_ERROR("vkCreateGraphicsPipelines: only TRIANGLE_LIST, "
                      "TRIANGLE_STRIP, TRIANGLE_FAN, POINT_LIST, LINE_LIST, "
                      "LINE_STRIP and the four adjacency topologies are "
                      "supported (topology %d)",
                      static_cast<int>(ias.topology));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        // Primitive restart is bounded to strip topologies (including
        // adjacency strips), matching Vulkan's requirement that list
        // topologies leave it disabled.
        const bool strip_topology =
            ias.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
        if (ias.primitiveRestartEnable != VK_FALSE && !strip_topology) {
            ICD_ERROR("vkCreateGraphicsPipelines: primitive restart requires "
                      "a strip topology (topology %d)",
                      static_cast<int>(ias.topology));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineViewportStateCreateInfo& vps = *ci.pViewportState;
        if (vps.viewportCount != 1 || vps.scissorCount != 1 ||
            !vps.pViewports || !vps.pScissors) {
            ICD_ERROR("vkCreateGraphicsPipelines: exactly one static viewport "
                      "and scissor are required");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkViewport& vp = vps.pViewports[0];
        const VkRect2D& sc = vps.pScissors[0];
        if (!(vp.width > 0.0f) || !(vp.height > 0.0f) ||
            !std::isfinite(vp.x) || !std::isfinite(vp.y)) {
            ICD_ERROR("vkCreateGraphicsPipelines: viewport must have a "
                      "positive, finite extent");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (sc.offset.x < 0 || sc.offset.y < 0 || sc.extent.width == 0 ||
            sc.extent.height == 0) {
            ICD_ERROR("vkCreateGraphicsPipelines: scissor must be a non-empty "
                      "rectangle inside the framebuffer");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        const VkPipelineRasterizationStateCreateInfo& rs =
            *ci.pRasterizationState;
        const VkCullModeFlags cull = rs.cullMode;
        const bool bias_valid =
            rs.depthBiasEnable == VK_FALSE ||
            (std::isfinite(rs.depthBiasConstantFactor) &&
             rs.depthBiasSlopeFactor == 0.0f);
        if (rs.rasterizerDiscardEnable != VK_FALSE ||
            rs.polygonMode != VK_POLYGON_MODE_FILL ||
            !bias_valid ||
            (cull & ~(VK_CULL_MODE_FRONT_BIT | VK_CULL_MODE_BACK_BIT)) != 0 ||
            (rs.frontFace != VK_FRONT_FACE_COUNTER_CLOCKWISE &&
             rs.frontFace != VK_FRONT_FACE_CLOCKWISE)) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterization state outside "
                      "the Aurora subset (FILL, constant depth bias only (slope "
                      "must be 0), optional depth clamp, discard off, cull "
                      "NONE/FRONT/BACK)");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!std::isfinite(rs.lineWidth) || !(rs.lineWidth >= 1.0f) ||
            !(rs.lineWidth <= 8.0f)) {
            ICD_ERROR("vkCreateGraphicsPipelines: lineWidth must be a finite "
                      "value in [1.0, 8.0] (got %f)",
                      static_cast<double>(rs.lineWidth));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        // The advertised lineWidthGranularity is 1/16 pixel; round to the
        // nearest supported width (Vulkan's nearest-supported-width rule).
        const double lw_scaled =
            static_cast<double>(rs.lineWidth) * 65536.0;
        uint32_t line_width_fixed = static_cast<uint32_t>(
            std::llround(lw_scaled / 4096.0) * 4096.0);
        if (line_width_fixed < 65536u) line_width_fixed = 65536u;
        if (line_width_fixed > (8u << 16)) line_width_fixed = 8u << 16;
        const VkPipelineMultisampleStateCreateInfo& ms = *ci.pMultisampleState;
        const VkSampleCountFlagBits pipeline_samples = ms.rasterizationSamples;
        const bool non_triangle_topology =
            ias.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
        if (non_triangle_topology && cull != VK_CULL_MODE_NONE) {
            ICD_ERROR("vkCreateGraphicsPipelines: front/back culling does "
                      "not apply to point/line topologies");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (non_triangle_topology &&
            pipeline_samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateGraphicsPipelines: point/line rasterization "
                      "supports 1x only (got %d samples)",
                      static_cast<int>(pipeline_samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (pipeline_samples != VK_SAMPLE_COUNT_1_BIT &&
            pipeline_samples != VK_SAMPLE_COUNT_4_BIT &&
            pipeline_samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterizationSamples %d is "
                      "outside the 1x/4x/8x subset",
                      static_cast<int>(pipeline_samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!dynamic_pipeline && pipeline_samples != rp->samples) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterizationSamples %d "
                      "does not match the render pass sample count %d",
                      static_cast<int>(pipeline_samples),
                      static_cast<int>(rp->samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (pipeline_samples != VK_SAMPLE_COUNT_1_BIT) {
            bool msaa_formats_ok = true;
            for (uint32_t c = 0; c < pipeline_color_formats.size(); ++c) {
                if (!is_color_attachment_format(
                        pipeline_color_formats[c]) ||
                    (c > 0 && pipeline_color_formats[c] ==
                                  VK_FORMAT_R16G16B16A16_UNORM)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: MSAA colour "
                              "attachment %u format %d is not supported "
                              "(RGBA8/RGB10A2/sRGB8_ALPHA8 plus RGBA16 at "
                              "attachment 0 only)", c,
                              static_cast<int>(pipeline_color_formats[c]));
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    msaa_formats_ok = false;
                    break;
                }
            }
            if (!msaa_formats_ok) continue;
            if (pipeline_has_depth &&
                pipeline_depth_format != VK_FORMAT_D32_SFLOAT &&
                !is_stencil_image_format(pipeline_depth_format)) {
                ICD_ERROR("vkCreateGraphicsPipelines: MSAA depth format %d "
                          "is not supported",
                          static_cast<int>(pipeline_depth_format));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        // G6.5: the RTL path implements fixed-pattern 4x/8x for the same
        // RGBA8 colour / D32 depth attachments as the host reference. The
        // format combination is checked when the draw runs (the pipeline
        // object does not retain the render-pass attachment formats).

        if (ms.alphaToCoverageEnable != VK_FALSE ||
            ms.alphaToOneEnable != VK_FALSE) {
            // G6.5h: alpha-to-coverage/alpha-to-one are defined only for the
            // bounded 4x/8x MSAA path; 1x (and any other count) is rejected
            // loudly rather than silently ignored.
            if (pipeline_samples != VK_SAMPLE_COUNT_4_BIT &&
                pipeline_samples != VK_SAMPLE_COUNT_8_BIT) {
                ICD_ERROR("vkCreateGraphicsPipelines: alpha-to-coverage and "
                          "alpha-to-one require 4x or 8x MSAA (got %d "
                          "samples)",
                          static_cast<int>(pipeline_samples));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (ms.sampleShadingEnable != VK_FALSE) {
            // G6.5 fractional sample-rate shading: minSampleShading must be
            // finite and in (0, 1].  The number of samples shaded per covered
            // pixel is max(1, ceil(minSampleShading * rasterizationSamples)),
            // selecting the lowest N covered sample ids.
            if (!(ms.minSampleShading > 0.0f) ||
                ms.minSampleShading > 1.0f) {
                ICD_ERROR("vkCreateGraphicsPipelines: sample shading requires "
                          "minSampleShading in (0, 1] (got %f)",
                          static_cast<double>(ms.minSampleShading));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (pipeline_samples == VK_SAMPLE_COUNT_1_BIT) {
                // One sample per pixel is identical to ordinary 1x shading;
                // keep the feature path but no per-sample launch is needed.
            }
        }
        if (ci.pDepthStencilState) {
            const VkPipelineDepthStencilStateCreateInfo& ds =
                *ci.pDepthStencilState;
            if (ds.depthBoundsTestEnable != VK_FALSE) {
                if (!pipeline_has_depth ||
                    !std::isfinite(ds.minDepthBounds) ||
                    !std::isfinite(ds.maxDepthBounds) ||
                    ds.minDepthBounds < 0.0f ||
                    ds.maxDepthBounds > 1.0f ||
                    ds.minDepthBounds > ds.maxDepthBounds) {
                    ICD_ERROR("vkCreateGraphicsPipelines: depth bounds need a "
                              "depth attachment and 0 <= min <= max <= 1");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    continue;
                }
            }
            if (ds.stencilTestEnable != VK_FALSE) {
                if (!pipeline_has_depth ||
                    !is_stencil_image_format(pipeline_depth_format)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: stencil testing "
                              "requires a D24_UNORM_S8_UINT or "
                              "D32_SFLOAT_S8_UINT depth attachment");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                // G6.5b: per-sample stencil is supported at 4x/8x on
                // D24S8/D32S8 attachments with the same front=back state.
                const VkStencilOpState& f = ds.front;
                const VkStencilOpState& b = ds.back;
                if (f.failOp != b.failOp || f.passOp != b.passOp ||
                    f.depthFailOp != b.depthFailOp ||
                    f.compareOp != b.compareOp || f.compareMask != b.compareMask ||
                    f.writeMask != b.writeMask || f.reference != b.reference) {
                    ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has one "
                              "stencil state; front and back must match");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                if (f.compareOp < VK_COMPARE_OP_NEVER ||
                    f.compareOp > VK_COMPARE_OP_ALWAYS ||
                    f.failOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                    f.passOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                    f.depthFailOp > VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                    ICD_ERROR("vkCreateGraphicsPipelines: invalid stencil "
                              "compare/op state");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    continue;
                }
            }
            const bool depth_used = ds.depthTestEnable != VK_FALSE ||
                                    ds.depthWriteEnable != VK_FALSE;
            if (ds.depthTestEnable != VK_FALSE &&
                (ds.depthCompareOp < VK_COMPARE_OP_NEVER ||
                 ds.depthCompareOp > VK_COMPARE_OP_ALWAYS)) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid depthCompareOp "
                          "%d",
                          static_cast<int>(ds.depthCompareOp));
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (depth_used && !pipeline_has_depth) {
                ICD_ERROR("vkCreateGraphicsPipelines: depth testing is "
                          "enabled but the pipeline has no depth "
                          "attachment");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        const VkPipelineColorBlendStateCreateInfo& cbs = *ci.pColorBlendState;
        if (cbs.logicOpEnable != VK_FALSE || cbs.attachmentCount < 1 ||
            cbs.attachmentCount > 4 || !cbs.pAttachments) {
            ICD_ERROR("vkCreateGraphicsPipelines: 1..4 colour blend "
                      "attachments without logic op are required (got %u)",
                      cbs.attachmentCount);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        std::vector<uint32_t> blend_modes(cbs.attachmentCount, 0);
        bool blend_ok = true;
        for (uint32_t i = 0; i < cbs.attachmentCount; ++i) {
            const VkPipelineColorBlendAttachmentState& ba =
                cbs.pAttachments[i];
            if (!rtl_blend_mode(ba, &blend_modes[i])) {
                ICD_ERROR("vkCreateGraphicsPipelines: colour attachment %u "
                          "blend factors/ops are not implemented by the RTL "
                          "ROP (equal colour/alpha factors; ADD with "
                          "SRC_ALPHA/ONE_MINUS_SRC_ALPHA, ONE/ONE, "
                          "ONE_MINUS_DST_ALPHA/DST_ALPHA, "
                          "ONE_MINUS_SRC_ALPHA/SRC_ALPHA, ONE/ZERO; SUBTRACT "
                          "or REVERSE_SUBTRACT with ONE/ONE; MIN/MAX with "
                          "ONE/ONE)",
                          i);
                blend_ok = false;
                break;
            }
            // G6.12: per-target blend/mask applies per sample at 4x/8x too;
            // only the RTL ROP blend-mode subset above is accepted.
        }
        if (!blend_ok) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineColorBlendAttachmentState& cba = cbs.pAttachments[0];

        // Compile both stages through the SPIR-V -> AISA compiler.  The RTL
        // graphics path runs both stages as 32-thread blocks (the fragment
        // launch and the ROP share the rasterizer's fragment stream) and needs
        // the narrow-address codegen; the host reference keeps 64.
        aurora::CompileOptions opts;
        opts.graphics_block = d->backend->rtl_graphics() ? 32 : 64;
        opts.narrow_addresses = d->backend->requires_narrow_addresses();
        opts.binding_offsets = layout->slot_offsets;
        collect_binding_counts(layout, &opts);
        opts.robust_buffer_access =
            d->robust_buffer_access || d->null_descriptor;
        auto compile_stage = [&](const VkPipelineShaderStageCreateInfo* st,
                                 aurora::CompileResult* out) -> bool {
            VkShaderModule_T* m =
                reinterpret_cast<VkShaderModule_T*>(st->module);
            *out = compile_shader(
                reinterpret_cast<const uint8_t*>(m->code.data()),
                m->code.size() * 4, opts);
            if (!out->ok) {
                ICD_ERROR("graphics pipeline stage '%s' rejected: %s",
                          st->pName, out->error.c_str());
                return false;
            }
            return true;
        };
        aurora::CompileResult vcr, fcr;
        if (!compile_stage(vs, &vcr) || !compile_stage(fs, &fcr)) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (vcr.uses_bda || fcr.uses_bda) {
            if (!d->buffer_device_address) {
                ICD_ERROR("graphics pipeline rejected: PhysicalStorageBuffer "
                          "requires the bufferDeviceAddress feature to be "
                          "enabled at device creation");
            } else {
                ICD_ERROR("graphics pipeline rejected: PhysicalStorageBuffer "
                          "(buffer device address) is implemented for compute "
                          "pipelines only in the bounded G5.xb slice");
            }
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (vcr.graphics.stage != aurora::GraphicsInfo::Vertex) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex stage module is not a "
                      "Vertex SPIR-V entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (fcr.graphics.stage != aurora::GraphicsInfo::Fragment) {
            ICD_ERROR("vkCreateGraphicsPipelines: fragment stage module is not "
                      "a Fragment SPIR-V entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Every shader vertex input location must be supplied by an attribute.
        bool inputs_ok = true;
        for (uint32_t loc : vcr.graphics.input_locations) {
            bool found = false;
            for (uint32_t a = 0; a < vis.vertexAttributeDescriptionCount; ++a)
                if (vis.pVertexAttributeDescriptions[a].location == loc)
                    found = true;
            if (!found) {
                ICD_ERROR("vkCreateGraphicsPipelines: vertex shader input "
                          "location %u has no VkVertexInputAttributeDescription",
                          loc);
                inputs_ok = false;
            }
        }
        if (!inputs_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Every fragment varying must be written by the vertex stage.
        bool varyings_ok = true;
        for (uint32_t loc : fcr.graphics.input_locations) {
            if (std::find(vcr.graphics.output_locations.begin(),
                          vcr.graphics.output_locations.end(),
                          loc) == vcr.graphics.output_locations.end()) {
                ICD_ERROR("vkCreateGraphicsPipelines: fragment input location "
                          "%u is not written by the vertex stage",
                          loc);
                varyings_ok = false;
            }
        }
        if (!varyings_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // A graphics push-constant block must be covered by a declared
        // VkPushConstantRange.  Without this check the shader would read
        // zero-filled constant-bank bytes: a silent wrong answer.
        const uint32_t push_needed =
            std::max(vcr.graphics.push_constant_bytes,
                     fcr.graphics.push_constant_bytes);
        if (push_needed > 0) {
            // The compiler addresses the graphics push-constant block from
            // constant-bank offset PUSH_CONSTANT (block offset 0).  A range
            // with a non-zero offset would be copied at the wrong place, so
            // only offset-0 ranges are accepted rather than silently
            // misreading the constant bank.
            bool push_ok = false;
            for (const VkPushConstantRange& r : layout->push_ranges) {
                const VkShaderStageFlags stages =
                    r.stageFlags & (VK_SHADER_STAGE_VERTEX_BIT |
                                    VK_SHADER_STAGE_FRAGMENT_BIT);
                if (stages != 0 && r.offset == 0 && r.size >= push_needed) {
                    push_ok = true;
                    break;
                }
            }
            if (!push_ok) {
                ICD_ERROR("vkCreateGraphicsPipelines: shaders use %u bytes of "
                          "push constants but no vertex/fragment range "
                          "covering [0, %u) is declared (non-zero push range "
                          "offsets are not supported)",
                          push_needed, push_needed);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }

        VkPipeline_T* p = new_obj<VkPipeline_T>();
        p->h.type = ObjType::Pipeline;
        p->kind = PipelineKind::Graphics;
        p->device = d;
        p->layout = layout;
        p->render_pass = dynamic_pipeline ? nullptr : rp;
        p->subpass = pipeline_subpass;
        p->dynamic_rendering = dynamic_pipeline;
        p->dynamic_color_formats = pipeline_color_formats;
        p->dynamic_depth_format = pipeline_depth_format;
        p->dynamic_stencil_format = pipeline_stencil_format;
        p->dynamic_samples = pipeline_samples;
        p->graphics.bindings.assign(vis.pVertexBindingDescriptions,
                                    vis.pVertexBindingDescriptions +
                                        vis.vertexBindingDescriptionCount);
        p->graphics.attributes.assign(vis.pVertexAttributeDescriptions,
                                      vis.pVertexAttributeDescriptions +
                                          vis.vertexAttributeDescriptionCount);
        p->graphics.divisors = binding_divisors;
        p->graphics.topology = ias.topology;
        p->graphics.primitive_restart =
            ias.primitiveRestartEnable != VK_FALSE;
        p->graphics.viewport = vp;
        p->graphics.scissor = sc;
        p->graphics.cull_mode = cull;
        p->graphics.front_face = rs.frontFace;
        p->graphics.line_width_fixed = line_width_fixed;
        p->graphics.line_width =
            static_cast<float>(line_width_fixed) / 65536.0f;
        p->graphics.color_write_mask = cba.colorWriteMask;
        p->graphics.blend_enable = cba.blendEnable != VK_FALSE;
        (void)rtl_blend_mode(cba, &p->graphics.blend_mode);
        p->graphics.color_write_masks.clear();
        p->graphics.blend_enables.clear();
        p->graphics.blend_modes.clear();
        for (uint32_t i = 0; i < cbs.attachmentCount; ++i) {
            p->graphics.color_write_masks.push_back(
                cbs.pAttachments[i].colorWriteMask);
            p->graphics.blend_enables.push_back(
                cbs.pAttachments[i].blendEnable != VK_FALSE);
            p->graphics.blend_modes.push_back(blend_modes[i]);
        }
        if (ms.pSampleMask) {
            p->graphics.sample_mask = ms.pSampleMask[0];
            if (pipeline_samples == VK_SAMPLE_COUNT_8_BIT)
                p->graphics.sample_mask &= 0xFFu;
            else if (pipeline_samples == VK_SAMPLE_COUNT_4_BIT)
                p->graphics.sample_mask &= 0xFu;
            else
                p->graphics.sample_mask =
                    (p->graphics.sample_mask & 1u) ? 1u : 0u;
        } else {
            p->graphics.sample_mask =
                pipeline_samples == VK_SAMPLE_COUNT_8_BIT
                    ? 0xFFu
                    : (pipeline_samples == VK_SAMPLE_COUNT_4_BIT ? 0xFu : 1u);
        }
        p->graphics.sample_shading =
            ms.sampleShadingEnable != VK_FALSE &&
            (pipeline_samples == VK_SAMPLE_COUNT_4_BIT ||
             pipeline_samples == VK_SAMPLE_COUNT_8_BIT);
        p->graphics.min_sample_shading = ms.minSampleShading;
        p->graphics.alpha_to_coverage =
            ms.alphaToCoverageEnable != VK_FALSE;
        p->graphics.alpha_to_one = ms.alphaToOneEnable != VK_FALSE;
        p->graphics.depth_clamp_enable = rs.depthClampEnable != VK_FALSE;
        p->graphics.depth_bias_constant =
            rs.depthBiasEnable != VK_FALSE ? rs.depthBiasConstantFactor : 0.0f;
        if (ci.pDepthStencilState) {
            p->graphics.depth_test_enable =
                ci.pDepthStencilState->depthTestEnable != VK_FALSE;
            p->graphics.depth_write_enable =
                ci.pDepthStencilState->depthWriteEnable != VK_FALSE;
            p->graphics.depth_compare_op = ci.pDepthStencilState->depthCompareOp;
            p->graphics.depth_bounds_enable =
                ci.pDepthStencilState->depthBoundsTestEnable != VK_FALSE;
            p->graphics.depth_bounds_min = ci.pDepthStencilState->minDepthBounds;
            p->graphics.depth_bounds_max = ci.pDepthStencilState->maxDepthBounds;
            p->graphics.stencil_test_enable =
                ci.pDepthStencilState->stencilTestEnable != VK_FALSE;
            p->graphics.stencil = ci.pDepthStencilState->front;
        }
        auto fill_kernel = [](aurora::Kernel* k,
                              const aurora::CompileResult& cr) {
            k->code = cr.code;
            k->entry_pc = cr.entry_pc[0];
            k->smem_bytes = cr.smem_bytes;
            k->num_gprs = cr.num_gprs;
            k->launch.block[0] = cr.local_size[0];
            k->launch.block[1] = cr.local_size[1];
            k->launch.block[2] = cr.local_size[2];
            k->max_instructions = 100'000'000;
        };
        fill_kernel(&p->vertex_kernel, vcr);
        fill_kernel(&p->fragment_kernel, fcr);
        p->vertex_info = vcr.graphics;
        p->fragment_info = fcr.graphics;
        // Descriptor bindings used by either stage (the ICD fills the same
        // constant-bank slots for both stage launches).
        auto add_binding = [&](const aurora::BindingSlot& b) {
            for (const aurora::BindingSlot& e : p->used_bindings)
                if (e.set == b.set && e.binding == b.binding) return;
            p->used_bindings.push_back(b);
        };
        for (const aurora::BindingSlot& b : vcr.bindings) add_binding(b);
        for (const aurora::BindingSlot& b : fcr.bindings) add_binding(b);
        std::string binding_error;
        if (!validate_used_binding_kinds(layout, p->used_bindings,
                                         &binding_error)) {
            ICD_ERROR("graphics pipeline rejected: %s",
                      binding_error.c_str());
            free_obj(p);
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (!dynamic_pipeline) {
            const bool input_ok = [&]() {
                for (const aurora::BindingSlot& b : p->used_bindings) {
                    if (b.kind !=
                        aurora::BindingSlot::Kind::InputAttachment)
                        continue;
                    if (b.input_attachment_index >=
                        rp->subpasses[pipeline_subpass].inputs.size()) {
                        ICD_ERROR("graphics pipeline rejected: shader input "
                                  "attachment index %u is outside subpass "
                                  "%u (%zu input attachment(s))",
                                  b.input_attachment_index,
                                  pipeline_subpass,
                                  rp->subpasses[pipeline_subpass]
                                      .inputs.size());
                        return false;
                    }
                }
                return true;
            }();
            if (!input_ok) {
                free_obj(p);
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
        }
        pPipelines[i] = reinterpret_cast<VkPipeline>(p);
    }
    return overall;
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
        cb->vertex_buffers.clear();
        cb->index_buffer = nullptr;
        cb->index_offset = 0;
        cb->index_type = VK_INDEX_TYPE_UINT16;
        cb->active_render_pass = nullptr;
        cb->active_framebuffer = nullptr;
        cb->active_subpass = 0;
        cb->active_render_pass_drew = false;
        cb->active_secondary_contents = false;
        cb->active_dynamic_rendering = false;
        cb->active_rendering_flags = 0;
        cb->inherited_render_pass = nullptr;
        cb->inherited_subpass = 0;
        cb->inherited_framebuffer = nullptr;
        cb->inherited_dynamic_rendering = false;
        cb->inherited_rendering_flags = 0;
        cb->inherited_color_formats.clear();
        cb->inherited_depth_format = VK_FORMAT_UNDEFINED;
        cb->inherited_stencil_format = VK_FORMAT_UNDEFINED;
        cb->inherited_samples = VK_SAMPLE_COUNT_1_BIT;
        cb->inherited_view_mask = 0;
        cb->secondary_drew = false;
        cb->active_color_views.clear();
        cb->active_color_formats.clear();
        cb->active_color_resolve_views.clear();
        cb->active_color_resolve_layouts.clear();
        cb->active_depth_view = nullptr;
        cb->active_has_depth = false;
        cb->active_stencil_view = nullptr;
        cb->active_has_stencil = false;
        cb->active_depth_resolve_view = nullptr;
        cb->active_depth_resolve_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_depth_resolve_mode = 0;
        cb->active_stencil_resolve_view = nullptr;
        cb->active_stencil_resolve_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_stencil_resolve_mode = 0;
        cb->active_conditional = false;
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
    if (pAllocateInfo->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
        pAllocateInfo->level != VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
        ICD_ERROR("vkAllocateCommandBuffers: unknown command buffer level %d",
                  static_cast<int>(pAllocateInfo->level));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // G6.9g: secondary command buffers are allocated for the bounded
    // render-pass inheritance/execution subset; see vkBeginCommandBuffer and
    // vkCmdExecuteCommands for validation.
    for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
        VkCommandBuffer_T* cb = new_obj<VkCommandBuffer_T>();
        cb->h.type = ObjType::CommandBuffer;
        cb->device = reinterpret_cast<VkDevice_T*>(device);
        cb->pool = pool;
        cb->is_secondary =
            pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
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
    aurora::trace::Span trace_span(
        "vkBeginCommandBuffer",
        aurora::trace::Args().u64(
            "commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer)));
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    VkRenderPass_T* inherited_rp = nullptr;
    uint32_t inherited_subpass = 0;
    VkFramebuffer_T* inherited_fb = nullptr;
    bool inherited_dynamic = false;
    VkRenderingFlags inherited_render_flags = 0;
    std::vector<VkFormat> inherited_color_formats;
    VkFormat inherited_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat inherited_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t inherited_view_mask = 0;
    if (cb->is_secondary) {
        if (!pBeginInfo ||
            pBeginInfo->sType !=
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO ||
            !pBeginInfo->pInheritanceInfo ||
            pBeginInfo->pInheritanceInfo->sType !=
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO) {
            ICD_ERROR("vkBeginCommandBuffer: a secondary command buffer "
                      "requires VkCommandBufferInheritanceInfo with a valid "
                      "sType");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const VkCommandBufferInheritanceInfo* ih =
            pBeginInfo->pInheritanceInfo;
        if (ih->occlusionQueryEnable != VK_FALSE || ih->queryFlags != 0 ||
            ih->pipelineStatistics != 0) {
            ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                      "inheritance of occlusion/pipeline-statistics queries "
                      "is not supported");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        inherited_rp =
            reinterpret_cast<VkRenderPass_T*>(ih->renderPass);
        if (inherited_rp) {
            if (ih->pNext) {
                ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                          "render-pass inheritance does not support pNext "
                          "chains");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!is_obj(&inherited_rp->h, ObjType::RenderPass) ||
                inherited_rp->device != cb->device) {
                ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                          "inheritance requires a valid render pass for the "
                          "same device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (ih->subpass >= inherited_rp->subpasses.size()) {
                ICD_ERROR("vkBeginCommandBuffer: inherited subpass %u is not "
                          "part of the render pass (%zu subpass(es))",
                          ih->subpass, inherited_rp->subpasses.size());
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            inherited_subpass = ih->subpass;
            inherited_fb =
                reinterpret_cast<VkFramebuffer_T*>(ih->framebuffer);
            if (inherited_fb &&
                (!is_obj(&inherited_fb->h, ObjType::Framebuffer) ||
                 inherited_fb->device != cb->device ||
                 inherited_fb->render_pass != inherited_rp)) {
                ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                          "inherited framebuffer is invalid or was not "
                          "created for the inherited render pass");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else {
            // G6.9g.3: dynamic-rendering secondary command buffer.  The
            // VkCommandBufferInheritanceRenderingInfo structure describes the
            // attachment formats/sample count the primary rendering must use
            // when the secondary is executed.
            if (ih->framebuffer != VK_NULL_HANDLE) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic-rendering secondary "
                          "inheritance requires framebuffer VK_NULL_HANDLE");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (ih->subpass != 0) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic-rendering secondary "
                          "inheritance requires subpass 0 (got %u)",
                          ih->subpass);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkCommandBufferInheritanceRenderingInfo* iri = nullptr;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ih->pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO) {
                    if (iri) {
                        ICD_ERROR("vkBeginCommandBuffer: duplicate "
                                  "VkCommandBufferInheritanceRenderingInfo "
                                  "in the inheritance pNext chain");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    iri = reinterpret_cast<
                        const VkCommandBufferInheritanceRenderingInfo*>(b);
                } else {
                    ICD_ERROR("vkBeginCommandBuffer: unsupported secondary "
                              "inheritance pNext structure sType %d "
                              "(conditional/viewport-scissor/query "
                              "inheritance is not supported)",
                              static_cast<int>(b->sType));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if (!iri) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic-rendering secondary "
                          "inheritance requires "
                          "VkCommandBufferInheritanceRenderingInfo in the "
                          "pNext chain");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (iri->flags != 0) {
                ICD_ERROR("vkBeginCommandBuffer: unsupported dynamic "
                          "rendering inheritance flags 0x%x (suspend/resume, "
                          "inline/legacy dithering and contents flags are "
                          "outside the subset)",
                          static_cast<unsigned>(iri->flags));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (iri->viewMask != 0) {
                ICD_ERROR("vkBeginCommandBuffer: multiview (viewMask 0x%x) is "
                          "not supported for dynamic rendering secondary "
                          "inheritance",
                          iri->viewMask);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (iri->colorAttachmentCount < 1 ||
                iri->colorAttachmentCount > 4 ||
                !iri->pColorAttachmentFormats) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic rendering secondary "
                          "inheritance supports 1..4 colour formats (got %u)",
                          iri->colorAttachmentCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            inherited_color_formats.assign(
                iri->pColorAttachmentFormats,
                iri->pColorAttachmentFormats + iri->colorAttachmentCount);
            for (uint32_t i = 0; i < inherited_color_formats.size(); ++i) {
                const VkFormat f = inherited_color_formats[i];
                if (!is_color_attachment_format(f)) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic colour "
                              "format %d (attachment %u) is not a ROP v2 "
                              "colour attachment",
                              static_cast<int>(f), i);
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                if (i > 0 && f == VK_FORMAT_R16G16B16A16_UNORM) {
                    ICD_ERROR("vkBeginCommandBuffer: RGBA16 inherited dynamic "
                              "colour attachment %u is not supported (the "
                              "batched ROP keeps RGBA16 at attachment 0 only)",
                              i);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            inherited_depth_format = iri->depthAttachmentFormat;
            inherited_stencil_format = iri->stencilAttachmentFormat;
            if (inherited_depth_format != VK_FORMAT_UNDEFINED) {
                if (!is_depth_image_format(inherited_depth_format)) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic depth "
                              "format %d is not supported (D32_SFLOAT, "
                              "D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT)",
                              static_cast<int>(inherited_depth_format));
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                if (is_stencil_image_format(inherited_depth_format)) {
                    if (inherited_stencil_format != inherited_depth_format) {
                        ICD_ERROR("vkBeginCommandBuffer: combined dynamic "
                                  "depth/stencil format %d requires "
                                  "stencilAttachmentFormat to match (got %d)",
                                  static_cast<int>(inherited_depth_format),
                                  static_cast<int>(inherited_stencil_format));
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                } else if (inherited_stencil_format != VK_FORMAT_UNDEFINED) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic "
                              "stencilAttachmentFormat %d requires a matching "
                              "combined depth/stencil depthAttachmentFormat",
                              static_cast<int>(inherited_stencil_format));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            } else if (inherited_stencil_format != VK_FORMAT_UNDEFINED) {
                ICD_ERROR("vkBeginCommandBuffer: inherited dynamic stencil "
                          "attachment requires a depth attachment format");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (iri->rasterizationSamples != VK_SAMPLE_COUNT_1_BIT &&
                iri->rasterizationSamples != VK_SAMPLE_COUNT_4_BIT &&
                iri->rasterizationSamples != VK_SAMPLE_COUNT_8_BIT) {
                ICD_ERROR("vkBeginCommandBuffer: inherited dynamic "
                          "rasterizationSamples %d is outside the 1x/4x/8x "
                          "subset",
                          static_cast<int>(iri->rasterizationSamples));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            inherited_samples = iri->rasterizationSamples;
            inherited_dynamic = true;
        }
    }
    cb->recording = true;
    cb->executable = false;
    cb->pipeline = nullptr;
    cb->bound_sets.clear();
    cb->vertex_buffers.clear();
    cb->index_buffer = nullptr;
    cb->index_offset = 0;
    cb->index_type = VK_INDEX_TYPE_UINT16;
    cb->active_render_pass = nullptr;
    cb->active_framebuffer = nullptr;
    cb->active_subpass = 0;
    cb->active_render_pass_drew = false;
    cb->active_secondary_contents = false;
    cb->active_dynamic_rendering = false;
    cb->active_rendering_flags = 0;
    cb->inherited_render_pass = inherited_rp;
    cb->inherited_subpass = inherited_subpass;
    cb->inherited_framebuffer = inherited_fb;
    cb->inherited_dynamic_rendering = inherited_dynamic;
    cb->inherited_rendering_flags = inherited_render_flags;
    cb->inherited_color_formats = std::move(inherited_color_formats);
    cb->inherited_depth_format = inherited_depth_format;
    cb->inherited_stencil_format = inherited_stencil_format;
    cb->inherited_samples = inherited_samples;
    cb->inherited_view_mask = inherited_view_mask;
    cb->secondary_drew = false;
    cb->active_color_views.clear();
    cb->active_color_formats.clear();
    cb->active_color_resolve_views.clear();
    cb->active_color_resolve_layouts.clear();
    cb->active_depth_view = nullptr;
    cb->active_has_depth = false;
    cb->active_stencil_view = nullptr;
    cb->active_has_stencil = false;
    cb->active_depth_resolve_view = nullptr;
    cb->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_mode = 0;
    cb->active_stencil_resolve_view = nullptr;
    cb->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_resolve_mode = 0;
    cb->active_query_pool = nullptr;
    cb->active_query_index = 0;
    cb->active_query_flags = 0;
    cb->active_query_scope = 0;
    cb->active_conditional = false;
    std::memset(cb->push, 0, sizeof cb->push);
    cb->cmds.clear();
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    aurora::trace::Span trace_span(
        "vkEndCommandBuffer",
        aurora::trace::Args().u64(
            "commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer)));
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->recording) {
        ICD_ERROR("vkEndCommandBuffer: command buffer is not recording");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_render_pass) {
        ICD_ERROR("vkEndCommandBuffer: a render pass is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_dynamic_rendering) {
        ICD_ERROR("vkEndCommandBuffer: dynamic rendering is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_query_pool) {
        ICD_ERROR("vkEndCommandBuffer: an occlusion query is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_conditional) {
        ICD_ERROR("vkEndCommandBuffer: conditional rendering is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    cb->recording = false;
    cb->executable = true;
    trace_span.arg(aurora::trace::Args().num(
        "commandCount", static_cast<int64_t>(cb->cmds.size())));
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
    cb->vertex_buffers.clear();
    cb->index_buffer = nullptr;
    cb->index_offset = 0;
    cb->index_type = VK_INDEX_TYPE_UINT16;
    cb->active_render_pass = nullptr;
    cb->active_framebuffer = nullptr;
    cb->active_subpass = 0;
    cb->active_render_pass_drew = false;
    cb->active_secondary_contents = false;
    cb->active_dynamic_rendering = false;
    cb->active_rendering_flags = 0;
    cb->inherited_render_pass = nullptr;
    cb->inherited_subpass = 0;
    cb->inherited_framebuffer = nullptr;
    cb->inherited_dynamic_rendering = false;
    cb->inherited_rendering_flags = 0;
    cb->inherited_color_formats.clear();
    cb->inherited_depth_format = VK_FORMAT_UNDEFINED;
    cb->inherited_stencil_format = VK_FORMAT_UNDEFINED;
    cb->inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    cb->inherited_view_mask = 0;
    cb->secondary_drew = false;
    cb->active_color_views.clear();
    cb->active_color_formats.clear();
    cb->active_color_resolve_views.clear();
    cb->active_color_resolve_layouts.clear();
    cb->active_depth_view = nullptr;
    cb->active_has_depth = false;
    cb->active_stencil_view = nullptr;
    cb->active_has_stencil = false;
    cb->active_depth_resolve_view = nullptr;
    cb->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_mode = 0;
    cb->active_stencil_resolve_view = nullptr;
    cb->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_resolve_mode = 0;
    cb->active_query_pool = nullptr;
    cb->active_query_index = 0;
    cb->active_query_flags = 0;
    cb->active_query_scope = 0;
    cb->active_conditional = false;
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

// G6.9g: the render pass a recording command buffer draws into.  Primary
// command buffers use the render pass begun by vkCmdBeginRenderPass while
// secondary command buffers use the render pass inherited at
// vkBeginCommandBuffer.
VkRenderPass_T* recording_render_pass(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_render_pass
                                  : cb->inherited_render_pass;
}

VkFramebuffer_T* recording_framebuffer(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_framebuffer
                                  : cb->inherited_framebuffer;
}

uint32_t recording_subpass(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_subpass
                                  : cb->inherited_subpass;
}

// Commands outside the bounded secondary subset are rejected loudly at
// record time without recording anything.
bool reject_secondary_command(VkCommandBuffer cb, const char* what) {
    VkCommandBuffer_T* c = cb;
    if (c && c->is_secondary) {
        ICD_ERROR("%s: secondary command buffers support only graphics-state "
                  "binds and draws inside an inherited render pass or "
                  "dynamic-rendering inheritance", what);
        return true;
    }
    return false;
}

// A render pass begun with SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS accepts
// only vkCmdExecuteCommands until vkCmdEndRenderPass (apart from state binds
// which record nothing).
bool reject_inline_in_secondary_contents(const VkCommandBuffer_T* cb,
                                          const char* what) {
    if (cb->active_secondary_contents) {
        ICD_ERROR("%s: the active render pass or dynamic rendering was begun "
                  "with secondary command buffer contents; record the draw "
                  "in a secondary command buffer and execute it with "
                  "vkCmdExecuteCommands", what);
        return true;
    }
    return false;
}

// Both render-pass and dynamic-rendering draws require the pipeline to be
// compatible with the active attachments.  Dynamic pipelines carry the
// formats from VkPipelineRenderingCreateInfo instead of a VkRenderPass.
bool check_pipeline_matches_target(VkCommandBuffer_T* cb, VkPipeline_T* p,
                                   const char* what) {
    if (p->device != cb->device) {
        ICD_ERROR("%s: the bound pipeline belongs to a different device",
                  what);
        return false;
    }
    if (cb->active_dynamic_rendering) {
        if (!p->dynamic_rendering) {
            ICD_ERROR("%s: the bound pipeline was created with a render pass, "
                      "but dynamic rendering is active",
                      what);
            return false;
        }
        if (p->dynamic_color_formats.size() !=
            cb->active_color_formats.size()) {
            ICD_ERROR("%s: pipeline declares %zu dynamic colour attachment(s) "
                      "but the active rendering has %zu",
                      what, p->dynamic_color_formats.size(),
                      cb->active_color_formats.size());
            return false;
        }
        for (size_t i = 0; i < p->dynamic_color_formats.size(); ++i) {
            if (p->dynamic_color_formats[i] != cb->active_color_formats[i]) {
                ICD_ERROR("%s: pipeline colour format %d for attachment %zu "
                          "does not match the dynamic colour attachment format "
                          "%d",
                          what,
                          static_cast<int>(p->dynamic_color_formats[i]), i,
                          static_cast<int>(cb->active_color_formats[i]));
                return false;
            }
        }
        const VkFormat want_depth = cb->active_has_depth
                                        ? cb->active_depth_format
                                        : VK_FORMAT_UNDEFINED;
        if (p->dynamic_depth_format != want_depth) {
            ICD_ERROR("%s: pipeline depth format %d does not match the dynamic "
                      "depth attachment format %d",
                      what, static_cast<int>(p->dynamic_depth_format),
                      static_cast<int>(want_depth));
            return false;
        }
        const VkFormat want_stencil = cb->active_has_stencil
                                          ? cb->active_depth_format
                                          : VK_FORMAT_UNDEFINED;
        if (p->dynamic_stencil_format != want_stencil) {
            ICD_ERROR("%s: pipeline stencil format %d does not match the "
                      "dynamic stencil attachment format %d",
                      what, static_cast<int>(p->dynamic_stencil_format),
                      static_cast<int>(want_stencil));
            return false;
        }
        for (size_t i = 0; i < cb->active_color_views.size(); ++i) {
            VkImageView_T* v = cb->active_color_views[i];
            if (v && v->image &&
                v->image->info.samples != p->dynamic_samples) {
                ICD_ERROR("%s: pipeline sample count %d does not match the "
                          "dynamic colour attachment %zu sample count %d",
                          what, static_cast<int>(p->dynamic_samples), i,
                          static_cast<int>(v->image->info.samples));
                return false;
            }
        }
        if (cb->active_has_depth && cb->active_depth_view &&
            cb->active_depth_view->image &&
            cb->active_depth_view->image->info.samples != p->dynamic_samples) {
            ICD_ERROR("%s: pipeline sample count %d does not match the dynamic "
                      "depth attachment sample count %d",
                      what, static_cast<int>(p->dynamic_samples),
                      static_cast<int>(
                          cb->active_depth_view->image->info.samples));
            return false;
        }
        return true;
    }
    if (cb->inherited_dynamic_rendering) {
        if (!p->dynamic_rendering) {
            ICD_ERROR("%s: the bound pipeline was created with a render pass, "
                      "but the secondary command buffer inherited dynamic "
                      "rendering",
                      what);
            return false;
        }
        if (p->dynamic_color_formats.size() !=
            cb->inherited_color_formats.size()) {
            ICD_ERROR("%s: pipeline declares %zu dynamic colour attachment(s) "
                      "but the inherited dynamic rendering has %zu",
                      what, p->dynamic_color_formats.size(),
                      cb->inherited_color_formats.size());
            return false;
        }
        for (size_t i = 0; i < p->dynamic_color_formats.size(); ++i) {
            if (p->dynamic_color_formats[i] != cb->inherited_color_formats[i]) {
                ICD_ERROR("%s: pipeline colour format %d for attachment %zu "
                          "does not match the inherited dynamic colour "
                          "attachment format %d",
                          what,
                          static_cast<int>(p->dynamic_color_formats[i]), i,
                          static_cast<int>(cb->inherited_color_formats[i]));
                return false;
            }
        }
        if (p->dynamic_depth_format != cb->inherited_depth_format) {
            ICD_ERROR("%s: pipeline depth format %d does not match the "
                      "inherited dynamic depth attachment format %d",
                      what, static_cast<int>(p->dynamic_depth_format),
                      static_cast<int>(cb->inherited_depth_format));
            return false;
        }
        if (p->dynamic_stencil_format != cb->inherited_stencil_format) {
            ICD_ERROR("%s: pipeline stencil format %d does not match the "
                      "inherited dynamic stencil attachment format %d",
                      what, static_cast<int>(p->dynamic_stencil_format),
                      static_cast<int>(cb->inherited_stencil_format));
            return false;
        }
        if (p->dynamic_samples != cb->inherited_samples) {
            ICD_ERROR("%s: pipeline sample count %d does not match the "
                      "inherited dynamic rendering sample count %d",
                      what, static_cast<int>(p->dynamic_samples),
                      static_cast<int>(cb->inherited_samples));
            return false;
        }
        return true;
    }
    VkRenderPass_T* rp = recording_render_pass(cb);
    if (p->dynamic_rendering || p->render_pass != rp) {
        ICD_ERROR("%s: the bound pipeline was not created for the active "
                  "render pass",
                  what);
        return false;
    }
    if (p->subpass != recording_subpass(cb)) {
        ICD_ERROR("%s: the bound pipeline was created for subpass %u but "
                  "subpass %u is active",
                  what, p->subpass, recording_subpass(cb));
        return false;
    }
    return true;
}

// Copies the active render-pass or dynamic-rendering target into a draw
// command.  The execution path resolves it again through
// resolve_render_target().
void capture_draw_target(VkCommandBuffer_T* cb, Cmd* c) {
    c->render_pass = recording_render_pass(cb);
    c->framebuffer = recording_framebuffer(cb);
    c->subpass = recording_subpass(cb);
    c->dynamic_rendering =
        cb->active_dynamic_rendering || cb->inherited_dynamic_rendering;
    if (cb->active_render_pass) cb->active_render_pass_drew = true;
    if (cb->is_secondary) cb->secondary_drew = true;
    c->color_views = cb->active_color_views;
    c->color_formats = cb->active_color_formats;
    c->color_resolve_views = cb->active_color_resolve_views;
    c->color_resolve_layouts = cb->active_color_resolve_layouts;
    c->depth_view = cb->active_depth_view;
    c->has_depth = cb->active_has_depth;
    c->stencil_view = cb->active_stencil_view;
    c->has_stencil = cb->active_has_stencil;
    c->depth_format = cb->active_depth_format;
}

// Record-time checks shared by vkCmdDraw*Indirect.  The argument contents are
// not readable yet (Vulkan requires execution-time reads); only the buffer,
// offset, stride, range and count bound are checked here.
bool validate_indirect_buffer(VkBuffer_T* b, const char* what) {
    if (!b || !is_obj(&b->h, ObjType::Buffer)) {
        ICD_ERROR("%s: invalid indirect buffer", what);
        return false;
    }
    if (!b->bound) {
        ICD_ERROR("%s: the indirect buffer is not bound to device memory", what);
        return false;
    }
    if (!(b->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)) {
        ICD_ERROR("%s: the buffer was not created with "
                  "VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT",
                  what);
        return false;
    }
    return true;
}

bool validate_indirect_struct_range(VkBuffer_T* b, uint64_t offset,
                                    uint32_t count, uint32_t stride,
                                    uint64_t struct_bytes, const char* what) {
    if (!validate_indirect_buffer(b, what)) return false;
    if (offset % 4 != 0) {
        ICD_ERROR("%s: offset %llu is not 4-byte aligned", what,
                  static_cast<unsigned long long>(offset));
        return false;
    }
    // Vulkan constrains stride only when more than one structure is read.
    if (count > 1) {
        if (stride % 4 != 0) {
            ICD_ERROR("%s: stride %u is not a multiple of 4", what, stride);
            return false;
        }
        if (stride < struct_bytes) {
            ICD_ERROR("%s: stride %u is smaller than the %llu-byte argument "
                      "structure for drawCount=%u",
                      what, stride,
                      static_cast<unsigned long long>(struct_bytes), count);
            return false;
        }
    }
    if (count == 0) return true;
    const uint64_t bytes =
        static_cast<uint64_t>(count - 1) * stride + struct_bytes;
    if (offset > b->size || bytes > b->size - offset) {
        ICD_ERROR("%s: argument range [%llu, +%llu) is outside the %llu-byte "
                  "buffer",
                  what, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(bytes),
                  static_cast<unsigned long long>(b->size));
        return false;
    }
    return true;
}

bool validate_indirect_count_buffer(VkBuffer_T* b, uint64_t offset,
                                    uint32_t max_draw_count, const char* what) {
    if (!validate_indirect_buffer(b, what)) return false;
    if (offset % 4 != 0) {
        ICD_ERROR("%s: count-buffer offset %llu is not 4-byte aligned", what,
                  static_cast<unsigned long long>(offset));
        return false;
    }
    if (max_draw_count > kMaxDrawIndirectCount) {
        ICD_ERROR("%s: maxDrawCount %u exceeds maxDrawIndirectCount %u", what,
                  max_draw_count, kMaxDrawIndirectCount);
        return false;
    }
    if (offset > b->size || sizeof(uint32_t) > b->size - offset) {
        ICD_ERROR("%s: count-buffer range [%llu, +4) is outside the %llu-byte "
                  "buffer",
                  what, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(b->size));
        return false;
    }
    return true;
}

// Captures the same pipeline/target/vertex state as vkCmdDraw.
bool prepare_indirect_draw(VkCommandBuffer_T* cb, const char* what, Cmd* c) {
    if (reject_inline_in_secondary_contents(cb, what)) return false;
    if (!recording_render_pass(cb) && !cb->active_dynamic_rendering &&
        !cb->inherited_dynamic_rendering) {
        ICD_ERROR("%s: no render pass or dynamic rendering is active", what);
        return false;
    }
    if (!cb->pipeline || cb->pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("%s: no graphics pipeline is bound", what);
        return false;
    }
    if (!check_pipeline_matches_target(cb, cb->pipeline, what)) return false;
    c->kind = Cmd::Kind::Draw;
    c->pipeline = cb->pipeline;
    capture_draw_target(cb, c);
    c->sets = cb->bound_sets;
    std::memcpy(c->push, cb->push, sizeof c->push);
    c->vertex_buffers = cb->vertex_buffers;
    return true;
}

// ---------------------------------------------------------------------------
// Copy / blit / resolve command validation (Vulkan 1.0 + copy_commands2)
// ---------------------------------------------------------------------------

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    *out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

// A non-null pNext chain on a copy command or region would request a copy
// transform or another unadvertised extension structure.  Only the identity
// path (no pNext) is implemented, so any chain is rejected loudly instead of
// being ignored.
bool validate_copy_pnext(const void* pnext, const char* what) {
    if (!pnext) return true;
    ICD_ERROR("%s: non-null pNext chains are not supported (copy transform "
              "and extension pNext structures must be NULL)", what);
    return false;
}

bool validate_copy_struct_type(VkStructureType actual,
                               VkStructureType expected, const char* what,
                               uint32_t index) {
    if (actual == expected) return true;
    ICD_ERROR("%s: region %u has sType %d, expected %d", what, index,
              static_cast<int>(actual), static_cast<int>(expected));
    return false;
}

// Linear-image formats have a single plane; the depth-attachment formats
// (D32_SFLOAT, D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT) use the depth aspect
// and every other format (including the scalar R8/R16/D16 sampled formats)
// uses the colour aspect.  D24S8/D32S8 have no transfer usage.
bool image_copy_aspect_valid(const VkImage_T* image, VkImageAspectFlags aspect) {
    if (is_depth_image_format(image->info.format))
        return aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
    return aspect == VK_IMAGE_ASPECT_COLOR_BIT;
}

struct ImageRectSpan {
    uint32_t mip = 0;
    uint32_t layer0 = 0;
    uint32_t layer1 = 0;
    int64_t z0 = 0;
    int64_t z1 = 0;
    int64_t x0 = 0;
    int64_t y0 = 0;
    int64_t x1 = 0;
    int64_t y1 = 0;
};

bool spans_overlap(const ImageRectSpan& a, const ImageRectSpan& b) {
    return a.mip == b.mip && a.layer0 < b.layer1 && b.layer0 < a.layer1 &&
           a.z0 < b.z1 && b.z0 < a.z1 && a.x0 < b.x1 && b.x0 < a.x1 &&
           a.y0 < b.y1 && b.y0 < a.y1;
}

bool buffer_ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < b1 && b0 < a1;
}

bool image_copy_side_valid(const VkImage_T* image,
                           const VkImageSubresourceLayers& sub,
                           const VkOffset3D& offset,
                           const VkExtent3D& extent, const char* what,
                           uint32_t index, const char* side,
                           ImageRectSpan* span) {
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(image);
    const uint32_t mip = sub.mipLevel;
    const bool volume = image->info.imageType == VK_IMAGE_TYPE_3D;
    if (!image_copy_aspect_valid(image, sub.aspectMask)) {
        ICD_ERROR("%s: region %u %s aspect 0x%x is not valid for format %d "
                  "(single-plane image; depth images use DEPTH, others COLOR)",
                  what, index, side, static_cast<unsigned>(sub.aspectMask),
                  static_cast<int>(image->info.format));
        return false;
    }
    if (mip >= mips) {
        ICD_ERROR("%s: region %u %s mip %u is outside 0..%u", what, index,
                  side, mip, mips - 1);
        return false;
    }
    if (sub.layerCount == 0) {
        ICD_ERROR("%s: region %u %s layerCount is 0", what, index, side);
        return false;
    }
    if (offset.x < 0 || offset.y < 0 || offset.z < 0) {
        ICD_ERROR("%s: region %u %s negative image offset (%d,%d,%d)", what,
                  index, side, offset.x, offset.y, offset.z);
        return false;
    }
    if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
        ICD_ERROR("%s: region %u %s has a zero image extent", what, index,
                  side);
        return false;
    }
    const uint32_t mip_w = image_mip_width(image, mip);
    const uint32_t mip_h = image_mip_height(image, mip);
    const uint32_t mip_d = image_mip_depth(image, mip);
    if (volume) {
        if (sub.baseArrayLayer != 0 || sub.layerCount != 1) {
            ICD_ERROR("%s: region %u %s 3D images require baseArrayLayer=0 "
                      "and layerCount=1", what, index, side);
            return false;
        }
        if (static_cast<uint64_t>(offset.z) + extent.depth > mip_d) {
            ICD_ERROR("%s: region %u %s z range %d..%llu is outside mip %u "
                      "depth %u", what, index, side, offset.z,
                      static_cast<unsigned long long>(
                          static_cast<uint64_t>(offset.z) + extent.depth),
                      mip, mip_d);
            return false;
        }
    } else {
        if (offset.z != 0 || extent.depth != 1) {
            ICD_ERROR("%s: region %u %s 2D images require imageOffset.z=0 and "
                      "imageExtent.depth=1", what, index, side);
            return false;
        }
        if (sub.baseArrayLayer >= layers ||
            sub.layerCount > layers - sub.baseArrayLayer) {
            ICD_ERROR("%s: region %u %s layer range %u+%u is outside %u "
                      "layer(s)", what, index, side, sub.baseArrayLayer,
                      sub.layerCount, layers);
            return false;
        }
    }
    if (static_cast<uint64_t>(offset.x) + extent.width > mip_w ||
        static_cast<uint64_t>(offset.y) + extent.height > mip_h) {
        ICD_ERROR("%s: region %u %s extent %ux%u at (%d,%d) is outside mip %u "
                  "(%ux%u)", what, index, side, extent.width, extent.height,
                  offset.x, offset.y, mip, mip_w, mip_h);
        return false;
    }
    if (is_compressed_image_format(image->info.format)) {
        if (volume && !is_astc_image_format(image->info.format)) {
            ICD_ERROR("%s: region %u %s BC compressed 3D volume copies are "
                      "not supported", what, index, side);
            return false;
        }
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(image->info.format, &bw, &bh);
        // G6.6r.2/G6.6r.5 bounded compressed partial copies (BC1..BC5 and
        // ASTC): block-aligned offsets and extents that are either a whole
        // number of blocks or end at the mip edge (padded edge blocks).
        if (offset.x % static_cast<int>(bw) != 0 ||
            offset.y % static_cast<int>(bh) != 0) {
            ICD_ERROR("%s: region %u %s compressed offset (%d,%d) must be "
                      "block-aligned (%ux%u)", what, index, side, offset.x,
                      offset.y, bw, bh);
            return false;
        }
        if ((extent.width % bw != 0 &&
             static_cast<uint64_t>(offset.x) + extent.width != mip_w) ||
            (extent.height % bh != 0 &&
             static_cast<uint64_t>(offset.y) + extent.height != mip_h)) {
            ICD_ERROR("%s: region %u %s compressed extent %ux%u is not a "
                      "multiple of the %ux%u block and does not end at the "
                      "mip edge", what, index, side, extent.width,
                      extent.height, bw, bh);
            return false;
        }
    }
    span->mip = mip;
    if (volume) {
        span->layer0 = 0;
        span->layer1 = 1;
        span->z0 = offset.z;
        span->z1 = static_cast<int64_t>(offset.z) + extent.depth;
    } else {
        span->layer0 = sub.baseArrayLayer;
        span->layer1 = sub.baseArrayLayer + sub.layerCount;
        span->z0 = 0;
        span->z1 = 1;
    }
    span->x0 = offset.x;
    span->y0 = offset.y;
    span->x1 = static_cast<int64_t>(offset.x) + extent.width;
    span->y1 = static_cast<int64_t>(offset.y) + extent.height;
    return true;
}

bool record_buffer_copy(VkCommandBuffer_T* cb, VkBuffer_T* src, VkBuffer_T* dst,
                        const std::vector<VkBufferCopy>& regions,
                        const char* what) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Buffer) ||
        !is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("%s: invalid source or destination buffer", what);
        return false;
    }
    if (!src->bound || !dst->bound) {
        ICD_ERROR("%s: source or destination buffer is not bound to memory",
                  what);
        return false;
    }
    if (!(src->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !(dst->usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferCopy& r = regions[i];
        if (!buffer_range_ok(src, r.srcOffset, r.size) ||
            !buffer_range_ok(dst, r.dstOffset, r.size)) {
            ICD_ERROR("%s: region %u [%llu,+%llu) -> [%llu,+%llu) is out of "
                      "bounds (src %llu, dst %llu bytes)", what, i,
                      static_cast<unsigned long long>(r.srcOffset),
                      static_cast<unsigned long long>(r.size),
                      static_cast<unsigned long long>(r.dstOffset),
                      static_cast<unsigned long long>(r.size),
                      static_cast<unsigned long long>(src->size),
                      static_cast<unsigned long long>(dst->size));
            return false;
        }
    }
    // Destination ranges may not overlap each other; a same-buffer copy may
    // not have any source range overlap a destination range.
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (regions[i].size == 0) continue;
        for (uint32_t j = i + 1; j < regions.size(); ++j) {
            if (regions[j].size == 0) continue;
            if (buffer_ranges_overlap(regions[i].dstOffset,
                                      regions[i].dstOffset + regions[i].size,
                                      regions[j].dstOffset,
                                      regions[j].dstOffset + regions[j].size)) {
                ICD_ERROR("%s: destination regions %u and %u overlap in the "
                          "destination buffer", what, i, j);
                return false;
            }
            if (src == dst &&
                buffer_ranges_overlap(regions[i].srcOffset,
                                      regions[i].srcOffset + regions[i].size,
                                      regions[j].srcOffset,
                                      regions[j].srcOffset +
                                          regions[j].size)) {
                ICD_ERROR("%s: source regions %u and %u overlap in a "
                          "same-buffer copy", what, i, j);
                return false;
            }
        }
        if (src == dst) {
            for (uint32_t j = 0; j < regions.size(); ++j) {
                if (regions[j].size == 0) continue;
                if (buffer_ranges_overlap(regions[i].srcOffset,
                                          regions[i].srcOffset +
                                              regions[i].size,
                                          regions[j].dstOffset,
                                          regions[j].dstOffset +
                                              regions[j].size)) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same buffer", what, i, j);
                    return false;
                }
            }
        }
    }
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferCopy& r = regions[i];
        if (r.size == 0) continue;
        Cmd c;
        c.kind = Cmd::Kind::CopyBuffer;
        c.src = src;
        c.dst = dst;
        c.src_offset = r.srcOffset;
        c.dst_offset = r.dstOffset;
        c.size = r.size;
        cb->cmds.push_back(std::move(c));
    }
    return true;
}

bool record_buffer_image_copy(VkCommandBuffer_T* cb, VkImage_T* image,
                              VkBuffer_T* buffer, VkImageLayout layout,
                              bool image_to_buffer,
                              const std::vector<VkBufferImageCopy>& regions,
                              const char* what) {
    if (!image || !is_obj(&image->h, ObjType::Image) || !image->bound ||
        !buffer || !is_obj(&buffer->h, ObjType::Buffer) || !buffer->bound) {
        ICD_ERROR("%s: invalid or unbound image/buffer", what);
        return false;
    }
    if (!(buffer->usage & (image_to_buffer ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                           : VK_BUFFER_USAGE_TRANSFER_SRC_BIT))) {
        ICD_ERROR("%s: buffer was not created with %s", what,
                  image_to_buffer ? "VK_BUFFER_USAGE_TRANSFER_DST_BIT"
                                  : "VK_BUFFER_USAGE_TRANSFER_SRC_BIT");
        return false;
    }
    if (image_sample_count(image) != 1) {
        ICD_ERROR("%s: multisampled images cannot be copied directly; use a "
                  "resolve", what);
        return false;
    }
    const VkImageLayout want_layout =
        image_to_buffer ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                        : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (layout != want_layout && layout != VK_IMAGE_LAYOUT_GENERAL) {
        ICD_ERROR("%s: image layout %d must be %s or GENERAL", what,
                  static_cast<int>(layout),
                  image_to_buffer ? "TRANSFER_SRC_OPTIMAL"
                                  : "TRANSFER_DST_OPTIMAL");
        return false;
    }
    const VkImageUsageFlags want_usage =
        image_to_buffer ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        : VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!(image->info.usage & want_usage)) {
        ICD_ERROR("%s: image was not created with %s", what,
                  image_to_buffer ? "VK_IMAGE_USAGE_TRANSFER_SRC_BIT"
                                  : "VK_IMAGE_USAGE_TRANSFER_DST_BIT");
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    const VkFormat fmt = image->info.format;
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(image);
    const bool volume = image->info.imageType == VK_IMAGE_TYPE_3D;
    const bool compressed = is_compressed_image_format(fmt);
    const bool astc_compressed = is_astc_image_format(fmt);
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    const uint32_t block_bytes =
        compressed ? compressed_block_bytes(fmt) : bpp;
    uint32_t block_w = 4, block_h = 4;
    if (compressed) compressed_block_dims(fmt, &block_w, &block_h);
    struct BufferImageSpan {
        ImageRectSpan image;
        uint64_t b0 = 0;
        uint64_t b1 = 0;
    };
    std::vector<BufferImageSpan> spans;
    spans.reserve(regions.size());
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferImageCopy& r = regions[i];
        const uint32_t mip = r.imageSubresource.mipLevel;
        if (!image_copy_aspect_valid(image, r.imageSubresource.aspectMask)) {
            ICD_ERROR("%s: region %u aspect 0x%x is not valid for format %d "
                      "(single-plane image; depth images use DEPTH, others "
                      "COLOR)", what, i,
                      static_cast<unsigned>(r.imageSubresource.aspectMask),
                      static_cast<int>(fmt));
            return false;
        }
        if (mip >= mips) {
            ICD_ERROR("%s: region %u mip %u is outside 0..%u", what, i, mip,
                      mips - 1);
            return false;
        }
        if (r.imageSubresource.layerCount == 0) {
            ICD_ERROR("%s: region %u layerCount is 0", what, i);
            return false;
        }
        if (r.imageOffset.x < 0 || r.imageOffset.y < 0 ||
            r.imageOffset.z < 0) {
            ICD_ERROR("%s: region %u negative image offset (%d,%d,%d)", what,
                      i, r.imageOffset.x, r.imageOffset.y, r.imageOffset.z);
            return false;
        }
        if (r.imageExtent.width == 0 || r.imageExtent.height == 0 ||
            r.imageExtent.depth == 0) {
            ICD_ERROR("%s: region %u has a zero image extent", what, i);
            return false;
        }
        const uint32_t mip_w = image_mip_width(image, mip);
        const uint32_t mip_h = image_mip_height(image, mip);
        const uint32_t mip_d = image_mip_depth(image, mip);
        if (volume) {
            if (r.imageSubresource.baseArrayLayer != 0 ||
                r.imageSubresource.layerCount != 1) {
                ICD_ERROR("%s: region %u 3D images require baseArrayLayer=0 "
                          "and layerCount=1", what, i);
                return false;
            }
            if (static_cast<uint64_t>(r.imageOffset.z) +
                    r.imageExtent.depth > mip_d) {
                ICD_ERROR("%s: region %u z range %d depth %u is outside mip %u "
                          "depth %u", what, i, r.imageOffset.z,
                          r.imageExtent.depth, mip, mip_d);
                return false;
            }
        } else {
            if (r.imageOffset.z != 0 || r.imageExtent.depth != 1) {
                ICD_ERROR("%s: region %u 2D images require imageOffset.z=0 and "
                          "imageExtent.depth=1", what, i);
                return false;
            }
            if (r.imageSubresource.baseArrayLayer >= layers ||
                r.imageSubresource.layerCount >
                    layers - r.imageSubresource.baseArrayLayer) {
                ICD_ERROR("%s: region %u layer range %u+%u is outside %u "
                          "layer(s)", what, i,
                          r.imageSubresource.baseArrayLayer,
                          r.imageSubresource.layerCount, layers);
                return false;
            }
        }
        if (static_cast<uint64_t>(r.imageOffset.x) + r.imageExtent.width >
                mip_w ||
            static_cast<uint64_t>(r.imageOffset.y) + r.imageExtent.height >
                mip_h) {
            ICD_ERROR("%s: region %u extent %ux%u at (%d,%d) is outside mip %u "
                      "(%ux%u)", what, i, r.imageExtent.width,
                      r.imageExtent.height, r.imageOffset.x, r.imageOffset.y,
                      mip, mip_w, mip_h);
            return false;
        }
        if (compressed) {
            if (volume && !astc_compressed) {
                ICD_ERROR("%s: region %u BC compressed 3D volume copies are "
                          "not supported", what, i);
                return false;
            }
            // G6.6r.2/G6.6r.4/G6.6r.5 bounded compressed partial copies
            // (BC1..BC5 and ASTC): block-aligned offsets, extents multiple of
            // the block or ending at the mip edge, optional block-aligned
            // padded row/height.  Standard 2D ASTC volumes may also upload
            // arbitrary z-slice ranges (imageOffset.z/imageExtent.depth).
            if (r.imageOffset.x % static_cast<int>(block_w) != 0 ||
                r.imageOffset.y % static_cast<int>(block_h) != 0) {
                ICD_ERROR("%s: region %u compressed partial copy offset "
                          "(%d,%d) must be block-aligned (%ux%u)", what, i,
                          r.imageOffset.x, r.imageOffset.y, block_w, block_h);
                return false;
            }
            if ((r.imageExtent.width % block_w != 0 &&
                 static_cast<uint64_t>(r.imageOffset.x) +
                         r.imageExtent.width != mip_w) ||
                (r.imageExtent.height % block_h != 0 &&
                 static_cast<uint64_t>(r.imageOffset.y) +
                         r.imageExtent.height != mip_h)) {
                ICD_ERROR("%s: region %u compressed partial extent %ux%u is "
                          "not a multiple of the %ux%u block and does not "
                          "end at the mip edge", what, i,
                          r.imageExtent.width, r.imageExtent.height,
                          block_w, block_h);
                return false;
            }
            if ((r.bufferRowLength != 0 &&
                 (r.bufferRowLength % block_w != 0 ||
                  r.bufferRowLength < r.imageExtent.width)) ||
                (r.bufferImageHeight != 0 &&
                 (r.bufferImageHeight % block_h != 0 ||
                  r.bufferImageHeight < r.imageExtent.height))) {
                ICD_ERROR("%s: region %u compressed bufferRowLength=%u / "
                          "bufferImageHeight=%u must be 0 or block-aligned "
                          "and >= the extent", what, i, r.bufferRowLength,
                          r.bufferImageHeight);
                return false;
            }
        } else {
            if (r.bufferRowLength != 0 &&
                r.bufferRowLength < r.imageExtent.width) {
                ICD_ERROR("%s: region %u bufferRowLength %u is smaller than "
                          "the extent width %u", what, i, r.bufferRowLength,
                          r.imageExtent.width);
                return false;
            }
            if (r.bufferImageHeight != 0 &&
                r.bufferImageHeight < r.imageExtent.height) {
                ICD_ERROR("%s: region %u bufferImageHeight %u is smaller than "
                          "the extent height %u", what, i,
                          r.bufferImageHeight, r.imageExtent.height);
                return false;
            }
        }
        if (block_bytes > 1 && (r.bufferOffset % block_bytes) != 0) {
            ICD_ERROR("%s: region %u bufferOffset %llu is not a multiple of "
                      "the %u-byte texel block", what, i,
                      static_cast<unsigned long long>(r.bufferOffset),
                      block_bytes);
            return false;
        }
        const uint64_t row_bytes =
            compressed ? format_row_bytes(fmt, r.imageExtent.width)
                       : static_cast<uint64_t>(r.imageExtent.width) * bpp;
        const uint64_t row_stride =
            compressed
                ? (r.bufferRowLength != 0
                       ? static_cast<uint64_t>(r.bufferRowLength / block_w) *
                             block_bytes
                       : row_bytes)
                : static_cast<uint64_t>(r.bufferRowLength
                                            ? r.bufferRowLength
                                            : r.imageExtent.width) *
                      bpp;
        const uint64_t rows =
            compressed ? format_row_count(fmt, r.imageExtent.height)
                       : static_cast<uint64_t>(r.imageExtent.height);
        const uint64_t slice_rows =
            compressed
                ? (r.bufferImageHeight != 0
                       ? static_cast<uint64_t>(r.bufferImageHeight / block_h)
                       : rows)
                : static_cast<uint64_t>(r.bufferImageHeight
                                            ? r.bufferImageHeight
                                            : r.imageExtent.height);
        uint64_t slice_stride = 0;
        if (!checked_mul_u64(row_stride, slice_rows, &slice_stride)) {
            ICD_ERROR("%s: region %u buffer slice stride overflows", what, i);
            return false;
        }
        const uint64_t slices =
            volume ? static_cast<uint64_t>(r.imageExtent.depth)
                   : static_cast<uint64_t>(r.imageSubresource.layerCount);
        uint64_t last_slice = 0, last_row = 0, footprint = 0;
        if (!checked_mul_u64(slices - 1, slice_stride, &last_slice) ||
            !checked_mul_u64(rows - 1, row_stride, &last_row) ||
            !checked_add_u64(last_slice, last_row, &footprint) ||
            !checked_add_u64(footprint, row_bytes, &footprint) ||
            r.bufferOffset > buffer->size ||
            footprint > buffer->size - r.bufferOffset) {
            ICD_ERROR("%s: region %u (with %llu slice(s)) overruns the "
                      "%llu-byte buffer at offset %llu", what, i,
                      static_cast<unsigned long long>(slices),
                      static_cast<unsigned long long>(buffer->size),
                      static_cast<unsigned long long>(r.bufferOffset));
            return false;
        }
        BufferImageSpan sp;
        sp.image.mip = mip;
        if (volume) {
            sp.image.layer0 = 0;
            sp.image.layer1 = 1;
            sp.image.z0 = r.imageOffset.z;
            sp.image.z1 =
                static_cast<int64_t>(r.imageOffset.z) + r.imageExtent.depth;
        } else {
            sp.image.layer0 = r.imageSubresource.baseArrayLayer;
            sp.image.layer1 = r.imageSubresource.baseArrayLayer +
                              r.imageSubresource.layerCount;
            sp.image.z0 = 0;
            sp.image.z1 = 1;
        }
        sp.image.x0 = r.imageOffset.x;
        sp.image.y0 = r.imageOffset.y;
        sp.image.x1 =
            static_cast<int64_t>(r.imageOffset.x) + r.imageExtent.width;
        sp.image.y1 =
            static_cast<int64_t>(r.imageOffset.y) + r.imageExtent.height;
        sp.b0 = r.bufferOffset;
        sp.b1 = r.bufferOffset + footprint;
        for (uint32_t j = 0; j < spans.size(); ++j) {
            if (buffer_ranges_overlap(sp.b0, sp.b1, spans[j].b0, spans[j].b1)) {
                ICD_ERROR("%s: region %u buffer range overlaps region %u",
                          what, i, j);
                return false;
            }
            if (spans_overlap(sp.image, spans[j].image)) {
                ICD_ERROR("%s: region %u image subresource overlaps region %u",
                          what, i, j);
                return false;
            }
        }
        spans.push_back(sp);
    }
    Cmd c;
    c.kind = image_to_buffer ? Cmd::Kind::CopyImageToBuffer
                             : Cmd::Kind::CopyBufferToImage;
    c.image = image;
    c.image_buffer = buffer;
    c.regions = regions;
    cb->cmds.push_back(std::move(c));
    image->layout = layout;
    return true;
}

bool record_copy_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageCopyRegion>& regions,
                       const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    if (image_sample_count(src) != 1 || image_sample_count(dst) != 1) {
        ICD_ERROR("%s: multisampled images cannot be copied directly; use a "
                  "resolve", what);
        return false;
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if (!(src->info.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(dst->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    if (src->info.format != dst->info.format) {
        ICD_ERROR("%s: source format %d and destination format %d differ; "
                  "format conversion is not implemented", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format));
        return false;
    }
    if (src->info.imageType != dst->info.imageType) {
        ICD_ERROR("%s: source and destination image types differ (2D/3D "
                  "mixing is not supported)", what);
        return false;
    }
    if (!is_supported_image_format(src->info.format)) {
        ICD_ERROR("%s: format %d is not supported", what,
                  static_cast<int>(src->info.format));
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    std::vector<ImageRectSpan> src_spans, dst_spans;
    src_spans.reserve(regions.size());
    dst_spans.reserve(regions.size());
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const ImageCopyRegion& r = regions[i];
        if (r.src_subresource.layerCount != r.dst_subresource.layerCount) {
            ICD_ERROR("%s: region %u source layerCount %u differs from "
                      "destination layerCount %u", what, i,
                      r.src_subresource.layerCount,
                      r.dst_subresource.layerCount);
            return false;
        }
        ImageRectSpan ss, ds;
        if (!image_copy_side_valid(src, r.src_subresource, r.src_offset,
                                   r.extent, what, i, "source", &ss) ||
            !image_copy_side_valid(dst, r.dst_subresource, r.dst_offset,
                                   r.extent, what, i, "destination", &ds)) {
            return false;
        }
        for (uint32_t j = 0; j < dst_spans.size(); ++j) {
            if (spans_overlap(ds, dst_spans[j])) {
                ICD_ERROR("%s: destination region %u overlaps region %u",
                          what, i, j);
                return false;
            }
        }
        if (src == dst) {
            if (spans_overlap(ss, ds)) {
                ICD_ERROR("%s: source region %u overlaps destination region "
                          "%u in the same image", what, i, i);
                return false;
            }
            for (uint32_t j = 0; j < dst_spans.size(); ++j) {
                if (spans_overlap(ss, dst_spans[j])) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
            for (uint32_t j = 0; j < src_spans.size(); ++j) {
                if (spans_overlap(ds, src_spans[j])) {
                    ICD_ERROR("%s: destination region %u overlaps source "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
        }
        src_spans.push_back(ss);
        dst_spans.push_back(ds);
    }
    Cmd c;
    c.kind = Cmd::Kind::CopyImage;
    c.copy_src_image = src;
    c.copy_dst_image = dst;
    c.image_copy_regions = regions;
    cb->cmds.push_back(std::move(c));
    src->layout = src_layout;
    dst->layout = dst_layout;
    return true;
}

bool blit_format_supported(VkFormat format, VkFilter filter) {
    if (format != VK_FORMAT_R8G8B8A8_UNORM &&
        format != VK_FORMAT_R8G8B8A8_SRGB &&
        format != VK_FORMAT_R8G8B8A8_UINT &&
        format != VK_FORMAT_R8G8B8A8_SINT)
        return false;
    if (filter == VK_FILTER_NEAREST) return true;
    // Linear filtering is defined only for the 8-bit normalized colour
    // format; sRGB needs decode/encode and integer formats cannot filter.
    return filter == VK_FILTER_LINEAR &&
           format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool record_blit_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageBlitRegion>& regions,
                       VkFilter filter, const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    if (image_sample_count(src) != 1 || image_sample_count(dst) != 1) {
        ICD_ERROR("%s: multisampled images cannot be blitted", what);
        return false;
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if (!(src->info.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(dst->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    if (src->info.format != dst->info.format) {
        ICD_ERROR("%s: source format %d and destination format %d differ; "
                  "format conversion is not implemented", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format));
        return false;
    }
    if (!blit_format_supported(src->info.format, filter)) {
        ICD_ERROR("%s: format %d with filter %d is not supported (bounded "
                  "blit: uncompressed RGBA8 UNORM/SRGB/UINT/SINT images, "
                  "NEAREST for all and LINEAR only for RGBA8_UNORM)", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(filter));
        return false;
    }
    if (src->info.imageType != VK_IMAGE_TYPE_2D ||
        dst->info.imageType != VK_IMAGE_TYPE_2D) {
        ICD_ERROR("%s: only 2D images (including array layers) are supported; "
                  "3D blits are rejected", what);
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    std::vector<ImageRectSpan> src_spans, dst_spans;
    auto check_side = [&](const VkImage_T* image,
                          const VkImageSubresourceLayers& sub,
                          const VkOffset3D offsets[2], uint32_t index,
                          const char* side, ImageRectSpan* span) -> bool {
        const uint32_t mips =
            image->info.mipLevels ? image->info.mipLevels : 1;
        const uint32_t layers = image_array_layers(image);
        if (!image_copy_aspect_valid(image, sub.aspectMask)) {
            ICD_ERROR("%s: region %u %s aspect 0x%x is not valid for format "
                      "%d", what, index, side,
                      static_cast<unsigned>(sub.aspectMask),
                      static_cast<int>(image->info.format));
            return false;
        }
        if (sub.mipLevel >= mips) {
            ICD_ERROR("%s: region %u %s mip %u is outside 0..%u", what, index,
                      side, sub.mipLevel, mips - 1);
            return false;
        }
        if (sub.layerCount == 0 || sub.baseArrayLayer >= layers ||
            sub.layerCount > layers - sub.baseArrayLayer) {
            ICD_ERROR("%s: region %u %s layer range %u+%u is outside %u "
                      "layer(s)", what, index, side, sub.baseArrayLayer,
                      sub.layerCount, layers);
            return false;
        }
        if (offsets[0].x < 0 || offsets[0].y < 0 || offsets[1].x <= 0 ||
            offsets[1].y <= 0 || offsets[0].z != 0 || offsets[1].z != 1) {
            ICD_ERROR("%s: region %u %s offsets must have non-negative "
                      "lower/positive upper x/y and z=(0,1)", what, index,
                      side);
            return false;
        }
        if (offsets[1].x <= offsets[0].x || offsets[1].y <= offsets[0].y) {
            ICD_ERROR("%s: region %u %s reversed/mirrored blit extents are "
                      "not supported (upper offsets must exceed lower "
                      "offsets)", what, index, side);
            return false;
        }
        if (static_cast<uint64_t>(offsets[1].x) >
                image_mip_width(image, sub.mipLevel) ||
            static_cast<uint64_t>(offsets[1].y) >
                image_mip_height(image, sub.mipLevel)) {
            ICD_ERROR("%s: region %u %s blit rectangle %d,%d..%d,%d is "
                      "outside mip %u (%ux%u)", what, index, side,
                      offsets[0].x, offsets[0].y, offsets[1].x, offsets[1].y,
                      sub.mipLevel, image_mip_width(image, sub.mipLevel),
                      image_mip_height(image, sub.mipLevel));
            return false;
        }
        span->mip = sub.mipLevel;
        span->layer0 = sub.baseArrayLayer;
        span->layer1 = sub.baseArrayLayer + sub.layerCount;
        span->z0 = 0;
        span->z1 = 1;
        span->x0 = offsets[0].x;
        span->y0 = offsets[0].y;
        span->x1 = offsets[1].x;
        span->y1 = offsets[1].y;
        return true;
    };
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const ImageBlitRegion& r = regions[i];
        if (r.src_subresource.layerCount != r.dst_subresource.layerCount) {
            ICD_ERROR("%s: region %u source layerCount %u differs from "
                      "destination layerCount %u", what, i,
                      r.src_subresource.layerCount,
                      r.dst_subresource.layerCount);
            return false;
        }
        ImageRectSpan ss, ds;
        if (!check_side(src, r.src_subresource, r.src_offsets, i, "source",
                        &ss) ||
            !check_side(dst, r.dst_subresource, r.dst_offsets, i,
                        "destination", &ds)) {
            return false;
        }
        for (uint32_t j = 0; j < dst_spans.size(); ++j) {
            if (spans_overlap(ds, dst_spans[j])) {
                ICD_ERROR("%s: destination region %u overlaps region %u",
                          what, i, j);
                return false;
            }
        }
        if (src == dst) {
            if (spans_overlap(ss, ds)) {
                ICD_ERROR("%s: source region %u overlaps destination region "
                          "%u in the same image", what, i, i);
                return false;
            }
            for (uint32_t j = 0; j < dst_spans.size(); ++j) {
                if (spans_overlap(ss, dst_spans[j])) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
            for (uint32_t j = 0; j < src_spans.size(); ++j) {
                if (spans_overlap(ds, src_spans[j])) {
                    ICD_ERROR("%s: destination region %u overlaps source "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
        }
        src_spans.push_back(ss);
        dst_spans.push_back(ds);
    }
    Cmd c;
    c.kind = Cmd::Kind::BlitImage;
    c.copy_src_image = src;
    c.copy_dst_image = dst;
    c.blit_regions = regions;
    c.blit_filter = filter;
    cb->cmds.push_back(std::move(c));
    src->layout = src_layout;
    dst->layout = dst_layout;
    return true;
}

bool record_resolve_image(VkCommandBuffer_T* cb, VkImage_T* src,
                          VkImageLayout src_layout, VkImage_T* dst,
                          VkImageLayout dst_layout,
                          const std::vector<VkImageResolve>& regions,
                          const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    if (image_array_layers(src) != 1 || image_array_layers(dst) != 1) {
        ICD_ERROR("%s: array images cannot be multisampled resolve sources or "
                  "destinations", what);
        return false;
    }
    const uint32_t resolve_samples = image_sample_count(src);
    if ((resolve_samples != 4 && resolve_samples != 8) ||
        image_sample_count(dst) != 1) {
        ICD_ERROR("%s: source must be 4x or 8x and destination 1x", what);
        return false;
    }
    if (!is_color_attachment_format(src->info.format) ||
        src->info.format != dst->info.format) {
        ICD_ERROR("%s: only matching ROP colour-attachment formats "
                  "(RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16) are supported; "
                  "depth/stencil resolve uses a render-pass or dynamic-"
                  "rendering resolve attachment with VkResolveMode", what);
        return false;
    }
    if (!(src->info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !(dst->info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        ICD_ERROR("%s: source and destination images must be created with "
                  "COLOR_ATTACHMENT usage", what);
        return false;
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    const uint32_t width = src->info.extent.width;
    const uint32_t height = src->info.extent.height;
    if (dst->info.extent.width != width ||
        dst->info.extent.height != height) {
        ICD_ERROR("%s: source and destination extents differ", what);
        return false;
    }
    if (regions.size() > 1) {
        ICD_ERROR("%s: only one full-image resolve region is supported "
                  "(multiple full-image regions overlap)", what);
        return false;
    }
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkImageResolve& r = regions[i];
        const bool sub_ok =
            r.srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            r.srcSubresource.mipLevel == 0 &&
            r.srcSubresource.baseArrayLayer == 0 &&
            r.srcSubresource.layerCount == 1 &&
            r.dstSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            r.dstSubresource.mipLevel == 0 &&
            r.dstSubresource.baseArrayLayer == 0 &&
            r.dstSubresource.layerCount == 1;
        const bool full_image =
            r.srcOffset.x == 0 && r.srcOffset.y == 0 && r.srcOffset.z == 0 &&
            r.dstOffset.x == 0 && r.dstOffset.y == 0 && r.dstOffset.z == 0 &&
            r.extent.width == width && r.extent.height == height &&
            r.extent.depth == 1;
        if (!sub_ok || !full_image) {
            ICD_ERROR("%s: only a full-image 2D colour resolve (mip 0, layer "
                      "0, zero offsets, depth 1) is supported", what);
            return false;
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::ResolveImage;
    c.resolve_src = src;
    c.resolve_dst = dst;
    cb->cmds.push_back(std::move(c));
    src->layout = src_layout;
    dst->layout = dst_layout;
    return true;
}
}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline) {
    aurora::trace::Span trace_span(
        "vkCmdBindPipeline",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("bindPoint", static_cast<int>(pipelineBindPoint))
            .u64("pipeline", reinterpret_cast<uintptr_t>(pipeline)));
    if (!check_recording(commandBuffer, "vkCmdBindPipeline")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
        pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        ICD_ERROR("vkCmdBindPipeline: bind point %d is not supported",
                  static_cast<int>(pipelineBindPoint));
        return;
    }
    VkPipeline_T* p = reinterpret_cast<VkPipeline_T*>(pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline)) {
        ICD_ERROR("vkCmdBindPipeline: invalid pipeline");
        return;
    }
    if ((pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) !=
        (p->kind == PipelineKind::Graphics)) {
        ICD_ERROR("vkCmdBindPipeline: pipeline kind does not match the bind "
                  "point");
        return;
    }
    if (p->device != commandBuffer->device) {
        ICD_ERROR("vkCmdBindPipeline: the pipeline belongs to a different "
                  "device");
        return;
    }
    commandBuffer->pipeline = p;
    trace_span.arg(aurora::trace::Args().str("kernel", p->kernel.name.c_str()));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount,
    const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
    const uint32_t* pDynamicOffsets) {
    aurora::trace::Span trace_span(
        "vkCmdBindDescriptorSets",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("firstSet", firstSet)
            .num("descriptorSetCount", descriptorSetCount)
            .num("dynamicOffsetCount", dynamicOffsetCount));
    if (!check_recording(commandBuffer, "vkCmdBindDescriptorSets")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
        pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        ICD_ERROR("vkCmdBindDescriptorSets: bind point 0x%x is not supported",
                  static_cast<unsigned>(pipelineBindPoint));
        return;
    }
    VkPipelineLayout_T* l = reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&l->h, ObjType::PipelineLayout)) {
        ICD_ERROR("vkCmdBindDescriptorSets: invalid pipeline layout");
        return;
    }
    if (l->device != commandBuffer->device) {
        ICD_ERROR("vkCmdBindDescriptorSets: the pipeline layout belongs to a "
                  "different device");
        return;
    }
    if (descriptorSetCount > 0 && !pDescriptorSets) {
        ICD_ERROR("vkCmdBindDescriptorSets: null pDescriptorSets");
        return;
    }
    if (dynamicOffsetCount > 0 && !pDynamicOffsets) {
        ICD_ERROR("vkCmdBindDescriptorSets: null pDynamicOffsets with %u "
                  "dynamic offsets", dynamicOffsetCount);
        return;
    }
    const VkDevice_T* dev = commandBuffer->device;
    const VkPhysicalDeviceLimits& limits =
        dev ? dev->props.limits : physical_device()->props.limits;
    std::vector<BoundDescriptorSet> new_sets;
    new_sets.reserve(descriptorSetCount);
    uint32_t expected_offsets = 0;
    for (uint32_t i = 0; i < descriptorSetCount; ++i) {
        VkDescriptorSet_T* set =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        if (!is_obj(&set->h, ObjType::DescriptorSet)) {
            ICD_ERROR("vkCmdBindDescriptorSets: invalid descriptor set %u", i);
            return;
        }
        if (set->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBindDescriptorSets: descriptor set %u belongs to a "
                      "different device", i);
            return;
        }
        const uint32_t set_index = firstSet + i;
        if (set_index >= l->set_layouts.size()) {
            ICD_ERROR("vkCmdBindDescriptorSets: set %u is outside the "
                      "pipeline layout's %zu set layouts", set_index,
                      l->set_layouts.size());
            return;
        }
        VkDescriptorSetLayout_T* sl = l->set_layouts[set_index];
        if (!is_obj(&sl->h, ObjType::DescriptorSetLayout)) {
            ICD_ERROR("vkCmdBindDescriptorSets: pipeline layout set %u has an "
                      "invalid descriptor set layout", set_index);
            return;
        }
        if (set->layout != sl) {
            ICD_ERROR("vkCmdBindDescriptorSets: descriptor set %u was "
                      "allocated from a different layout than pipeline "
                      "layout set %u", i, set_index);
            return;
        }
        BoundDescriptorSet bs;
        bs.set = set_index;
        bs.descriptor_set = set;
        std::vector<const LayoutBinding*> ordered;
        ordered.reserve(sl->bindings.size());
        for (const LayoutBinding& lb : sl->bindings) ordered.push_back(&lb);
        std::sort(ordered.begin(), ordered.end(),
                  [](const LayoutBinding* a, const LayoutBinding* b) {
                      return a->binding < b->binding;
                  });
        for (const LayoutBinding* lb : ordered) {
            const bool uniform_dynamic =
                lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            const bool storage_dynamic =
                lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            if (!uniform_dynamic && !storage_dynamic) continue;
            uint32_t alignment =
                uniform_dynamic ? limits.minUniformBufferOffsetAlignment
                                : limits.minStorageBufferOffsetAlignment;
            if (alignment == 0) alignment = 1;
            for (uint32_t e = 0; e < lb->count; ++e) {
                if (expected_offsets >= dynamicOffsetCount) {
                    ICD_ERROR("vkCmdBindDescriptorSets: layout requires more "
                              "than %u dynamic offsets (set %u binding %u "
                              "element %u)",
                              dynamicOffsetCount, set_index, lb->binding, e);
                    return;
                }
                const uint32_t off = pDynamicOffsets[expected_offsets];
                if (off % alignment != 0) {
                    ICD_ERROR("vkCmdBindDescriptorSets: dynamic offset %u for "
                              "set %u binding %u element %u is not aligned to "
                              "%u", off, set_index, lb->binding, e, alignment);
                    return;
                }
                bs.dynamic_offsets[
                    (static_cast<uint64_t>(lb->binding) << 32) | e] = off;
                ++expected_offsets;
            }
        }
        new_sets.push_back(std::move(bs));
    }
    if (expected_offsets != dynamicOffsetCount) {
        ICD_ERROR("vkCmdBindDescriptorSets: dynamicOffsetCount %u does not "
                  "match the %u dynamic descriptor(s) in the bound sets",
                  dynamicOffsetCount, expected_offsets);
        return;
    }
    commandBuffer->bound_sets = std::move(new_sets);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(
    VkCommandBuffer commandBuffer, VkPipelineLayout layout,
    VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
    const void* pValues) {
    if (!check_recording(commandBuffer, "vkCmdPushConstants")) return;
    VkPipelineLayout_T* pipeline_layout =
        reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&pipeline_layout->h, ObjType::PipelineLayout) ||
        pipeline_layout->device != commandBuffer->device) {
        ICD_ERROR("vkCmdPushConstants: invalid pipeline layout or one from a "
                  "different device");
        return;
    }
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
    aurora::trace::Span trace_span(
        "vkCmdDispatch",
        aurora::trace::Args()
            .num("gridX", groupCountX)
            .num("gridY", groupCountY)
            .num("gridZ", groupCountZ));
    if (!check_recording(commandBuffer, "vkCmdDispatch")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdDispatch")) return;
    if (!commandBuffer->pipeline) {
        ICD_ERROR("vkCmdDispatch: no compute pipeline is bound");
        return;
    }
    if (commandBuffer->pipeline->kind != PipelineKind::Compute) {
        ICD_ERROR("vkCmdDispatch: the bound pipeline is not a compute "
                  "pipeline");
        return;
    }
    if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) {
        ICD_ERROR("vkCmdDispatch: zero workgroup count");
        return;
    }
    const VkPhysicalDeviceLimits& limits = physical_device()->props.limits;
    if (groupCountX > limits.maxComputeWorkGroupCount[0] ||
        groupCountY > limits.maxComputeWorkGroupCount[1] ||
        groupCountZ > limits.maxComputeWorkGroupCount[2]) {
        ICD_ERROR("vkCmdDispatch: groupCount (%u, %u, %u) exceeds "
                  "maxComputeWorkGroupCount (%u, %u, %u)", groupCountX,
                  groupCountY, groupCountZ, limits.maxComputeWorkGroupCount[0],
                  limits.maxComputeWorkGroupCount[1],
                  limits.maxComputeWorkGroupCount[2]);
        return;
    }
    const uint64_t total_workgroups =
        static_cast<uint64_t>(groupCountX) * groupCountY * groupCountZ;
    if (total_workgroups > aurora::kAisaMaxTotalWorkgroups) {
        ICD_ERROR("vkCmdDispatch: total workgroup count %llu overflows the "
                  "32-bit workgroup index (max %llu)",
                  static_cast<unsigned long long>(total_workgroups),
                  static_cast<unsigned long long>(aurora::kAisaMaxTotalWorkgroups));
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
    trace_span.arg(aurora::trace::Args()
                       .u64("pipeline",
                            reinterpret_cast<uintptr_t>(c.pipeline))
                       .str("kernel", c.pipeline->kernel.name.c_str())
                       .num("blockX", c.pipeline->local_size[0])
                       .num("blockY", c.pipeline->local_size[1])
                       .num("blockZ", c.pipeline->local_size[2])
                       .num("workgroups",
                            static_cast<int64_t>(groupCountX) * groupCountY *
                                groupCountZ));
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    aurora::trace::Span trace_span(
        "vkCmdDispatchIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset)));
    if (!check_recording(commandBuffer, "vkCmdDispatchIndirect")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdDispatchIndirect")) return;
    if (!commandBuffer->pipeline) {
        ICD_ERROR("vkCmdDispatchIndirect: no compute pipeline is bound");
        return;
    }
    if (commandBuffer->pipeline->kind != PipelineKind::Compute) {
        ICD_ERROR("vkCmdDispatchIndirect: the bound pipeline is not a compute "
                  "pipeline");
        return;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!validate_indirect_struct_range(
            b, offset, 1, 0, sizeof(VkDispatchIndirectCommand),
            "vkCmdDispatchIndirect"))
        return;
    Cmd c;
    c.kind = Cmd::Kind::Dispatch;
    c.pipeline = commandBuffer->pipeline;
    c.sets = commandBuffer->bound_sets;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.indirect = true;
    c.indirect_buffer = b;
    c.indirect_offset = offset;
    trace_span.arg(aurora::trace::Args()
                       .str("kernel", c.pipeline->kernel.name.c_str())
                       .num("indirect", 1));
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
    uint32_t regionCount, const VkBufferCopy* pRegions) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount));
    if (!check_recording(commandBuffer, "vkCmdCopyBuffer")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyBuffer")) return;
    if (regionCount > 0 && !pRegions) {
        ICD_ERROR("vkCmdCopyBuffer: regionCount %u with a null pRegions",
                  regionCount);
        return;
    }
    std::vector<VkBufferCopy> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) regions.push_back(pRegions[i]);
    record_buffer_copy(commandBuffer,
                       reinterpret_cast<VkBuffer_T*>(srcBuffer),
                       reinterpret_cast<VkBuffer_T*>(dstBuffer), regions,
                       "vkCmdCopyBuffer");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize size, uint32_t data) {
    aurora::trace::Span trace_span(
        "vkCmdFillBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .u64("dstOffset", dstOffset)
            .u64("size", size)
            .num("data", static_cast<int64_t>(data)));
    if (!check_recording(commandBuffer, "vkCmdFillBuffer")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdFillBuffer")) return;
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
    aurora::trace::Span trace_span(
        "vkCmdUpdateBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .u64("dstOffset", dstOffset)
            .u64("dataSize", dataSize));
    if (!check_recording(commandBuffer, "vkCmdUpdateBuffer")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdUpdateBuffer")) return;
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

// ---------------------------------------------------------------------------
// Graphics command recording
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pBeginInfo,
    VkSubpassContents contents) {
    if (!check_recording(commandBuffer, "vkCmdBeginRenderPass")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginRenderPass")) return;
    if (!pBeginInfo ||
        pBeginInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO) {
        ICD_ERROR("vkCmdBeginRenderPass: bad or null pBeginInfo");
        return;
    }
    VkRenderPass_T* rp =
        reinterpret_cast<VkRenderPass_T*>(pBeginInfo->renderPass);
    VkFramebuffer_T* fb =
        reinterpret_cast<VkFramebuffer_T*>(pBeginInfo->framebuffer);
    if (!is_obj(&rp->h, ObjType::RenderPass) ||
        !is_obj(&fb->h, ObjType::Framebuffer)) {
        ICD_ERROR("vkCmdBeginRenderPass: invalid render pass or framebuffer");
        return;
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdBeginRenderPass: a render pass or dynamic rendering is "
                  "already active");
        return;
    }
    if (commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdBeginRenderPass: an occlusion query is active; queries "
                  "must not span render-pass boundaries");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdBeginRenderPass: conditional rendering is active; it "
                  "must not span render-pass boundaries");
        return;
    }
    if (contents != VK_SUBPASS_CONTENTS_INLINE &&
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS) {
        ICD_ERROR("vkCmdBeginRenderPass: unsupported subpass contents %d "
                  "(only VK_SUBPASS_CONTENTS_INLINE and "
                  "VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS are "
                  "supported)",
                  static_cast<int>(contents));
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::BeginRenderPass;
    c.render_pass = rp;
    c.framebuffer = fb;
    const uint32_t color_count =
        static_cast<uint32_t>(rp->color_formats.size());
    const uint32_t needed_clears = color_count + (rp->has_depth ? 1u : 0u);
    bool needs_clear = false;
    for (uint32_t i = 0; i < color_count; ++i)
        needs_clear = needs_clear ||
                      rp->color_load_ops[i] == VK_ATTACHMENT_LOAD_OP_CLEAR;
    needs_clear = needs_clear ||
                  (rp->has_depth &&
                   rp->depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
    if (needs_clear && pBeginInfo->clearValueCount < needed_clears) {
        ICD_ERROR("vkCmdBeginRenderPass: loadOp CLEAR requires %u clear "
                  "value(s), got %u",
                  needed_clears, pBeginInfo->clearValueCount);
        return;
    }
    if (pBeginInfo->clearValueCount > 0 && pBeginInfo->pClearValues) {
        for (uint32_t i = 0; i < pBeginInfo->clearValueCount; ++i)
            c.clear_values.push_back(pBeginInfo->pClearValues[i]);
        c.clear_value = c.clear_values[0];
    }
    if (rp->has_depth && pBeginInfo->clearValueCount > color_count &&
        pBeginInfo->pClearValues)
        c.depth_clear = pBeginInfo->pClearValues[color_count];
    commandBuffer->active_render_pass = rp;
    commandBuffer->active_framebuffer = fb;
    commandBuffer->active_subpass = 0;
    commandBuffer->active_render_pass_drew = false;
    commandBuffer->active_secondary_contents =
        contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
    commandBuffer->active_clear = c.clear_value;
    commandBuffer->active_depth_clear = c.depth_clear;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndRenderPass")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndRenderPass")) return;
    if (!commandBuffer->active_render_pass) {
        ICD_ERROR("vkCmdEndRenderPass: no render pass is active");
        return;
    }
    if (commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdEndRenderPass: an occlusion query is still active; "
                  "end it before ending the render pass");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdEndRenderPass: conditional rendering is still active; "
                  "end it before ending the render pass");
        return;
    }
    const uint32_t subpass_count = static_cast<uint32_t>(
        commandBuffer->active_render_pass->subpasses.size());
    if (commandBuffer->active_subpass + 1 != subpass_count) {
        ICD_ERROR("vkCmdEndRenderPass: subpass %u of %u is active; call "
                  "vkCmdNextSubpass before ending the render pass",
                  commandBuffer->active_subpass, subpass_count);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndRenderPass;
    c.render_pass = commandBuffer->active_render_pass;
    c.framebuffer = commandBuffer->active_framebuffer;
    c.render_pass_drew = commandBuffer->active_render_pass_drew;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_render_pass = nullptr;
    commandBuffer->active_framebuffer = nullptr;
    commandBuffer->active_subpass = 0;
    commandBuffer->active_render_pass_drew = false;
    commandBuffer->active_secondary_contents = false;
}

// G6.9g.2 bounded multi-subpass transitions (core + render-pass 2 forms).
static void record_next_subpass(VkCommandBuffer_T* cb,
                                VkSubpassContents contents,
                                const char* what) {
    if (!check_recording(cb, what)) return;
    if (reject_secondary_command(cb, what)) return;
    if (!cb->active_render_pass) {
        ICD_ERROR("%s: no render pass is active", what);
        return;
    }
    if (cb->active_query_pool) {
        ICD_ERROR("%s: an occlusion query is active; end it before "
                  "vkCmdNextSubpass", what);
        return;
    }
    if (cb->active_conditional) {
        ICD_ERROR("%s: conditional rendering is active; it must not span "
                  "subpass transitions", what);
        return;
    }
    if (contents != VK_SUBPASS_CONTENTS_INLINE &&
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS) {
        ICD_ERROR("%s: unsupported subpass contents %d", what,
                  static_cast<int>(contents));
        return;
    }
    const uint32_t subpass_count = static_cast<uint32_t>(
        cb->active_render_pass->subpasses.size());
    if (cb->active_subpass + 1 >= subpass_count) {
        ICD_ERROR("%s: subpass %u is the last subpass of the render pass",
                  what, cb->active_subpass);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::NextSubpass;
    c.render_pass = cb->active_render_pass;
    c.framebuffer = cb->active_framebuffer;
    c.subpass = cb->active_subpass;
    c.next_subpass = cb->active_subpass + 1;
    cb->cmds.push_back(std::move(c));
    cb->active_subpass = c.next_subpass;
    cb->active_secondary_contents =
        contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdNextSubpass(VkCommandBuffer commandBuffer, VkSubpassContents contents) {
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return;
    record_next_subpass(commandBuffer, contents, "vkCmdNextSubpass");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo) {
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return;
    if (!pSubpassBeginInfo ||
        pSubpassBeginInfo->sType !=
            VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO ||
        !pSubpassEndInfo ||
        pSubpassEndInfo->sType != VK_STRUCTURE_TYPE_SUBPASS_END_INFO) {
        ICD_ERROR("vkCmdNextSubpass2: bad or null subpass begin/end info");
        return;
    }
    if (pSubpassBeginInfo->pNext || pSubpassEndInfo->pNext) {
        ICD_ERROR("vkCmdNextSubpass2: subpass begin/end pNext chains are not "
                  "supported");
        return;
    }
    record_next_subpass(commandBuffer, pSubpassBeginInfo->contents,
                        "vkCmdNextSubpass2");
}

// G6.9g bounded secondary command buffer execution.  Only render-pass
// secondary buffers recorded with a matching inherited render pass/subpass 0
// (and either the matching framebuffer or a null framebuffer resolved to the
// active one) can be executed while a render pass begun with
// VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS is active.  The whole list is
// validated before anything is recorded.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdExecuteCommands(
    VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers) {
    if (!check_recording(commandBuffer, "vkCmdExecuteCommands")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (cb->is_secondary) {
        ICD_ERROR("vkCmdExecuteCommands: nested execution from a secondary "
                  "command buffer is not supported");
        return;
    }
    if (!cb->active_render_pass && !cb->active_dynamic_rendering) {
        ICD_ERROR("vkCmdExecuteCommands: an active render pass or dynamic "
                  "rendering is required");
        return;
    }
    if (!cb->active_secondary_contents) {
        if (cb->active_dynamic_rendering) {
            ICD_ERROR("vkCmdExecuteCommands: the active dynamic rendering was "
                      "begun without "
                      "VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT");
        } else {
            ICD_ERROR("vkCmdExecuteCommands: the active render pass was begun "
                      "with VK_SUBPASS_CONTENTS_INLINE; use "
                      "VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS");
        }
        return;
    }
    if (cb->active_query_pool) {
        ICD_ERROR("vkCmdExecuteCommands: an occlusion query is active; "
                  "queries cannot span secondary command buffer execution");
        return;
    }
    if (cb->active_conditional) {
        ICD_ERROR("vkCmdExecuteCommands: conditional rendering is active; "
                  "secondary conditional inheritance is not supported");
        return;
    }
    if (commandBufferCount == 0) return;
    if (!pCommandBuffers) {
        ICD_ERROR("vkCmdExecuteCommands: commandBufferCount %u with a null "
                  "pCommandBuffers",
                  commandBufferCount);
        return;
    }
    const VkSampleCountFlagBits active_samples =
        (cb->active_color_views.empty() || !cb->active_color_views[0] ||
         !cb->active_color_views[0]->image)
            ? VK_SAMPLE_COUNT_1_BIT
            : cb->active_color_views[0]->image->info.samples;
    auto validate_dynamic_secondary = [&](VkCommandBuffer_T* sec,
                                          uint32_t i) -> bool {
        if (!sec->inherited_dynamic_rendering ||
            sec->inherited_render_pass != nullptr) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u was "
                      "not recorded with dynamic-rendering inheritance "
                      "(renderPass must be VK_NULL_HANDLE)", i);
            return false;
        }
        if (sec->inherited_framebuffer != nullptr) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u must inherit a null framebuffer", i);
            return false;
        }
        if (sec->inherited_rendering_flags !=
                (cb->active_rendering_flags &
                 ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
            sec->inherited_view_mask != 0) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inheritance flags/viewMask do not "
                      "match the active rendering", i);
            return false;
        }
        if (sec->inherited_color_formats.size() !=
                cb->active_color_formats.size() ||
            sec->inherited_color_formats != cb->active_color_formats) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited colour attachment formats "
                      "that do not match the active rendering", i);
            return false;
        }
        const VkFormat want_depth = cb->active_has_depth
                                        ? cb->active_depth_format
                                        : VK_FORMAT_UNDEFINED;
        if (sec->inherited_depth_format != want_depth) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited depth format %d but the "
                      "active depth attachment format is %d", i,
                      static_cast<int>(sec->inherited_depth_format),
                      static_cast<int>(want_depth));
            return false;
        }
        const VkFormat want_stencil = cb->active_has_stencil
                                          ? cb->active_depth_format
                                          : VK_FORMAT_UNDEFINED;
        if (sec->inherited_stencil_format != want_stencil) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited stencil format %d but the "
                      "active stencil attachment format is %d", i,
                      static_cast<int>(sec->inherited_stencil_format),
                      static_cast<int>(want_stencil));
            return false;
        }
        if (sec->inherited_samples != active_samples) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited %d samples but the active "
                      "attachments use %d", i,
                      static_cast<int>(sec->inherited_samples),
                      static_cast<int>(active_samples));
            return false;
        }
        for (const Cmd& sc : sec->cmds) {
            if (sc.kind != Cmd::Kind::Draw) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u contains a command outside the "
                          "bounded draw-only subset", i);
                return false;
            }
            if (!sc.dynamic_rendering || sc.render_pass != nullptr ||
                sc.framebuffer != nullptr || sc.subpass != 0) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u has a draw recorded outside its "
                          "inherited dynamic rendering", i);
                return false;
            }
            if (!sc.pipeline ||
                !is_obj(&sc.pipeline->h, ObjType::Pipeline) ||
                !sc.pipeline->dynamic_rendering ||
                sc.pipeline->device != cb->device) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u has an invalid or incompatible "
                          "pipeline", i);
                return false;
            }
        }
        return true;
    };
    std::vector<VkCommandBuffer_T*> secondary;
    secondary.reserve(commandBufferCount);
    bool any_draw = false;
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        VkCommandBuffer_T* sec = reinterpret_cast<VkCommandBuffer_T*>(
            pCommandBuffers[i]);
        if (!is_obj(&sec->h, ObjType::CommandBuffer)) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u is invalid", i);
            return;
        }
        if (sec->device != cb->device) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u belongs to a "
                      "different device", i);
            return;
        }
        if (!sec->is_secondary) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u is not a "
                      "secondary command buffer", i);
            return;
        }
        if (sec->recording || !sec->executable) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u is "
                      "not executable (begin/end recording first)", i);
            return;
        }
        if (cb->active_dynamic_rendering) {
            if (!validate_dynamic_secondary(sec, i)) return;
        } else {
            if (sec->inherited_render_pass != cb->active_render_pass) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited a different render pass than the active "
                          "render pass", i);
                return;
            }
            if (sec->inherited_subpass != cb->active_subpass) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited subpass %u but subpass %u is active", i,
                          sec->inherited_subpass, cb->active_subpass);
                return;
            }
            if (sec->inherited_framebuffer &&
                sec->inherited_framebuffer != cb->active_framebuffer) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited a different framebuffer than the active "
                          "render pass framebuffer", i);
                return;
            }
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind != Cmd::Kind::Draw) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command buffer "
                              "%u contains a command outside the bounded "
                              "draw-only subset", i);
                    return;
                }
                if (sc.render_pass != cb->active_render_pass ||
                    (sc.framebuffer &&
                     sc.framebuffer != cb->active_framebuffer) ||
                    sc.subpass != cb->active_subpass) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command buffer "
                              "%u has a draw recorded for another render-pass "
                              "subpass/framebuffer", i);
                    return;
                }
            }
        }
        any_draw = any_draw || sec->secondary_drew;
        secondary.push_back(sec);
    }
    Cmd c;
    c.kind = Cmd::Kind::ExecuteCommands;
    if (cb->active_dynamic_rendering) {
        c.dynamic_rendering = true;
        c.color_views = cb->active_color_views;
        c.color_formats = cb->active_color_formats;
        c.color_resolve_views = cb->active_color_resolve_views;
        c.color_resolve_layouts = cb->active_color_resolve_layouts;
        c.depth_view = cb->active_depth_view;
        c.has_depth = cb->active_has_depth;
        c.stencil_view = cb->active_stencil_view;
        c.has_stencil = cb->active_has_stencil;
        c.depth_format = cb->active_depth_format;
    }
    c.secondary_cmds = std::move(secondary);
    cb->cmds.push_back(std::move(c));
    if (any_draw && cb->active_render_pass) cb->active_render_pass_drew = true;
}

// Dynamic rendering is a second front end onto the same attachment machinery:
// 1..4 colour views (optional all-or-none per-attachment 1x AVERAGE colour
// resolves), an optional shared D32/D24S8/D32S8 depth/stencil attachment with
// bounded depth/stencil resolves, per-attachment load/store ops and clear
// values are validated here and carried on the BeginRendering/EndRendering
// commands. It never synthesizes a render pass or framebuffer and never falls
// back to another backend: draws use the same attachment lists and batched
// MRT ROP engine as render passes. The render area must cover the whole
// attachment because the RTL/RefBackend path renders the full attachment
// extent.
extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdBeginRendering(VkCommandBuffer commandBuffer,
                    const VkRenderingInfo* pRenderingInfo) {
    aurora::trace::Span trace_span(
        "vkCmdBeginRendering",
        aurora::trace::Args().num(
            "colorAttachmentCount",
            pRenderingInfo ? pRenderingInfo->colorAttachmentCount : 0));
    if (!check_recording(commandBuffer, "vkCmdBeginRendering")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginRendering")) return;
    if (!pRenderingInfo ||
        pRenderingInfo->sType != VK_STRUCTURE_TYPE_RENDERING_INFO) {
        ICD_ERROR("vkCmdBeginRendering: bad or null pRenderingInfo");
        return;
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdBeginRendering: a render pass or dynamic rendering is "
                  "already active");
        return;
    }
    if (commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdBeginRendering: an occlusion query is active; queries "
                  "must not span dynamic-rendering boundaries");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdBeginRendering: conditional rendering is active; it "
                  "must not span dynamic-rendering boundaries");
        return;
    }
    // G6.9g.3: dynamic rendering supports inline draws (flags 0) or
    // VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT; suspend/resume,
    // inline-content, legacy dithering and fragment-shading-rate flags remain
    // outside the bounded subset.
    if (pRenderingInfo->flags &
        ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) {
        ICD_ERROR("vkCmdBeginRendering: flags 0x%x are not supported "
                  "(suspend/resume, legacy dithering and fragment shading "
                  "rate are outside the subset)",
                  static_cast<unsigned>(pRenderingInfo->flags));
        return;
    }
    if (pRenderingInfo->viewMask != 0) {
        ICD_ERROR("vkCmdBeginRendering: multiview (viewMask 0x%x) is not "
                  "supported",
                  pRenderingInfo->viewMask);
        return;
    }
    if (pRenderingInfo->layerCount != 1) {
        ICD_ERROR("vkCmdBeginRendering: layerCount must be 1 (got %u)",
                  pRenderingInfo->layerCount);
        return;
    }
    if (pRenderingInfo->colorAttachmentCount < 1 ||
        pRenderingInfo->colorAttachmentCount > 4 ||
        !pRenderingInfo->pColorAttachments) {
        ICD_ERROR("vkCmdBeginRendering: 1..4 colour attachments are supported "
                  "(got %u)",
                  pRenderingInfo->colorAttachmentCount);
        return;
    }
    const uint32_t color_count = pRenderingInfo->colorAttachmentCount;
    std::vector<VkImageView_T*> color_views;
    std::vector<VkImage_T*> color_images;
    std::vector<VkFormat> color_formats;
    std::vector<VkAttachmentLoadOp> color_load_ops;
    std::vector<VkAttachmentStoreOp> color_store_ops;
    std::vector<VkClearValue> color_clears;
    color_views.reserve(color_count);
    color_images.reserve(color_count);
    color_formats.reserve(color_count);
    color_load_ops.reserve(color_count);
    color_store_ops.reserve(color_count);
    color_clears.reserve(color_count);
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkRenderingAttachmentInfo& ca =
            pRenderingInfo->pColorAttachments[i];
        if (ca.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad colour attachment %u sType", i);
            return;
        }
        VkImageView_T* color_view =
            reinterpret_cast<VkImageView_T*>(ca.imageView);
        if (!is_obj(&color_view->h, ObjType::ImageView) ||
            !color_view->image ||
            !is_obj(&color_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid colour attachment %u view",
                      i);
            return;
        }
        if (color_view->device != commandBuffer->device ||
            color_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u view or image "
                      "belongs to a different device", i);
            return;
        }
        VkImage_T* color_image = color_view->image;
        if (color_view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
            color_image->info.arrayLayers != 1) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u must be a "
                      "non-arrayed 2D view", i);
            return;
        }
        if (!color_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u image is not "
                      "bound",
                      i);
            return;
        }
        if (!(color_image->info.usage &
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u image was "
                      "not created with COLOR_ATTACHMENT usage", i);
            return;
        }
        if (ca.imageLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u layout %d is "
                      "outside the subset (COLOR_ATTACHMENT_OPTIMAL only)",
                      i, static_cast<int>(ca.imageLayout));
            return;
        }
        if (ca.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
            ca.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
            ca.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported colour attachment %u "
                      "loadOp %d",
                      i, static_cast<int>(ca.loadOp));
            return;
        }
        if (ca.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
            ca.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported colour attachment %u "
                      "storeOp %d",
                      i, static_cast<int>(ca.storeOp));
            return;
        }
        if (!is_color_attachment_format(color_image->info.format)) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u format %d is "
                      "not a ROP v2 colour attachment",
                      i, static_cast<int>(color_image->info.format));
            return;
        }
        if (i > 0 &&
            color_image->info.format == VK_FORMAT_R16G16B16A16_UNORM) {
            ICD_ERROR("vkCmdBeginRendering: RGBA16 colour attachment %u is not "
                      "supported (the batched ROP keeps RGBA16 at attachment 0 "
                      "only)", i);
            return;
        }
        if (color_image->info.samples != VK_SAMPLE_COUNT_1_BIT &&
            color_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            color_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u sample count "
                      "%d is outside the 1x/4x/8x subset",
                      i, static_cast<int>(color_image->info.samples));
            return;
        }
        if (i > 0) {
            if (color_image->info.extent.width !=
                    color_images[0]->info.extent.width ||
                color_image->info.extent.height !=
                    color_images[0]->info.extent.height) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u extent "
                          "%ux%u does not match attachment 0 %ux%u",
                          i, color_image->info.extent.width,
                          color_image->info.extent.height,
                          color_images[0]->info.extent.width,
                          color_images[0]->info.extent.height);
                return;
            }
            if (color_image->info.samples != color_images[0]->info.samples) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u sample "
                          "count %d does not match attachment 0 %d",
                          i, static_cast<int>(color_image->info.samples),
                          static_cast<int>(color_images[0]->info.samples));
                return;
            }
        }
        // G6.9 MRT + MSAA supports all four ROP colour formats (RGBA8,
        // RGB10A2, sRGB8_ALPHA8, RGBA16 at attachment 0 only); vanish
        // unsupported sample counts were rejected above.
        color_views.push_back(color_view);
        color_images.push_back(color_image);
        color_formats.push_back(color_image->info.format);
        color_load_ops.push_back(ca.loadOp);
        color_store_ops.push_back(ca.storeOp);
        color_clears.push_back(ca.clearValue);
    }
    // G6.9f dynamic colour resolve: all-or-none per pass, exact per-field
    // average only (matching render-pass resolve attachments and the ROP's
    // bounded resolve phase). Every colour attachment must carry a valid 1x
    // matching-format resolve view and the AVERAGE resolve mode.
    bool any_color_resolve = false;
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkRenderingAttachmentInfo& ca =
            pRenderingInfo->pColorAttachments[i];
        if (ca.resolveMode != VK_RESOLVE_MODE_NONE ||
            ca.resolveImageView != VK_NULL_HANDLE)
            any_color_resolve = true;
    }
    std::vector<VkImageView_T*> color_resolve_views;
    std::vector<VkImageLayout> color_resolve_layouts;
    if (any_color_resolve) {
        if (color_images[0]->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            color_images[0]->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic colour resolve requires "
                      "4x or 8x colour attachments");
            return;
        }
        color_resolve_views.reserve(color_count);
        color_resolve_layouts.reserve(color_count);
        for (uint32_t i = 0; i < color_count; ++i) {
            const VkRenderingAttachmentInfo& ca =
                pRenderingInfo->pColorAttachments[i];
            if (ca.resolveMode != VK_RESOLVE_MODE_AVERAGE_BIT) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                          "resolveMode 0x%x is not supported (all colour "
                          "attachments must use AVERAGE resolve or none; "
                          "partial resolves are rejected)",
                          i, static_cast<unsigned>(ca.resolveMode));
                return;
            }
            if (ca.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u AVERAGE "
                          "resolve requires a resolveImageView", i);
                return;
            }
            VkImageView_T* rv =
                reinterpret_cast<VkImageView_T*>(ca.resolveImageView);
            if (!is_obj(&rv->h, ObjType::ImageView) || !rv->image ||
                !is_obj(&rv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u has an "
                          "invalid resolve image view", i);
                return;
            }
            if (rv->device != commandBuffer->device ||
                rv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "view or image belongs to a different device", i);
                return;
            }
            VkImage_T* rimg = rv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "image is not bound", i);
                return;
            }
            if (!(rimg->info.usage &
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "image was not created with COLOR_ATTACHMENT usage",
                          i);
                return;
            }
            if (rv->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                rimg->info.arrayLayers != 1) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "attachment must be a non-arrayed 2D view", i);
                return;
            }
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "attachment must be 1x", i);
                return;
            }
            if (rv->format != color_formats[i] ||
                rimg->info.format != color_formats[i]) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "format %d must match the colour attachment format "
                          "%d", i, static_cast<int>(rimg->info.format),
                          static_cast<int>(color_formats[i]));
                return;
            }
            if (rimg->info.extent.width !=
                    color_images[i]->info.extent.width ||
                rimg->info.extent.height !=
                    color_images[i]->info.extent.height) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "extent does not match the colour attachment", i);
                return;
            }
            for (uint32_t s = 0; s < color_count; ++s) {
                if (rimg == color_images[s]) {
                    ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                              "resolve image aliases colour attachment %u", i,
                              s);
                    return;
                }
            }
            if (ca.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                !is_supported_color_layout(ca.resolveImageLayout)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "layout %d is outside the supported colour layouts",
                          i, static_cast<int>(ca.resolveImageLayout));
                return;
            }
            color_resolve_views.push_back(rv);
            color_resolve_layouts.push_back(ca.resolveImageLayout);
        }
    }
    if (pRenderingInfo->renderArea.offset.x != 0 ||
        pRenderingInfo->renderArea.offset.y != 0 ||
        pRenderingInfo->renderArea.extent.width !=
            color_images[0]->info.extent.width ||
        pRenderingInfo->renderArea.extent.height !=
            color_images[0]->info.extent.height) {
        ICD_ERROR("vkCmdBeginRendering: renderArea %dx%d+%d+%d must cover the "
                  "whole %ux%u attachment (the backend renders the framebuffer "
                  "extent)",
                  pRenderingInfo->renderArea.extent.width,
                  pRenderingInfo->renderArea.extent.height,
                  pRenderingInfo->renderArea.offset.x,
                  pRenderingInfo->renderArea.offset.y,
                  color_images[0]->info.extent.width,
                  color_images[0]->info.extent.height);
        return;
    }
    VkImageView_T* depth_view = nullptr;
    VkImage_T* depth_image = nullptr;
    VkAttachmentLoadOp depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    VkAttachmentStoreOp depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkClearValue depth_clear{};
    VkImageView_T* depth_resolve_view = nullptr;
    VkImageLayout depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t depth_resolve_mode = 0;
    if (pRenderingInfo->pDepthAttachment &&
        pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        const VkRenderingAttachmentInfo& da =
            *pRenderingInfo->pDepthAttachment;
        if (da.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad depth attachment sType");
            return;
        }
        depth_view = reinterpret_cast<VkImageView_T*>(da.imageView);
        if (!is_obj(&depth_view->h, ObjType::ImageView) || !depth_view->image ||
            !is_obj(&depth_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid depth attachment view");
            return;
        }
        if (depth_view->device != commandBuffer->device ||
            depth_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment view or image "
                      "belongs to a different device");
            return;
        }
        depth_image = depth_view->image;
        if (depth_view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
            depth_image->info.arrayLayers != 1) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment must be a "
                      "non-arrayed 2D view");
            return;
        }
        if (!depth_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment image is not "
                      "bound");
            return;
        }
        if (!(depth_image->info.usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment image was not "
                      "created with DEPTH_STENCIL_ATTACHMENT usage");
            return;
        }
        if (!is_depth_image_format(depth_image->info.format)) {
            ICD_ERROR("vkCmdBeginRendering: depth format %d is not supported "
                      "(D32_SFLOAT, D24_UNORM_S8_UINT, "
                      "D32_SFLOAT_S8_UINT)",
                      static_cast<int>(depth_image->info.format));
            return;
        }
        if (depth_image->info.samples != VK_SAMPLE_COUNT_1_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment sample count %d "
                      "is outside the 1x/4x/8x subset",
                      static_cast<int>(depth_image->info.samples));
            return;
        }
        if (!resolve_mode_code(da.resolveMode, false,
                               &depth_resolve_mode)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported dynamic depth resolve "
                      "mode 0x%x (SAMPLE_ZERO/AVERAGE/MIN/MAX supported)",
                      static_cast<unsigned>(da.resolveMode));
            return;
        }
        if (depth_resolve_mode == 0) {
            if (da.resolveImageView != VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: depth resolveImageView must be "
                          "null when resolveMode is NONE");
                return;
            }
        } else {
            if (da.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve requires "
                          "a resolveImageView");
                return;
            }
            VkImageView_T* drv =
                reinterpret_cast<VkImageView_T*>(da.resolveImageView);
            if (!is_obj(&drv->h, ObjType::ImageView) || !drv->image ||
                !is_obj(&drv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: invalid dynamic depth resolve "
                          "image view");
                return;
            }
            if (drv->device != commandBuffer->device ||
                drv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve view or "
                          "image belongs to a different device");
                return;
            }
            VkImage_T* rimg = drv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve image is "
                          "not bound");
                return;
            }
            if (!(rimg->info.usage &
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve image "
                          "was not created with DEPTH_STENCIL_ATTACHMENT "
                          "usage");
                return;
            }
            if (drv->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                rimg->info.arrayLayers != 1) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve "
                          "attachment must be a non-arrayed 2D view");
                return;
            }
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve "
                          "attachment must be 1x");
                return;
            }
            if (rimg->info.format != depth_image->info.format) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve format "
                          "%d must match the depth attachment format %d",
                          static_cast<int>(rimg->info.format),
                          static_cast<int>(depth_image->info.format));
                return;
            }
            if (rimg->info.extent.width != depth_image->info.extent.width ||
                rimg->info.extent.height != depth_image->info.extent.height) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve extent "
                          "does not match the depth attachment");
                return;
            }
            if (da.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                !is_supported_depth_layout(da.resolveImageLayout)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve layout "
                          "%d is outside the supported depth layouts",
                          static_cast<int>(da.resolveImageLayout));
                return;
            }
            depth_resolve_view = drv;
            depth_resolve_layout = da.resolveImageLayout;
        }
        if (depth_resolve_mode != 0 &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve requires a "
                      "4x or 8x depth attachment");
            return;
        }
        if (da.imageLayout !=
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            ICD_ERROR("vkCmdBeginRendering: depth layout %d is outside the "
                      "subset (DEPTH_STENCIL_ATTACHMENT_OPTIMAL only)",
                      static_cast<int>(da.imageLayout));
            return;
        }
        if (depth_image->info.extent.width !=
                color_images[0]->info.extent.width ||
            depth_image->info.extent.height !=
                color_images[0]->info.extent.height ||
            depth_image->info.samples != color_images[0]->info.samples) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment extent/samples "
                      "must match colour attachment 0");
            return;
        }
        if (da.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
            da.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
            da.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported depth loadOp %d",
                      static_cast<int>(da.loadOp));
            return;
        }
        if (da.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
            da.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported depth storeOp %d",
                      static_cast<int>(da.storeOp));
            return;
        }
        depth_load_op = da.loadOp;
        depth_store_op = da.storeOp;
        depth_clear = da.clearValue;
    }
    // G6.9f dynamic stencil attachment / combined depth-stencil support. A
    // combined D24S8/D32S8 depth attachment requires pStencilAttachment to
    // name the same non-arrayed 2D view/layout; stencil resolve modes are
    // SAMPLE_ZERO/MIN/MAX (AVERAGE rejected loudly).
    VkImageView_T* stencil_view = nullptr;
    VkImage_T* stencil_image = nullptr;
    VkAttachmentLoadOp stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp stencil_store_op =
        VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkClearValue stencil_clear{};
    VkImageView_T* stencil_resolve_view = nullptr;
    VkImageLayout stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t stencil_resolve_mode = 0;
    if (pRenderingInfo->pStencilAttachment &&
        pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE) {
        const VkRenderingAttachmentInfo& sa =
            *pRenderingInfo->pStencilAttachment;
        if (sa.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad stencil attachment sType");
            return;
        }
        if (!depth_image ||
            !is_stencil_image_format(depth_image->info.format)) {
            ICD_ERROR("vkCmdBeginRendering: a stencil attachment requires a "
                      "combined D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT depth "
                      "attachment");
            return;
        }
        stencil_view =
            reinterpret_cast<VkImageView_T*>(sa.imageView);
        if (!is_obj(&stencil_view->h, ObjType::ImageView) ||
            !stencil_view->image ||
            !is_obj(&stencil_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid stencil attachment view");
            return;
        }
        if (stencil_view->device != commandBuffer->device ||
            stencil_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment view or image "
                      "belongs to a different device");
            return;
        }
        stencil_image = stencil_view->image;
        if (stencil_view != depth_view || stencil_image != depth_image) {
            ICD_ERROR("vkCmdBeginRendering: combined depth/stencil requires "
                      "pStencilAttachment to use the same image view as "
                      "pDepthAttachment");
            return;
        }
        if (!stencil_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment image is not "
                      "bound");
            return;
        }
        if (sa.imageLayout !=
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            ICD_ERROR("vkCmdBeginRendering: stencil layout %d is outside the "
                      "subset (DEPTH_STENCIL_ATTACHMENT_OPTIMAL only)",
                      static_cast<int>(sa.imageLayout));
            return;
        }
        if (sa.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
            sa.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD &&
            sa.loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported stencil loadOp %d",
                      static_cast<int>(sa.loadOp));
            return;
        }
        if (sa.storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
            sa.storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) {
            ICD_ERROR("vkCmdBeginRendering: unsupported stencil storeOp %d",
                      static_cast<int>(sa.storeOp));
            return;
        }
        if (!resolve_mode_code(sa.resolveMode, true,
                               &stencil_resolve_mode)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported dynamic stencil "
                      "resolve mode 0x%x (SAMPLE_ZERO/MIN/MAX supported; "
                      "AVERAGE is rejected loudly)",
                      static_cast<unsigned>(sa.resolveMode));
            return;
        }
        if (stencil_resolve_mode == 0) {
            if (sa.resolveImageView != VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: stencil resolveImageView must "
                          "be null when resolveMode is NONE");
                return;
            }
        } else {
            if (sa.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve "
                          "requires a resolveImageView");
                return;
            }
            VkImageView_T* srv =
                reinterpret_cast<VkImageView_T*>(sa.resolveImageView);
            if (!is_obj(&srv->h, ObjType::ImageView) || !srv->image ||
                !is_obj(&srv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: invalid dynamic stencil "
                          "resolve image view");
                return;
            }
            if (srv->device != commandBuffer->device ||
                srv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve view "
                          "or image belongs to a different device");
                return;
            }
            VkImage_T* rimg = srv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve image "
                          "is not bound");
                return;
            }
            if (!(rimg->info.usage &
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve image "
                          "was not created with DEPTH_STENCIL_ATTACHMENT "
                          "usage");
                return;
            }
            if (srv->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                rimg->info.arrayLayers != 1) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve "
                          "attachment must be a non-arrayed 2D view");
                return;
            }
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve "
                          "attachment must be 1x");
                return;
            }
            if (rimg->info.format != depth_image->info.format) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve format "
                          "%d must match the depth attachment format %d",
                          static_cast<int>(rimg->info.format),
                          static_cast<int>(depth_image->info.format));
                return;
            }
            if (rimg->info.extent.width != depth_image->info.extent.width ||
                rimg->info.extent.height != depth_image->info.extent.height) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve extent "
                          "does not match the depth attachment");
                return;
            }
            if (sa.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                !is_supported_depth_layout(sa.resolveImageLayout)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve layout "
                          "%d is outside the supported depth layouts",
                          static_cast<int>(sa.resolveImageLayout));
                return;
            }
            if (depth_resolve_mode != 0 &&
                (srv != depth_resolve_view ||
                 sa.resolveImageLayout != depth_resolve_layout)) {
                ICD_ERROR("vkCmdBeginRendering: simultaneous depth and stencil "
                          "resolve must share one resolveImageView and layout");
                return;
            }
            stencil_resolve_view = srv;
            stencil_resolve_layout = sa.resolveImageLayout;
        }
        if (stencil_resolve_mode != 0 &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve requires a "
                      "4x or 8x depth/stencil attachment");
            return;
        }
        stencil_load_op = sa.loadOp;
        stencil_store_op = sa.storeOp;
        stencil_clear = sa.clearValue;
    } else if (depth_image &&
               is_stencil_image_format(depth_image->info.format)) {
        ICD_ERROR("vkCmdBeginRendering: combined depth/stencil attachment "
                  "requires pStencilAttachment with the same image view");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::BeginRendering;
    c.dynamic_rendering = true;
    c.color_views = color_views;
    c.color_resolve_views = color_resolve_views;
    c.color_resolve_layouts = color_resolve_layouts;
    c.color_formats = color_formats;
    c.color_load_ops = color_load_ops;
    c.color_store_ops = color_store_ops;
    c.clear_values = color_clears;
    c.clear_value = color_clears[0];
    c.depth_view = depth_view;
    c.has_depth = depth_image != nullptr;
    c.stencil_view = stencil_view;
    c.has_stencil = stencil_image != nullptr;
    c.depth_format = depth_image ? depth_image->info.format
                                 : VK_FORMAT_UNDEFINED;
    c.depth_load_op = depth_load_op;
    c.depth_store_op = depth_store_op;
    c.depth_clear = depth_clear;
    c.stencil_load_op = stencil_load_op;
    c.stencil_store_op = stencil_store_op;
    c.stencil_clear = stencil_clear;
    c.depth_resolve_view = depth_resolve_view;
    c.depth_resolve_layout = depth_resolve_layout;
    c.depth_resolve_mode = depth_resolve_mode;
    c.stencil_resolve_view = stencil_resolve_view;
    c.stencil_resolve_layout = stencil_resolve_layout;
    c.stencil_resolve_mode = stencil_resolve_mode;
    commandBuffer->active_dynamic_rendering = true;
    commandBuffer->active_rendering_flags = pRenderingInfo->flags;
    commandBuffer->active_secondary_contents =
        (pRenderingInfo->flags &
         VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) != 0;
    commandBuffer->active_color_views = color_views;
    commandBuffer->active_color_formats = color_formats;
    commandBuffer->active_color_resolve_views = color_resolve_views;
    commandBuffer->active_color_resolve_layouts = color_resolve_layouts;
    commandBuffer->active_depth_view = depth_view;
    commandBuffer->active_has_depth = c.has_depth;
    commandBuffer->active_stencil_view = stencil_view;
    commandBuffer->active_has_stencil = c.has_stencil;
    commandBuffer->active_depth_format = c.depth_format;
    commandBuffer->active_clear = c.clear_value;
    commandBuffer->active_depth_clear = c.depth_clear;
    commandBuffer->active_depth_resolve_view = depth_resolve_view;
    commandBuffer->active_depth_resolve_layout = depth_resolve_layout;
    commandBuffer->active_depth_resolve_mode = depth_resolve_mode;
    commandBuffer->active_stencil_resolve_view = stencil_resolve_view;
    commandBuffer->active_stencil_resolve_layout = stencil_resolve_layout;
    commandBuffer->active_stencil_resolve_mode = stencil_resolve_mode;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndRendering(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndRendering")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndRendering")) return;
    if (!commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdEndRendering: no dynamic rendering is active");
        return;
    }
    if (commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdEndRendering: an occlusion query is still active; end "
                  "it before ending dynamic rendering");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdEndRendering: conditional rendering is still active; "
                  "end it before ending dynamic rendering");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndRendering;
    c.dynamic_rendering = true;
    c.color_views = commandBuffer->active_color_views;
    c.color_formats = commandBuffer->active_color_formats;
    c.color_resolve_views = commandBuffer->active_color_resolve_views;
    c.color_resolve_layouts = commandBuffer->active_color_resolve_layouts;
    c.depth_view = commandBuffer->active_depth_view;
    c.has_depth = commandBuffer->active_has_depth;
    c.stencil_view = commandBuffer->active_stencil_view;
    c.has_stencil = commandBuffer->active_has_stencil;
    c.depth_format = commandBuffer->active_depth_format;
    c.depth_resolve_view = commandBuffer->active_depth_resolve_view;
    c.depth_resolve_layout = commandBuffer->active_depth_resolve_layout;
    c.depth_resolve_mode = commandBuffer->active_depth_resolve_mode;
    c.stencil_resolve_view = commandBuffer->active_stencil_resolve_view;
    c.stencil_resolve_layout = commandBuffer->active_stencil_resolve_layout;
    c.stencil_resolve_mode = commandBuffer->active_stencil_resolve_mode;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_dynamic_rendering = false;
    commandBuffer->active_secondary_contents = false;
    commandBuffer->active_rendering_flags = 0;
    commandBuffer->active_color_views.clear();
    commandBuffer->active_color_formats.clear();
    commandBuffer->active_color_resolve_views.clear();
    commandBuffer->active_color_resolve_layouts.clear();
    commandBuffer->active_depth_view = nullptr;
    commandBuffer->active_has_depth = false;
    commandBuffer->active_stencil_view = nullptr;
    commandBuffer->active_has_stencil = false;
    commandBuffer->active_depth_resolve_view = nullptr;
    commandBuffer->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_depth_resolve_mode = 0;
    commandBuffer->active_stencil_resolve_view = nullptr;
    commandBuffer->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_stencil_resolve_mode = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(
    VkCommandBuffer commandBuffer, uint32_t firstBinding,
    uint32_t bindingCount, const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets) {
    if (!check_recording(commandBuffer, "vkCmdBindVertexBuffers")) return;
    if (bindingCount > 0 && (!pBuffers || !pOffsets)) {
        ICD_ERROR("vkCmdBindVertexBuffers: null buffer or offset array");
        return;
    }
    for (uint32_t i = 0; i < bindingCount; ++i) {
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pBuffers[i]);
        if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
            ICD_ERROR("vkCmdBindVertexBuffers: binding %u is not a bound "
                      "buffer",
                      firstBinding + i);
            return;
        }
        if (b->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBindVertexBuffers: binding %u belongs to a "
                      "different device",
                      firstBinding + i);
            return;
        }
        commandBuffer->vertex_buffers[firstBinding + i] = {b, pOffsets[i]};
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkIndexType indexType) {
    aurora::trace::Span trace_span(
        "vkCmdBindIndexBuffer",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("indexType", static_cast<int>(indexType)));
    if (!check_recording(commandBuffer, "vkCmdBindIndexBuffer")) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
        ICD_ERROR("vkCmdBindIndexBuffer: buffer is not bound");
        return;
    }
    if (b->device != commandBuffer->device) {
        ICD_ERROR("vkCmdBindIndexBuffer: buffer belongs to a different device");
        return;
    }
    uint32_t element = 0;
    if (!index_element_bytes(indexType, &element)) {
        ICD_ERROR("vkCmdBindIndexBuffer: index type %d is not supported "
                  "(UINT16/UINT32 only)",
                  static_cast<int>(indexType));
        return;
    }
    if ((offset % element) != 0) {
        ICD_ERROR("vkCmdBindIndexBuffer: offset %llu is not aligned to the "
                  "%u-byte index size",
                  static_cast<unsigned long long>(offset), element);
        return;
    }
    if (offset > b->size) {
        ICD_ERROR("vkCmdBindIndexBuffer: offset %llu is outside the %llu-byte "
                  "buffer",
                  static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(b->size));
        return;
    }
    commandBuffer->index_buffer = b;
    commandBuffer->index_offset = offset;
    commandBuffer->index_type = indexType;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDraw(
    VkCommandBuffer commandBuffer, uint32_t vertexCount,
    uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) {
    aurora::trace::Span trace_span(
        "vkCmdDraw",
        aurora::trace::Args()
            .num("vertexCount", vertexCount)
            .num("instanceCount", instanceCount)
            .num("firstVertex", firstVertex)
            .u64("pipeline",
                 reinterpret_cast<uintptr_t>(commandBuffer
                                                 ? commandBuffer->pipeline
                                                 : nullptr)));
    if (!check_recording(commandBuffer, "vkCmdDraw")) return;
    if (reject_inline_in_secondary_contents(commandBuffer, "vkCmdDraw"))
        return;
    if (!recording_render_pass(commandBuffer) &&
        !commandBuffer->active_dynamic_rendering &&
        !commandBuffer->inherited_dynamic_rendering) {
        ICD_ERROR("vkCmdDraw: no render pass or dynamic rendering is active");
        return;
    }
    if (!commandBuffer->pipeline ||
        commandBuffer->pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("vkCmdDraw: no graphics pipeline is bound");
        return;
    }
    if (!check_pipeline_matches_target(commandBuffer,
                                       commandBuffer->pipeline, "vkCmdDraw"))
        return;
    if (instanceCount > kMaxInstanceCount) {
        ICD_ERROR("vkCmdDraw: instanceCount=%u exceeds the backend limit of "
                  "%u instances per draw",
                  instanceCount, kMaxInstanceCount);
        return;
    }
    if (instanceCount != 0 &&
        firstInstance > 0xFFFFFFFFu - (instanceCount - 1u)) {
        ICD_ERROR("vkCmdDraw: firstInstance=%u + instanceCount=%u overflows "
                  "the 32-bit instance index range",
                  firstInstance, instanceCount);
        return;
    }
    if (vertexCount == 0 || instanceCount == 0) return;
    Cmd c;
    c.kind = Cmd::Kind::Draw;
    c.pipeline = commandBuffer->pipeline;
    capture_draw_target(commandBuffer, &c);
    c.sets = commandBuffer->bound_sets;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.vertex_buffers = commandBuffer->vertex_buffers;
    c.vertex_count = vertexCount;
    c.first_vertex = firstVertex;
    c.instance_count = instanceCount;
    c.first_instance = firstInstance;
    trace_span.arg(aurora::trace::Args().str(
        "kernel", commandBuffer->pipeline->kernel.name.c_str()));
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexed",
        aurora::trace::Args()
            .num("indexCount", indexCount)
            .num("instanceCount", instanceCount)
            .num("firstIndex", firstIndex)
            .num("vertexOffset", vertexOffset)
            .num("firstInstance", firstInstance));
    if (!check_recording(commandBuffer, "vkCmdDrawIndexed")) return;
    if (reject_inline_in_secondary_contents(commandBuffer, "vkCmdDrawIndexed"))
        return;
    if (!recording_render_pass(commandBuffer) &&
        !commandBuffer->active_dynamic_rendering &&
        !commandBuffer->inherited_dynamic_rendering) {
        ICD_ERROR("vkCmdDrawIndexed: no render pass or dynamic rendering is "
                  "active");
        return;
    }
    if (!commandBuffer->pipeline ||
        commandBuffer->pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("vkCmdDrawIndexed: no graphics pipeline is bound");
        return;
    }
    if (!check_pipeline_matches_target(
            commandBuffer, commandBuffer->pipeline, "vkCmdDrawIndexed"))
        return;
    if (instanceCount > kMaxInstanceCount) {
        ICD_ERROR("vkCmdDrawIndexed: instanceCount=%u exceeds the backend "
                  "limit of %u instances per draw",
                  instanceCount, kMaxInstanceCount);
        return;
    }
    if (instanceCount != 0 &&
        firstInstance > 0xFFFFFFFFu - (instanceCount - 1u)) {
        ICD_ERROR("vkCmdDrawIndexed: firstInstance=%u + instanceCount=%u "
                  "overflows the 32-bit instance index range",
                  firstInstance, instanceCount);
        return;
    }
    if (indexCount == 0 || instanceCount == 0) return;
    VkBuffer_T* ib = commandBuffer->index_buffer;
    uint32_t element = 0;
    if (!ib || !is_obj(&ib->h, ObjType::Buffer) || !ib->bound) {
        ICD_ERROR("vkCmdDrawIndexed: no index buffer is bound with "
                  "vkCmdBindIndexBuffer");
        return;
    }
    if (!index_element_bytes(commandBuffer->index_type, &element)) {
        ICD_ERROR("vkCmdDrawIndexed: index type %d is not supported "
                  "(UINT16/UINT32 only)",
                  static_cast<int>(commandBuffer->index_type));
        return;
    }
    if ((commandBuffer->index_offset % element) != 0) {
        ICD_ERROR("vkCmdDrawIndexed: index buffer offset is not aligned");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Draw;
    c.pipeline = commandBuffer->pipeline;
    capture_draw_target(commandBuffer, &c);
    c.sets = commandBuffer->bound_sets;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.vertex_buffers = commandBuffer->vertex_buffers;
    c.indexed = true;
    c.index_buffer = ib;
    c.index_offset = commandBuffer->index_offset;
    c.index_type = commandBuffer->index_type;
    c.index_count = indexCount;
    c.first_index = firstIndex;
    c.vertex_offset = vertexOffset;
    c.instance_count = instanceCount;
    c.first_instance = firstInstance;
    trace_span.arg(aurora::trace::Args().str(
        "kernel", commandBuffer->pipeline->kernel.name.c_str()));
    commandBuffer->cmds.push_back(std::move(c));
}

namespace {
// Shared record path for vkCmdDrawIndirect/vkCmdDrawIndexedIndirect and their
// bounded *Count forms.
void record_indirect_draw(VkCommandBuffer_T* cb, VkBuffer buffer,
                          VkDeviceSize offset, uint32_t draw_count,
                          uint32_t stride, bool indexed,
                          VkBuffer count_buffer, VkDeviceSize count_offset,
                          bool count_from_buffer, const char* what) {
    if (!check_recording(cb, what)) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!count_from_buffer && draw_count > kMaxDrawIndirectCount) {
        ICD_ERROR("%s: drawCount %u exceeds maxDrawIndirectCount %u", what,
                  draw_count, kMaxDrawIndirectCount);
        return;
    }
    if (count_from_buffer) {
        VkBuffer_T* count_buf = reinterpret_cast<VkBuffer_T*>(count_buffer);
        if (!validate_indirect_count_buffer(count_buf, count_offset, draw_count,
                                            what))
            return;
    }
    const uint64_t struct_bytes = indexed
                                      ? sizeof(VkDrawIndexedIndirectCommand)
                                      : sizeof(VkDrawIndirectCommand);
    if (!validate_indirect_struct_range(b, offset, draw_count, stride,
                                        struct_bytes, what))
        return;
    Cmd c;
    if (!prepare_indirect_draw(cb, what, &c)) return;
    c.indirect = true;
    c.indirect_count = count_from_buffer;
    c.indirect_buffer = b;
    c.indirect_offset = offset;
    c.indirect_stride = stride;
    c.indirect_draw_count = draw_count;
    if (count_from_buffer) {
        c.indirect_count_buffer = reinterpret_cast<VkBuffer_T*>(count_buffer);
        c.indirect_count_offset = count_offset;
    }
    if (indexed) {
        VkBuffer_T* ib = cb->index_buffer;
        uint32_t element = 0;
        if (!ib || !is_obj(&ib->h, ObjType::Buffer) || !ib->bound) {
            ICD_ERROR("%s: no index buffer is bound with vkCmdBindIndexBuffer",
                      what);
            return;
        }
        if (!index_element_bytes(cb->index_type, &element)) {
            ICD_ERROR("%s: index type %d is not supported (UINT16/UINT32 only)",
                      what, static_cast<int>(cb->index_type));
            return;
        }
        if ((cb->index_offset % element) != 0) {
            ICD_ERROR("%s: index buffer offset is not aligned", what);
            return;
        }
        c.indexed = true;
        c.index_buffer = ib;
        c.index_offset = cb->index_offset;
        c.index_type = cb->index_type;
    }
    cb->cmds.push_back(std::move(c));
}
}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("drawCount", drawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, drawCount, stride,
                         false, VK_NULL_HANDLE, 0, false, "vkCmdDrawIndirect");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexedIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("drawCount", drawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, drawCount, stride, true,
                         VK_NULL_HANDLE, 0, false,
                         "vkCmdDrawIndexedIndirect");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndirectCount",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("countBufferOffset", static_cast<int64_t>(countBufferOffset))
            .num("maxDrawCount", maxDrawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, maxDrawCount, stride,
                         false, countBuffer, countBufferOffset, true,
                         "vkCmdDrawIndirectCount");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexedIndirectCount",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("countBufferOffset", static_cast<int64_t>(countBufferOffset))
            .num("maxDrawCount", maxDrawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, maxDrawCount, stride,
                         true, countBuffer, countBufferOffset, true,
                         "vkCmdDrawIndexedIndirectCount");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCountKHR(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    vkCmdDrawIndirectCount(commandBuffer, buffer, offset, countBuffer,
                           countBufferOffset, maxDrawCount, stride);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    vkCmdDrawIndexedIndirectCount(commandBuffer, buffer, offset, countBuffer,
                                  countBufferOffset, maxDrawCount, stride);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges) {
    if (!check_recording(commandBuffer, "vkCmdClearColorImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdClearColorImage")) return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !img->bound) {
        ICD_ERROR("vkCmdClearColorImage: image is not a bound VkImage");
        return;
    }
    if (image_array_layers(img) != 1) {
        ICD_ERROR("vkCmdClearColorImage: array images are not render targets "
                  "and cannot be cleared");
        return;
    }
    if (!is_color_attachment_format(img->info.format)) {
        ICD_ERROR("vkCmdClearColorImage: image format %d is not a ROP v2 "
                  "colour attachment format",
                  static_cast<int>(img->info.format));
        return;
    }
    if (!pColor || rangeCount == 0 || !pRanges) {
        ICD_ERROR("vkCmdClearColorImage: null colour or ranges");
        return;
    }
    if (imageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
        !is_supported_image_layout(imageLayout)) {
        ICD_ERROR("vkCmdClearColorImage: layout %d is not usable for clears",
                  static_cast<int>(imageLayout));
        return;
    }
    for (uint32_t i = 0; i < rangeCount; ++i) {
        const VkImageSubresourceRange& r = pRanges[i];
        if (r.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || r.baseMipLevel != 0 ||
            r.levelCount != 1 || r.baseArrayLayer != 0 || r.layerCount != 1) {
            ICD_ERROR("vkCmdClearColorImage: only the full colour subresource "
                      "is supported");
            return;
        }
        Cmd c;
        c.kind = Cmd::Kind::ClearColorImage;
        c.image = img;
        c.clear_color = *pColor;
        commandBuffer->cmds.push_back(std::move(c));
    }
    img->layout = imageLayout;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdClearDepthStencilImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil, uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges) {
    if (!check_recording(commandBuffer, "vkCmdClearDepthStencilImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdClearDepthStencilImage")) return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !img->bound) {
        ICD_ERROR("vkCmdClearDepthStencilImage: image is not a bound VkImage");
        return;
    }
    if (image_array_layers(img) != 1) {
        ICD_ERROR("vkCmdClearDepthStencilImage: array images are not render "
                  "targets and cannot be cleared");
        return;
    }
    if (!is_depth_image_format(img->info.format)) {
        ICD_ERROR("vkCmdClearDepthStencilImage: image format %d is not a "
                  "supported depth format (VK_FORMAT_D32_SFLOAT)",
                  static_cast<int>(img->info.format));
        return;
    }
    if (!pDepthStencil || rangeCount == 0 || !pRanges) {
        ICD_ERROR("vkCmdClearDepthStencilImage: null clear value or ranges");
        return;
    }
    if (!is_supported_depth_layout(imageLayout) ||
        imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
        ICD_ERROR("vkCmdClearDepthStencilImage: layout %d is not usable for "
                  "clears",
                  static_cast<int>(imageLayout));
        return;
    }
    for (uint32_t i = 0; i < rangeCount; ++i) {
        const VkImageSubresourceRange& r = pRanges[i];
        if (r.aspectMask != VK_IMAGE_ASPECT_DEPTH_BIT ||
            r.baseMipLevel != 0 || r.levelCount != 1 ||
            r.baseArrayLayer != 0 || r.layerCount != 1) {
            ICD_ERROR("vkCmdClearDepthStencilImage: only the full depth "
                      "subresource is supported");
            return;
        }
        Cmd c;
        c.kind = Cmd::Kind::ClearDepthStencilImage;
        c.image = img;
        c.depth_clear.depthStencil.depth = pDepthStencil->depth;
        c.depth_clear.depthStencil.stencil = pDepthStencil->stencil;
        commandBuffer->cmds.push_back(std::move(c));
    }
    img->layout = imageLayout;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkBuffer dstBuffer, uint32_t regionCount,
    const VkBufferImageCopy* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdCopyImageToBuffer")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyImageToBuffer")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyImageToBuffer: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions(pRegions, pRegions + regionCount);
    record_buffer_image_copy(
        commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
        reinterpret_cast<VkBuffer_T*>(dstBuffer), srcImageLayout, true,
        regions, "vkCmdCopyImageToBuffer");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkBufferImageCopy* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdCopyBufferToImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyBufferToImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyBufferToImage: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions(pRegions, pRegions + regionCount);
    record_buffer_image_copy(
        commandBuffer, reinterpret_cast<VkImage_T*>(dstImage),
        reinterpret_cast<VkBuffer_T*>(srcBuffer), dstImageLayout, false,
        regions, "vkCmdCopyBufferToImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageCopy* pRegions) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImage",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount));
    if (!check_recording(commandBuffer, "vkCmdCopyImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyImage: null or empty region list");
        return;
    }
    std::vector<ImageCopyRegion> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) {
        const VkImageCopy& r = pRegions[i];
        ImageCopyRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offset = r.srcOffset;
        out.dst_subresource = r.dstSubresource;
        out.dst_offset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_copy_image(commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
                      srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                      dstImageLayout, regions, "vkCmdCopyImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageBlit* pRegions, VkFilter filter) {
    aurora::trace::Span trace_span(
        "vkCmdBlitImage",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount)
            .num("filter", static_cast<int>(filter)));
    if (!check_recording(commandBuffer, "vkCmdBlitImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBlitImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdBlitImage: null or empty region list");
        return;
    }
    std::vector<ImageBlitRegion> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) {
        const VkImageBlit& r = pRegions[i];
        ImageBlitRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offsets[0] = r.srcOffsets[0];
        out.src_offsets[1] = r.srcOffsets[1];
        out.dst_subresource = r.dstSubresource;
        out.dst_offsets[0] = r.dstOffsets[0];
        out.dst_offsets[1] = r.dstOffsets[1];
        regions.push_back(out);
    }
    record_blit_image(commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
                      srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                      dstImageLayout, regions, filter, "vkCmdBlitImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageResolve* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdResolveImage")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdResolveImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdResolveImage: null or empty region list");
        return;
    }
    std::vector<VkImageResolve> regions(pRegions, pRegions + regionCount);
    record_resolve_image(commandBuffer,
                         reinterpret_cast<VkImage_T*>(srcImage),
                         srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                         dstImageLayout, regions, "vkCmdResolveImage");
}

// ---------------------------------------------------------------------------
// VK_KHR_copy_commands2 / Vulkan 1.3 copy command entry points
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2(
    VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBuffer2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyBufferInfo ? pCopyBufferInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyBuffer2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyBuffer2")) return;
    if (!pCopyBufferInfo ||
        pCopyBufferInfo->sType != VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2) {
        ICD_ERROR("vkCmdCopyBuffer2: null pCopyBufferInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyBufferInfo->pNext, "vkCmdCopyBuffer2"))
        return;
    if (pCopyBufferInfo->regionCount > 0 && !pCopyBufferInfo->pRegions) {
        ICD_ERROR("vkCmdCopyBuffer2: regionCount %u with a null pRegions",
                  pCopyBufferInfo->regionCount);
        return;
    }
    std::vector<VkBufferCopy> regions;
    regions.reserve(pCopyBufferInfo->regionCount);
    for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; ++i) {
        const VkBufferCopy2& r = pCopyBufferInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                       "vkCmdCopyBuffer2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdCopyBuffer2 region")) return;
        VkBufferCopy out{};
        out.srcOffset = r.srcOffset;
        out.dstOffset = r.dstOffset;
        out.size = r.size;
        regions.push_back(out);
    }
    record_buffer_copy(commandBuffer,
                       reinterpret_cast<VkBuffer_T*>(
                           pCopyBufferInfo->srcBuffer),
                       reinterpret_cast<VkBuffer_T*>(
                           pCopyBufferInfo->dstBuffer),
                       regions, "vkCmdCopyBuffer2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2(
    VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyImageInfo ? pCopyImageInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyImage2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyImage2")) return;
    if (!pCopyImageInfo ||
        pCopyImageInfo->sType != VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdCopyImage2: null pCopyImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyImageInfo->pNext, "vkCmdCopyImage2"))
        return;
    if (pCopyImageInfo->regionCount == 0 || !pCopyImageInfo->pRegions) {
        ICD_ERROR("vkCmdCopyImage2: null or empty region list");
        return;
    }
    std::vector<ImageCopyRegion> regions;
    regions.reserve(pCopyImageInfo->regionCount);
    for (uint32_t i = 0; i < pCopyImageInfo->regionCount; ++i) {
        const VkImageCopy2& r = pCopyImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_COPY_2,
                                       "vkCmdCopyImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdCopyImage2 region")) return;
        ImageCopyRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offset = r.srcOffset;
        out.dst_subresource = r.dstSubresource;
        out.dst_offset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_copy_image(
        commandBuffer, reinterpret_cast<VkImage_T*>(pCopyImageInfo->srcImage),
        pCopyImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pCopyImageInfo->dstImage),
        pCopyImageInfo->dstImageLayout, regions, "vkCmdCopyImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2(
    VkCommandBuffer commandBuffer,
    const VkCopyBufferToImageInfo2* pCopyBufferToImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBufferToImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyBufferToImageInfo
                     ? pCopyBufferToImageInfo->regionCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyBufferToImage2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyBufferToImage2")) return;
    if (!pCopyBufferToImageInfo ||
        pCopyBufferToImageInfo->sType !=
            VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdCopyBufferToImage2: null info or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyBufferToImageInfo->pNext,
                             "vkCmdCopyBufferToImage2"))
        return;
    if (pCopyBufferToImageInfo->regionCount == 0 ||
        !pCopyBufferToImageInfo->pRegions) {
        ICD_ERROR("vkCmdCopyBufferToImage2: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(pCopyBufferToImageInfo->regionCount);
    for (uint32_t i = 0; i < pCopyBufferToImageInfo->regionCount; ++i) {
        const VkBufferImageCopy2& r = pCopyBufferToImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                                       "vkCmdCopyBufferToImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext,
                                 "vkCmdCopyBufferToImage2 region"))
            return;
        VkBufferImageCopy out{};
        out.bufferOffset = r.bufferOffset;
        out.bufferRowLength = r.bufferRowLength;
        out.bufferImageHeight = r.bufferImageHeight;
        out.imageSubresource = r.imageSubresource;
        out.imageOffset = r.imageOffset;
        out.imageExtent = r.imageExtent;
        regions.push_back(out);
    }
    record_buffer_image_copy(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pCopyBufferToImageInfo->dstImage),
        reinterpret_cast<VkBuffer_T*>(pCopyBufferToImageInfo->srcBuffer),
        pCopyBufferToImageInfo->dstImageLayout, false, regions,
        "vkCmdCopyBufferToImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2(
    VkCommandBuffer commandBuffer,
    const VkCopyImageToBufferInfo2* pCopyImageToBufferInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImageToBuffer2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyImageToBufferInfo
                     ? pCopyImageToBufferInfo->regionCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyImageToBuffer2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyImageToBuffer2")) return;
    if (!pCopyImageToBufferInfo ||
        pCopyImageToBufferInfo->sType !=
            VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2) {
        ICD_ERROR("vkCmdCopyImageToBuffer2: null info or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyImageToBufferInfo->pNext,
                             "vkCmdCopyImageToBuffer2"))
        return;
    if (pCopyImageToBufferInfo->regionCount == 0 ||
        !pCopyImageToBufferInfo->pRegions) {
        ICD_ERROR("vkCmdCopyImageToBuffer2: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(pCopyImageToBufferInfo->regionCount);
    for (uint32_t i = 0; i < pCopyImageToBufferInfo->regionCount; ++i) {
        const VkBufferImageCopy2& r = pCopyImageToBufferInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                                       "vkCmdCopyImageToBuffer2", i))
            return;
        if (!validate_copy_pnext(r.pNext,
                                 "vkCmdCopyImageToBuffer2 region"))
            return;
        VkBufferImageCopy out{};
        out.bufferOffset = r.bufferOffset;
        out.bufferRowLength = r.bufferRowLength;
        out.bufferImageHeight = r.bufferImageHeight;
        out.imageSubresource = r.imageSubresource;
        out.imageOffset = r.imageOffset;
        out.imageExtent = r.imageExtent;
        regions.push_back(out);
    }
    record_buffer_image_copy(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pCopyImageToBufferInfo->srcImage),
        reinterpret_cast<VkBuffer_T*>(pCopyImageToBufferInfo->dstBuffer),
        pCopyImageToBufferInfo->srcImageLayout, true, regions,
        "vkCmdCopyImageToBuffer2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2(
    VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdBlitImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pBlitImageInfo ? pBlitImageInfo->regionCount : 0)
            .num("filter",
                 pBlitImageInfo ? static_cast<int>(pBlitImageInfo->filter)
                                : 0));
    if (!check_recording(commandBuffer, "vkCmdBlitImage2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBlitImage2")) return;
    if (!pBlitImageInfo ||
        pBlitImageInfo->sType != VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdBlitImage2: null pBlitImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pBlitImageInfo->pNext, "vkCmdBlitImage2")) return;
    if (pBlitImageInfo->regionCount == 0 || !pBlitImageInfo->pRegions) {
        ICD_ERROR("vkCmdBlitImage2: null or empty region list");
        return;
    }
    std::vector<ImageBlitRegion> regions;
    regions.reserve(pBlitImageInfo->regionCount);
    for (uint32_t i = 0; i < pBlitImageInfo->regionCount; ++i) {
        const VkImageBlit2& r = pBlitImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
                                       "vkCmdBlitImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdBlitImage2 region")) return;
        ImageBlitRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offsets[0] = r.srcOffsets[0];
        out.src_offsets[1] = r.srcOffsets[1];
        out.dst_subresource = r.dstSubresource;
        out.dst_offsets[0] = r.dstOffsets[0];
        out.dst_offsets[1] = r.dstOffsets[1];
        regions.push_back(out);
    }
    record_blit_image(
        commandBuffer, reinterpret_cast<VkImage_T*>(pBlitImageInfo->srcImage),
        pBlitImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pBlitImageInfo->dstImage),
        pBlitImageInfo->dstImageLayout, regions, pBlitImageInfo->filter,
        "vkCmdBlitImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2(
    VkCommandBuffer commandBuffer,
    const VkResolveImageInfo2* pResolveImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdResolveImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pResolveImageInfo ? pResolveImageInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdResolveImage2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdResolveImage2")) return;
    if (!pResolveImageInfo ||
        pResolveImageInfo->sType != VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdResolveImage2: null pResolveImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pResolveImageInfo->pNext, "vkCmdResolveImage2"))
        return;
    if (pResolveImageInfo->regionCount == 0 || !pResolveImageInfo->pRegions) {
        ICD_ERROR("vkCmdResolveImage2: null or empty region list");
        return;
    }
    std::vector<VkImageResolve> regions;
    regions.reserve(pResolveImageInfo->regionCount);
    for (uint32_t i = 0; i < pResolveImageInfo->regionCount; ++i) {
        const VkImageResolve2& r = pResolveImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
                                       "vkCmdResolveImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdResolveImage2 region")) return;
        VkImageResolve out{};
        out.srcSubresource = r.srcSubresource;
        out.srcOffset = r.srcOffset;
        out.dstSubresource = r.dstSubresource;
        out.dstOffset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_resolve_image(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pResolveImageInfo->srcImage),
        pResolveImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pResolveImageInfo->dstImage),
        pResolveImageInfo->dstImageLayout, regions, "vkCmdResolveImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2KHR(
    VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    vkCmdCopyBuffer2(commandBuffer, pCopyBufferInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2KHR(
    VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    vkCmdCopyImage2(commandBuffer, pCopyImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2KHR(
    VkCommandBuffer commandBuffer,
    const VkCopyBufferToImageInfo2* pCopyBufferToImageInfo) {
    vkCmdCopyBufferToImage2(commandBuffer, pCopyBufferToImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2KHR(
    VkCommandBuffer commandBuffer,
    const VkCopyImageToBufferInfo2* pCopyImageToBufferInfo) {
    vkCmdCopyImageToBuffer2(commandBuffer, pCopyImageToBufferInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2KHR(
    VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    vkCmdBlitImage2(commandBuffer, pBlitImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2KHR(
    VkCommandBuffer commandBuffer,
    const VkResolveImageInfo2* pResolveImageInfo) {
    vkCmdResolveImage2(commandBuffer, pResolveImageInfo);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers) {
    aurora::trace::Span trace_span(
        "vkCmdPipelineBarrier",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("memoryBarrierCount", memoryBarrierCount)
            .num("bufferMemoryBarrierCount", bufferMemoryBarrierCount)
            .num("imageMemoryBarrierCount", imageMemoryBarrierCount));
    if (!check_recording(commandBuffer, "vkCmdPipelineBarrier")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdPipelineBarrier")) return;
    (void)srcStageMask;
    (void)dstStageMask;
    (void)dependencyFlags;
    // Memory barriers are validated but a no-op to record: RefBackend
    // execution is synchronous and the submit-time fence orders all device
    // memory.  A real sequencer fence is still issued when the barrier
    // executes (see execute_command_buffer).
    if (memoryBarrierCount > 0 && !pMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier: null memory barrier array");
        return;
    }
    if (bufferMemoryBarrierCount > 0 && !pBufferMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier: null buffer barrier array");
        return;
    }
    if (imageMemoryBarrierCount > 0 && !pImageMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier: null image barrier array");
        return;
    }
    for (uint32_t i = 0; i < bufferMemoryBarrierCount; ++i) {
        const VkBufferMemoryBarrier& b = pBufferMemoryBarriers[i];
        VkBuffer_T* buf = reinterpret_cast<VkBuffer_T*>(b.buffer);
        if (!is_obj(&buf->h, ObjType::Buffer)) {
            ICD_ERROR("vkCmdPipelineBarrier: buffer barrier %u uses an "
                      "invalid buffer",
                      i);
            return;
        }
        if (b.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
            b.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED) {
            ICD_ERROR("vkCmdPipelineBarrier: queue family ownership transfers "
                      "are not supported");
            return;
        }
        const VkDeviceSize bsize = b.size == VK_WHOLE_SIZE
                                       ? buf->size - b.offset
                                       : b.size;
        if (b.offset > buf->size || bsize > buf->size - b.offset) {
            ICD_ERROR("vkCmdPipelineBarrier: buffer barrier %u is out of "
                      "range",
                      i);
            return;
        }
    }
    for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
        const VkImageMemoryBarrier& ib = pImageMemoryBarriers[i];
        VkImage_T* img = reinterpret_cast<VkImage_T*>(ib.image);
        if (!is_obj(&img->h, ObjType::Image)) {
            ICD_ERROR("vkCmdPipelineBarrier: image barrier %u uses an invalid "
                      "image",
                      i);
            return;
        }
        if (ib.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
            ib.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED) {
            ICD_ERROR("vkCmdPipelineBarrier: queue family ownership transfers "
                      "are not supported");
            return;
        }
        const bool depth_image = is_depth_image_format(img->info.format);
        const bool storage_only = is_storage_only_format(img->info.format);
        const bool layouts_ok = storage_only
            ? (is_storage_image_layout(ib.oldLayout) &&
               is_storage_image_layout(ib.newLayout))
            : (depth_image
                ? (is_supported_depth_layout(ib.oldLayout) &&
                   is_supported_depth_layout(ib.newLayout))
                : (is_supported_color_layout(ib.oldLayout) &&
                   is_supported_color_layout(ib.newLayout)));
        if (!layouts_ok) {
            ICD_ERROR("vkCmdPipelineBarrier: image layout transition %d -> %d "
                      "is outside the graphics subset",
                      static_cast<int>(ib.oldLayout),
                      static_cast<int>(ib.newLayout));
            return;
        }
        const VkImageSubresourceRange& r = ib.subresourceRange;
        const VkImageAspectFlags expected_aspect =
            depth_image ? VK_IMAGE_ASPECT_DEPTH_BIT
                        : VK_IMAGE_ASPECT_COLOR_BIT;
        const uint32_t bar_mips = img->info.mipLevels ? img->info.mipLevels : 1;
        const uint32_t bar_layers = image_array_layers(img);
        if (r.aspectMask != expected_aspect || r.baseMipLevel != 0 ||
            (r.levelCount != 1 && r.levelCount != bar_mips) ||
            r.baseArrayLayer != 0 ||
            (r.layerCount != 1 && r.layerCount != bar_layers)) {
            ICD_ERROR("vkCmdPipelineBarrier: image barriers need base mip 0, "
                      "1 or all %u mips, base layer 0 and 1 or all %u "
                      "layers",
                      bar_mips, bar_layers);
            return;
        }
        // Layout transitions are validated no-ops: every supported layout
        // addresses the same linear device memory, and the backend is
        // synchronous.
        img->layout = ib.newLayout;
    }
    Cmd c;
    c.kind = Cmd::Kind::Barrier;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    aurora::trace::Span trace_span(
        "vkCmdPipelineBarrier2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("memoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->memoryBarrierCount : 0)
            .num("bufferMemoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->bufferMemoryBarrierCount
                                : 0)
            .num("imageMemoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->imageMemoryBarrierCount
                                : 0));
    if (!check_recording(commandBuffer, "vkCmdPipelineBarrier2")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdPipelineBarrier2")) return;
    if (!pDependencyInfo) {
        ICD_ERROR("vkCmdPipelineBarrier2: null pDependencyInfo");
        return;
    }
    if (pDependencyInfo->memoryBarrierCount > 0 &&
        !pDependencyInfo->pMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier2: null memory barrier array");
        return;
    }
    if (pDependencyInfo->bufferMemoryBarrierCount > 0 &&
        !pDependencyInfo->pBufferMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier2: null buffer barrier array");
        return;
    }
    if (pDependencyInfo->imageMemoryBarrierCount > 0 &&
        !pDependencyInfo->pImageMemoryBarriers) {
        ICD_ERROR("vkCmdPipelineBarrier2: null image barrier array");
        return;
    }
    for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; ++i) {
        const VkBufferMemoryBarrier2& b =
            pDependencyInfo->pBufferMemoryBarriers[i];
        VkBuffer_T* buf = reinterpret_cast<VkBuffer_T*>(b.buffer);
        if (!is_obj(&buf->h, ObjType::Buffer)) {
            ICD_ERROR("vkCmdPipelineBarrier2: buffer barrier %u uses an "
                      "invalid buffer",
                      i);
            return;
        }
        if (b.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
            b.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED) {
            ICD_ERROR("vkCmdPipelineBarrier2: queue family ownership transfers "
                      "are not supported");
            return;
        }
        const VkDeviceSize bsize = b.size == VK_WHOLE_SIZE
                                       ? buf->size - b.offset
                                       : b.size;
        if (b.offset > buf->size || bsize > buf->size - b.offset) {
            ICD_ERROR("vkCmdPipelineBarrier2: buffer barrier %u is out of "
                      "range",
                      i);
            return;
        }
    }
    for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
        const VkImageMemoryBarrier2& ib =
            pDependencyInfo->pImageMemoryBarriers[i];
        VkImage_T* img = reinterpret_cast<VkImage_T*>(ib.image);
        if (!is_obj(&img->h, ObjType::Image)) {
            ICD_ERROR("vkCmdPipelineBarrier2: image barrier %u uses an invalid "
                      "image",
                      i);
            return;
        }
        if (ib.srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
            ib.dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED) {
            ICD_ERROR("vkCmdPipelineBarrier2: queue family ownership transfers "
                      "are not supported");
            return;
        }
        const bool depth_image = is_depth_image_format(img->info.format);
        const bool storage_only = is_storage_only_format(img->info.format);
        const bool layouts_ok = storage_only
            ? (is_storage_image_layout(ib.oldLayout) &&
               is_storage_image_layout(ib.newLayout))
            : (depth_image
                ? (is_supported_depth_layout(ib.oldLayout) &&
                   is_supported_depth_layout(ib.newLayout))
                : (is_supported_color_layout(ib.oldLayout) &&
                   is_supported_color_layout(ib.newLayout)));
        if (!layouts_ok) {
            ICD_ERROR("vkCmdPipelineBarrier2: image layout transition %d -> %d "
                      "is outside the graphics subset",
                      static_cast<int>(ib.oldLayout),
                      static_cast<int>(ib.newLayout));
            return;
        }
        const VkImageSubresourceRange& r = ib.subresourceRange;
        const VkImageAspectFlags expected_aspect =
            depth_image ? VK_IMAGE_ASPECT_DEPTH_BIT
                        : VK_IMAGE_ASPECT_COLOR_BIT;
        const uint32_t bar2_mips =
            img->info.mipLevels ? img->info.mipLevels : 1;
        const uint32_t bar2_layers = image_array_layers(img);
        if (r.aspectMask != expected_aspect || r.baseMipLevel != 0 ||
            (r.levelCount != 1 && r.levelCount != bar2_mips) ||
            r.baseArrayLayer != 0 ||
            (r.layerCount != 1 && r.layerCount != bar2_layers)) {
            ICD_ERROR("vkCmdPipelineBarrier2: image barriers need base mip 0, "
                      "1 or all %u mips, base layer 0 and 1 or all %u "
                      "layers",
                      bar2_mips, bar2_layers);
            return;
        }
        img->layout = ib.newLayout;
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
    aurora::trace::Span trace_span(
        "vkWaitForFences",
        aurora::trace::Args()
            .num("fenceCount", fenceCount)
            .boolean("waitAll", waitAll != VK_FALSE)
            .u64("timeout", timeout));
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
    if (waitAll ? all : any) {
        trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
        return VK_SUCCESS;
    }
    (void)timeout;
    ICD_WARN("vkWaitForFences: fences cannot become signaled (synchronous "
             "backend); returning VK_TIMEOUT");
    trace_span.arg(aurora::trace::Args().str("result", "VK_TIMEOUT"));
    return VK_TIMEOUT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pSemaphore)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkSemaphoreType type = VK_SEMAPHORE_TYPE_BINARY;
    uint64_t initial_value = 0;
    const VkSemaphoreTypeCreateInfo* type_info = nullptr;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (b->sType != VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO)
            continue;
        if (type_info) {
            ICD_ERROR("vkCreateSemaphore: duplicate "
                      "VkSemaphoreTypeCreateInfo in the pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        type_info = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(b);
    }
    if (type_info) {
        type = type_info->semaphoreType;
        initial_value = type_info->initialValue;
        if (type != VK_SEMAPHORE_TYPE_BINARY &&
            type != VK_SEMAPHORE_TYPE_TIMELINE) {
            ICD_ERROR("vkCreateSemaphore: unsupported semaphore type %d",
                      static_cast<int>(type));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (type == VK_SEMAPHORE_TYPE_BINARY && initial_value != 0) {
            ICD_ERROR("vkCreateSemaphore: a binary semaphore must have "
                      "initialValue 0, not %llu",
                      static_cast<unsigned long long>(initial_value));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (type == VK_SEMAPHORE_TYPE_TIMELINE && !d->timeline_semaphore) {
            ICD_ERROR("vkCreateSemaphore: a timeline semaphore requires the "
                      "timelineSemaphore feature to be enabled at device "
                      "creation");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    VkSemaphore_T* s = new_obj<VkSemaphore_T>();
    s->h.type = ObjType::Semaphore;
    s->device = d;
    s->type = type;
    s->value = initial_value;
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
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkGetSemaphoreCounterValue: only timeline semaphores have a "
                  "counter value");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::lock_guard<std::mutex> lock(s->mutex);
    *pValue = s->value;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    aurora::trace::Span trace_span(
        "vkWaitSemaphores",
        aurora::trace::Args()
            .num("semaphoreCount", pWaitInfo ? pWaitInfo->semaphoreCount : 0)
            .num("flags", pWaitInfo ? static_cast<int>(pWaitInfo->flags) : 0)
            .u64("timeout", timeout));
    if (!valid_device(device) || !pWaitInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (pWaitInfo->semaphoreCount == 0) {
        ICD_ERROR("vkWaitSemaphores: semaphoreCount must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pWaitInfo->pSemaphores || !pWaitInfo->pValues) {
        ICD_ERROR("vkWaitSemaphores: pSemaphores and pValues must be non-null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pWaitInfo->flags & ~VK_SEMAPHORE_WAIT_ANY_BIT) {
        ICD_ERROR("vkWaitSemaphores: unsupported flags 0x%x",
                  static_cast<unsigned>(pWaitInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::vector<VkSemaphore_T*> sems(pWaitInfo->semaphoreCount);
    for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
        VkSemaphore_T* s =
            reinterpret_cast<VkSemaphore_T*>(pWaitInfo->pSemaphores[i]);
        if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
            return VK_ERROR_INITIALIZATION_FAILED;
        if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
            ICD_ERROR("vkWaitSemaphores: only timeline semaphores can be "
                      "waited on");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        sems[i] = s;
    }
    auto satisfied = [&]() {
        bool all_ok = true, any_ok = false;
        for (uint32_t i = 0; i < sems.size(); ++i) {
            std::lock_guard<std::mutex> lock(sems[i]->mutex);
            if (sems[i]->value >= pWaitInfo->pValues[i])
                any_ok = true;
            else
                all_ok = false;
        }
        return (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) ? any_ok
                                                              : all_ok;
    };
    if (satisfied()) return VK_SUCCESS;
    if (timeout == 0) return VK_TIMEOUT;
    auto deadline = std::chrono::steady_clock::time_point::max();
    if (timeout != UINT64_MAX) {
        // steady_clock's duration is signed; clamp a very large u64 timeout
        // instead of overflowing the addition.
        constexpr uint64_t kMaxWaitNs =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
        const auto ns = std::chrono::nanoseconds(
            static_cast<int64_t>(std::min(timeout, kMaxWaitNs)));
        deadline = std::chrono::steady_clock::now() + ns;
    }
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        if (satisfied()) return VK_SUCCESS;
    }
    return satisfied() ? VK_SUCCESS : VK_TIMEOUT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice device, const VkSemaphoreSignalInfo* pSignalInfo) {
    aurora::trace::Span trace_span(
        "vkSignalSemaphore",
        aurora::trace::Args()
            .u64("semaphore",
                 pSignalInfo
                     ? reinterpret_cast<uintptr_t>(pSignalInfo->semaphore)
                     : 0)
            .u64("value", pSignalInfo ? pSignalInfo->value : 0));
    if (!valid_device(device) || !pSignalInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkSemaphore_T* s =
        reinterpret_cast<VkSemaphore_T*>(pSignalInfo->semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkSignalSemaphore: only timeline semaphores can be "
                  "signaled from the host");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        if (pSignalInfo->value <= s->value) {
            ICD_ERROR("vkSignalSemaphore: value %llu is not greater than the "
                      "current value %llu",
                      static_cast<unsigned long long>(pSignalInfo->value),
                      static_cast<unsigned long long>(s->value));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        s->value = pSignalInfo->value;
    }
    s->cv.notify_all();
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
// Query pools (timestamp)
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(
    VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pQueryPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO) {
        ICD_ERROR("vkCreateQueryPool: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->queryType != VK_QUERY_TYPE_TIMESTAMP &&
        pCreateInfo->queryType != VK_QUERY_TYPE_OCCLUSION) {
        ICD_ERROR("vkCreateQueryPool: query type %d is not implemented; only "
                  "VK_QUERY_TYPE_TIMESTAMP and VK_QUERY_TYPE_OCCLUSION are "
                  "bounded by implemented counters (pipeline-statistics "
                  "pools are rejected)",
                  static_cast<int>(pCreateInfo->queryType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->queryCount == 0) {
        ICD_ERROR("vkCreateQueryPool: queryCount must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pipelineStatistics != 0) {
        ICD_ERROR("vkCreateQueryPool: pipelineStatistics are not supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    const uint64_t bytes = static_cast<uint64_t>(pCreateInfo->queryCount) * 8ull;
    if (bytes > kHeapSize) {
        ICD_ERROR("vkCreateQueryPool: query pool is too large");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::string err;
    const uint64_t base = d->memory.allocate(static_cast<size_t>(bytes), 16,
                                             &err);
    if (!base) {
        ICD_ERROR("vkCreateQueryPool: %s", err.c_str());
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkQueryPool_T* q = new_obj<VkQueryPool_T>();
    q->h.type = ObjType::QueryPool;
    q->device = d;
    q->type = pCreateInfo->queryType;
    q->count = pCreateInfo->queryCount;
    q->base = base;
    q->available.assign(q->count, 0);
    *pQueryPool = reinterpret_cast<VkQueryPool>(q);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(
    VkDevice device, VkQueryPool queryPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !queryPool) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) return;
    if (q->device && q->base) {
        std::string err;
        q->device->memory.release(q->base, &err);
        q->base = 0;
    }
    free_obj(q);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkResetQueryPool(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount) {
    if (!valid_device(device)) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkResetQueryPool: invalid query pool");
        return;
    }
    if (firstQuery > q->count || queryCount > q->count - firstQuery) {
        ICD_ERROR("vkResetQueryPool: range [%u, %u) is outside the %u-query "
                  "pool",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    std::string err;
    std::vector<uint64_t> zero(queryCount, 0);
    if (queryCount &&
        !q->device->memory.write(q->base + static_cast<uint64_t>(firstQuery) * 8,
                                 zero.data(), zero.size() * sizeof(uint64_t),
                                 &err)) {
        ICD_ERROR("vkResetQueryPool: %s", err.c_str());
        return;
    }
    for (uint32_t i = 0; i < queryCount; ++i) q->available[firstQuery + i] = 0;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride,
    VkQueryResultFlags flags) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkGetQueryPoolResults: invalid query pool");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (firstQuery > q->count || queryCount > q->count - firstQuery) {
        ICD_ERROR("vkGetQueryPoolResults: range [%u, %u) is outside the "
                  "%u-query pool",
                  firstQuery, firstQuery + queryCount, q->count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (queryCount == 0) return VK_SUCCESS;
    if (!pData) return VK_ERROR_INITIALIZATION_FAILED;
    const bool with_availability =
        (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    const bool wide = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    const size_t value_bytes = wide ? 8u : 4u;
    const size_t elem_bytes = value_bytes + (with_availability ? 4u : 0u);
    if (stride < elem_bytes) {
        ICD_ERROR("vkGetQueryPoolResults: stride %llu is smaller than the "
                  "%zu-byte result element",
                  static_cast<unsigned long long>(stride), elem_bytes);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (queryCount > 0 &&
        dataSize < stride * (queryCount - 1) + elem_bytes) {
        ICD_ERROR("vkGetQueryPoolResults: dataSize %zu is too small for %u "
                  "queries at stride %llu",
                  dataSize, queryCount, static_cast<unsigned long long>(stride));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (flags & ~(VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                  VK_QUERY_RESULT_PARTIAL_BIT)) {
        ICD_ERROR("vkGetQueryPoolResults: unsupported flags 0x%x",
                  static_cast<unsigned>(flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    bool any_available = false;
    bool all_available = true;
    for (uint32_t i = 0; i < queryCount; ++i) {
        const uint32_t index = firstQuery + i;
        uint8_t* out = static_cast<uint8_t*>(pData) +
                       static_cast<size_t>(i) * static_cast<size_t>(stride);
        const bool avail = q->available[index] != 0;
        any_available = any_available || avail;
        all_available = all_available && avail;
        uint64_t value = 0;
        if (avail) {
            std::string err;
            if (!q->device->memory.read(q->base + static_cast<uint64_t>(index) * 8,
                                        &value, sizeof value, &err)) {
                ICD_ERROR("vkGetQueryPoolResults: %s", err.c_str());
                return VK_ERROR_DEVICE_LOST;
            }
        }
        if (wide) {
            std::memcpy(out, &value, 8);
        } else {
            const uint32_t lo = static_cast<uint32_t>(value);
            std::memcpy(out, &lo, 4);
        }
        if (with_availability) {
            const uint32_t a = avail ? 1u : 0u;
            std::memcpy(out + value_bytes, &a, 4);
        }
    }
    if (with_availability) {
        // The availability flag itself reports unwritten queries; the call
        // still succeeds, as required for this flag.
        if (!all_available && (flags & VK_QUERY_RESULT_WAIT_BIT))
            ICD_WARN("vkGetQueryPoolResults: WAIT_BIT on a query that is not "
                     "yet written; reporting availability 0 instead of "
                     "blocking forever");
        return VK_SUCCESS;
    }
    if (!all_available && !(flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
        if (flags & VK_QUERY_RESULT_WAIT_BIT) {
            // Submission is synchronous, so an unwritten query can only mean
            // the writer has not been submitted yet.  Report it instead of
            // blocking forever (the same policy as vkWaitForFences).
            ICD_WARN("vkGetQueryPoolResults: WAIT_BIT on a query that is not "
                     "yet written; returning VK_NOT_READY");
        }
        return VK_NOT_READY;
    }
    if (flags & VK_QUERY_RESULT_PARTIAL_BIT) {
        return any_available ? VK_SUCCESS : VK_NOT_READY;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount) {
    if (!check_recording(commandBuffer, "vkCmdResetQueryPool")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdResetQueryPool")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdResetQueryPool: invalid query pool");
        return;
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdResetQueryPool: a query pool cannot be reset inside a "
                  "render pass");
        return;
    }
    if (commandBuffer->active_query_pool == q) {
        ICD_ERROR("vkCmdResetQueryPool: a query pool cannot be reset while one "
                  "of its queries is active");
        return;
    }
    if (firstQuery > q->count || queryCount > q->count - firstQuery) {
        ICD_ERROR("vkCmdResetQueryPool: range [%u, %u) is outside the %u-query "
                  "pool",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::ResetQueryPool;
    c.query_pool = q;
    c.query_index = firstQuery;
    c.query_count = queryCount;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(
    VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage,
    VkQueryPool queryPool, uint32_t query) {
    aurora::trace::Span trace_span(
        "vkCmdWriteTimestamp",
        aurora::trace::Args()
            .num("stage", static_cast<int>(pipelineStage))
            .u64("queryPool", reinterpret_cast<uintptr_t>(queryPool))
            .num("query", query));
    if (!check_recording(commandBuffer, "vkCmdWriteTimestamp")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdWriteTimestamp")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdWriteTimestamp: invalid query pool");
        return;
    }
    if (q->type != VK_QUERY_TYPE_TIMESTAMP) {
        ICD_ERROR("vkCmdWriteTimestamp: only timestamp query pools are "
                  "supported");
        return;
    }
    if (query >= q->count) {
        ICD_ERROR("vkCmdWriteTimestamp: query %u is outside the %u-query pool",
                  query, q->count);
        return;
    }
    if (pipelineStage != VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_ALL_COMMANDS_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_VERTEX_SHADER_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT &&
        pipelineStage != VK_PIPELINE_STAGE_TRANSFER_BIT) {
        ICD_ERROR("vkCmdWriteTimestamp: stage 0x%x is not a supported "
                  "timestamp stage",
                  static_cast<unsigned>(pipelineStage));
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::WriteTimestamp;
    c.query_pool = q;
    c.query_index = query;
    c.query_count = 1;
    c.timestamp_stage = pipelineStage;
    commandBuffer->cmds.push_back(std::move(c));
}

// G6.9b occlusion queries. Only occlusion pools can be begun/ended; timestamp
// pools use vkCmdWriteTimestamp and pipeline-statistics pools remain rejected
// at creation. Begin/end may be recorded inside a render pass/dynamic
// rendering or outside, but a query cannot span that boundary, be nested, or
// overlap another active query.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query,
    VkQueryControlFlags flags) {
    if (!check_recording(commandBuffer, "vkCmdBeginQuery")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginQuery")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdBeginQuery: invalid query pool");
        return;
    }
    if (q->type != VK_QUERY_TYPE_OCCLUSION) {
        ICD_ERROR("vkCmdBeginQuery: query type %d is not an occlusion pool "
                  "(timestamp queries use vkCmdWriteTimestamp; pipeline "
                  "statistics are rejected)",
                  static_cast<int>(q->type));
        return;
    }
    if (query >= q->count) {
        ICD_ERROR("vkCmdBeginQuery: query %u is outside the %u-query pool",
                  query, q->count);
        return;
    }
    if (flags & ~VK_QUERY_CONTROL_PRECISE_BIT) {
        ICD_ERROR("vkCmdBeginQuery: unsupported control flags 0x%x",
                  static_cast<unsigned>(flags));
        return;
    }
    if (commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdBeginQuery: nested or overlapping query begin "
                  "(query %u is still active)",
                  commandBuffer->active_query_index);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::BeginQuery;
    c.query_pool = q;
    c.query_index = query;
    c.query_flags = flags;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_query_pool = q;
    commandBuffer->active_query_index = query;
    commandBuffer->active_query_flags = flags;
    commandBuffer->active_query_scope =
        commandBuffer->active_render_pass
            ? 1
            : (commandBuffer->active_dynamic_rendering ? 2 : 0);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdEndQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query) {
    if (!check_recording(commandBuffer, "vkCmdEndQuery")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndQuery")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdEndQuery: invalid query pool");
        return;
    }
    if (q->type != VK_QUERY_TYPE_OCCLUSION) {
        ICD_ERROR("vkCmdEndQuery: query type %d is not an occlusion pool",
                  static_cast<int>(q->type));
        return;
    }
    if (query >= q->count) {
        ICD_ERROR("vkCmdEndQuery: query %u is outside the %u-query pool",
                  query, q->count);
        return;
    }
    if (!commandBuffer->active_query_pool) {
        ICD_ERROR("vkCmdEndQuery: no query is active (query %u has no matching "
                  "vkCmdBeginQuery)",
                  query);
        return;
    }
    if (commandBuffer->active_query_pool != q ||
        commandBuffer->active_query_index != query) {
        ICD_ERROR("vkCmdEndQuery: query %u does not match the active query %u "
                  "from %s",
                  query, commandBuffer->active_query_index,
                  commandBuffer->active_query_pool == q ? "the same pool"
                                                        : "another pool");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndQuery;
    c.query_pool = q;
    c.query_index = query;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_query_pool = nullptr;
    commandBuffer->active_query_index = 0;
    commandBuffer->active_query_flags = 0;
    commandBuffer->active_query_scope = 0;
}

// G6.9c conditional rendering. VK_EXT_conditional_rendering reads a 32-bit
// predicate from the bound buffer at offset; nonzero runs (zero skips) and the
// inverted bit flips the decision. The condition must not be nested, must be
// paired with vkCmdEndConditionalRenderingEXT, and may not span a render-pass
// or dynamic-rendering boundary. Secondary command buffers stay unsupported
// (inheritedConditionalRendering is false).
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer commandBuffer,
    const VkConditionalRenderingBeginInfoEXT* pConditionalRenderingBegin) {
    if (!check_recording(commandBuffer, "vkCmdBeginConditionalRenderingEXT"))
        return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginConditionalRenderingEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (!dev || !dev->conditional_rendering) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: requires the "
                  "VK_EXT_conditional_rendering extension and "
                  "conditionalRendering feature to be enabled at device "
                  "creation");
        return;
    }
    if (!pConditionalRenderingBegin ||
        pConditionalRenderingBegin->sType !=
            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: bad or null "
                  "pConditionalRenderingBegin");
        return;
    }
    if (cb->active_conditional) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: nested conditional "
                  "rendering is not allowed");
        return;
    }
    VkBuffer_T* b =
        reinterpret_cast<VkBuffer_T*>(pConditionalRenderingBegin->buffer);
    if (!is_obj(&b->h, ObjType::Buffer) || b->device != dev) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: invalid predicate "
                  "buffer");
        return;
    }
    if (!b->bound || !b->device_address) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate buffer is not "
                  "bound to device memory");
        return;
    }
    const VkDeviceSize off = pConditionalRenderingBegin->offset;
    if (off % 4 != 0) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate offset %llu "
                  "must be 4-byte aligned",
                  static_cast<unsigned long long>(off));
        return;
    }
    if (off > b->size || sizeof(uint32_t) > b->size - off) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate range "
                  "[%llu, +4) is outside the %llu-byte buffer",
                  static_cast<unsigned long long>(off),
                  static_cast<unsigned long long>(b->size));
        return;
    }
    const VkConditionalRenderingFlagsEXT flags =
        pConditionalRenderingBegin->flags;
    if (flags & ~VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: unsupported flags 0x%x "
                  "(only the inverted bit is implemented)",
                  static_cast<unsigned>(flags));
        return;
    }
    aurora::trace::Span trace_span(
        "vkCmdBeginConditionalRenderingEXT",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(b))
            .u64("offset", off)
            .num("inverted",
                 (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) ? 1 : 0));
    Cmd c;
    c.kind = Cmd::Kind::BeginConditionalRendering;
    c.cond_buffer = b;
    c.cond_offset = off;
    c.cond_inverted =
        (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
    cb->cmds.push_back(std::move(c));
    cb->active_conditional = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndConditionalRenderingEXT"))
        return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndConditionalRenderingEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device || !cb->device->conditional_rendering) {
        ICD_ERROR("vkCmdEndConditionalRenderingEXT: requires the "
                  "VK_EXT_conditional_rendering extension and "
                  "conditionalRendering feature to be enabled at device "
                  "creation");
        return;
    }
    if (!cb->active_conditional) {
        ICD_ERROR("vkCmdEndConditionalRenderingEXT: no conditional rendering "
                  "is active");
        return;
    }
    aurora::trace::Span trace_span(
        "vkCmdEndConditionalRenderingEXT", aurora::trace::Args());
    Cmd c;
    c.kind = Cmd::Kind::EndConditionalRendering;
    cb->cmds.push_back(std::move(c));
    cb->active_conditional = false;
}

// Copy query pool results into a device buffer. The conditional-rendering
// end-to-end test uses this to feed a previous occlusion-query result to
// vkCmdBeginConditionalRenderingEXT without a host round trip.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyQueryPoolResults(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool,
    uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer,
    VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!check_recording(commandBuffer, "vkCmdCopyQueryPoolResults")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdCopyQueryPoolResults")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool) || q->device != dev) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: invalid query pool");
        return;
    }
    if (firstQuery > q->count || queryCount > q->count - firstQuery) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: range [%u, %u) is outside the "
                  "%u-query pool",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer) || dst->device != dev) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: invalid destination buffer");
        return;
    }
    if (!dst->bound) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: destination buffer is not bound "
                  "to device memory");
        return;
    }
    if (flags & ~(VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                  VK_QUERY_RESULT_PARTIAL_BIT)) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: unsupported flags 0x%x",
                  static_cast<unsigned>(flags));
        return;
    }
    const bool wide = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    const bool with_avail =
        (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    const uint64_t value_bytes = wide ? 8u : 4u;
    const uint64_t elem_bytes = value_bytes + (with_avail ? 4u : 0u);
    if (queryCount > 0 && stride < elem_bytes) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: stride %llu is smaller than the "
                  "%llu-byte result element",
                  static_cast<unsigned long long>(stride),
                  static_cast<unsigned long long>(elem_bytes));
        return;
    }
    if (dstOffset % 4 != 0) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: destination offset %llu must be "
                  "4-byte aligned",
                  static_cast<unsigned long long>(dstOffset));
        return;
    }
    if (queryCount > 0) {
        const uint64_t bytes =
            stride * static_cast<uint64_t>(queryCount - 1) + elem_bytes;
        if (dstOffset > dst->size || bytes > dst->size - dstOffset) {
            ICD_ERROR("vkCmdCopyQueryPoolResults: destination range "
                      "[%llu, +%llu) is outside the %llu-byte buffer",
                      static_cast<unsigned long long>(dstOffset),
                      static_cast<unsigned long long>(bytes),
                      static_cast<unsigned long long>(dst->size));
            return;
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::CopyQueryPoolResults;
    c.query_pool = q;
    c.query_index = firstQuery;
    c.query_count = queryCount;
    c.query_dst = dst;
    c.query_dst_offset = dstOffset;
    c.query_stride = stride;
    c.query_result_flags = flags;
    cb->cmds.push_back(std::move(c));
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
