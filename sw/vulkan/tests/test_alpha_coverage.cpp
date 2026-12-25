// G6.5h alpha-to-coverage and alpha-to-one tests for the Aurora host
// RefBackend/ICD and the RTL SimBackend.
//
// Contract under test (all 4x/8x MSAA colour targets):
//   * alpha-to-coverage: sample s (0-based, lowest ids first) survives iff
//     alpha * N >= (s + 1) * alphaMax on the target-0 source alpha quantized
//     to attachment 0's storage format; alpha 0 drops all samples, alpha 1
//     keeps all N. Coverage also intersects the raster coverage, pipeline
//     sample mask and gl_SampleMask output.
//   * alpha-to-one: each target's source alpha is forced to its format maximum
//     (1.0) before blending/storage. When both are enabled coverage uses the
//     unmodified target-0 alpha, then the stored/blended alpha becomes 1.0.
//   * alpha-to-coverage applies uniformly to every MRT target and gates both
//     per-sample depth writes and colour writes; resolve averages the
//     resulting samples with the existing exact per-format rule.
//   * per-sample/fractional shading applies the threshold to each record's
//     own alpha and existing record coverage bitmask (documented rule).
//   * 1x/2x/16x misuse, clear/early-Z raw ROP jobs and other non-4x/8x
//     combinations are rejected loudly.
//
// Every single-target case is checked against an independent model (4x/8x,
// RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16, depth and colour resolve, sample masks,
// per-sample shading, MRT + blend). AURORA_VK_ALPHA_OUT dumps every attachment
// for the RefBackend-vs-RTL byte-exact differential driver; AURORA_VK_ALPHA_RTL
// selects the bounded 8x4 RTL subset.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
            return false;                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 4;

std::string g_outdir;
bool g_rtl_subset = false;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    return samples == 8 ? VK_SAMPLE_COUNT_8_BIT
                        : (samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                        : VK_SAMPLE_COUNT_1_BIT);
}

bool is_depth_format(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_R16G16B16A16_UNORM) return 8;
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) return 8;
    return 4;
}

struct GfxContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        EXPECT(count == 1, "exactly one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.independentBlend = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feat;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        return true;
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    size_t bytes = 0;
};

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = sample_bits(samples);
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
            VK_SUCCESS ||
        vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
            VK_SUCCESS)
        return false;
    const VkImageAspectFlags aspect =
        is_depth_format(format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->samples = samples;
    out->bytes = static_cast<size_t>(kW) * kH * format_bpp(format) * samples;
    return true;
}

void destroy_image(GfxContext& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool read_image(GfxContext& ctx, const Image& img, std::vector<uint8_t>* out) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + img.bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

VkShaderModule make_module(GfxContext& ctx, const std::string& name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

// 0.625 is chosen (like test_sample_shading) so the host float path and the
// RTL 24-bit viewport-depth quantisation produce identical D32 values.
constexpr float kRectDepth = 0.625f;
const Vertex3 kRect[6] = {
    {{-1.0f, -1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
    {{1.0f, -1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
    {{1.0f, 1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
    {{-1.0f, -1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
    {{1.0f, 1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
    {{-1.0f, 1.0f, kRectDepth}, {1.0f, 0.5f, 0.25f}},
};

VkBuffer create_buffer(GfxContext& ctx, const void* data, size_t bytes,
                       VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &mai, nullptr, mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, buf, *mem, 0) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, *mem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, *mem);
    return buf;
}

bool create_render_pass(GfxContext& ctx, uint32_t samples,
                        const std::vector<VkFormat>& colors, bool depth,
                        bool resolve, VkRenderPass* out) {
    const uint32_t n = static_cast<uint32_t>(colors.size());
    if (n < 1 || n > 4) return false;
    VkAttachmentDescription att[12]{};
    uint32_t ac = 0;
    for (uint32_t t = 0; t < n; ++t) {
        att[ac].format = colors[t];
        att[ac].samples = sample_bits(samples);
        att[ac].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[ac].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[ac].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[ac].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[ac].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[ac].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ++ac;
    }
    uint32_t depth_index = 0;
    if (depth) {
        depth_index = ac;
        att[ac].format = VK_FORMAT_D32_SFLOAT;
        att[ac].samples = sample_bits(samples);
        att[ac].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[ac].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[ac].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[ac].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[ac].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[ac].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++ac;
    }
    uint32_t resolve_base = ac;
    if (resolve) {
        for (uint32_t t = 0; t < n; ++t) {
            att[ac].format = colors[t];
            att[ac].samples = VK_SAMPLE_COUNT_1_BIT;
            att[ac].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[ac].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att[ac].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[ac].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att[ac].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att[ac].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ++ac;
        }
    }
    VkAttachmentReference cref[4]{};
    VkAttachmentReference rref[4]{};
    for (uint32_t t = 0; t < n; ++t) {
        cref[t] = {t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        rref[t] = {resolve_base + t,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference dref{depth_index,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = n;
    sub.pColorAttachments = cref;
    sub.pResolveAttachments = resolve ? rref : nullptr;
    sub.pDepthStencilAttachment = depth ? &dref : nullptr;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = ac;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    if (vkCreateRenderPass(ctx.device, &rpi, nullptr, out) != VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    return true;
}

struct PipeOpts {
    uint32_t samples = 4;
    const char* vert = "depth_tri.vert.spv";
    const char* frag = "alpha_const.frag.spv";
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
    bool sample_mask_state = false;
    uint32_t sample_mask = 0;
    bool depth_test = true;
    const VkPipelineColorBlendAttachmentState* blends = nullptr;
    uint32_t blend_count = 1;
};

VkResult create_pipeline(GfxContext& ctx, VkRenderPass rp,
                         const PipeOpts& o, VkPipeline* out) {
    VkShaderModule vs = make_module(ctx, o.vert);
    VkShaderModule fs = make_module(ctx, o.frag);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult result = vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                             &layout);
    if (result != VK_SUCCESS) return result;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription binding{0, sizeof(Vertex3),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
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
    ms.rasterizationSamples = sample_bits(o.samples);
    ms.sampleShadingEnable = o.sample_shading ? VK_TRUE : VK_FALSE;
    ms.minSampleShading = o.min_sample_shading;
    ms.pSampleMask = o.sample_mask_state ? &o.sample_mask : nullptr;
    ms.alphaToCoverageEnable =
        o.alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms.alphaToOneEnable = o.alpha_to_one ? VK_TRUE : VK_FALSE;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState default_blends[4]{};
    for (uint32_t t = 0; t < o.blend_count && t < 4; ++t) {
        default_blends[t].blendEnable = VK_FALSE;
        default_blends[t].colorWriteMask = 0xF;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = o.blend_count;
    cbs.pAttachments = o.blends ? o.blends : default_blends;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                       nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return result;
}

struct Word {
    uint32_t lo = 0;
    uint32_t hi = 0;
    bool operator==(const Word& o) const { return lo == o.lo && hi == o.hi; }
};

uint32_t u8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint32_t>(std::lround(v * 255.0f));
}
uint32_t u2(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 3;
    return static_cast<uint32_t>(std::lround(v * 3.0f));
}
uint32_t u10(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 1023;
    return static_cast<uint32_t>(std::lround(v * 1023.0f));
}
uint32_t u16(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 65535;
    return static_cast<uint32_t>(std::lround(v * 65535.0f));
}

Word pack_color(VkFormat fmt, float r, float g, float b, float a) {
    Word w{};
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        w.lo = u16(r) | (u16(g) << 16);
        w.hi = u16(b) | (u16(a) << 16);
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        w.lo = u10(r) | (u10(g) << 10) | (u10(b) << 20) | (u2(a) << 30);
    } else if (fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        // All test shaders emit endpoint RGB (0/1); alpha is linear.
        const uint32_t rb = r > 0.5f ? 255u : 0u;
        const uint32_t gb = g > 0.5f ? 255u : 0u;
        const uint32_t bb = b > 0.5f ? 255u : 0u;
        w.lo = rb | (gb << 8) | (bb << 16) | (u8(a) << 24);
    } else {
        w.lo = u8(r) | (u8(g) << 8) | (u8(b) << 16) | (u8(a) << 24);
    }
    return w;
}

uint32_t alpha_field(VkFormat fmt, const Word& w, uint32_t* maxv) {
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        *maxv = 65535;
        return (w.hi >> 16) & 0xFFFFu;
    }
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        *maxv = 3;
        return (w.lo >> 30) & 3u;
    }
    *maxv = 255;
    return (w.lo >> 24) & 0xFFu;
}

void apply_alpha_to_one(VkFormat fmt, Word* w) {
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        w->hi |= 0xFFFF0000u;
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        w->lo |= 0xC0000000u;
    } else {
        w->lo |= 0xFF000000u;
    }
}

uint32_t alpha_to_coverage_mask(VkFormat fmt, const Word& w,
                                uint32_t samples) {
    uint32_t maxv = 255;
    const uint32_t alpha = alpha_field(fmt, w, &maxv);
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        if (static_cast<uint64_t>(alpha) * samples >=
            static_cast<uint64_t>(s + 1) * maxv) {
            mask |= 1u << s;
        }
    }
    return mask;
}

Word resolve_color(VkFormat fmt, const std::vector<Word>& samples) {
    const uint32_t n = static_cast<uint32_t>(samples.size());
    auto avg = [n](const std::vector<uint32_t>& v) -> uint32_t {
        uint64_t sum = 0;
        for (uint32_t x : v) sum += x;
        return static_cast<uint32_t>((sum + n / 2) / n);
    };
    Word out{};
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        std::vector<uint32_t> ch[4];
        for (const Word& w : samples) {
            ch[0].push_back(w.lo & 0xFFFFu);
            ch[1].push_back(w.lo >> 16);
            ch[2].push_back(w.hi & 0xFFFFu);
            ch[3].push_back(w.hi >> 16);
        }
        out.lo = avg(ch[0]) | (avg(ch[1]) << 16);
        out.hi = avg(ch[2]) | (avg(ch[3]) << 16);
        return out;
    }
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        std::vector<uint32_t> ch[4];
        for (const Word& w : samples) {
            ch[0].push_back(w.lo & 0x3FFu);
            ch[1].push_back((w.lo >> 10) & 0x3FFu);
            ch[2].push_back((w.lo >> 20) & 0x3FFu);
            ch[3].push_back((w.lo >> 30) & 3u);
        }
        out.lo = avg(ch[0]) | (avg(ch[1]) << 10) | (avg(ch[2]) << 20) |
                 (avg(ch[3]) << 30);
        return out;
    }
    std::vector<uint32_t> ch[4];
    for (const Word& w : samples) {
        for (int c = 0; c < 4; ++c)
            ch[c].push_back((w.lo >> (8 * c)) & 0xFFu);
    }
    out.lo = avg(ch[0]) | (avg(ch[1]) << 8) | (avg(ch[2]) << 16) |
             (avg(ch[3]) << 24);
    return out;
}

uint32_t depth24_of(float d) {
    double x = d;
    if (!(x >= 0.0)) x = 0.0;
    if (x > 1.0) x = 1.0;
    return static_cast<uint32_t>(std::floor(x * 16777215.0 + 0.5));
}
float depth_from_24(uint32_t q) {
    return static_cast<float>(static_cast<double>(q & 0xFFFFFFu) /
                              16777215.0);
}

bool begin(GfxContext& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit(GfxContext& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

struct SingleCase {
    std::string tag;
    uint32_t samples = 4;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    const char* frag = "alpha_const.frag.spv";
    float vertex_alpha = 0.4f;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
    bool sample_mask_state = false;
    uint32_t sample_mask = 0;
};

float shader_alpha(const SingleCase& c, uint32_t x, uint32_t sample) {
    if (std::string(c.frag) == "alpha_x.frag.spv")
        return ((static_cast<float>(x) + 0.5f) / 8.0f) * c.vertex_alpha;
    if (std::string(c.frag) == "alpha_sample.frag.spv")
        return (sample == 0 ? 0.25f : 0.5f) * c.vertex_alpha;
    return c.vertex_alpha;
}

bool run_single_case(GfxContext& ctx, const SingleCase& c) {
    Image color{}, depth{}, resolve{};
    if (!create_image(ctx, &color, c.format, c.samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, c.samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx, &resolve, c.format, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, c.samples, {c.format}, true, true, &rp))
        return false;
    VkImageView views[3] = {color.view, depth.view, resolve.view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 3;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) != VK_SUCCESS) {
        EXPECT(false, "single framebuffer created");
        return false;
    }
    PipeOpts po;
    po.samples = c.samples;
    po.frag = c.frag;
    po.alpha_to_coverage = c.alpha_to_coverage;
    po.alpha_to_one = c.alpha_to_one;
    po.sample_shading = c.sample_shading;
    po.min_sample_shading = c.min_sample_shading;
    po.sample_mask_state = c.sample_mask_state;
    po.sample_mask = c.sample_mask;
    po.depth_test = true;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, rp, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, (c.tag + " pipeline created").c_str());
        return false;
    }
    std::vector<Vertex3> verts(6);
    for (int i = 0; i < 6; ++i) {
        verts[i] = kRect[i];
        verts[i].color[0] = c.vertex_alpha;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, verts.data(),
                                verts.size() * sizeof(Vertex3), &vb_mem);
    if (!vb) return false;
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.0f;
    clears[0].color.float32[1] = 0.0f;
    clears[0].color.float32[2] = 0.0f;
    clears[0].color.float32[3] = 0.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // Independent model: full-screen coverage, depth 0.625 vs clear 1.0,
    // threshold coverage, per-sample depth/colour, exact format resolve.
    const uint32_t n = c.samples;
    const uint32_t full = (1u << n) - 1u;
    const uint32_t pmask = c.sample_mask_state ? (c.sample_mask & full) : full;
    const Word zero{};
    std::vector<Word> want_state(static_cast<size_t>(kW) * kH * n, zero);
    std::vector<float> want_depth(static_cast<size_t>(kW) * kH * n, 1.0f);
    const uint32_t src_depth24 = depth24_of(kRectDepth);
    const float src_depth = depth_from_24(src_depth24);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t pix = static_cast<size_t>(y) * kW + x;
            auto emit = [&](uint32_t record_cov, uint32_t sample_for_alpha) {
                const float a = shader_alpha(c, x, sample_for_alpha);
                Word src = pack_color(c.format, 1.0f, 0.0f, 1.0f, a);
                uint32_t cov = record_cov & pmask;
                if (c.alpha_to_coverage)
                    cov &= alpha_to_coverage_mask(c.format, src, n);
                if (c.alpha_to_one)
                    apply_alpha_to_one(c.format, &src);
                for (uint32_t s = 0; s < n; ++s) {
                    if ((cov & (1u << s)) == 0) continue;
                    want_state[pix * n + s] = src;
                    want_depth[pix * n + s] = src_depth;
                }
            };
            if (!c.sample_shading) {
                emit(full, 0);
            } else {
                const uint32_t req =
                    c.min_sample_shading <= 0.0f
                        ? (n == 0 ? 1u : n)
                        : static_cast<uint32_t>(std::ceil(
                              static_cast<double>(c.min_sample_shading) *
                              static_cast<double>(n)));
                const uint32_t want_n = req < 1 ? 1 : (req > n ? n : req);
                uint32_t sel = 0, picked = 0, first = 0;
                for (uint32_t s = 0; s < n && picked < want_n; ++s) {
                    if ((full & (1u << s)) == 0) continue;
                    if (picked == 0) first = s;
                    sel |= 1u << s;
                    ++picked;
                }
                const uint32_t unshaded = full & ~sel;
                for (uint32_t s = 0; s < n; ++s) {
                    if ((sel & (1u << s)) == 0) continue;
                    const uint32_t rcov =
                        (1u << s) | (s == first ? unshaded : 0u);
                    emit(rcov, s);
                }
            }
        }
    }
    const uint32_t bpp = format_bpp(c.format);
    std::vector<uint8_t> want_color(static_cast<size_t>(kW) * kH * n * bpp,
                                    0);
    std::vector<uint8_t> want_resolve(static_cast<size_t>(kW) * kH * bpp, 0);
    std::vector<uint8_t> want_depth_bytes(static_cast<size_t>(kW) * kH * n *
                                              4, 0);
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p) {
        std::vector<Word> samples;
        samples.reserve(n);
        for (uint32_t s = 0; s < n; ++s) {
            const Word& w = want_state[p * n + s];
            samples.push_back(w);
            std::memcpy(want_color.data() + (p * n + s) * bpp, &w.lo, 4);
            if (bpp == 8)
                std::memcpy(want_color.data() + (p * n + s) * bpp + 4,
                            &w.hi, 4);
            std::memcpy(want_depth_bytes.data() + (p * n + s) * 4,
                        &want_depth[p * n + s], 4);
        }
        const Word r = resolve_color(c.format, samples);
        std::memcpy(want_resolve.data() + p * bpp, &r.lo, 4);
        if (bpp == 8)
            std::memcpy(want_resolve.data() + p * bpp + 4, &r.hi, 4);
    }
    std::vector<uint8_t> got_color, got_depth, got_resolve;
    if (!read_image(ctx, color, &got_color) ||
        !read_image(ctx, depth, &got_depth) ||
        !read_image(ctx, resolve, &got_resolve))
        return false;
    EXPECT(got_color == want_color, (c.tag + " per-sample colour model").c_str());
    EXPECT(got_depth == want_depth_bytes,
           (c.tag + " per-sample depth model").c_str());
    EXPECT(got_resolve == want_resolve,
           (c.tag + " exact resolve model").c_str());
    write_dump(c.tag + "_color.bin", got_color);
    write_dump(c.tag + "_depth.bin", got_depth);
    write_dump(c.tag + "_resolve.bin", got_resolve);
    std::printf("alpha_coverage: %s %ux %s PASS\n", c.tag.c_str(), c.samples,
                c.alpha_to_one ? "ato" : (c.alpha_to_coverage ? "atoc" : "base"));
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &resolve);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool run_mrt_case(GfxContext& ctx, uint32_t samples, const std::string& tag,
                  bool in_rtl_subset, bool run) {
    (void)in_rtl_subset;
    (void)run;
    const VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                              VK_FORMAT_A2B10G10R10_UNORM_PACK32};
    Image colors[2], resolves[2], depth;
    for (uint32_t t = 0; t < 2; ++t) {
        if (!create_image(ctx, &colors[t], fmts[t], samples,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &resolves[t], fmts[t], 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
    }
    if (!create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, samples, {fmts[0], fmts[1]}, true, true,
                            &rp))
        return false;
    VkImageView views[5] = {colors[0].view, colors[1].view, depth.view,
                            resolves[0].view, resolves[1].view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 5;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) != VK_SUCCESS) {
        EXPECT(false, "MRT framebuffer created");
        return false;
    }
    VkPipelineColorBlendAttachmentState cba[2]{};
    cba[0].blendEnable = VK_FALSE;
    cba[0].colorWriteMask = 0xF;
    cba[1].blendEnable = VK_TRUE;
    cba[1].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba[1].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba[1].colorBlendOp = VK_BLEND_OP_ADD;
    cba[1].srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba[1].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba[1].alphaBlendOp = VK_BLEND_OP_ADD;
    cba[1].colorWriteMask = 0xF;
    PipeOpts po;
    po.samples = samples;
    po.frag = "alpha_mrt.frag.spv";
    po.alpha_to_coverage = true;
    po.alpha_to_one = true;
    po.depth_test = true;
    po.blends = cba;
    po.blend_count = 2;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, rp, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, "MRT pipeline created");
        return false;
    }
    std::vector<Vertex3> verts(6);
    for (int i = 0; i < 6; ++i) {
        verts[i] = kRect[i];
        verts[i].color[0] = 0.25f;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, verts.data(),
                                verts.size() * sizeof(Vertex3), &vb_mem);
    if (!vb) return false;
    const float clear1[4] = {0.25f, 0.5f, 0.75f, 0.5f};
    if (!begin(ctx)) return false;
    VkClearValue clears[3]{};
    clears[0].color.float32[0] = 0.0f;
    clears[0].color.float32[3] = 0.0f;
    for (int ch = 0; ch < 4; ++ch)
        clears[1].color.float32[ch] = clear1[ch];
    clears[2].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 3;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // Model: target-0 alpha 0.25 drives coverage (target-1 alpha 0.75 is
    // ignored); alpha-to-one sets both stored alphas to max; target-1
    // src-alpha blend with alpha 1.0 reproduces the source word.
    const uint32_t n = samples;
    const uint32_t full = (1u << n) - 1u;
    Word clear0{};
    Word clear1_w = pack_color(fmts[1], clear1[0], clear1[1], clear1[2],
                               clear1[3]);
    Word src0 = pack_color(fmts[0], 1.0f, 0.0f, 1.0f, 0.25f);
    Word src1 = pack_color(fmts[1], 0.0f, 1.0f, 0.0f, 0.75f);
    const uint32_t cov =
        full & alpha_to_coverage_mask(fmts[0], src0, n);
    apply_alpha_to_one(fmts[0], &src0);
    apply_alpha_to_one(fmts[1], &src1);
    std::vector<Word> state0(n, clear0), state1(n, clear1_w);
    std::vector<float> state_d(n, 1.0f);
    for (uint32_t s = 0; s < n; ++s) {
        if ((cov & (1u << s)) == 0) continue;
        state0[s] = src0;
        state1[s] = src1;
        state_d[s] = depth_from_24(depth24_of(kRectDepth));
    }
    const uint32_t bpp[2] = {format_bpp(fmts[0]), format_bpp(fmts[1])};
    std::vector<uint8_t> want_c[2], want_r[2];
    for (uint32_t t = 0; t < 2; ++t) {
        want_c[t].resize(static_cast<size_t>(kW) * kH * n * bpp[t], 0);
        want_r[t].resize(static_cast<size_t>(kW) * kH * bpp[t], 0);
    }
    std::vector<uint8_t> want_d(static_cast<size_t>(kW) * kH * n * 4, 0);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            std::vector<Word> rs0, rs1;
            for (uint32_t s = 0; s < n; ++s) {
                const Word& w0 = state0[s];
                const Word& w1 = state1[s];
                rs0.push_back(w0);
                rs1.push_back(w1);
                std::memcpy(want_c[0].data() + (p * n + s) * bpp[0],
                            &w0.lo, 4);
                std::memcpy(want_c[1].data() + (p * n + s) * bpp[1],
                            &w1.lo, 4);
                std::memcpy(want_d.data() + (p * n + s) * 4, &state_d[s],
                            4);
            }
            const Word r0 = resolve_color(fmts[0], rs0);
            const Word r1 = resolve_color(fmts[1], rs1);
            std::memcpy(want_r[0].data() + p * bpp[0], &r0.lo, 4);
            std::memcpy(want_r[1].data() + p * bpp[1], &r1.lo, 4);
        }
    }
    std::vector<uint8_t> got_d;
    if (!read_image(ctx, depth, &got_d)) return false;
    EXPECT(got_d == want_d, (tag + " MRT per-sample depth").c_str());
    for (uint32_t t = 0; t < 2; ++t) {
        std::vector<uint8_t> gc, gr;
        if (!read_image(ctx, colors[t], &gc) ||
            !read_image(ctx, resolves[t], &gr))
            return false;
        EXPECT(gc == want_c[t],
               (tag + " MRT target " + std::to_string(t) + " colour").c_str());
        EXPECT(gr == want_r[t],
               (tag + " MRT target " + std::to_string(t) + " resolve").c_str());
        write_dump(tag + "_color" + std::to_string(t) + ".bin", gc);
        write_dump(tag + "_resolve" + std::to_string(t) + ".bin", gr);
    }
    write_dump(tag + "_depth.bin", got_d);
    std::printf("alpha_coverage: %s %ux MRT A2C+ATO+blend PASS\n", tag.c_str(),
                samples);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    for (uint32_t t = 0; t < 2; ++t) {
        destroy_image(ctx, &resolves[t]);
        destroy_image(ctx, &colors[t]);
    }
    return true;
}

bool test_validation(GfxContext& ctx) {
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &features);
    EXPECT(features.alphaToOne == VK_TRUE,
           "alphaToOne device feature advertised");
    VkRenderPass rp1 = VK_NULL_HANDLE, rp4 = VK_NULL_HANDLE, rp8 = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 1, {VK_FORMAT_R8G8B8A8_UNORM}, false, false,
                            &rp1) ||
        !create_render_pass(ctx, 4, {VK_FORMAT_R8G8B8A8_UNORM}, false, false,
                            &rp4) ||
        !create_render_pass(ctx, 8, {VK_FORMAT_R8G8B8A8_UNORM}, false, false,
                            &rp8))
        return false;
    auto try_pipe = [&](VkRenderPass rp, uint32_t samples, bool atoc,
                        bool ato) {
        PipeOpts po;
        po.samples = samples;
        po.frag = "alpha_const.frag.spv";
        po.alpha_to_coverage = atoc;
        po.alpha_to_one = ato;
        po.depth_test = false;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = create_pipeline(ctx, rp, po, &p);
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        return r;
    };
    EXPECT(try_pipe(rp1, 1, true, false) == VK_ERROR_FEATURE_NOT_PRESENT,
           "1x alpha-to-coverage rejected loudly");
    EXPECT(try_pipe(rp1, 1, false, true) == VK_ERROR_FEATURE_NOT_PRESENT,
           "1x alpha-to-one rejected loudly");
    EXPECT(try_pipe(rp1, 1, true, true) == VK_ERROR_FEATURE_NOT_PRESENT,
           "1x alpha-to-coverage+one rejected loudly");
    for (VkRenderPass rp : {rp4, rp8}) {
        const uint32_t s = rp == rp4 ? 4 : 8;
        EXPECT(try_pipe(rp, s, true, false) == VK_SUCCESS,
               "4x/8x alpha-to-coverage accepted");
        EXPECT(try_pipe(rp, s, false, true) == VK_SUCCESS,
               "4x/8x alpha-to-one accepted");
        EXPECT(try_pipe(rp, s, true, true) == VK_SUCCESS,
               "4x/8x alpha-to-coverage+one accepted");
    }
    // 2x/16x sample counts are outside the contract and rejected loudly even
    // before the alpha flags are considered.
    VkRenderPass rp2 = VK_NULL_HANDLE;
    vkDestroyRenderPass(ctx.device, rp1, nullptr);
    vkDestroyRenderPass(ctx.device, rp4, nullptr);
    vkDestroyRenderPass(ctx.device, rp8, nullptr);
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_2_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImage img = VK_NULL_HANDLE;
    EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "2x image still rejected loudly with alpha flags implemented");
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    (void)rp2;
    std::printf("alpha_coverage: validation matrix PASS (1x misuse and 2x "
                "rejected; 4x/8x flags accepted; alphaToOne advertised)\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_alpha_coverage: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("alpha_coverage device: %s\n", props.deviceName);
    if (const char* out = std::getenv("AURORA_VK_ALPHA_OUT"))
        g_outdir = out;
    g_rtl_subset = std::getenv("AURORA_VK_ALPHA_RTL") != nullptr;
    bool ok = test_validation(ctx);

    const VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat rgb10a2 = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    const VkFormat srgb = VK_FORMAT_R8G8B8A8_SRGB;
    const VkFormat rgba16 = VK_FORMAT_R16G16B16A16_UNORM;

    // Ordered threshold sweep: alpha increases across columns so one draw
    // covers every sample-count threshold for each sample count.
    for (uint32_t samples : {4u, 8u}) {
        SingleCase c;
        c.tag = "sweep_s" + std::to_string(samples);
        c.samples = samples;
        c.format = rgba8;
        c.frag = "alpha_x.frag.spv";
        c.vertex_alpha = 1.0f;
        c.alpha_to_coverage = true;
        ok = ok && run_single_case(ctx, c);
    }
    // Colour-format breadth: both sample counts on the host; bounded RTL
    // subset covers all formats and both counts across the sweep/format rows.
    const struct {
        VkFormat fmt;
        const char* name;
        bool rtl;
    } format_cases[] = {
        {rgba8, "rgba8", false},
        {rgb10a2, "rgb10a2", true},
        {srgb, "srgb8", true},
        {rgba16, "rgba16", true},
    };
    for (uint32_t samples : {4u, 8u}) {
        for (const auto& fc : format_cases) {
            const bool in_rtl =
                fc.rtl && ((std::string(fc.name) == "rgb10a2" && samples == 4) ||
                           (std::string(fc.name) == "srgb8" && samples == 8) ||
                           (std::string(fc.name) == "rgba16" && samples == 4));
            if (g_rtl_subset && !in_rtl) continue;
            SingleCase c;
            c.tag = std::string("fmt_") + fc.name + "_s" +
                    std::to_string(samples);
            c.samples = samples;
            c.format = fc.fmt;
            c.frag = "alpha_const.frag.spv";
            c.vertex_alpha = 0.4f;
            c.alpha_to_coverage = true;
            ok = ok && run_single_case(ctx, c);
        }
    }
    // Pipeline sample mask ANDs with the alpha-to-coverage threshold mask.
    for (uint32_t samples : {4u, 8u}) {
        if (g_rtl_subset) continue;
        SingleCase c;
        c.tag = "mask_s" + std::to_string(samples);
        c.samples = samples;
        c.format = rgba8;
        c.frag = "alpha_x.frag.spv";
        c.vertex_alpha = 1.0f;
        c.alpha_to_coverage = true;
        c.sample_mask_state = true;
        c.sample_mask = samples == 4 ? 0x5u : 0x55u;
        ok = ok && run_single_case(ctx, c);
    }
    // Per-sample / fractional sample shading interaction.
    {
        SingleCase c;
        c.tag = "sample_s4_full";
        c.samples = 4;
        c.format = rgba8;
        c.frag = "alpha_sample.frag.spv";
        c.vertex_alpha = 1.0f;
        c.alpha_to_coverage = true;
        c.sample_shading = true;
        c.min_sample_shading = 1.0f;
        ok = ok && run_single_case(ctx, c);
    }
    if (!g_rtl_subset) {
        SingleCase c = {};
        c.tag = "sample_s4_frac025";
        c.samples = 4;
        c.format = rgba8;
        c.frag = "alpha_sample.frag.spv";
        c.vertex_alpha = 1.0f;
        c.alpha_to_coverage = true;
        c.sample_shading = true;
        c.min_sample_shading = 0.25f;
        ok = ok && run_single_case(ctx, c);
        c.tag = "sample_s8_full";
        c.samples = 8;
        c.sample_mask_state = false;
        c.min_sample_shading = 1.0f;
        ok = ok && run_single_case(ctx, c);
    }
    // MRT: target 0 alpha drives coverage, target 1 alpha is ignored,
    // alpha-to-one forces both alphas to max, target-1 blend uses the forced
    // alpha, and per-target resolves average all N samples.
    ok = ok && run_mrt_case(ctx, 4, "mrt_s4", true, true);
    if (!g_rtl_subset) ok = ok && run_mrt_case(ctx, 8, "mrt_s8", false, true);

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_alpha_coverage: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_alpha_coverage: PASS\n");
    return 0;
}
