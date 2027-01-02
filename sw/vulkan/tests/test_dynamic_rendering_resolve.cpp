// G6.9f dynamic-rendering attachment breadth tests for the Aurora host
// RefBackend/ICD and the RTL SimBackend.
//
// Bounded 8x4 suite covering:
//   * dynamic-rendering colour resolve attachments (all-or-none, AVERAGE)
//     on 1..4 mixed-format MSAA targets with shared depth, blend, masks and
//     clear/load/store ops;
//   * combined D24S8/D32S8 dynamic depth/stencil attachments at 1x and
//     4x/8x with stencil clear/test/write and depth/stencil resolve modes
//     (depth SAMPLE_ZERO/AVERAGE/MIN/MAX, stencil SAMPLE_ZERO/MIN/MAX,
//     including depth-only/stencil-only resolves that preserve the other
//     aspect);
//   * dynamic colour resolve interacting with alpha-to-coverage/alpha-to-one
//     and per-sample shading, averaged-centroid interpolation (compared to
//     the equivalent render pass), and clear-only dynamic resolve;
//   * the loud negative validation matrix (partial/resolve-mode/format/
//     samples/extent/layout/usage/alias/mismatch cases and combined
//     depth/stencil pipeline mismatches), plus GENERAL-layout colour/depth/
//     stencil dynamic-rendering attachments.
//
// Every dump is written to AURORA_VK_DYNRES_OUT for the RefBackend-vs-RTL
// byte-exact differential driver.
#include <vulkan/vulkan.h>

#include <algorithm>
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
constexpr float kEdgeNdc = 0.125f;  // screen x = 4.5
constexpr float kRectDepth = 0.625f;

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

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    return samples == 8 ? VK_SAMPLE_COUNT_8_BIT
                        : (samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                        : VK_SAMPLE_COUNT_1_BIT);
}

bool is_depth_format(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D16_UNORM ||
           f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_S8_UINT;
}

uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_D16_UNORM) return 2;
    if (f == VK_FORMAT_S8_UINT) return 1;
    if (f == VK_FORMAT_R16G16B16A16_UNORM ||
        f == VK_FORMAT_D32_SFLOAT_S8_UINT)
        return 8;
    return 4;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    uint32_t width = kW;
    uint32_t height = kH;
    size_t bytes = 0;
};

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage,
                  uint32_t width = kW, uint32_t height = kH,
                  const VkImageStencilUsageCreateInfo* stencil_usage =
                      nullptr) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.pNext = stencil_usage;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {width, height, 1};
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
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {format == VK_FORMAT_S8_UINT
                               ? VK_IMAGE_ASPECT_STENCIL_BIT
                               : (is_depth_format(format)
                                      ? VK_IMAGE_ASPECT_DEPTH_BIT
                                      : VK_IMAGE_ASPECT_COLOR_BIT),
                           0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->samples = samples;
    out->width = width;
    out->height = height;
    out->bytes = static_cast<size_t>(width) * height * samples *
                 format_bpp(format);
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

void seed_image(GfxContext& ctx, Image& img, const std::vector<uint8_t>& pat) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    uint8_t* p = static_cast<uint8_t*>(mapped);
    for (size_t i = 0; i < img.bytes; ++i) p[i] = pat[i % pat.size()];
    vkUnmapMemory(ctx.device, img.memory);
}

std::string g_outdir;

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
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
struct Vertex4 {
    float pos[4];
    float attr[4];
};

const Vertex3 kFarRect[6] = {
    {{-1.0f, -1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, -1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, -1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, 1.0f, 0.875f}, {0.0f, 0.0f, 1.0f}},
};
const Vertex3 kNearRect[6] = {
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
};
const Vertex3 kFullRect[6] = {
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
};
const Vertex3 kAlphaRect[6] = {
    {{-1.0f, -1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, kRectDepth}, {1.0f, 0.0f, 0.0f}},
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

struct BlendSpec {
    bool blend = false;
    VkBlendFactor src = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst = VK_BLEND_FACTOR_ONE;
    VkBlendOp op = VK_BLEND_OP_ADD;
    VkColorComponentFlags mask = 0xF;
};

struct PipeOpts {
    uint32_t samples = 4;
    std::vector<VkFormat> color_formats{VK_FORMAT_R8G8B8A8_UNORM};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format = VK_FORMAT_UNDEFINED;
    std::string vert = "depth_tri.vert.spv";
    std::string frag = "triangle.frag.spv";
    bool vec4_vertex = false;
    bool depth_test = false;
    bool depth_write = false;
    VkCompareOp depth_cmp = VK_COMPARE_OP_LESS;
    bool stencil_enable = false;
    VkCompareOp stencil_cmp = VK_COMPARE_OP_ALWAYS;
    VkStencilOp stencil_pass = VK_STENCIL_OP_KEEP;
    uint8_t stencil_ref = 0;
    std::vector<BlendSpec> blends;
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
};

VkResult create_pipeline(GfxContext& ctx, VkRenderPass rp,
                         const PipeOpts& o, VkPipeline* out) {
    VkShaderModule vs = make_module(ctx, o.vert);
    VkShaderModule fs = make_module(ctx, o.frag);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) return r;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    const uint32_t stride =
        o.vec4_vertex ? sizeof(Vertex4) : sizeof(Vertex3);
    VkVertexInputBindingDescription bind{0, stride,
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs;
    if (o.vec4_vertex) {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
    } else {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12});
    }
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attrs.size());
    vis.pVertexAttributeDescriptions = attrs.data();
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
    ms.alphaToCoverageEnable = o.alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms.alphaToOneEnable = o.alpha_to_one ? VK_TRUE : VK_FALSE;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (size_t i = 0; i < o.color_formats.size() && i < 4; ++i) {
        const BlendSpec b = i < o.blends.size() ? o.blends[i] : BlendSpec{};
        cba[i].blendEnable = b.blend ? VK_TRUE : VK_FALSE;
        cba[i].srcColorBlendFactor = b.src;
        cba[i].dstColorBlendFactor = b.dst;
        cba[i].colorBlendOp = b.op;
        cba[i].srcAlphaBlendFactor = b.src;
        cba[i].dstAlphaBlendFactor = b.dst;
        cba[i].alphaBlendOp = b.op;
        cba[i].colorWriteMask = b.mask;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(o.color_formats.size());
    cbs.pAttachments = cba;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = o.depth_cmp;
    ds.stencilTestEnable = o.stencil_enable ? VK_TRUE : VK_FALSE;
    ds.front.compareOp = o.stencil_cmp;
    ds.front.passOp = o.stencil_pass;
    ds.front.failOp = VK_STENCIL_OP_KEEP;
    ds.front.depthFailOp = VK_STENCIL_OP_KEEP;
    ds.front.compareMask = 0xFF;
    ds.front.writeMask = 0xFF;
    ds.front.reference = o.stencil_ref;
    ds.back = ds.front;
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
    VkPipelineRenderingCreateInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    if (rp == VK_NULL_HANDLE) {
        ri.colorAttachmentCount = static_cast<uint32_t>(o.color_formats.size());
        ri.pColorAttachmentFormats = o.color_formats.data();
        ri.depthAttachmentFormat = o.depth_format;
        ri.stencilAttachmentFormat = o.stencil_format;
        ci.pNext = &ri;
        ci.renderPass = VK_NULL_HANDLE;
    } else {
        ci.renderPass = rp;
        ci.subpass = 0;
    }
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return r;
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

// ---------------------------------------------------------------------------
// Numeric/model helpers
// ---------------------------------------------------------------------------
struct Word {
    uint32_t lo = 0;
    uint32_t hi = 0;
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
        w.lo = (r > 0.5f ? 255u : 0u) | ((g > 0.5f ? 255u : 0u) << 8) |
               ((b > 0.5f ? 255u : 0u) << 16) | (u8(a) << 24);
    } else {
        w.lo = u8(r) | (u8(g) << 8) | (u8(b) << 16) | (u8(a) << 24);
    }
    return w;
}

Word additive_blend(VkFormat fmt, const Word& src, const Word& dst,
                    uint32_t mask) {
    Word out = dst;
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        uint32_t s[4] = {src.lo & 0xFFFFu, src.lo >> 16, src.hi & 0xFFFFu,
                         src.hi >> 16};
        uint32_t d[4] = {dst.lo & 0xFFFFu, dst.lo >> 16, dst.hi & 0xFFFFu,
                         dst.hi >> 16};
        uint32_t o[4] = {d[0], d[1], d[2], d[3]};
        for (int c = 0; c < 4; ++c)
            if ((mask >> c) & 1u)
                o[c] = std::min(65535u, s[c] + d[c]);
        out.lo = o[0] | (o[1] << 16);
        out.hi = o[2] | (o[3] << 16);
        return out;
    }
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        uint32_t s[4] = {src.lo & 0x3FFu, (src.lo >> 10) & 0x3FFu,
                         (src.lo >> 20) & 0x3FFu, (src.lo >> 30) & 3u};
        uint32_t d[4] = {dst.lo & 0x3FFu, (dst.lo >> 10) & 0x3FFu,
                         (dst.lo >> 20) & 0x3FFu, (dst.lo >> 30) & 3u};
        uint32_t o[4] = {d[0], d[1], d[2], d[3]};
        const uint32_t mx[4] = {1023, 1023, 1023, 3};
        for (int c = 0; c < 4; ++c)
            if ((mask >> c) & 1u)
                o[c] = std::min(mx[c], s[c] + d[c]);
        out.lo = o[0] | (o[1] << 10) | (o[2] << 20) | (o[3] << 30);
        return out;
    }
    if (fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        uint32_t o[4];
        for (int c = 0; c < 3; ++c) {
            const uint32_t s = (src.lo >> (8 * c)) & 0xFFu;
            const uint32_t d = (dst.lo >> (8 * c)) & 0xFFu;
            o[c] = ((mask >> c) & 1u) ? (s == 0 ? d : 255u) : d;
        }
        const uint32_t sa = (src.lo >> 24) & 0xFFu;
        const uint32_t da = (dst.lo >> 24) & 0xFFu;
        o[3] = ((mask >> 3) & 1u) ? std::min(255u, sa + da) : da;
        out.lo = o[0] | (o[1] << 8) | (o[2] << 16) | (o[3] << 24);
        return out;
    }
    uint32_t o[4];
    for (int c = 0; c < 4; ++c) {
        const uint32_t s = (src.lo >> (8 * c)) & 0xFFu;
        const uint32_t d = (dst.lo >> (8 * c)) & 0xFFu;
        o[c] = ((mask >> c) & 1u) ? std::min(255u, s + d) : d;
    }
    out.lo = o[0] | (o[1] << 8) | (o[2] << 16) | (o[3] << 24);
    return out;
}

Word resolve_colors(VkFormat fmt, const std::vector<Word>& samples) {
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
    for (const Word& w : samples)
        for (int c = 0; c < 4; ++c)
            ch[c].push_back((w.lo >> (8 * c)) & 0xFFu);
    out.lo = avg(ch[0]) | (avg(ch[1]) << 8) | (avg(ch[2]) << 16) |
             (avg(ch[3]) << 24);
    return out;
}

uint32_t alpha_field(VkFormat fmt, const Word& w, uint32_t* maxv) {
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        *maxv = 0xFFFFu;
        return w.hi >> 16;
    }
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        *maxv = 3u;
        return w.lo >> 30;
    }
    *maxv = 255u;
    return w.lo >> 24;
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
    uint32_t maxv = 0;
    const uint32_t a = alpha_field(fmt, w, &maxv);
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        if (static_cast<uint64_t>(a) * samples >=
            static_cast<uint64_t>(s + 1) * maxv)
            mask |= 1u << s;
    }
    return mask;
}

uint32_t depth24_of(float d) {
    double x = d;
    if (!(x >= 0.0)) x = 0.0;
    if (x > 1.0) x = 1.0;
    return static_cast<uint32_t>(std::floor(x * 16777215.0 + 0.5));
}
float depth24_to_float(uint32_t v) {
    return static_cast<float>(static_cast<double>(v & 0xFFFFFFu) /
                              16777215.0);
}
float depth32_to_float(uint32_t v) {
    return static_cast<float>(static_cast<double>(v) / 4294967295.0);
}
uint32_t depth24_to_32(uint32_t d24) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(d24 & 0xFFFFFFu) * 4294967295ull +
         0x7FFFFFull) / 0xFFFFFFull);
}
uint32_t depth16_of(float d) {
    double x = d;
    if (!(x >= 0.0)) x = 0.0;
    if (x > 1.0) x = 1.0;
    return static_cast<uint32_t>(std::floor(x * 65535.0 + 0.5));
}

bool sample_near(uint32_t samples, uint32_t s) {
    static const float xs4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
    static const float xs8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                                 0.1875f, 0.0625f, 0.6875f, 0.9375f};
    return (samples == 8 ? xs8[s] : xs4[s]) < 0.5f;
}

uint32_t near_count(uint32_t samples, uint32_t x) {
    if (x < 4) return samples;
    if (x > 4) return 0;
    uint32_t k = 0;
    for (uint32_t s = 0; s < samples; ++s)
        if (sample_near(samples, s)) ++k;
    return k;
}

// ---------------------------------------------------------------------------
// Dynamic colour resolve: mixed-format MRT + shared D32 + 4x/8x MSAA
// ---------------------------------------------------------------------------
bool run_mix_case(GfxContext& ctx, uint32_t samples) {
    const VkFormat fmts[4] = {VK_FORMAT_R16G16B16A16_UNORM,
                              VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                              VK_FORMAT_R8G8B8A8_SRGB,
                              VK_FORMAT_R8G8B8A8_UNORM};
    const VkColorComponentFlags masks[4] = {0x7, 0xB, 0xE, 0x3};
    const float clears[4][4] = {
        {0.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 1.0f, 1.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
    };
    Image colors[4], resolves[4], depth;
    for (uint32_t t = 0; t < 4; ++t) {
        if (!create_image(ctx, &colors[t], fmts[t], samples,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &resolves[t], fmts[t], 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
    }
    if (!create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;

    PipeOpts po;
    po.samples = samples;
    po.color_formats.assign(fmts, fmts + 4);
    po.depth_format = VK_FORMAT_D32_SFLOAT;
    po.frag = "mrt_depth.frag.spv";
    po.depth_test = true;
    po.depth_write = true;
    for (uint32_t t = 0; t < 4; ++t) {
        BlendSpec b;
        b.blend = true;
        b.src = VK_BLEND_FACTOR_ONE;
        b.dst = VK_BLEND_FACTOR_ONE;
        b.op = VK_BLEND_OP_ADD;
        b.mask = masks[t];
        po.blends.push_back(b);
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic mixed MRT resolve pipeline created");
        return false;
    }
    std::vector<Vertex3> verts(12);
    std::memcpy(verts.data(), kFarRect, sizeof(kFarRect));
    std::memcpy(verts.data() + 6, kNearRect, sizeof(kNearRect));
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, verts.data(),
                                verts.size() * sizeof(Vertex3), &vb_mem);
    if (!vb) return false;
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca[4]{};
    for (uint32_t t = 0; t < 4; ++t) {
        ca[t].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[t].imageView = colors[t].view;
        ca[t].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[t].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca[t].resolveImageView = resolves[t].view;
        ca[t].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[t].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca[t].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int c = 0; c < 4; ++c)
            ca[t].clearValue.color.float32[c] = clears[t][c];
    }
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 4;
    ri.pColorAttachments = ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 12, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> want_color[4], want_res[4], want_depth;
    for (uint32_t t = 0; t < 4; ++t) {
        want_color[t].resize(static_cast<size_t>(kW) * kH * samples *
                             format_bpp(fmts[t]));
        want_res[t].resize(static_cast<size_t>(kW) * kH *
                           format_bpp(fmts[t]));
    }
    want_depth.resize(static_cast<size_t>(kW) * kH * samples * 4);
    const Word src_far[4] = {
        pack_color(fmts[0], 0.0f, 0.0f, 1.0f, 1.0f),
        pack_color(fmts[1], 0.0f, 1.0f, 0.0f, 0.5f),
        pack_color(fmts[2], 1.0f, 0.0f, 0.0f, 0.75f),
        pack_color(fmts[3], 0.0f, 0.0f, 1.0f, 0.25f),
    };
    const Word src_near[4] = {
        pack_color(fmts[0], 0.0f, 1.0f, 0.0f, 1.0f),
        pack_color(fmts[1], 1.0f, 0.0f, 0.0f, 0.5f),
        pack_color(fmts[2], 0.0f, 0.0f, 1.0f, 0.75f),
        pack_color(fmts[3], 0.0f, 1.0f, 0.0f, 0.25f),
    };
    Word far_state[4], near_state[4], clear_word[4];
    for (uint32_t t = 0; t < 4; ++t) {
        clear_word[t] = pack_color(fmts[t], clears[t][0], clears[t][1],
                                   clears[t][2], clears[t][3]);
        far_state[t] = additive_blend(fmts[t], src_far[t], clear_word[t],
                                      masks[t]);
        near_state[t] = additive_blend(fmts[t], src_near[t], far_state[t],
                                       masks[t]);
    }
    const uint32_t q_near = depth24_of(0.625f);
    const uint32_t q_far = depth24_of(0.875f);
    const float d32_far = depth24_to_float(q_far);
    const float d32_near = depth24_to_float(q_near);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            std::vector<Word> per_target[4];
            for (uint32_t t = 0; t < 4; ++t)
                per_target[t].reserve(samples);
            for (uint32_t s = 0; s < samples; ++s) {
                const bool near_cov = (x < 4) ||
                    (x == 4 && sample_near(samples, s));
                const Word w[4] = {
                    near_cov ? near_state[0] : far_state[0],
                    near_cov ? near_state[1] : far_state[1],
                    near_cov ? near_state[2] : far_state[2],
                    near_cov ? near_state[3] : far_state[3]};
                const size_t pix = static_cast<size_t>(y) * kW + x;
                for (uint32_t t = 0; t < 4; ++t) {
                    per_target[t].push_back(w[t]);
                    const size_t bpp = format_bpp(fmts[t]);
                    uint8_t* dst = want_color[t].data() +
                                   (pix * samples + s) * bpp;
                    std::memcpy(dst, &w[t].lo, 4);
                    if (bpp == 8) std::memcpy(dst + 4, &w[t].hi, 4);
                }
                const float d = near_cov ? d32_near : d32_far;
                std::memcpy(want_depth.data() + (pix * samples + s) * 4,
                            &d, 4);
            }
            const size_t pix = static_cast<size_t>(y) * kW + x;
            for (uint32_t t = 0; t < 4; ++t) {
                const Word r = resolve_colors(fmts[t], per_target[t]);
                const size_t bpp = format_bpp(fmts[t]);
                uint8_t* dst = want_res[t].data() + pix * bpp;
                std::memcpy(dst, &r.lo, 4);
                if (bpp == 8) std::memcpy(dst + 4, &r.hi, 4);
            }
        }
    }
    std::vector<uint8_t> got_depth;
    if (!read_image(ctx, depth, &got_depth)) return false;
    EXPECT(got_depth == want_depth,
           "dynamic MRT resolve: per-sample depth matches the model");
    const std::string tag = "dyn_mix_s" + std::to_string(samples);
    write_dump(tag + "_depth.bin", got_depth);
    for (uint32_t t = 0; t < 4; ++t) {
        std::vector<uint8_t> got, got_res;
        if (!read_image(ctx, colors[t], &got) ||
            !read_image(ctx, resolves[t], &got_res))
            return false;
        EXPECT(got == want_color[t],
               "dynamic MRT resolve: per-sample colour matches the model");
        EXPECT(got_res == want_res[t],
               "dynamic MRT resolve: exact per-field average resolve");
        write_dump(tag + "_color" + std::to_string(t) + ".bin", got);
        write_dump(tag + "_resolve" + std::to_string(t) + ".bin", got_res);
    }
    std::printf("dynamic_rendering_resolve: mixed MRT colour resolve %ux PASS\n",
                samples);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &depth);
    for (uint32_t t = 0; t < 4; ++t) {
        destroy_image(ctx, &resolves[t]);
        destroy_image(ctx, &colors[t]);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic combined depth/stencil resolve (D24S8/D32S8, 4x/8x)
// ---------------------------------------------------------------------------
uint32_t resolve_mode_code(VkResolveModeFlagBits m, bool stencil) {
    switch (m) {
        case VK_RESOLVE_MODE_NONE: return 0;
        case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: return 1;
        case VK_RESOLVE_MODE_AVERAGE_BIT: return stencil ? 0 : 2;
        case VK_RESOLVE_MODE_MIN_BIT: return 3;
        case VK_RESOLVE_MODE_MAX_BIT: return 4;
        default: return 0;
    }
}

bool run_ds_resolve_case(GfxContext& ctx, uint32_t samples, VkFormat depth_fmt,
                         VkResolveModeFlagBits dmode,
                         VkResolveModeFlagBits smode,
                         const std::string& tag) {
    Image color{}, depth{}, color_res{}, ds_res{};
    const bool separate_stencil = is_depth_format(depth_fmt) &&
                                  (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                   depth_fmt ==
                                       VK_FORMAT_D32_SFLOAT_S8_UINT);
    VkImageStencilUsageCreateInfo su{};
    su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    const VkImageStencilUsageCreateInfo* sup =
        separate_stencil ? &su : nullptr;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, depth_fmt, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, kW, kH,
                      sup) ||
        !create_image(ctx, &color_res, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &ds_res, depth_fmt, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, kW, kH,
                      sup))
        return false;
    // Seed the resolve destination so NONE aspects can be checked as
    // preserved raw bytes.
    std::vector<uint8_t> seed;
    if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        seed.resize(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
            const uint32_t w = 0x00345678u | (0xA5u << 24);
            std::memcpy(seed.data() + i * 4, &w, 4);
        }
    } else {
        seed.resize(static_cast<size_t>(kW) * kH * 8);
        const float f = 0.375f;
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
            std::memcpy(seed.data() + i * 8, &f, 4);
            seed[i * 8 + 4] = 0xA5;
            seed[i * 8 + 5] = 0;
            seed[i * 8 + 6] = 0;
            seed[i * 8 + 7] = 0;
        }
    }
    seed_image(ctx, ds_res, seed);

    PipeOpts po;
    po.samples = samples;
    po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
    po.depth_format = depth_fmt;
    po.stencil_format = depth_fmt;
    po.frag = "triangle.frag.spv";
    po.depth_test = true;
    po.depth_write = true;
    po.stencil_enable = true;
    po.stencil_cmp = VK_COMPARE_OP_ALWAYS;
    po.stencil_pass = VK_STENCIL_OP_REPLACE;
    po.stencil_ref = 0x22;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth/stencil resolve pipeline created");
        return false;
    }
    Vertex3 verts[6];
    std::memcpy(verts, kNearRect, sizeof(kNearRect));
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, verts, sizeof(verts), &vb_mem);
    if (!vb) return false;
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    ca.resolveImageView = color_res.view;
    ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[0] = 0.25f;
    ca.clearValue.color.float32[1] = 0.50f;
    ca.clearValue.color.float32[2] = 0.75f;
    ca.clearValue.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.resolveMode = dmode;
    da.resolveImageView = dmode != VK_RESOLVE_MODE_NONE ? ds_res.view
                                                        : VK_NULL_HANDLE;
    da.resolveImageLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 0.875f;
    da.clearValue.depthStencil.stencil = 0x11;
    VkRenderingAttachmentInfo sa = da;
    sa.resolveMode = smode;
    sa.resolveImageView = smode != VK_RESOLVE_MODE_NONE ? ds_res.view
                                                        : VK_NULL_HANDLE;
    sa.clearValue.depthStencil.stencil = 0x11;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    ri.pStencilAttachment = &sa;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    const uint32_t dcode = resolve_mode_code(dmode, false);
    const uint32_t scode = resolve_mode_code(smode, true);
    const uint32_t q_near = depth24_of(0.625f);
    const uint32_t q_far = depth24_of(0.875f);
    const uint32_t d32_near = depth24_to_32(q_near);
    const uint32_t d32_far = depth24_to_32(q_far);
    const Word c_near = pack_color(VK_FORMAT_R8G8B8A8_UNORM, 0.0f, 1.0f,
                                   0.0f, 1.0f);
    const Word c_far = pack_color(VK_FORMAT_R8G8B8A8_UNORM, 0.25f, 0.50f,
                                  0.75f, 1.0f);
    std::vector<uint8_t> want_color_res(static_cast<size_t>(kW) * kH * 4);
    std::vector<uint8_t> want_ds(static_cast<size_t>(kW) * kH *
                                 format_bpp(depth_fmt));
    std::vector<uint8_t> want_src(static_cast<size_t>(kW) * kH * samples *
                                  format_bpp(depth_fmt));
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t k = near_count(samples, x);
            const uint32_t near_total = k;
            const uint32_t far_total = samples - k;
            std::vector<Word> cs;
            cs.reserve(samples);
            std::vector<uint32_t> qs, ss;
            for (uint32_t s = 0; s < samples; ++s) {
                const bool nc = (x < 4) || (x == 4 && sample_near(samples, s));
                cs.push_back(nc ? c_near : c_far);
                qs.push_back(nc ? q_near : q_far);
                ss.push_back(nc ? 0x22u : 0x11u);
                const size_t idx =
                    ((static_cast<size_t>(y) * kW + x) * samples + s);
                if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                    const uint32_t w = qs.back() | (ss.back() << 24);
                    std::memcpy(want_src.data() + idx * 4, &w, 4);
                } else {
                    const float d = depth32_to_float(nc ? d32_near : d32_far);
                    uint8_t* p = want_src.data() + idx * 8;
                    std::memcpy(p, &d, 4);
                    p[4] = static_cast<uint8_t>(ss.back());
                    p[5] = p[6] = p[7] = 0;
                }
            }
            uint32_t q_res = 0, st_res = 0;
            if (dcode == 1) {
                q_res = qs[0];
            } else if (dcode == 2) {
                q_res = (near_total * q_near + far_total * q_far + samples / 2) /
                        samples;
            } else if (dcode == 3) {
                q_res = near_total > 0 ? q_near : q_far;
            } else if (dcode == 4) {
                q_res = far_total > 0 ? q_far : q_near;
            }
            bool s0_near = k == samples ||
                           (x == 4 && k > 0 && sample_near(samples, 0));
            if (scode == 1) {
                st_res = s0_near ? 0x22u : 0x11u;
            } else if (scode == 3) {
                st_res = near_total == samples ? 0x22u : 0x11u;
            } else if (scode == 4) {
                st_res = near_total > 0 ? 0x22u : 0x11u;
            }
            const size_t pix = static_cast<size_t>(y) * kW + x;
            const Word cr = resolve_colors(VK_FORMAT_R8G8B8A8_UNORM, cs);
            std::memcpy(want_color_res.data() + pix * 4, &cr.lo, 4);
            if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                const uint32_t old = seed[pix * 4] |
                                     (seed[pix * 4 + 1] << 8) |
                                     (seed[pix * 4 + 2] << 16) |
                                     (seed[pix * 4 + 3] << 24);
                const uint32_t out_d =
                    dcode != 0 ? (q_res & 0xFFFFFFu) : (old & 0xFFFFFFu);
                const uint32_t out_s =
                    scode != 0 ? st_res : (old >> 24);
                const uint32_t out = out_d | (out_s << 24);
                std::memcpy(want_ds.data() + pix * 4, &out, 4);
            } else {
                uint8_t* dst = want_ds.data() + pix * 8;
                if (dcode != 0) {
                    const float d = depth24_to_float(q_res);
                    std::memcpy(dst, &d, 4);
                } else {
                    std::memcpy(dst, seed.data() + pix * 8, 4);
                }
                dst[4] = static_cast<uint8_t>(
                    scode != 0 ? st_res : seed[pix * 8 + 4]);
                dst[5] = dst[6] = dst[7] = 0;
            }
        }
    }
    std::vector<uint8_t> got_color_res, got_ds, got_src;
    if (!read_image(ctx, color_res, &got_color_res) ||
        !read_image(ctx, ds_res, &got_ds) ||
        !read_image(ctx, depth, &got_src))
        return false;
    EXPECT(got_color_res == want_color_res,
           (tag + " dynamic colour resolve matches model").c_str());
    EXPECT(got_ds == want_ds,
           (tag + " dynamic depth/stencil resolve matches model").c_str());
    EXPECT(got_src == want_src,
           (tag + " combined depth/stencil source matches model").c_str());
    write_dump(tag + "_color_res.bin", got_color_res);
    write_dump(tag + "_ds_res.bin", got_ds);
    write_dump(tag + "_ds_src.bin", got_src);
    std::printf("dynamic_rendering_resolve: %s %ux PASS\n", tag.c_str(),
                samples);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &ds_res);
    destroy_image(ctx, &color_res);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic combined depth/stencil at 1x
// ---------------------------------------------------------------------------
bool run_1x_ds_case(GfxContext& ctx, VkFormat depth_fmt,
                    const std::string& tag) {
    Image color{}, depth{};
    VkImageStencilUsageCreateInfo su{};
    su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, depth_fmt, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, kW, kH,
                      &su))
        return false;
    PipeOpts po;
    po.samples = 1;
    po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
    po.depth_format = depth_fmt;
    po.stencil_format = depth_fmt;
    po.frag = "triangle.frag.spv";
    po.depth_test = true;
    po.depth_write = true;
    po.stencil_enable = true;
    po.stencil_cmp = VK_COMPARE_OP_ALWAYS;
    po.stencil_pass = VK_STENCIL_OP_REPLACE;
    po.stencil_ref = 0x5A;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, "1x combined depth/stencil dynamic pipeline created");
        return false;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, kFullRect, sizeof(kFullRect), &vb_mem);
    if (!vb) return false;
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[0] = 0.25f;
    ca.clearValue.color.float32[1] = 0.50f;
    ca.clearValue.color.float32[2] = 0.75f;
    ca.clearValue.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 0.875f;
    da.clearValue.depthStencil.stencil = 0x11;
    VkRenderingAttachmentInfo sa = da;
    sa.clearValue.depthStencil.stencil = 0x11;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    ri.pStencilAttachment = &sa;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    const Word green = pack_color(VK_FORMAT_R8G8B8A8_UNORM, 0.0f, 1.0f, 0.0f,
                                  1.0f);
    std::vector<uint8_t> want_color(static_cast<size_t>(kW) * kH * 4);
    std::vector<uint8_t> want_depth(
        static_cast<size_t>(kW) * kH * format_bpp(depth_fmt));
    const uint32_t q = depth24_of(0.625f);
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
        std::memcpy(want_color.data() + i * 4, &green.lo, 4);
        if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            const uint32_t w = q | (0x5Au << 24);
            std::memcpy(want_depth.data() + i * 4, &w, 4);
        } else {
            const float d = depth32_to_float(depth24_to_32(q));
            uint8_t* p = want_depth.data() + i * 8;
            std::memcpy(p, &d, 4);
            p[4] = 0x5A;
            p[5] = p[6] = p[7] = 0;
        }
    }
    std::vector<uint8_t> got_color, got_depth;
    if (!read_image(ctx, color, &got_color) ||
        !read_image(ctx, depth, &got_depth))
        return false;
    EXPECT(got_color == want_color, (tag + " 1x colour matches model").c_str());
    EXPECT(got_depth == want_depth,
           (tag + " 1x combined depth/stencil matches model").c_str());
    write_dump(tag + "_color.bin", got_color);
    write_dump(tag + "_depth.bin", got_depth);
    std::printf("dynamic_rendering_resolve: %s 1x PASS\n", tag.c_str());
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic colour resolve + clear-only path
// ---------------------------------------------------------------------------
bool run_clear_only_case(GfxContext& ctx) {
    const VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                              VK_FORMAT_A2B10G10R10_UNORM_PACK32};
    Image colors[2], resolves[2];
    for (uint32_t t = 0; t < 2; ++t) {
        if (!create_image(ctx, &colors[t], fmts[t], 4,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &resolves[t], fmts[t], 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
    }
    const float clears[2][4] = {{0.25f, 0.5f, 0.75f, 1.0f},
                                {0.5f, 0.25f, 1.0f, 0.75f}};
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca[2]{};
    for (uint32_t t = 0; t < 2; ++t) {
        ca[t].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[t].imageView = colors[t].view;
        ca[t].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[t].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca[t].resolveImageView = resolves[t].view;
        ca[t].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[t].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca[t].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int c = 0; c < 4; ++c)
            ca[t].clearValue.color.float32[c] = clears[t][c];
    }
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 2;
    ri.pColorAttachments = ca;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    for (uint32_t t = 0; t < 2; ++t) {
        const Word w = pack_color(fmts[t], clears[t][0], clears[t][1],
                                  clears[t][2], clears[t][3]);
        std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
            std::memcpy(want.data() + i * 4, &w.lo, 4);
        std::vector<uint8_t> got;
        if (!read_image(ctx, resolves[t], &got)) return false;
        EXPECT(got == want,
               "clear-only dynamic resolve matches the cleared format word");
        write_dump("dyn_clear_s4_res" + std::to_string(t) + ".bin", got);
    }
    std::printf("dynamic_rendering_resolve: clear-only dynamic resolve PASS\n");
    for (uint32_t t = 0; t < 2; ++t) {
        destroy_image(ctx, &resolves[t]);
        destroy_image(ctx, &colors[t]);
    }
    return true;
}

bool run_general_layout_case(GfxContext& ctx) {
    Image color{}, depth{};
    VkImageStencilUsageCreateInfo su{};
    su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, kW, kH,
                      &su))
        return false;
    const float clear[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int c = 0; c < 4; ++c) ca.clearValue.color.float32[c] = clear[c];
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    da.clearValue.depthStencil.stencil = 0x5Au;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    ri.pStencilAttachment = &da;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    const Word w = pack_color(VK_FORMAT_R8G8B8A8_UNORM, clear[0], clear[1],
                              clear[2], clear[3]);
    std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4);
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
        std::memcpy(want.data() + i * 4, &w.lo, 4);
    std::vector<uint8_t> got;
    if (!read_image(ctx, color, &got)) return false;
    EXPECT(got == want,
           "GENERAL-layout dynamic rendering colour/depth clear matches");
    write_dump("dyn_general_layout_color.bin", got);
    std::printf("dynamic_rendering_resolve: GENERAL-layout attachments PASS\n");
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic colour resolve + alpha-to-coverage/alpha-to-one + sample shading
// ---------------------------------------------------------------------------
bool run_alpha_case(GfxContext& ctx) {
    const uint32_t samples = 4;
    Image color{}, depth{}, resolve{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx, &resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    PipeOpts po;
    po.samples = samples;
    po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
    po.depth_format = VK_FORMAT_D32_SFLOAT;
    po.frag = "alpha_sample.frag.spv";
    po.depth_test = true;
    po.depth_write = true;
    po.sample_shading = true;
    po.min_sample_shading = 1.0f;
    po.alpha_to_coverage = true;
    po.alpha_to_one = true;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
        EXPECT(false, "alpha-to-coverage dynamic resolve pipeline created");
        return false;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, kAlphaRect, sizeof(kAlphaRect), &vb_mem);
    if (!vb) return false;
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    ca.resolveImageView = resolve.view;
    ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[0] = 0.0f;
    ca.clearValue.color.float32[1] = 0.0f;
    ca.clearValue.color.float32[2] = 0.0f;
    ca.clearValue.color.float32[3] = 0.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    const uint32_t n = samples;
    const uint32_t full = (1u << n) - 1u;
    const Word zero{};
    std::vector<Word> want_state(static_cast<size_t>(kW) * kH * n, zero);
    std::vector<float> want_depth(static_cast<size_t>(kW) * kH * n, 1.0f);
    const float src_depth = depth24_to_float(depth24_of(kRectDepth));
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t pix = static_cast<size_t>(y) * kW + x;
            auto emit = [&](uint32_t record_cov, uint32_t sample_for_alpha) {
                const float a = sample_for_alpha == 0 ? 0.25f : 0.5f;
                Word src = pack_color(VK_FORMAT_R8G8B8A8_UNORM, 1.0f, 0.0f,
                                      1.0f, a);
                uint32_t cov = record_cov & full;
                cov &= alpha_to_coverage_mask(VK_FORMAT_R8G8B8A8_UNORM, src,
                                              n);
                apply_alpha_to_one(VK_FORMAT_R8G8B8A8_UNORM, &src);
                for (uint32_t s = 0; s < n; ++s) {
                    if ((cov & (1u << s)) == 0) continue;
                    want_state[pix * n + s] = src;
                    want_depth[pix * n + s] = src_depth;
                }
            };
            for (uint32_t s = 0; s < n; ++s)
                emit(1u << s, s);
        }
    }
    std::vector<uint8_t> want_color(static_cast<size_t>(kW) * kH * n * 4, 0);
    std::vector<uint8_t> want_resolve(static_cast<size_t>(kW) * kH * 4, 0);
    std::vector<uint8_t> want_depth_bytes(static_cast<size_t>(kW) * kH * n *
                                              4, 0);
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p) {
        std::vector<Word> samples_w;
        for (uint32_t s = 0; s < n; ++s) {
            const Word& w = want_state[p * n + s];
            samples_w.push_back(w);
            std::memcpy(want_color.data() + (p * n + s) * 4, &w.lo, 4);
            std::memcpy(want_depth_bytes.data() + (p * n + s) * 4,
                        &want_depth[p * n + s], 4);
        }
        const Word r =
            resolve_colors(VK_FORMAT_R8G8B8A8_UNORM, samples_w);
        std::memcpy(want_resolve.data() + p * 4, &r.lo, 4);
    }
    std::vector<uint8_t> got_color, got_depth, got_resolve;
    if (!read_image(ctx, color, &got_color) ||
        !read_image(ctx, depth, &got_depth) ||
        !read_image(ctx, resolve, &got_resolve))
        return false;
    EXPECT(got_color == want_color,
           "alpha-to-coverage/one + sample shading per-sample colour");
    EXPECT(got_depth == want_depth_bytes,
           "alpha-to-coverage/one + sample shading per-sample depth");
    EXPECT(got_resolve == want_resolve,
           "alpha-to-coverage/one + sample shading dynamic resolve");
    write_dump("dyn_alpha_s4_color.bin", got_color);
    write_dump("dyn_alpha_s4_depth.bin", got_depth);
    write_dump("dyn_alpha_s4_resolve.bin", got_resolve);
    std::printf("dynamic_rendering_resolve: alpha/sample-shading resolve "
                "PASS\n");
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &resolve);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic colour resolve + averaged centroid (dynamic vs render pass)
// ---------------------------------------------------------------------------
Vertex4 make_cent_vertex(float screen_x, float screen_y, float w,
                         float attr) {
    Vertex4 v{};
    const float nx = screen_x / (kW * 0.5f) - 1.0f;
    const float ny = screen_y / (kH * 0.5f) - 1.0f;
    v.pos[0] = nx * w;
    v.pos[1] = ny * w;
    v.pos[2] = kRectDepth * w;
    v.pos[3] = w;
    for (int c = 0; c < 4; ++c) v.attr[c] = attr;
    return v;
}

bool run_centroid_case(GfxContext& ctx) {
    const uint32_t samples = 4;
    const Vertex4 verts_src[3] = {
        make_cent_vertex(0.0f, 0.0f, 1.0f, 0.1875f),
        make_cent_vertex(8.0f, 0.0f, 2.0f, 0.9375f),
        make_cent_vertex(0.0f, 4.0f, 4.0f, 0.6875f),
    };
    Image dyn_color{}, dyn_res{}, rp_color{}, rp_res{};
    if (!create_image(ctx, &dyn_color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &dyn_res, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &rp_color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &rp_res, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    // Equivalent render pass with a 1x resolve attachment.
    VkAttachmentDescription att[3]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sample_bits(samples);
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att[1].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pResolveAttachments = &rref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) != VK_SUCCESS) {
        EXPECT(false, "centroid render pass created");
        return false;
    }
    VkImageView fbviews[2] = {rp_color.view, rp_res.view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 2;
    fbi.pAttachments = fbviews;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) != VK_SUCCESS) {
        EXPECT(false, "centroid framebuffer created");
        return false;
    }
    PipeOpts po;
    po.samples = samples;
    po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
    po.vert = "centroid.vert.spv";
    po.frag = "msaa_cent.frag.spv";
    po.vec4_vertex = true;
    VkPipeline dyn_pipe = VK_NULL_HANDLE, rp_pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, po, &dyn_pipe) != VK_SUCCESS ||
        create_pipeline(ctx, rp, po, &rp_pipe) != VK_SUCCESS) {
        EXPECT(false, "centroid pipelines created");
        return false;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, verts_src, sizeof(verts_src), &vb_mem);
    if (!vb) return false;
    const float clear[4] = {0.125f, 0.25f, 0.375f, 1.0f};
    // Render-pass run.
    if (!begin(ctx)) return false;
    VkClearValue cv{};
    for (int c = 0; c < 4; ++c) cv.color.float32[c] = clear[c];
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &cv;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;
    // Dynamic run.
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = dyn_color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    ca.resolveImageView = dyn_res.view;
    ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int c = 0; c < 4; ++c) ca.clearValue.color.float32[c] = clear[c];
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> dc, dr, rc, rr;
    if (!read_image(ctx, dyn_color, &dc) || !read_image(ctx, dyn_res, &dr) ||
        !read_image(ctx, rp_color, &rc) || !read_image(ctx, rp_res, &rr))
        return false;
    EXPECT(dc == rc, "dynamic centroid source colour equals render pass");
    EXPECT(dr == rr, "dynamic centroid resolve equals render pass");
    write_dump("dyn_centroid_color.bin", dc);
    write_dump("dyn_centroid_resolve.bin", dr);
    write_dump("rp_centroid_color.bin", rc);
    write_dump("rp_centroid_resolve.bin", rr);
    std::printf("dynamic_rendering_resolve: centroid resolve equals render "
                "pass PASS\n");
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &rp_res);
    destroy_image(ctx, &rp_color);
    destroy_image(ctx, &dyn_res);
    destroy_image(ctx, &dyn_color);
    return true;
}

// ---------------------------------------------------------------------------
// Negative validation matrix
// ---------------------------------------------------------------------------
bool create_extra_view(GfxContext& ctx, const Image& img, VkImageView* out) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange = {is_depth_format(img.format)
                               ? VK_IMAGE_ASPECT_DEPTH_BIT
                               : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, 0, 1};
    return vkCreateImageView(ctx.device, &vi, nullptr, out) == VK_SUCCESS;
}

void test_validation(GfxContext& ctx) {
    Image c1x{}, c4{}, res_ok{}, res_badfmt{}, res_badlay{}, res_msaa{},
        res_small{}, res_transfer{}, d32{}, d32_res{}, d24{}, d24_res{},
        d32s8{}, d32s8_res{}, d24_1x{};
    bool ok = create_image(ctx, &c1x, VK_FORMAT_R8G8B8A8_UNORM, 1,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &c4, VK_FORMAT_R8G8B8A8_UNORM, 4,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &res_ok, VK_FORMAT_R8G8B8A8_UNORM, 1,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &res_badfmt,
                           VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &res_badlay, VK_FORMAT_R8G8B8A8_UNORM, 1,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &res_msaa, VK_FORMAT_R8G8B8A8_UNORM, 4,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
              create_image(ctx, &res_small, VK_FORMAT_R8G8B8A8_UNORM, 1,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 4, kH) &&
              create_image(ctx, &res_transfer, VK_FORMAT_R8G8B8A8_UNORM, 1,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
              create_image(ctx, &d32, VK_FORMAT_D32_SFLOAT, 4,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d32_res, VK_FORMAT_D32_SFLOAT, 1,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d24, VK_FORMAT_D24_UNORM_S8_UINT, 4,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d24_res, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d32s8, VK_FORMAT_D32_SFLOAT_S8_UINT, 4,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d32s8_res, VK_FORMAT_D32_SFLOAT_S8_UINT, 1,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              create_image(ctx, &d24_1x, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (!ok) {
        EXPECT(false, "validation images created");
        return;
    }
    VkImageView d24_view2 = VK_NULL_HANDLE, d24_res_view2 = VK_NULL_HANDLE;
    VkImageView c4_view2 = VK_NULL_HANDLE;
    if (!create_extra_view(ctx, d24, &d24_view2) ||
        !create_extra_view(ctx, d24_res, &d24_res_view2) ||
        !create_extra_view(ctx, c4, &c4_view2)) {
        EXPECT(false, "validation extra views created");
        return;
    }
    // Seed the 4x colour attachment; all rejected begins must leave it
    // untouched.
    std::vector<uint8_t> seed_pat;
    for (size_t i = 0; i < c4.bytes; ++i)
        seed_pat.push_back(static_cast<uint8_t>(0x60 + (i % 17)));
    seed_image(ctx, c4, seed_pat);
    std::vector<uint8_t> before;
    if (!read_image(ctx, c4, &before)) return;

    if (!begin(ctx)) return;
    auto make_attr = [](VkImageView view, VkImageLayout layout =
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        VkRenderingAttachmentInfo a{};
        a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        a.imageView = view;
        a.imageLayout = layout;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.clearValue.color.float32[0] = 1.0f;
        a.clearValue.color.float32[3] = 1.0f;
        return a;
    };
    auto base_ri = [&](VkRenderingAttachmentInfo* ca, uint32_t count) {
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = count;
        ri.pColorAttachments = ca;
        return ri;
    };
    auto try_bad = [&](VkRenderingInfo& ri) { vkCmdBeginRendering(ctx.cb, &ri); };

    // 1x colour resolve rejected.
    {
        VkRenderingAttachmentInfo ca = make_attr(c1x.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_ok.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    // partial colour resolve slots backed by the same source image rejected.
    {
        VkRenderingAttachmentInfo ca[2] = {make_attr(c4.view),
                                           make_attr(c4.view)};
        ca[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca[0].resolveImageView = res_ok.view;
        ca[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(ca, 2);
        try_bad(ri);
    }
    // unsupported colour resolve mode, missing/extra view, wrong format,
    // non-1x resolve, wrong extent, wrong usage, alias source, bad layout.
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        ca.resolveImageView = res_ok.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveImageView = res_ok.view;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_badfmt.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_msaa.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_small.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_transfer.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = c4.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        ca.resolveImageView = res_badlay.view;
        ca.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkRenderingInfo ri = base_ri(&ca, 1);
        try_bad(ri);
    }
    // G6.9g.4 S3.2: aliased colour attachments (distinct views of the same
    // image) are rejected loudly instead of silently corrupting MRT output.
    {
        VkRenderingAttachmentInfo ca[2] = {make_attr(c4.view),
                                           make_attr(c4_view2)};
        VkRenderingInfo ri = base_ri(ca, 2);
        try_bad(ri);
    }
    // Combined depth/stencil attachment errors.  A combined-format
    // pDepthAttachment without pStencilAttachment is valid per dynamic
    // rendering rules (the stencil aspect is simply not attached); only a
    // mismatched stencil view is rejected.
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo sa = da;
        sa.imageView = d24_view2;  // different view of the same image
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d32.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo sa = da;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);  // depth-only D32 format cannot have a stencil attachment
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pStencilAttachment = &sa;
        try_bad(ri);  // stencil attachment without a depth attachment
    }
    // Stencil resolve errors: AVERAGE, mismatched resolve view, wrong format,
    // wrong samples, bad layout, 1x resolve.
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo sa = da;
        sa.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        sa.resolveImageView = d24_res.view;
        sa.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        da.resolveImageView = d24_res.view;
        da.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = da;
        sa.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        sa.resolveImageView = d24_res_view2;
        sa.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        da.resolveImageView = d32_res.view;
        da.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        da.resolveImageView = d24.view;  // 4x resolve view
        da.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = da;
        sa.resolveImageView = d24_res.view;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = static_cast<VkResolveModeFlagBits>(
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT);
        da.resolveImageView = d24_res.view;
        da.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveImageView = d24_res.view;
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        sa.resolveImageView = d24_res.view;
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo ca = make_attr(c4.view);
        VkRenderingAttachmentInfo da = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        da.resolveImageView = d24_res.view;
        da.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = make_attr(
            d24.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkRenderingInfo ri = base_ri(&ca, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);
    }
    {
        VkRenderingAttachmentInfo da = make_attr(
            d24_1x.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        da.resolveImageView = d24_res.view;
        da.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo sa = da;
        sa.resolveMode = VK_RESOLVE_MODE_NONE;
        sa.resolveImageView = VK_NULL_HANDLE;
        VkRenderingAttachmentInfo c1 = make_attr(c1x.view);
        VkRenderingInfo ri = base_ri(&c1, 1);
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        try_bad(ri);  // resolve on 1x combined attachment
    }
    // End the recording with no rejected begin leaving active rendering.
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return;
    std::vector<uint8_t> after;
    if (!read_image(ctx, c4, &after)) return;
    EXPECT(before == after,
           "rejected dynamic rendering begins leave colour untouched");

    // Pipeline-create mismatches for dynamic combined depth/stencil.
    auto try_pipe = [&](VkFormat depth_fmt, VkFormat stencil_fmt) {
        PipeOpts po;
        po.samples = 4;
        po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
        po.depth_format = depth_fmt;
        po.stencil_format = stencil_fmt;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = create_pipeline(ctx, VK_NULL_HANDLE, po, &p);
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        return r;
    };
    EXPECT(try_pipe(VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_UNDEFINED) !=
               VK_SUCCESS,
           "combined depth pipeline requires matching stencil format");
    EXPECT(try_pipe(VK_FORMAT_D24_UNORM_S8_UINT,
                    VK_FORMAT_D32_SFLOAT_S8_UINT) != VK_SUCCESS,
           "mismatched combined depth/stencil pipeline formats rejected");
    EXPECT(try_pipe(VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT) !=
               VK_SUCCESS,
           "stencil format on depth-only pipeline rejected");
    EXPECT(try_pipe(VK_FORMAT_UNDEFINED, VK_FORMAT_D24_UNORM_S8_UINT) !=
               VK_SUCCESS,
           "stencil format without depth format rejected");
    EXPECT(try_pipe(VK_FORMAT_D24_UNORM_S8_UINT,
                    VK_FORMAT_D24_UNORM_S8_UINT) == VK_SUCCESS,
           "combined D24S8 depth/stencil pipeline accepted");
    std::printf("dynamic_rendering_resolve: validation matrix PASS\n");

    if (c4_view2) vkDestroyImageView(ctx.device, c4_view2, nullptr);
    if (d24_res_view2) vkDestroyImageView(ctx.device, d24_res_view2, nullptr);
    if (d24_view2) vkDestroyImageView(ctx.device, d24_view2, nullptr);
    destroy_image(ctx, &d24_1x);
    destroy_image(ctx, &d32s8_res);
    destroy_image(ctx, &d32s8);
    destroy_image(ctx, &d24_res);
    destroy_image(ctx, &d24);
    destroy_image(ctx, &d32_res);
    destroy_image(ctx, &d32);
    destroy_image(ctx, &res_transfer);
    destroy_image(ctx, &res_small);
    destroy_image(ctx, &res_msaa);
    destroy_image(ctx, &res_badlay);
    destroy_image(ctx, &res_badfmt);
    destroy_image(ctx, &res_ok);
    destroy_image(ctx, &c4);
    destroy_image(ctx, &c1x);
}

// ---------------------------------------------------------------------------
// 1x D16_UNORM / X8_D24_UNORM_PACK32 / S8_UINT attachment formats
// ---------------------------------------------------------------------------
bool run_depth_formats_case(GfxContext& ctx) {
    std::vector<uint8_t> pat(256);
    for (size_t i = 0; i < pat.size(); ++i)
        pat[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    // ---- D16_UNORM: clear and depth test/write (2-byte layout) ----
    {
        Image color{}, depth{};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &depth, VK_FORMAT_D16_UNORM, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        if (!begin(ctx)) return false;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.50f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 0.875f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> got;
        if (!read_image(ctx, depth, &got)) return false;
        std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 2);
        const uint16_t clear16 = static_cast<uint16_t>(depth16_of(0.875f));
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
            std::memcpy(want.data() + i * 2, &clear16, 2);
        EXPECT(got == want, "D16 1x depth clear layout matches model");
        write_dump("fmt_d16_clear_depth.bin", got);

        PipeOpts po;
        po.samples = 1;
        po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
        po.depth_format = VK_FORMAT_D16_UNORM;
        po.frag = "triangle.frag.spv";
        po.depth_test = true;
        po.depth_write = true;
        po.depth_cmp = VK_COMPARE_OP_LESS;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
            EXPECT(false, "D16 1x depth pipeline created");
            return false;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb =
            create_buffer(ctx, kFullRect, sizeof(kFullRect), &vb_mem);
        if (!vb) return false;
        if (!begin(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        if (!read_image(ctx, depth, &got)) return false;
        std::fill(want.begin(), want.end(), 0);
        const uint16_t draw16 = static_cast<uint16_t>(depth16_of(0.625f));
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i)
            std::memcpy(want.data() + i * 2, &draw16, 2);
        EXPECT(got == want, "D16 1x depth test/write matches model");
        write_dump("fmt_d16_draw_depth.bin", got);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
    }
    // ---- X8_D24_UNORM_PACK32: depth in low 24 bits, top 8 preserved ----
    {
        Image color{}, depth{};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &depth, VK_FORMAT_X8_D24_UNORM_PACK32, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        seed_image(ctx, depth, pat);
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.50f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 0.875f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        if (!begin(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> got;
        if (!read_image(ctx, depth, &got)) return false;
        std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4);
        const uint32_t clear24 = depth24_of(0.875f) & 0xFFFFFFu;
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
            const uint32_t top = pat[(4 * i + 3) % pat.size()];
            const uint32_t w = (top << 24) | clear24;
            std::memcpy(want.data() + i * 4, &w, 4);
        }
        EXPECT(got == want,
               "X8_D24 1x clear preserves the ignored top byte");
        write_dump("fmt_x8_clear_depth.bin", got);

        PipeOpts po;
        po.samples = 1;
        po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
        po.depth_format = VK_FORMAT_X8_D24_UNORM_PACK32;
        po.frag = "triangle.frag.spv";
        po.depth_test = true;
        po.depth_write = true;
        po.depth_cmp = VK_COMPARE_OP_LESS;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
            EXPECT(false, "X8_D24 1x depth pipeline created");
            return false;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb =
            create_buffer(ctx, kFullRect, sizeof(kFullRect), &vb_mem);
        if (!vb) return false;
        if (!begin(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        if (!read_image(ctx, depth, &got)) return false;
        const uint32_t draw24 = depth24_of(0.625f) & 0xFFFFFFu;
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
            const uint32_t top = pat[(4 * i + 3) % pat.size()];
            const uint32_t w = (top << 24) | draw24;
            std::memcpy(want.data() + i * 4, &w, 4);
        }
        EXPECT(got == want,
               "X8_D24 1x depth write preserves the ignored top byte");
        write_dump("fmt_x8_draw_depth.bin", got);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
    }
    // ---- S8_UINT: stencil-only clear and stencil test/write ----
    {
        Image color{}, depth{};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &depth, VK_FORMAT_S8_UINT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        seed_image(ctx, depth, pat);
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.50f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.stencil = 0x11;
        VkRenderingAttachmentInfo sa = da;
        sa.clearValue.depthStencil.stencil = 0x11;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = nullptr;
        ri.pStencilAttachment = &sa;
        if (!begin(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> got;
        if (!read_image(ctx, depth, &got)) return false;
        std::vector<uint8_t> want(static_cast<size_t>(kW) * kH, 0x11);
        EXPECT(got == want, "S8_UINT 1x stencil clear layout matches model");
        write_dump("fmt_s8_clear_stencil.bin", got);

        PipeOpts po;
        po.samples = 1;
        po.color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
        po.depth_format = VK_FORMAT_UNDEFINED;
        po.stencil_format = VK_FORMAT_S8_UINT;
        po.frag = "triangle.frag.spv";
        po.depth_test = false;
        po.depth_write = false;
        po.stencil_enable = true;
        po.stencil_cmp = VK_COMPARE_OP_ALWAYS;
        po.stencil_pass = VK_STENCIL_OP_REPLACE;
        po.stencil_ref = 0x5A;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (create_pipeline(ctx, VK_NULL_HANDLE, po, &pipe) != VK_SUCCESS) {
            EXPECT(false, "S8_UINT 1x stencil pipeline created");
            return false;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb =
            create_buffer(ctx, kFullRect, sizeof(kFullRect), &vb_mem);
        if (!vb) return false;
        if (!begin(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        if (!read_image(ctx, depth, &got)) return false;
        std::fill(want.begin(), want.end(), 0x5A);
        EXPECT(got == want, "S8_UINT 1x stencil test/write matches model");
        write_dump("fmt_s8_draw_stencil.bin", got);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
    }
    std::printf("dynamic_rendering_resolve: D16/X8_D24/S8 formats PASS\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_dynamic_rendering_resolve: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("dynamic_rendering_resolve device: %s\n", props.deviceName);
    const char* out_env = std::getenv("AURORA_VK_DYNRES_OUT");
    g_outdir = out_env ? out_env : "";
    bool ok = true;
    if (!g_outdir.empty()) {
        // Directory is created by the driver script.
    }
    ok = run_mix_case(ctx, 4) && ok;
    ok = run_mix_case(ctx, 8) && ok;
    ok = run_clear_only_case(ctx) && ok;
    ok = run_general_layout_case(ctx) && ok;
    ok = run_alpha_case(ctx) && ok;
    ok = run_centroid_case(ctx) && ok;
    ok = run_1x_ds_case(ctx, VK_FORMAT_D24_UNORM_S8_UINT, "dyn_1x_d24s8") &&
         ok;
    ok = run_1x_ds_case(ctx, VK_FORMAT_D32_SFLOAT_S8_UINT, "dyn_1x_d32s8") &&
         ok;
    ok = run_ds_resolve_case(ctx, 4, VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_RESOLVE_MODE_AVERAGE_BIT,
                             VK_RESOLVE_MODE_MAX_BIT,
                             "dyn_d24s8_s4_avg_max") &&
         ok;
    ok = run_ds_resolve_case(ctx, 8, VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                             VK_RESOLVE_MODE_MIN_BIT,
                             "dyn_d24s8_s8_zero_min") &&
         ok;
    ok = run_ds_resolve_case(ctx, 4, VK_FORMAT_D32_SFLOAT_S8_UINT,
                             VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_NONE,
                             "dyn_d32s8_s4_min") &&
         ok;
    ok = run_ds_resolve_case(ctx, 8, VK_FORMAT_D32_SFLOAT_S8_UINT,
                             VK_RESOLVE_MODE_MAX_BIT,
                             VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                             "dyn_d32s8_s8_max_zero") &&
         ok;
    ok = run_ds_resolve_case(ctx, 4, VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_RESOLVE_MODE_NONE,
                             VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                             "dyn_d24s8_s4_stencil_zero") &&
         ok;
    ok = run_depth_formats_case(ctx) && ok;
    test_validation(ctx);

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_dynamic_rendering_resolve: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_dynamic_rendering_resolve: PASS\n");
    return 0;
}
