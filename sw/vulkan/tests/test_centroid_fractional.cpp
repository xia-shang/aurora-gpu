// G6.5 centroid interpolation and fractional sample-rate shading tests for the
// Aurora host RefBackend and RTL SimBackend.
//
// Covers:
//   * fractional minSampleShading at 4x/8x: samples shaded per covered pixel =
//     max(1, ceil(minSampleShading * samples)); the lowest N covered sample ids
//     are shaded at their sample positions and the remaining covered samples
//     are replicated from the lowest selected sample;
//   * per-sample colour/depth/resolve and gl_SampleMaskIn/gl_SampleMask
//     interaction under fractional shading;
//   * centroid smooth and centroid-noperspective inputs evaluated at the
//     G6.5i averaged covered-sample centroid (rounded Q16.16 average, equal to
//     the pixel centre when fully covered) without sample shading, and at the
//     shaded sample position with sample shading (centroid ignored/consistent),
//     including a thin diagonal edge where the pixel centre extrapolates;
//   * SPIR-V Sample input decoration forcing per-sample shading even when the
//     pipeline's sampleShadingEnable is false;
//   * loud validation of minSampleShading <= 0, > 1, NaN and infinity,
//     1x alpha-to-coverage/one, and acceptance of centroid + derivatives.
//
// Every case checks an independent model; AURORA_VK_CENTROID_OUT dumps every
// attachment for the RefBackend-vs-RTL byte-exact differential driver.  When
// AURORA_VK_CENTROID_RTL is set a bounded subset is run for the RTL row.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr float kEdgeNdc = 0.125f;   // screen x = 4.5 in the 8x8 viewport
constexpr float kEdgeScreen = static_cast<float>(kW) / 2.0f + 0.5f;
constexpr float kNearDepth = 0.625f;
constexpr float kFarDepth = 0.875f;

constexpr float kPosX4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
constexpr float kPosY4[4] = {0.125f, 0.375f, 0.625f, 0.875f};
constexpr float kPosX8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                             0.1875f, 0.0625f, 0.6875f, 0.9375f};
constexpr float kPosY8[8] = {0.3125f, 0.6875f, 0.5625f, 0.1875f,
                             0.8125f, 0.4375f, 0.9375f, 0.0625f};

void sample_pos(uint32_t samples, uint32_t s, float* x, float* y) {
    if (samples == 8) {
        *x = kPosX8[s];
        *y = kPosY8[s];
    } else {
        *x = kPosX4[s];
        *y = kPosY4[s];
    }
}

// G6.5i averaged centroid: round-to-nearest (ties toward +infinity) of the
// Q16.16 sample offsets of the covered sample set.
void averaged_centroid(uint32_t samples, uint32_t coverage, double* ox,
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

uint8_t unorm8f(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

uint32_t depth24_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 16777215.0 + 0.5));
}

float depth_from_24(uint32_t depth) {
    return static_cast<float>(static_cast<double>(depth & 0xFFFFFFu) /
                              16777215.0);
}

float band_gradient(float v) {
    return (v > 0.25f ? 0.25f : 0.0f) +
           (v > 0.50f ? 0.25f : 0.0f) +
           (v > 0.75f ? 0.25f : 0.0f);
}

float centroid_band(float v) {
    return v > 0.5f ? 0.5f : 0.0f;
}

void sample_shade_color(uint32_t sample_id, float pos_x, float pos_y,
                        float color_r, uint8_t out[4]) {
    out[0] = unorm8f(band_gradient(color_r));
    out[1] = unorm8f(pos_x);
    out[2] = unorm8f(pos_y);
    out[3] = unorm8f((2.0f * static_cast<float>(sample_id) + 1.0f) / 32.0f);
}

std::string g_outdir;
bool g_rtl_subset = false;

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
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
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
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
    uint32_t bpp = 4;
};

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    return samples == 8 ? VK_SAMPLE_COUNT_8_BIT
                        : (samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                        : VK_SAMPLE_COUNT_1_BIT);
}

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect) {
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
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->samples = samples;
    out->bpp = (format == VK_FORMAT_R16G16B16A16_UNORM ||
                format == VK_FORMAT_D32_SFLOAT)
                   ? 4
                   : 4;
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
    const size_t bytes = static_cast<size_t>(kW) * kH * img.bpp * img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};
struct Vertex2 {
    float pos[2];
    float color[3];
};
struct CentVertex {
    float pos[4];
    float attr[4];
};

constexpr uint32_t kRectVerts = 6;
constexpr float kNearMidR = 0.45f * 4.0f / 4.5f;

const Vertex3 kFarRect[kRectVerts] = {
    {{-1.0f, -1.0f, kFarDepth}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, kFarDepth}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, kFarDepth}, {0.0f, 0.0f, 0.0f}},
};
const Vertex3 kFarRect2[kRectVerts] = {
    {{0.0f, -1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, kFarDepth}, {0.9f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, kFarDepth}, {0.9f, 0.0f, 0.0f}},
    {{0.0f, -1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, kFarDepth}, {0.9f, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kFarDepth}, {0.45f, 0.0f, 0.0f}},
};
const Vertex3 kNearRect[kRectVerts] = {
    {{-1.0f, -1.0f, kNearDepth}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, kNearDepth}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, kNearDepth}, {0.0f, 0.0f, 0.0f}},
};
const Vertex3 kNearRect2[kRectVerts] = {
    {{0.0f, -1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
    {{kEdgeNdc, -1.0f, kNearDepth}, {0.45f, 0.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, kNearDepth}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, -1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, kNearDepth}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, 1.0f, kNearDepth}, {kNearMidR, 0.0f, 0.0f}},
};
const Vertex2 kFullRect2[2 * kRectVerts] = {
    {{-1.0f, -1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {0.45f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {0.45f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {0.45f, 0.0f, 0.0f}},
    {{1.0f, -1.0f}, {0.9f, 0.0f, 0.0f}},
    {{1.0f, 1.0f}, {0.9f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {0.45f, 0.0f, 0.0f}},
    {{1.0f, 1.0f}, {0.9f, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {0.45f, 0.0f, 0.0f}},
};

VkShaderModule make_module(GfxContext& ctx, const std::string& name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::vector<uint8_t> blob = read_file_bytes(path);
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

struct PipelineOptions {
    // 0: depth_tri.vert + Vertex3 (24 B), 1: triangle.vert + Vertex2 (20 B),
    // 2: centroid.vert + CentVertex (80 B).
    int vertex_kind = 0;
    std::string frag = "sample_shade.frag.spv";
    uint32_t samples = 4;
    bool sample_shading = true;
    float min_sample_shading = 1.0f;
    bool sample_mask_state = false;
    uint32_t sample_mask = 0;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool depth_test = false;
    bool depth_write = false;
};

const char* vertex_shader_name(int kind) {
    return kind == 2 ? "centroid.vert.spv"
                     : (kind == 1 ? "triangle.vert.spv"
                                  : "depth_tri.vert.spv");
}

VkResult create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                                  const PipelineOptions& o,
                                  VkPipeline* out) {
    VkShaderModule vs = make_module(ctx, vertex_shader_name(o.vertex_kind));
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
    uint32_t stride = o.vertex_kind == 2 ? sizeof(CentVertex)
                     : (o.vertex_kind == 1 ? sizeof(Vertex2) : sizeof(Vertex3));
    VkVertexInputBindingDescription binding{0, stride,
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs;
    if (o.vertex_kind == 2) {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
    } else if (o.vertex_kind == 1) {
        attrs.push_back({0, 0, VK_FORMAT_R32G32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8});
    } else {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12});
    }
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attrs.size());
    vis.pVertexAttributeDescriptions = attrs.data();
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH),
                  0.0f, 1.0f};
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
    const uint32_t mask_word =
        o.sample_mask_state
            ? o.sample_mask
            : (o.samples == 8 ? 0xFFu : (o.samples == 4 ? 0xFu : 1u));
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = sample_bits(o.samples);
    ms.sampleShadingEnable = o.sample_shading ? VK_TRUE : VK_FALSE;
    ms.minSampleShading = o.min_sample_shading;
    ms.pSampleMask = o.sample_mask_state ? &mask_word : nullptr;
    ms.alphaToCoverageEnable =
        o.alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms.alphaToOneEnable = o.alpha_to_one ? VK_TRUE : VK_FALSE;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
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

struct PassObjects {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    Image color;
    Image depth;
    Image resolve;

    void destroy(GfxContext& ctx) {
        if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
        if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &resolve);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
        *this = PassObjects{};
    }
};

bool create_render_pass(GfxContext& ctx, uint32_t samples, bool depth,
                        bool resolve, VkRenderPass* out) {
    VkAttachmentDescription att[3]{};
    const VkSampleCountFlagBits sb = sample_bits(samples);
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sb;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    uint32_t count = 1;
    if (depth) {
        att[count].format = VK_FORMAT_D32_SFLOAT;
        att[count].samples = sb;
        att[count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[count].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++count;
    }
    uint32_t resolve_index = 0;
    if (resolve) {
        resolve_index = count;
        att[count].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[count].samples = VK_SAMPLE_COUNT_1_BIT;
        att[count].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[count].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ++count;
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{resolve_index,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    if (depth) sub.pDepthStencilAttachment = &dref;
    if (resolve) sub.pResolveAttachments = &rref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = count;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool setup_pass(GfxContext& ctx, const PipelineOptions& po, bool depth,
                bool resolve, const void* vb_data, size_t vb_bytes,
                PassObjects* o) {
    if (!create_image(ctx, &o->color, VK_FORMAT_R8G8B8A8_UNORM, po.samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    std::vector<const Image*> views{&o->color};
    if (depth) {
        if (!create_image(ctx, &o->depth, VK_FORMAT_D32_SFLOAT, po.samples,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT))
            return false;
        views.push_back(&o->depth);
    }
    if (resolve) {
        if (!create_image(ctx, &o->resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        views.push_back(&o->resolve);
    }
    if (!create_render_pass(ctx, po.samples, depth, resolve, &o->rp))
        return false;
    std::vector<VkImageView> iviews;
    for (const Image* im : views) iviews.push_back(im->view);
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = o->rp;
    fbi.attachmentCount = static_cast<uint32_t>(iviews.size());
    fbi.pAttachments = iviews.data();
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &o->fb));
    if (create_graphics_pipeline(ctx, o->rp, po, &o->pipeline) != VK_SUCCESS)
        return false;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = vb_bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &o->vb));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, o->vb, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &o->vb_mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, o->vb, o->vb_mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, o->vb_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, vb_data, vb_bytes);
    vkUnmapMemory(ctx.device, o->vb_mem);
    return true;
}

bool submit_draw(GfxContext& ctx, const PassObjects& o, uint32_t vertices,
                 bool depth) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.0f;
    clears[0].color.float32[1] = 0.0f;
    clears[0].color.float32[2] = 0.0f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = depth ? 2u : 1u;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, vertices, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

double edge2d(double ax, double ay, double bx, double by, double px,
              double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

bool is_top_left(double ax, double ay, double bx, double by) {
    const double dx = bx - ax;
    const double dy = by - ay;
    return (dy == 0.0 && dx > 0.0) || dy < 0.0;
}

bool point_in_tri(const double sx[3], const double sy[3], double area,
                  double px, double py) {
    const double e0 = edge2d(sx[1], sy[1], sx[2], sy[2], px, py);
    const double e1 = edge2d(sx[2], sy[2], sx[0], sy[0], px, py);
    const double e2 = edge2d(sx[0], sy[0], sx[1], sy[1], px, py);
    auto inside = [&](double e, int ia, int ib) {
        return e > 0.0 ||
               (e == 0.0 && is_top_left(sx[ia], sy[ia], sx[ib], sy[ib]));
    };
    if (area > 0.0) {
        return inside(e0, 1, 2) && inside(e1, 2, 0) && inside(e2, 0, 1);
    }
    return inside(-e0, 2, 1) && inside(-e1, 0, 2) && inside(-e2, 1, 0);
}

// Select the lowest min(n, popcount(mask)) set bits of an N-bit mask.
uint32_t select_lowest(uint32_t mask, uint32_t samples, uint32_t n) {
    if (n == 0 || n > samples) n = samples;
    uint32_t sel = 0;
    uint32_t picked = 0;
    for (uint32_t s = 0; s < samples && picked < n; ++s) {
        if ((mask & (1u << s)) != 0) {
            sel |= 1u << s;
            ++picked;
        }
    }
    return sel;
}

uint32_t lowest_bit(uint32_t mask, uint32_t samples) {
    for (uint32_t s = 0; s < samples; ++s)
        if ((mask & (1u << s)) != 0) return s;
    return 0;
}

// ---------------------------------------------------------------------------
// Fractional sample-shading model (far full-screen, near left edge)
// ---------------------------------------------------------------------------

bool run_fractional_case(GfxContext& ctx, uint32_t samples,
                         float min_sample_shading, const std::string& tag,
                         bool force_per_sample = false,
                         const char* frag_override = nullptr) {
    PipelineOptions po;
    po.vertex_kind = 0;
    po.frag = frag_override ? frag_override : "sample_shade.frag.spv";
    po.samples = samples;
    po.sample_shading = !force_per_sample;
    po.min_sample_shading = min_sample_shading;
    po.depth_test = true;
    po.depth_write = true;
    // For the sample-qualifier shader the pipeline sample shading state is
    // false; the SPIR-V Sample decoration forces full per-sample shading.
    if (force_per_sample) po.frag = "sample_qual.frag.spv";
    std::vector<uint8_t> vb(2 * sizeof(kFarRect) + 2 * sizeof(kNearRect));
    std::memcpy(vb.data(), kFarRect, sizeof(kFarRect));
    std::memcpy(vb.data() + sizeof(kFarRect), kFarRect2, sizeof(kFarRect2));
    std::memcpy(vb.data() + 2 * sizeof(kFarRect), kNearRect,
                sizeof(kNearRect));
    std::memcpy(vb.data() + 2 * sizeof(kFarRect) + sizeof(kNearRect),
                kNearRect2, sizeof(kNearRect2));
    PassObjects o;
    if (!setup_pass(ctx, po, true, true, vb.data(), vb.size(), &o)) {
        o.destroy(ctx);
        return false;
    }
    if (!submit_draw(ctx, o, kRectVerts * 4, true)) return false;
    std::vector<uint8_t> color, depth, resolve;
    if (!read_image(ctx, o.color, &color) || !read_image(ctx, o.depth, &depth) ||
        !read_image(ctx, o.resolve, &resolve))
        return false;
    write_dump(tag + "_color.bin", color);
    write_dump(tag + "_depth.bin", depth);
    write_dump(tag + "_resolve.bin", resolve);

    uint32_t n_shade;
    if (force_per_sample) {
        n_shade = samples;
    } else if (!po.sample_shading) {
        n_shade = 0;  // pixel centre mode
    } else {
        const double prod = static_cast<double>(min_sample_shading) *
                            static_cast<double>(samples);
        long long n = static_cast<long long>(std::ceil(prod));
        if (n < 1) n = 1;
        if (n > static_cast<long long>(samples)) n = samples;
        n_shade = static_cast<uint32_t>(n);
    }

    std::vector<uint8_t> want_color(
        static_cast<size_t>(kW) * kH * 4 * samples, 0);
    std::vector<uint8_t> want_depth(
        static_cast<size_t>(kW) * kH * 4 * samples, 0);
    std::vector<uint8_t> want_resolve(static_cast<size_t>(kW) * kH * 4, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    const float clear_depth = 1.0f;
    std::vector<Vertex3> tris;
    tris.insert(tris.end(), kFarRect, kFarRect + kRectVerts);
    tris.insert(tris.end(), kFarRect2, kFarRect2 + kRectVerts);
    tris.insert(tris.end(), kNearRect, kNearRect + kRectVerts);
    tris.insert(tris.end(), kNearRect2, kNearRect2 + kRectVerts);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s) {
                const size_t off = (p * samples + s) * 4;
                std::memcpy(want_color.data() + off, clear, 4);
                std::memcpy(want_depth.data() + off, &clear_depth, 4);
            }
            for (size_t t = 0; t + 2 < tris.size(); t += 3) {
                const Vertex3* tv = tris.data() + t;
                double sx[3], sy[3];
                for (int i = 0; i < 3; ++i) {
                    sx[i] = (static_cast<double>(tv[i].pos[0]) * 0.5 + 0.5) *
                            static_cast<double>(kW);
                    sy[i] = (static_cast<double>(tv[i].pos[1]) * 0.5 + 0.5) *
                            static_cast<double>(kH);
                }
                const double area = edge2d(sx[0], sy[0], sx[1], sy[1],
                                           sx[2], sy[2]);
                if (std::fabs(area) < 1e-12) continue;
                uint32_t cov = 0;
                for (uint32_t s = 0; s < samples; ++s) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    if (point_in_tri(sx, sy, area,
                                     static_cast<double>(x) + ox,
                                     static_cast<double>(y) + oy))
                        cov |= 1u << s;
                }
                if (cov == 0) continue;
                const uint32_t sel =
                    n_shade ? select_lowest(cov, samples, n_shade) : cov;
                const uint32_t first = lowest_bit(sel, samples);
                const uint32_t unshaded = cov & ~sel;
                const float tri_d = depth_from_24(depth24_from_float(
                    tv[0].pos[2]));
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((sel & (1u << s)) == 0) continue;
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    const double px = static_cast<double>(x) + ox;
                    const double py = static_cast<double>(y) + oy;
                    const double e0 = edge2d(sx[1], sy[1], sx[2], sy[2], px,
                                             py);
                    const double e1 = edge2d(sx[2], sy[2], sx[0], sy[0], px,
                                             py);
                    const double e2 = edge2d(sx[0], sy[0], sx[1], sy[1], px,
                                             py);
                    const double r =
                        (e0 / area) * tv[0].color[0] +
                        (e1 / area) * tv[1].color[0] +
                        (e2 / area) * tv[2].color[0];
                    uint8_t rgba[4];
                    sample_shade_color(s, ox, oy, static_cast<float>(r), rgba);
                    const uint32_t wm = (1u << s) |
                        (s == first ? unshaded : 0u);
                    for (uint32_t u = 0; u < samples; ++u) {
                        if ((wm & (1u << u)) == 0) continue;
                        const size_t off = (p * samples + u) * 4;
                        float dst_d = 0.0f;
                        std::memcpy(&dst_d, want_depth.data() + off, 4);
                        if (tri_d < dst_d) {
                            std::memcpy(want_color.data() + off, rgba, 4);
                            std::memcpy(want_depth.data() + off, &tri_d, 4);
                        }
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                uint32_t sum = 0;
                for (uint32_t s = 0; s < samples; ++s)
                    sum += want_color[(p * samples + s) * 4 + c];
                want_resolve[p * 4 + c] =
                    static_cast<uint8_t>((sum + samples / 2) / samples);
            }
        }
    }
    EXPECT(color == want_color,
           (tag + " fractional per-sample colour model").c_str());
    EXPECT(depth == want_depth,
           (tag + " fractional per-sample depth model").c_str());
    EXPECT(resolve == want_resolve,
           (tag + " fractional exact resolve model").c_str());

    // Directed evidence: at a fully covered interior pixel (0,7), an
    // unshaded covered sample must carry the lowest selected sample's colour
    // bytes (in particular its gl_SamplePosition/SampleID bytes).
    if (po.sample_shading && n_shade > 0 && n_shade < samples) {
        const uint32_t full =
            samples == 8 ? 0xFFu : ((1u << samples) - 1u);
        const uint32_t sel = select_lowest(full, samples, n_shade);
        const uint32_t first = lowest_bit(sel, samples);
        const uint32_t unshaded = full & ~sel;
        if (unshaded != 0) {
            const uint32_t t = lowest_bit(unshaded, samples);
            const size_t p = static_cast<size_t>(kH - 1) * kW;
            const size_t off_first = (p * samples + first) * 4;
            const size_t off_t = (p * samples + t) * 4;
            EXPECT(std::memcmp(color.data() + off_first,
                               color.data() + off_t, 4) == 0,
                   (tag + " unshaded sample replicates first selected "
                          "record").c_str());
        }
    }
    std::printf("%s: %ux min=%.2f -> %u shaded sample(s)/pixel, %zu colour "
                "bytes, %zu depth bytes, %zu resolve bytes\n",
                tag.c_str(), samples,
                static_cast<double>(min_sample_shading), n_shade,
                color.size(), depth.size(), resolve.size());
    o.destroy(ctx);
    return true;
}

// Fractional sample shading with gl_SampleMask output dropping odd samples on
// a full-screen rect: even samples are written, odd samples stay clear.
bool run_fractional_mask_case(GfxContext& ctx, uint32_t samples,
                              float min_sample_shading,
                              const std::string& tag) {
    PipelineOptions po;
    po.vertex_kind = 1;
    po.frag = "sample_mask.frag.spv";
    po.samples = samples;
    po.sample_shading = true;
    po.min_sample_shading = min_sample_shading;
    PassObjects o;
    if (!setup_pass(ctx, po, false, false, kFullRect2, sizeof(kFullRect2),
                    &o)) {
        o.destroy(ctx);
        return false;
    }
    if (!submit_draw(ctx, o, kRectVerts * 2, false)) return false;
    std::vector<uint8_t> color;
    if (!read_image(ctx, o.color, &color)) return false;
    write_dump(tag + "_color.bin", color);
    std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4 * samples, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    std::vector<Vertex2> tris(kFullRect2, kFullRect2 + 2 * kRectVerts);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s)
                std::memcpy(want.data() + (p * samples + s) * 4, clear, 4);
            for (size_t t = 0; t + 2 < tris.size(); t += 3) {
                const Vertex2* tv = tris.data() + t;
                double sx[3], sy[3];
                for (int i = 0; i < 3; ++i) {
                    sx[i] = (static_cast<double>(tv[i].pos[0]) * 0.5 + 0.5) *
                            static_cast<double>(kW);
                    sy[i] = (static_cast<double>(tv[i].pos[1]) * 0.5 + 0.5) *
                            static_cast<double>(kH);
                }
                const double area = edge2d(sx[0], sy[0], sx[1], sy[1],
                                           sx[2], sy[2]);
                if (std::fabs(area) < 1e-12) continue;
                uint32_t cov = 0;
                for (uint32_t s = 0; s < samples; ++s) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    if (point_in_tri(sx, sy, area,
                                     static_cast<double>(x) + ox,
                                     static_cast<double>(y) + oy))
                        cov |= 1u << s;
                }
                if (cov == 0) continue;
                const uint32_t mask_in =
                    cov & (samples == 8 ? 0xFFu : 0xFu);
                const uint32_t mask_out = mask_in & 0x55u;
                uint8_t rgba[4];
                rgba[0] = unorm8f(static_cast<float>(mask_in) / 256.0f);
                rgba[1] = unorm8f(0.25f);
                rgba[2] = unorm8f(0.5f);
                rgba[3] = 255;
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((mask_out & (1u << s)) == 0) continue;
                    std::memcpy(want.data() + (p * samples + s) * 4, rgba, 4);
                }
            }
        }
    }
    EXPECT(color == want, (tag + " fractional sample mask model").c_str());
    std::printf("%s: %ux min=%.2f sample mask even-only model ok\n",
                tag.c_str(), samples,
                static_cast<double>(min_sample_shading));
    o.destroy(ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Centroid interpolation model (thin diagonal triangle with perspective w)
// ---------------------------------------------------------------------------

struct TriModel {
    double sx[3] = {0, 0, 0};
    double sy[3] = {0, 0, 0};
    double w[3] = {1, 1, 1};
    double attr[3] = {0, 0, 0};
    double area = 0.0;
};

CentVertex make_cent_vertex(double screen_x, double screen_y, double w,
                            double attr) {
    CentVertex v{};
    const double nx = screen_x / (kW * 0.5) - 1.0;
    const double ny = screen_y / (kH * 0.5) - 1.0;
    v.pos[0] = static_cast<float>(nx * w);
    v.pos[1] = static_cast<float>(ny * w);
    v.pos[2] = static_cast<float>(0.5 * w);
    v.pos[3] = static_cast<float>(w);
    for (int c = 0; c < 4; ++c)
        v.attr[c] = static_cast<float>(attr);
    return v;
}

TriModel make_cent_tri() {
    TriModel t;
    const double sxs[3] = {0.0, 8.0, 0.0};
    const double sys[3] = {0.0, 0.0, 8.0};
    const double ws[3] = {1.0, 2.0, 4.0};
    const double attrs[3] = {0.1875, 0.9375, 0.6875};
    for (int i = 0; i < 3; ++i) {
        t.sx[i] = sxs[i];
        t.sy[i] = sys[i];
        t.w[i] = ws[i];
        t.attr[i] = attrs[i];
    }
    t.area = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], t.sx[2], t.sy[2]);
    return t;
}

uint32_t tri_mask_at(const TriModel& t, uint32_t samples, uint32_t x,
                     uint32_t y) {
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        float ox, oy;
        sample_pos(samples, s, &ox, &oy);
        if (point_in_tri(t.sx, t.sy, t.area,
                         static_cast<double>(x) + ox,
                         static_cast<double>(y) + oy))
            mask |= 1u << s;
    }
    return mask;
}

double tri_persp(const TriModel& t, double px, double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    const double l0 = e0 / t.area;
    const double l1 = e1 / t.area;
    const double l2 = e2 / t.area;
    const double den = l0 / t.w[0] + l1 / t.w[1] + l2 / t.w[2];
    if (std::fabs(den) < 1e-12) return 0.0;
    return (l0 * t.attr[0] / t.w[0] + l1 * t.attr[1] / t.w[1] +
            l2 * t.attr[2] / t.w[2]) /
           den;
}

double tri_linear(const TriModel& t, double px, double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    return (e0 / t.area) * t.attr[0] + (e1 / t.area) * t.attr[1] +
           (e2 / t.area) * t.attr[2];
}

bool run_centroid_case(GfxContext& ctx, uint32_t samples, bool sample_shading,
                       float min_sample_shading, const std::string& tag) {
    PipelineOptions po;
    po.vertex_kind = 2;
    po.frag = "centroid.frag.spv";
    po.samples = samples;
    po.sample_shading = sample_shading;
    po.min_sample_shading = min_sample_shading;
    CentVertex verts[3];
    const double sxs[3] = {0.0, 8.0, 0.0};
    const double sys[3] = {0.0, 0.0, 8.0};
    const double ws[3] = {1.0, 2.0, 4.0};
    const double attrs[3] = {0.1875, 0.9375, 0.6875};
    for (int i = 0; i < 3; ++i)
        verts[i] = make_cent_vertex(sxs[i], sys[i], ws[i], attrs[i]);
    PassObjects o;
    if (!setup_pass(ctx, po, false, true, verts, sizeof(verts), &o)) {
        o.destroy(ctx);
        return false;
    }
    if (!submit_draw(ctx, o, 3, false)) return false;
    std::vector<uint8_t> color, resolve;
    if (!read_image(ctx, o.color, &color) || !read_image(ctx, o.resolve, &resolve))
        return false;
    write_dump(tag + "_color.bin", color);
    write_dump(tag + "_resolve.bin", resolve);

    uint32_t n_shade = 0;
    if (sample_shading) {
        const double prod = static_cast<double>(min_sample_shading) *
                            static_cast<double>(samples);
        long long n = static_cast<long long>(std::ceil(prod));
        if (n < 1) n = 1;
        if (n > static_cast<long long>(samples)) n = samples;
        n_shade = static_cast<uint32_t>(n);
    }
    const TriModel tri = make_cent_tri();
    std::vector<uint8_t> want_color(
        static_cast<size_t>(kW) * kH * 4 * samples, 0);
    std::vector<uint8_t> want_resolve(static_cast<size_t>(kW) * kH * 4, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    uint32_t centroid_vs_center_diff = 0;
    uint32_t sample_vs_center_diff = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s)
                std::memcpy(want_color.data() + (p * samples + s) * 4,
                            clear, 4);
            const uint32_t cov = tri_mask_at(tri, samples, x, y);
            if (cov != 0) {
                // Non-sample-shaded: smooth at pixel centre, centroid inputs
                // at the averaged covered-sample centroid; sample-shaded: all
                // inputs at each selected sample (centroid matches sample).
                uint32_t sel = cov;
                uint32_t first = lowest_bit(cov, samples);
                if (n_shade != 0) {
                    sel = select_lowest(cov, samples, n_shade);
                    first = lowest_bit(sel, samples);
                }
                const float flat_term =
                    static_cast<float>(tri.attr[0]) > 0.5f ? 0.25f : 0.0f;
                if (n_shade == 0) {
                    uint8_t rgba[4];
                    const double center_persp =
                        tri_persp(tri, x + 0.5, y + 0.5);
                    double fox, foy;
                    averaged_centroid(samples, cov, &fox, &foy);
                    const double cent_persp =
                        tri_persp(tri, x + fox, y + foy);
                    const double cent_linear =
                        tri_linear(tri, x + fox, y + foy);
                    rgba[0] = unorm8f(band_gradient(
                        static_cast<float>(cent_persp)));
                    rgba[1] = unorm8f(band_gradient(
                        static_cast<float>(cent_linear)));
                    rgba[2] = unorm8f(band_gradient(
                        static_cast<float>(center_persp)));
                    rgba[3] = unorm8f(
                        flat_term +
                        (cent_persp > 0.5 ? 0.5f : 0.0f));
                    if (rgba[0] != rgba[2]) ++centroid_vs_center_diff;
                    for (uint32_t s = 0; s < samples; ++s) {
                        if ((cov & (1u << s)) != 0)
                            std::memcpy(
                                want_color.data() + (p * samples + s) * 4,
                                rgba, 4);
                    }
                } else {
                    const uint8_t center_band = unorm8f(band_gradient(
                        static_cast<float>(
                            tri_persp(tri, x + 0.5, y + 0.5))));
                    for (uint32_t s = 0; s < samples; ++s) {
                        if ((sel & (1u << s)) == 0) continue;
                        float ox, oy;
                        sample_pos(samples, s, &ox, &oy);
                        uint8_t rgba[4];
                        const double persp =
                            tri_persp(tri, x + ox, y + oy);
                        const double lin =
                            tri_linear(tri, x + ox, y + oy);
                        rgba[0] = unorm8f(band_gradient(
                            static_cast<float>(persp)));
                        rgba[1] = unorm8f(band_gradient(
                            static_cast<float>(lin)));
                        rgba[2] = unorm8f(band_gradient(
                            static_cast<float>(persp)));
                        rgba[3] = unorm8f(
                            flat_term +
                            (persp > 0.5 ? 0.5f : 0.0f));
                        if (rgba[2] != center_band)
                            ++sample_vs_center_diff;
                        // first selected record owns unshaded covered samples;
                        // each selected sample owns its own record.
                        const uint32_t write =
                            (1u << s) |
                            (s == first ? (cov & ~sel) : 0u);
                        for (uint32_t t = 0; t < samples; ++t) {
                            if ((write & (1u << t)) != 0)
                                std::memcpy(
                                    want_color.data() +
                                        (p * samples + t) * 4,
                                    rgba, 4);
                        }
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                uint32_t sum = 0;
                for (uint32_t s = 0; s < samples; ++s)
                    sum += want_color[(p * samples + s) * 4 + c];
                want_resolve[p * 4 + c] =
                    static_cast<uint8_t>((sum + samples / 2) / samples);
            }
        }
    }
    EXPECT(color == want_color,
           (tag + " centroid per-sample colour model").c_str());
    EXPECT(resolve == want_resolve,
           (tag + " centroid exact resolve model").c_str());
    if (!sample_shading) {
        EXPECT(centroid_vs_center_diff > 0,
               (tag + " centroid differs from pixel-centre interpolation").c_str());
    } else if (n_shade > 0 && n_shade < samples) {
        EXPECT(sample_vs_center_diff > 0,
               (tag + " sample shading evaluated at selected sample").c_str());
    }
    std::printf("%s: %ux centroid%s min=%.2f -> %zu colour bytes, %zu "
                "resolve bytes; center/centroid band diffs=%u sample/center "
                "band diffs=%u\n",
                tag.c_str(), samples,
                sample_shading ? "+sample-shading" : "",
                static_cast<double>(min_sample_shading), color.size(),
                resolve.size(), centroid_vs_center_diff,
                sample_vs_center_diff);
    o.destroy(ctx);
    return true;
}

bool test_validation(GfxContext& ctx) {
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &features);
    EXPECT(features.sampleRateShading == VK_TRUE,
           "sampleRateShading advertised");
    VkRenderPass rp1 = VK_NULL_HANDLE;
    VkRenderPass rp4 = VK_NULL_HANDLE;
    VkRenderPass rp8 = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 1, false, false, &rp1) ||
        !create_render_pass(ctx, 4, false, false, &rp4) ||
        !create_render_pass(ctx, 8, false, false, &rp8))
        return false;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float bad_mins[] = {0.0f, -0.25f, 1.0001f, 1.5f, nan, inf};
    for (float v : bad_mins) {
        PipelineOptions bad;
        bad.samples = 4;
        bad.sample_shading = true;
        bad.min_sample_shading = v;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "invalid minSampleShading rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    const float good_mins[] = {0.1f, 0.25f, 0.5f, 0.75f, 1.0f};
    for (float v : good_mins) {
        for (VkRenderPass rp : {rp4, rp8}) {
            PipelineOptions good;
            good.samples = rp == rp4 ? 4 : 8;
            good.sample_shading = true;
            good.min_sample_shading = v;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_graphics_pipeline(ctx, rp, good, &p) ==
                       VK_SUCCESS,
                   "fractional minSampleShading in (0,1] accepted");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        }
    }
    {
        PipelineOptions off;
        off.samples = 4;
        off.sample_shading = false;
        off.min_sample_shading = 0.5f;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, off, &p) == VK_SUCCESS,
               "minSampleShading ignored when sampleShadingEnable false");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions atc;
        atc.samples = 4;
        atc.sample_shading = false;
        atc.alpha_to_coverage = true;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, atc, &p) == VK_SUCCESS,
               "4x alpha-to-coverage accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        atc.samples = 1;
        EXPECT(create_graphics_pipeline(ctx, rp1, atc, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "1x alpha-to-coverage rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions ato;
        ato.samples = 4;
        ato.sample_shading = false;
        ato.alpha_to_one = true;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, ato, &p) == VK_SUCCESS,
               "4x alpha-to-one accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        ato.samples = 1;
        EXPECT(create_graphics_pipeline(ctx, rp1, ato, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "1x alpha-to-one rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions cd;
        cd.vertex_kind = 2;
        cd.frag = "centroid_deriv_bad.frag.spv";
        cd.samples = 4;
        cd.sample_shading = false;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, cd, &p) == VK_SUCCESS,
               "centroid input with derivatives accepted (unqualified plane)");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions ok;
        ok.frag = "sample_qual.frag.spv";
        ok.samples = 4;
        ok.sample_shading = false;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, ok, &p) == VK_SUCCESS,
               "SPIR-V Sample input qualifier accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    vkDestroyRenderPass(ctx.device, rp1, nullptr);
    vkDestroyRenderPass(ctx.device, rp4, nullptr);
    vkDestroyRenderPass(ctx.device, rp8, nullptr);
    std::printf("centroid_fractional: validation matrix PASS\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_centroid_fractional: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("centroid_fractional device: %s\n", props.deviceName);
    if (const char* out = std::getenv("AURORA_VK_CENTROID_OUT"))
        g_outdir = out;
    g_rtl_subset = std::getenv("AURORA_VK_CENTROID_RTL") != nullptr;
    bool ok = true;
    ok = ok && test_validation(ctx);

    const struct {
        uint32_t samples;
        float min;
        const char* tag;
        bool in_rtl_subset;
    } frac_cases[] = {
        {4, 0.25f, "frac4_min025", true},
        {4, 0.50f, "frac4_min050", false},
        {4, 0.75f, "frac4_min075", true},
        {4, 1.00f, "frac4_min100", false},
        {8, 0.25f, "frac8_min025", false},
        {8, 0.50f, "frac8_min050", true},
        {8, 0.75f, "frac8_min075", false},
        {8, 1.00f, "frac8_min100", false},
    };
    for (const auto& c : frac_cases) {
        if (g_rtl_subset && !c.in_rtl_subset) continue;
        ok = ok && run_fractional_case(ctx, c.samples, c.min, c.tag);
    }
    if (!g_rtl_subset) {
        ok = ok && run_fractional_mask_case(ctx, 4, 0.25f, "mask4_min025");
        ok = ok && run_fractional_mask_case(ctx, 8, 0.75f, "mask8_min075");
        ok = ok && run_centroid_case(ctx, 8, false, 1.0f, "cent8_nonshaded");
        ok = ok && run_fractional_case(ctx, 4, 0.0f, "samplequal4", true);
        ok = ok && run_fractional_case(ctx, 8, 0.0f, "samplequal8", true);
    } else {
        ok = ok && run_fractional_mask_case(ctx, 4, 0.25f, "mask4_min025");
    }
    ok = ok && run_centroid_case(ctx, 4, false, 1.0f, "cent4_nonshaded");
    ok = ok && run_centroid_case(ctx, 8, true, 0.5f, "cent8_shaded_min050");
    if (!g_rtl_subset) {
        ok = ok && run_centroid_case(ctx, 4, true, 0.75f, "cent4_shaded_min075");
    }

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_centroid_fractional: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_centroid_fractional: PASS\n");
    return 0;
}
