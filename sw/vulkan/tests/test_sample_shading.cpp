// G6.5 per-sample shading / sample builtins tests for Aurora host and RTL.
//
// Exercises 4x and 8x MSAA with VkPipelineMultisampleStateCreateInfo
// sampleShadingEnable = VK_TRUE and minSampleShading = 1.0:
//   * gl_SampleID / gl_SamplePosition in a fragment shader, with smooth
//     varying interpolation evaluated at each sample position;
//   * per-sample depth test/write where the edge pixel keeps both near and
//     far samples, verified through the per-sample colour, D32 depth array
//     and exact Nx->1x render-pass resolve;
//   * gl_SampleMaskIn and gl_SampleMask output behavior, and the pipeline
//     sample mask with per-sample shading;
//   * the non-sample-shaded 4x/8x path (one fragment per pixel at the pixel
//     centre) remains unchanged;
//   * loud rejection of out-of-range minSampleShading and 1x alpha flags.
// Every case is checked against an independent fixed-pattern model. When
// AURORA_VK_SAMPLE_SHADING_OUT is set, every attachment is dumped for the
// RefBackend-vs-RTL byte differential driver.
#include <vulkan/vulkan.h>

#include <cmath>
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

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr float kEdgeNdc = 0.125f;   // screen x = 4.5 in the 8x8 viewport
constexpr float kEdgeScreen = static_cast<float>(kW) / 2.0f + 0.5f;
// Near/far depths chosen so the 24-bit fixed-point viewport transform and the
// host float path quantise to identical D32 values (0.625 / 0.875).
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

void sample_shade_color(uint32_t samples, uint32_t id, float pos_x, float pos_y,
                        uint32_t sample_id, float color_r, uint8_t out[4]) {
    (void)samples;
    (void)id;
    out[0] = unorm8f(band_gradient(color_r));
    out[1] = unorm8f(pos_x);
    out[2] = unorm8f(pos_y);
    out[3] = unorm8f((2.0f * static_cast<float>(sample_id) + 1.0f) / 32.0f);
}

void write_dump(const std::string& dir, const std::string& name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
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
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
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
    out->aspect = aspect;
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
    const size_t bytes = static_cast<size_t>(kW) * kH * 4 * img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

struct Vertex2 {
    float pos[2];
    float color[3];
};
struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kRectVerts = 6;

constexpr float kNearMidR = 0.45f * 4.0f / 4.5f;

// Rectangles are split along the vertical line at screen x = 8 (clip x = 0)
// so no pixel has samples covered by both triangles; gl_SampleMaskIn is then
// the per-primitive coverage mask of the whole rectangle in that pixel.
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
const Vertex2 kLeftRect2[2 * kRectVerts] = {
    {{-1.0f, -1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {kNearMidR, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {kNearMidR, 0.0f, 0.0f}},
    {{-1.0f, -1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {kNearMidR, 0.0f, 0.0f}},
    {{-1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {kNearMidR, 0.0f, 0.0f}},
    {{kEdgeNdc, -1.0f}, {0.45f, 0.0f, 0.0f}},
    {{kEdgeNdc, 1.0f}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, -1.0f}, {kNearMidR, 0.0f, 0.0f}},
    {{kEdgeNdc, 1.0f}, {0.45f, 0.0f, 0.0f}},
    {{0.0f, 1.0f}, {kNearMidR, 0.0f, 0.0f}},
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
    bool pos3 = false;            // depth_tri.vert (vec3 position + depth)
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

VkResult create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                                  const PipelineOptions& o,
                                  VkPipeline* out) {
    VkShaderModule vs = make_module(ctx, o.pos3 ? "depth_tri.vert.spv"
                                                : "triangle.vert.spv");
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
    const uint32_t stride = o.pos3 ? sizeof(Vertex3) : sizeof(Vertex2);
    VkVertexInputBindingDescription binding{0, stride,
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, o.pos3 ? VK_FORMAT_R32G32B32_SFLOAT
                             : VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(o.pos3 ? 3 * sizeof(float)
                                             : 2 * sizeof(float))};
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
    ms.alphaToCoverageEnable = o.alpha_to_coverage ? VK_TRUE : VK_FALSE;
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

// The render pass must be recorded inside a begun command buffer; wrap the
// draw so setup stays simple.
bool submit_draw(GfxContext& ctx, const PassObjects& o, uint32_t vertices,
                 bool depth) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clears[2]{};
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

// Coverage mask of one triangle of a Vertex2 rectangle at pixel (x,y). The
// vertices are clip-space (w=1), matching triangle.vert and the rasterizers.
uint32_t tri_mask_v2(const Vertex2* vb, uint32_t tri, uint32_t x, uint32_t y,
                     uint32_t samples) {
    double sx[3], sy[3];
    for (int k = 0; k < 3; ++k) {
        const Vertex2& v = vb[tri * 3 + k];
        sx[k] = (static_cast<double>(v.pos[0]) * 0.5 + 0.5) * kW;
        sy[k] = (static_cast<double>(v.pos[1]) * 0.5 + 0.5) * kH;
    }
    const double area =
        edge2d(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if (std::fabs(area) < 1e-12) return 0;
    auto top_left = [](double ax, double ay, double bx, double by) {
        const double dx = bx - ax;
        const double dy = by - ay;
        return (dy == 0.0 && dx > 0.0) || dy < 0.0;
    };
    auto inside = [&](double e, int ia, int ib) {
        return e > 0.0 ||
               (e == 0.0 && top_left(sx[ia], sy[ia], sx[ib], sy[ib]));
    };
    auto test = [&](double px, double py) {
        const double e0 = edge2d(sx[1], sy[1], sx[2], sy[2], px, py);
        const double e1 = edge2d(sx[2], sy[2], sx[0], sy[0], px, py);
        const double e2 = edge2d(sx[0], sy[0], sx[1], sy[1], px, py);
        if (area > 0.0) {
            return inside(e0, 1, 2) && inside(e1, 2, 0) &&
                   inside(e2, 0, 1);
        }
        return inside(-e0, 2, 1) && inside(-e1, 0, 2) &&
               inside(-e2, 1, 0);
    };
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        float ox, oy;
        sample_pos(samples, s, &ox, &oy);
        if (test(static_cast<double>(x) + ox,
                 static_cast<double>(y) + oy))
            mask |= 1u << s;
    }
    return mask;
}

// Model: far full-screen rect then near left rect (screen x < kEdgeScreen) with
// depth LESS/WRITE, either sample-shaded (per-sample colors) or pixel-shaded
// (one center evaluation written to every covered sample).
bool run_depth_case(GfxContext& ctx, uint32_t samples, bool sample_shading,
                    const std::string& tag, const std::string& outdir,
                    bool implicit_sample_id = false) {
    PipelineOptions po;
    po.pos3 = true;
    po.samples = samples;
    po.sample_shading = sample_shading;
    po.min_sample_shading = 1.0f;
    po.depth_test = true;
    po.depth_write = true;
    // SampleId/SamplePosition in the shader interface imply sample shading
    // with minSampleShading 1.0 even when sampleShadingEnable is false.
    const bool effective_sample_shading = sample_shading || implicit_sample_id;
    po.frag = effective_sample_shading ? "sample_shade.frag.spv"
                                       : "sample_plain.frag.spv";
    std::vector<uint8_t> vb(2 * sizeof(kFarRect) + 2 * sizeof(kNearRect));
    std::memcpy(vb.data(), kFarRect, sizeof(kFarRect));
    std::memcpy(vb.data() + sizeof(kFarRect), kFarRect2, sizeof(kFarRect2));
    std::memcpy(vb.data() + 2 * sizeof(kFarRect), kNearRect,
                sizeof(kNearRect));
    std::memcpy(vb.data() + 2 * sizeof(kFarRect) + sizeof(kNearRect),
                kNearRect2, sizeof(kNearRect2));
    PassObjects o;
    if (!setup_pass(ctx, po, true, true, vb.data(), vb.size(), &o))
        return false;
    if (!submit_draw(ctx, o, kRectVerts * 4, true)) return false;
    std::vector<uint8_t> color, depth, resolve;
    if (!read_image(ctx, o.color, &color) || !read_image(ctx, o.depth, &depth) ||
        !read_image(ctx, o.resolve, &resolve))
        return false;
    write_dump(outdir, tag + "_color.bin", color);
    write_dump(outdir, tag + "_depth.bin", depth);
    write_dump(outdir, tag + "_resolve.bin", resolve);

    std::vector<uint8_t> want_color(static_cast<size_t>(kW) * kH * 4 * samples,
                                    0);
    std::vector<uint8_t> want_depth(static_cast<size_t>(kW) * kH * 4 * samples,
                                    0);
    std::vector<uint8_t> want_resolve(static_cast<size_t>(kW) * kH * 4, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    const float clear_depth = 1.0f;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s) {
                float ox, oy;
                sample_pos(samples, s, &ox, &oy);
                const size_t off = (p * samples + s) * 4;
                std::memcpy(want_color.data() + off, clear, 4);
                std::memcpy(want_depth.data() + off, &clear_depth, 4);
            }
            // Far full-screen pass.
            if (effective_sample_shading) {
                for (uint32_t s = 0; s < samples; ++s) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    const float sx = static_cast<float>(x) + ox;
                    uint8_t rgba[4];
                    sample_shade_color(samples, 0, ox, oy, s,
                                       0.9f * sx / static_cast<float>(kW),
                                       rgba);
                    const size_t off = (p * samples + s) * 4;
                    std::memcpy(want_color.data() + off, rgba, 4);
                    const float d = depth_from_24(depth24_from_float(kFarDepth));
                    std::memcpy(want_depth.data() + off, &d, 4);
                }
            } else {
                const float sx = static_cast<float>(x) + 0.5f;
                uint8_t rgba[4];
                sample_shade_color(samples, 0, 0.5f, 0.5f, 0,
                                   0.9f * sx / static_cast<float>(kW), rgba);
                const float d = depth_from_24(depth24_from_float(kFarDepth));
                for (uint32_t s = 0; s < samples; ++s) {
                    const size_t off = (p * samples + s) * 4;
                    std::memcpy(want_color.data() + off, rgba, 4);
                    std::memcpy(want_depth.data() + off, &d, 4);
                }
            }
            // Near left rect (screen x < kEdgeScreen) covers a subset of samples at
            // column 8 and all samples at columns 0..7.
            if (effective_sample_shading) {
                for (uint32_t s = 0; s < samples; ++s) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    const float sx = static_cast<float>(x) + ox;
                    if (sx >= kEdgeScreen) continue;
                    uint8_t rgba[4];
                    sample_shade_color(samples, 0, ox, oy, s,
                                       0.45f * sx / kEdgeScreen, rgba);
                    const size_t off = (p * samples + s) * 4;
                    std::memcpy(want_color.data() + off, rgba, 4);
                    const float d = depth_from_24(depth24_from_float(kNearDepth));
                    std::memcpy(want_depth.data() + off, &d, 4);
                }
            } else {
                for (uint32_t s = 0; s < samples; ++s) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    if (static_cast<float>(x) + ox >= kEdgeScreen) continue;
                    const float sx = static_cast<float>(x) + 0.5f;
                    uint8_t rgba[4];
                    sample_shade_color(samples, 0, 0.5f, 0.5f, 0,
                                       0.45f * sx / kEdgeScreen, rgba);
                    const size_t off = (p * samples + s) * 4;
                    std::memcpy(want_color.data() + off, rgba, 4);
                    const float d = depth_from_24(depth24_from_float(kNearDepth));
                    std::memcpy(want_depth.data() + off, &d, 4);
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
    EXPECT(color == want_color, (tag + " per-sample colour model").c_str());
    EXPECT(depth == want_depth, (tag + " per-sample depth model").c_str());
    EXPECT(resolve == want_resolve,
           (tag + " exact resolve average model").c_str());

    // Explicit edge and interior assertions.
    const uint32_t edge_x = kW / 2;
    uint32_t edge_winning_depth = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        float ox, oy;
        sample_pos(samples, s, &ox, &oy);
        const float* dp = reinterpret_cast<const float*>(
            depth.data() + (((kH / 2) * kW + edge_x) * samples + s) * 4);
        const bool near = (static_cast<float>(edge_x) + ox < kEdgeScreen);
        if (near) ++edge_winning_depth;
        EXPECT(std::fabs(*dp - (near ? kNearDepth : kFarDepth)) < 1e-5f,
               (tag + " edge sample depth split").c_str());
    }
    EXPECT(edge_winning_depth > 0 && edge_winning_depth < samples,
           (tag + " edge pixel keeps both near and far samples").c_str());
    const uint8_t* r_edge = resolve.data() + ((kH / 2) * kW + edge_x) * 4;
    std::printf("%s: edge depth near=%u/%u, resolve=(%u,%u,%u,%u)\n",
                tag.c_str(), edge_winning_depth, samples, r_edge[0], r_edge[1],
                r_edge[2], r_edge[3]);
    o.destroy(ctx);
    return true;
}

// Model: left rect (screen x < kEdgeScreen) with sample_mask.frag, which reads
// gl_SampleMaskIn[0] into R and writes gl_SampleMask[0] = mask & 0x55 so odd
// sample bits are dropped. With use_pipe_mask the pipeline sample mask is
// 0x5 / 0x55.
bool run_mask_case(GfxContext& ctx, uint32_t samples, bool use_pipe_mask,
                   const std::string& tag, const std::string& outdir) {
    PipelineOptions po;
    po.pos3 = false;
    po.samples = samples;
    po.sample_shading = true;
    po.min_sample_shading = 1.0f;
    po.frag = "sample_mask.frag.spv";
    const uint32_t pmask = use_pipe_mask
                               ? (samples == 8 ? 0x55u : 0x5u)
                               : (samples == 8 ? 0xFFu : 0xFu);
    po.sample_mask_state = true;
    po.sample_mask = pmask;
    const void* vb_data = use_pipe_mask
                              ? static_cast<const void*>(kFullRect2)
                              : static_cast<const void*>(kLeftRect2);
    const size_t vb_bytes =
        use_pipe_mask ? sizeof(kFullRect2) : sizeof(kLeftRect2);
    const uint32_t vb_verts = kRectVerts * 2;
    PassObjects o;
    if (!setup_pass(ctx, po, false, false, vb_data, vb_bytes, &o))
        return false;
    if (!submit_draw(ctx, o, vb_verts, false)) return false;
    std::vector<uint8_t> color;
    if (!read_image(ctx, o.color, &color)) return false;
    write_dump(outdir, tag + "_color.bin", color);

    std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4 * samples, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    const Vertex2* rect = use_pipe_mask ? kFullRect2 : kLeftRect2;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            uint32_t tmask[4] = {0, 0, 0, 0};
            for (uint32_t t = 0; t < 4; ++t)
                tmask[t] = tri_mask_v2(rect, t, x, y, samples);
            for (uint32_t s = 0; s < samples; ++s) {
                uint8_t rgba[4];
                std::memcpy(rgba, clear, 4);
                uint32_t owner = 0xFFFFFFFFu;
                for (uint32_t t = 0; t < 4; ++t) {
                    if ((tmask[t] & (1u << s)) != 0) {
                        owner = t;
                        break;
                    }
                }
                if (owner != 0xFFFFFFFFu) {
                    const uint32_t mask_in = tmask[owner] & pmask;
                    const uint32_t out_mask = mask_in & 0x55u;
                    if ((out_mask & (1u << s)) != 0) {
                        rgba[0] = unorm8f(
                            static_cast<float>(mask_in & 0xFFu) / 256.0f);
                        rgba[1] = unorm8f(0.25f);
                        rgba[2] = unorm8f(0.5f);
                        rgba[3] = 255;
                    }
                }
                std::memcpy(want.data() + (p * samples + s) * 4, rgba, 4);
            }
        }
    }
    EXPECT(color == want, (tag + " sample mask in/out model").c_str());
    std::printf("%s: sample mask pmask=0x%x in/out model ok\n", tag.c_str(),
                pmask);
    o.destroy(ctx);
    return true;
}

// Pipeline sample mask with sample_shade: only samples enabled by the mask
// are updated; the rest stay at the clear value.
bool run_pipeline_mask_case(GfxContext& ctx, uint32_t samples,
                            const std::string& tag,
                            const std::string& outdir) {
    PipelineOptions po;
    po.pos3 = false;
    po.samples = samples;
    po.sample_shading = true;
    po.min_sample_shading = 1.0f;
    po.frag = "sample_shade.frag.spv";
    const uint32_t pmask = samples == 8 ? 0x55u : 0x5u;
    po.sample_mask_state = true;
    po.sample_mask = pmask;
    PassObjects o;
    if (!setup_pass(ctx, po, false, false, kFullRect2, sizeof(kFullRect2), &o))
        return false;
    if (!submit_draw(ctx, o, kRectVerts * 2, false)) return false;
    std::vector<uint8_t> color;
    if (!read_image(ctx, o.color, &color)) return false;
    write_dump(outdir, tag + "_color.bin", color);
    std::vector<uint8_t> want(static_cast<size_t>(kW) * kH * 4 * samples, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s) {
                uint8_t rgba[4];
                std::memcpy(rgba, clear, 4);
                if ((pmask & (1u << s)) != 0) {
                    float ox, oy;
                    sample_pos(samples, s, &ox, &oy);
                    const float sx = static_cast<float>(x) + ox;
                    sample_shade_color(samples, 0, ox, oy, s,
                                       0.9f * sx / static_cast<float>(kW),
                                       rgba);
                }
                std::memcpy(want.data() + (p * samples + s) * 4, rgba, 4);
            }
        }
    }
    EXPECT(color == want, (tag + " pipeline sample mask model").c_str());
    std::printf("%s: pipeline sample mask 0x%x model ok\n", tag.c_str(), pmask);
    o.destroy(ctx);
    return true;
}

bool test_validation(GfxContext& ctx) {
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &features);
    EXPECT(features.sampleRateShading == VK_TRUE,
           "sampleRateShading feature advertised");
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 4, false, false, &rp)) return false;
    VkPipeline p = VK_NULL_HANDLE;
    PipelineOptions bad;
    bad.samples = 4;
    bad.sample_shading = true;
    bad.min_sample_shading = 0.0f;
    EXPECT(create_graphics_pipeline(ctx, rp, bad, &p) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "minSampleShading <= 0 rejected loudly");
    bad.min_sample_shading = 1.5f;
    EXPECT(create_graphics_pipeline(ctx, rp, bad, &p) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "minSampleShading > 1 rejected loudly");
    bad.min_sample_shading = 0.5f;
    EXPECT(create_graphics_pipeline(ctx, rp, bad, &p) == VK_SUCCESS,
           "fractional minSampleShading accepted");
    if (p) {
        vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    bad = PipelineOptions{};
    bad.samples = 4;
    bad.sample_shading = false;
    bad.alpha_to_coverage = true;
    EXPECT(create_graphics_pipeline(ctx, rp, bad, &p) == VK_SUCCESS,
           "4x alpha-to-coverage accepted");
    if (p) {
        vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    bad.alpha_to_coverage = false;
    bad.alpha_to_one = true;
    EXPECT(create_graphics_pipeline(ctx, rp, bad, &p) == VK_SUCCESS,
           "4x alpha-to-one accepted");
    if (p) {
        vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    {
        VkRenderPass rp1 = VK_NULL_HANDLE;
        if (!create_render_pass(ctx, 1, false, false, &rp1)) return false;
        bad.samples = 1;
        bad.alpha_to_coverage = true;
        bad.alpha_to_one = false;
        EXPECT(create_graphics_pipeline(ctx, rp1, bad, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "1x alpha-to-coverage rejected loudly");
        bad.alpha_to_coverage = false;
        bad.alpha_to_one = true;
        EXPECT(create_graphics_pipeline(ctx, rp1, bad, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "1x alpha-to-one rejected loudly");
        vkDestroyRenderPass(ctx.device, rp1, nullptr);
    }
    // G6.5c: non-RGBA8 4x MSAA colour targets are supported; multisampled
    // sampled usage stays rejected loudly.
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    ii.extent = {8, 8, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_4_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImage img = VK_NULL_HANDLE;
    EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
           "RGB10A2 4x MSAA colour target accepted");
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT;
    img = VK_NULL_HANDLE;
    EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "sampled 4x MSAA colour target rejected");
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    std::printf("sample_shading: validation: fractional minSampleShading "
                "accepted; <=0/>1, 1x alpha flags and sampled MSAA target "
                "rejected\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_sample_shading: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("sample_shading device: %s\n", props.deviceName);
    const char* out_env = std::getenv("AURORA_VK_SAMPLE_SHADING_OUT");
    const std::string outdir = out_env ? out_env : "";
    bool ok = true;
    ok = ok && run_depth_case(ctx, 4, true, "s4_shaded", outdir);
    ok = ok && run_depth_case(ctx, 8, true, "s8_shaded", outdir);
    ok = ok && run_depth_case(ctx, 4, false, "s4_nonshaded", outdir);
    ok = ok && run_depth_case(ctx, 8, false, "s8_nonshaded", outdir);
    ok = ok && run_depth_case(ctx, 4, false, "s4_implicit_sampleid", outdir,
                              true);
    ok = ok && run_depth_case(ctx, 8, false, "s8_implicit_sampleid", outdir,
                              true);
    ok = ok && run_mask_case(ctx, 4, false, "s4_mask", outdir);
    ok = ok && run_mask_case(ctx, 8, false, "s8_mask", outdir);
    ok = ok && run_pipeline_mask_case(ctx, 4, "s4_pipemask", outdir);
    ok = ok && run_pipeline_mask_case(ctx, 8, "s8_pipemask", outdir);
    ok = ok && test_validation(ctx);

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_sample_shading: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_sample_shading: PASS\n");
    return 0;
}
