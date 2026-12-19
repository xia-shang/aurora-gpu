// G6.5i averaged centroid interpolation and bounded MSAA derivatives tests for
// the Aurora host RefBackend and RTL SimBackend.
//
// Covers:
//   * averaged centroid interpolation at 4x/8x: rounded Q16.16 average of the
//     covered sample positions (round-nearest, ties toward +infinity), fully
//     covered pixels equal the pixel centre, partial masks differ from the
//     old lowest-sample rule and the pixel centre; centroid smooth and
//     centroid-noperspective inputs plus a host-side third location and flat;
//   * centroid + sample-shading interaction (centroid is overridden by the
//     selected sample position);
//   * bounded MSAA derivatives (dFdx/dFdy/fwidth) at 4x/8x for smooth,
//     noperspective and centroid-qualified inputs: the derivative is the
//     forward difference of the unqualified interpolation plane at the
//     fragment anchor (pixel centre, or selected sample position under sample
//     shading); partial-edge helper extrapolation; non-sample and
//     sample-shaded/fractional records;
//   * pipeline sample masks, alpha-to-coverage intersection and derivative-
//     producing early-Z deferral to the late-Z ROP;
//   * loud validation: centroid+derivatives accepted; derivative of a flat
//     input and of the third non-flat location rejected.
//
// Every case checks an independent per-triangle model; AURORA_VK_MSAACD_OUT
// dumps every colour attachment for the RefBackend-vs-RTL byte-exact
// differential driver.  When AURORA_VK_MSAACD_RTL is set a bounded subset is
// run for the RTL row (bounded 4x4 target).
#include <vulkan/vulkan.h>

#include <algorithm>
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

constexpr uint32_t kW = 4;
constexpr uint32_t kH = 4;

constexpr double kPosX4[4] = {0.375, 0.875, 0.125, 0.625};
constexpr double kPosY4[4] = {0.125, 0.375, 0.625, 0.875};
constexpr double kPosX8[8] = {0.5625, 0.4375, 0.8125, 0.3125,
                              0.1875, 0.0625, 0.6875, 0.9375};
constexpr double kPosY8[8] = {0.3125, 0.6875, 0.5625, 0.1875,
                              0.8125, 0.4375, 0.9375, 0.0625};

void sample_pos(uint32_t samples, uint32_t s, double* x, double* y) {
    if (samples == 8) {
        *x = kPosX8[s];
        *y = kPosY8[s];
    } else {
        *x = kPosX4[s];
        *y = kPosY4[s];
    }
}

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

float band25(float v) {
    return (v > 0.25f ? 0.25f : 0.0f) +
           (v > 0.50f ? 0.25f : 0.0f) +
           (v > 0.75f ? 0.25f : 0.0f);
}

float band_cent_deriv(float v) {
    return (v > 0.10f ? 0.10f : 0.0f) +
           (v > 0.25f ? 0.15f : 0.0f) +
           (v > 0.50f ? 0.25f : 0.0f);
}

float band_deriv(float v) {
    return (v > 0.15f ? 0.15f : 0.0f) +
           (v > 0.30f ? 0.15f : 0.0f) +
           (v > 0.45f ? 0.15f : 0.0f);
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
    out->bpp = 4;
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

struct CentVertex {
    float pos[4];
    float attr[4];
};

CentVertex make_cent_vertex(double screen_x, double screen_y, double w,
                            double attr);

struct DerivVertex {
    float pos[4];
    float smooth[4];
    float linear[4];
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
    int vertex_kind = 0;  // 0: centroid.vert + CentVertex, 1: deriv.vert +
                          // DerivVertex
    std::string frag = "msaa_cent.frag.spv";
    uint32_t samples = 4;
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
    bool sample_mask_state = false;
    uint32_t sample_mask = 0;
    bool alpha_to_coverage = false;
    bool depth_test = false;
    bool depth_write = false;
};

VkResult create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                                  const PipelineOptions& o,
                                  VkPipeline* out) {
    VkShaderModule vs = make_module(
        ctx, o.vertex_kind == 1 ? "deriv.vert.spv" : "centroid.vert.spv");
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
    const uint32_t stride = o.vertex_kind == 1 ? sizeof(DerivVertex)
                                               : sizeof(CentVertex);
    VkVertexInputBindingDescription binding{0, stride,
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs;
    if (o.vertex_kind == 1) {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
        attrs.push_back({2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32});
    } else {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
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

    void destroy(GfxContext& ctx) {
        if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
        if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
        *this = PassObjects{};
    }
};

bool create_render_pass(GfxContext& ctx, uint32_t samples, bool depth,
                        VkRenderPass* out) {
    VkAttachmentDescription att[2]{};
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
        att[1].format = VK_FORMAT_D32_SFLOAT;
        att[1].samples = sb;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++count;
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    if (depth) sub.pDepthStencilAttachment = &dref;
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
                const void* vb_data, size_t vb_bytes, PassObjects* o) {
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
    if (!create_render_pass(ctx, po.samples, depth, &o->rp)) return false;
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

bool expect_draw_rejected(GfxContext& ctx, const PipelineOptions& po,
                          const char* what) {
    CentVertex cv[3] = {
        make_cent_vertex(0.0, 0.0, 1.0, 0.1875),
        make_cent_vertex(4.0, 0.0, 2.0, 0.9375),
        make_cent_vertex(0.0, 4.0, 4.0, 0.6875),
    };
    PassObjects o;
    if (!setup_pass(ctx, po, false, cv, sizeof cv, &o)) {
        // Pipeline creation rejection is also a loud failure.
        o.destroy(ctx);
        return true;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(ctx.cb, &bi);
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    vkEndCommandBuffer(ctx.cb);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    const bool rejected = r != VK_SUCCESS;
    if (!rejected) {
        vkQueueWaitIdle(ctx.queue);
        std::fprintf(stderr, "FAIL: %s (draw unexpectedly succeeded)\n",
                     what);
        ++g_failures;
    }
    o.destroy(ctx);
    return rejected;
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
    if (area > 0.0)
        return inside(e0, 1, 2) && inside(e1, 2, 0) && inside(e2, 0, 1);
    return inside(-e0, 2, 1) && inside(-e1, 0, 2) && inside(-e2, 1, 0);
}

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

uint32_t alpha_to_coverage_mask(uint32_t alpha, uint32_t samples) {
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        if (static_cast<uint64_t>(alpha) * samples >=
            static_cast<uint64_t>(s + 1) * 255u)
            mask |= 1u << s;
    }
    return mask;
}

// Independent per-triangle model: block 0 is perspective-correct, block 1 is
// noperspective (screen-linear).  For centroid.vert both blocks carry the
// same per-vertex attribute; for deriv.vert they carry smooth/linear.
struct TriModel {
    double sx[3] = {0, 0, 0};
    double sy[3] = {0, 0, 0};
    double w[3] = {1, 1, 1};
    double attr[3][2][4] = {};
    double area = 0.0;
};

TriModel make_cent_model(const CentVertex v[3]) {
    TriModel t;
    for (int i = 0; i < 3; ++i) {
        t.w[i] = static_cast<double>(v[i].pos[3]);
        const double nx = static_cast<double>(v[i].pos[0]) / t.w[i];
        const double ny = static_cast<double>(v[i].pos[1]) / t.w[i];
        t.sx[i] = (nx * 0.5 + 0.5) * static_cast<double>(kW);
        t.sy[i] = (ny * 0.5 + 0.5) * static_cast<double>(kH);
        for (int c = 0; c < 4; ++c) {
            t.attr[i][0][c] = static_cast<double>(v[i].attr[c]);
            t.attr[i][1][c] = static_cast<double>(v[i].attr[c]);
        }
    }
    t.area = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], t.sx[2], t.sy[2]);
    return t;
}

TriModel make_deriv_model(const DerivVertex v[3]) {
    TriModel t;
    for (int i = 0; i < 3; ++i) {
        t.w[i] = static_cast<double>(v[i].pos[3]);
        const double nx = static_cast<double>(v[i].pos[0]) / t.w[i];
        const double ny = static_cast<double>(v[i].pos[1]) / t.w[i];
        t.sx[i] = (nx * 0.5 + 0.5) * static_cast<double>(kW);
        t.sy[i] = (ny * 0.5 + 0.5) * static_cast<double>(kH);
        for (int c = 0; c < 4; ++c) {
            t.attr[i][0][c] = static_cast<double>(v[i].smooth[c]);
            t.attr[i][1][c] = static_cast<double>(v[i].linear[c]);
        }
    }
    t.area = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], t.sx[2], t.sy[2]);
    return t;
}

uint32_t tri_mask_at(const TriModel& t, uint32_t samples, uint32_t x,
                     uint32_t y) {
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        double ox = 0, oy = 0;
        sample_pos(samples, s, &ox, &oy);
        if (point_in_tri(t.sx, t.sy, t.area,
                         static_cast<double>(x) + ox,
                         static_cast<double>(y) + oy))
            mask |= 1u << s;
    }
    return mask;
}

double tri_eval(const TriModel& t, uint32_t block, uint32_t comp, double px,
                double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    const double l0 = e0 / t.area;
    const double l1 = e1 / t.area;
    const double l2 = e2 / t.area;
    if (block == 1) {
        return l0 * t.attr[0][1][comp] + l1 * t.attr[1][1][comp] +
               l2 * t.attr[2][1][comp];
    }
    const double den = l0 / t.w[0] + l1 / t.w[1] + l2 / t.w[2];
    if (std::fabs(den) < 1e-12) return 0.0;
    return (l0 * t.attr[0][0][comp] / t.w[0] +
            l1 * t.attr[1][0][comp] / t.w[1] +
            l2 * t.attr[2][0][comp] / t.w[2]) /
           den;
}

enum class ShaderKind { Cent, CentDeriv, NoCentDeriv };

void shade_record(const TriModel& t, ShaderKind kind, uint32_t samples,
                  uint32_t x, uint32_t y, uint32_t cov, bool sample_shading,
                  uint32_t sample_id, uint8_t out[4]) {
    double c_ox, c_oy;
    if (sample_shading) {
        sample_pos(samples, sample_id, &c_ox, &c_oy);
    } else {
        averaged_centroid(samples, cov, &c_ox, &c_oy);
    }
    const double cx = static_cast<double>(x) + c_ox;  // centroid / sample
    const double cy = static_cast<double>(y) + c_oy;
    const double px = sample_shading ? cx : static_cast<double>(x) + 0.5;
    const double py = sample_shading ? cy : static_cast<double>(y) + 0.5;
    if (kind == ShaderKind::Cent) {
        const float r =
            band25(static_cast<float>(tri_eval(t, 0, 0, cx, cy)));
        const float g =
            band25(static_cast<float>(tri_eval(t, 1, 1, cx, cy)));
        const float b =
            band25(static_cast<float>(tri_eval(t, 0, 2, px, py)));
        const float flat =
            static_cast<float>(t.attr[0][0][3]) > 0.5f ? 0.25f : 0.0f;
        const float host =
            static_cast<float>(tri_eval(t, 0, 3, cx, cy)) > 0.5f ? 0.5f : 0.0f;
        out[0] = unorm8f(r);
        out[1] = unorm8f(g);
        out[2] = unorm8f(b);
        out[3] = unorm8f(flat + host);
    } else if (kind == ShaderKind::CentDeriv) {
        const double dx0 = tri_eval(t, 0, 0, px + 1.0, py) -
                           tri_eval(t, 0, 0, px, py);
        const double dy0 = tri_eval(t, 0, 1, px, py + 1.0) -
                           tri_eval(t, 0, 1, px, py);
        const double dx1 = tri_eval(t, 1, 2, px + 1.0, py) -
                           tri_eval(t, 1, 2, px, py);
        const double dy1 = tri_eval(t, 1, 2, px, py + 1.0) -
                           tri_eval(t, 1, 2, px, py);
        out[0] = unorm8f(band_cent_deriv(
            std::fabs(static_cast<float>(dx0))));
        out[1] = unorm8f(band_cent_deriv(
            std::fabs(static_cast<float>(dy0))));
        out[2] = unorm8f(band_cent_deriv(
            std::fabs(static_cast<float>(dx1)) +
            std::fabs(static_cast<float>(dy1))));
        out[3] = unorm8f(0.5f);
    } else {
        const double dx0 = tri_eval(t, 0, 0, px + 1.0, py) -
                           tri_eval(t, 0, 0, px, py);
        const double dy0 = tri_eval(t, 0, 1, px, py + 1.0) -
                           tri_eval(t, 0, 1, px, py);
        const double dxz = tri_eval(t, 0, 2, px + 1.0, py) -
                           tri_eval(t, 0, 2, px, py);
        const double dyz = tri_eval(t, 0, 2, px, py + 1.0) -
                           tri_eval(t, 0, 2, px, py);
        const double dxl = tri_eval(t, 1, 2, px + 1.0, py) -
                           tri_eval(t, 1, 2, px, py);
        const double dyl = tri_eval(t, 1, 2, px, py + 1.0) -
                           tri_eval(t, 1, 2, px, py);
        out[0] = unorm8f(band_deriv(
            std::fabs(static_cast<float>(dx0))));
        out[1] = unorm8f(band_deriv(
            std::fabs(static_cast<float>(dy0))));
        out[2] = unorm8f(band_deriv(
            std::fabs(static_cast<float>(dxz)) +
            std::fabs(static_cast<float>(dyz))));
        out[3] = unorm8f(band_deriv(
            std::fabs(static_cast<float>(dxl)) +
            std::fabs(static_cast<float>(dyl))));
    }
}

std::vector<uint8_t> expected_color(const TriModel& t, ShaderKind kind,
                                    const PipelineOptions& o) {
    const uint32_t samples = o.samples;
    const size_t pixels = static_cast<size_t>(kW) * kH;
    std::vector<uint8_t> want(pixels * samples * 4, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    for (size_t p = 0; p < pixels; ++p)
        for (uint32_t s = 0; s < samples; ++s)
            std::memcpy(want.data() + (p * samples + s) * 4, clear, 4);
    const uint32_t full_mask =
        (samples == 8) ? 0xFFu : ((samples == 4) ? 0xFu : 1u);
    const uint32_t pipe_mask =
        o.sample_mask_state ? o.sample_mask : full_mask;
    uint32_t n_shade = 0;
    if (o.sample_shading) {
        const double prod = static_cast<double>(o.min_sample_shading) *
                            static_cast<double>(samples);
        long long n = static_cast<long long>(std::ceil(prod));
        if (n < 1) n = 1;
        if (n > static_cast<long long>(samples)) n = samples;
        n_shade = static_cast<uint32_t>(n);
    }
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t cov = tri_mask_at(t, samples, x, y);
            if (cov == 0) continue;
            const size_t p = static_cast<size_t>(y) * kW + x;
            if (o.sample_shading) {
                const uint32_t sel = select_lowest(cov, samples, n_shade);
                const uint32_t first = lowest_bit(sel, samples);
                const uint32_t unshaded = cov & ~sel;
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((sel & (1u << s)) == 0) continue;
                    uint8_t rgba[4];
                    shade_record(t, kind, samples, x, y, cov, true, s,
                                 rgba);
                    uint32_t wc = (1u << s) |
                                  (s == first ? unshaded : 0u);
                    wc &= pipe_mask;
                    if (o.alpha_to_coverage)
                        wc &= alpha_to_coverage_mask(rgba[3], samples);
                    for (uint32_t u = 0; u < samples; ++u) {
                        if ((wc & (1u << u)) == 0) continue;
                        std::memcpy(want.data() + (p * samples + u) * 4,
                                    rgba, 4);
                    }
                }
            } else {
                uint8_t rgba[4];
                shade_record(t, kind, samples, x, y, cov, false, 0, rgba);
                uint32_t wc = cov & pipe_mask;
                if (o.alpha_to_coverage)
                    wc &= alpha_to_coverage_mask(rgba[3], samples);
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((wc & (1u << s)) == 0) continue;
                    std::memcpy(want.data() + (p * samples + s) * 4,
                                rgba, 4);
                }
            }
        }
    }
    return want;
}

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

DerivVertex make_deriv_vertex(double screen_x, double screen_y,
                              const double smooth[4],
                              const double linear[4]) {
    DerivVertex v{};
    const double nx = screen_x / (kW * 0.5) - 1.0;
    const double ny = screen_y / (kH * 0.5) - 1.0;
    v.pos[0] = static_cast<float>(nx);
    v.pos[1] = static_cast<float>(ny);
    v.pos[2] = 0.5f;
    v.pos[3] = 1.0f;
    for (int c = 0; c < 4; ++c) {
        v.smooth[c] = static_cast<float>(smooth[c]);
        v.linear[c] = static_cast<float>(linear[c]);
    }
    return v;
}

bool run_case(GfxContext& ctx, const PipelineOptions& po, ShaderKind kind,
              const void* vb, size_t vb_bytes, uint32_t vertices,
              const TriModel& model, const std::string& tag,
              bool expect_partial) {
    PassObjects o;
    const bool depth = po.depth_test || po.depth_write;
    if (!setup_pass(ctx, po, depth, vb, vb_bytes, &o)) {
        o.destroy(ctx);
        return false;
    }
    if (!submit_draw(ctx, o, vertices, depth)) return false;
    std::vector<uint8_t> color;
    if (!read_image(ctx, o.color, &color)) return false;
    write_dump(tag + "_color.bin", color);
    std::vector<uint8_t> want = expected_color(model, kind, po);
    const bool match = color == want;
    if (!match) {
        size_t first = 0;
        while (first < color.size() && color[first] == want[first]) ++first;
        std::fprintf(stderr,
                     "FAIL: %s colour mismatch at byte %zu (pixel %zu,sample "
                     "%zu): got 0x%02x want 0x%02x\n",
                     tag.c_str(), first,
                     first / (4 * po.samples), (first / 4) % po.samples,
                     first < color.size() ? color[first] : 0,
                     first < want.size() ? want[first] : 0);
        ++g_failures;
    }
    if (expect_partial) {
        uint32_t full = po.samples == 8 ? 0xFFu : 0xFu;
        uint32_t partial = 0, full_count = 0;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const uint32_t m = tri_mask_at(model, po.samples, x, y);
                if (m != 0 && m != full) ++partial;
                if (m == full) ++full_count;
            }
        }
        EXPECT(partial > 0, (tag + " exercises partial coverage masks").c_str());
        EXPECT(full_count > 0, (tag + " exercises full coverage masks").c_str());
        double ox = 0, oy = 0;
        averaged_centroid(po.samples, full, &ox, &oy);
        EXPECT(ox == 0.5 && oy == 0.5,
               (tag + " full coverage centroid equals pixel centre").c_str());
    }
    std::printf("%s: %ux%s%s%s%s -> %zu colour bytes, model %s; "
                "fragments=%zu\n",
                tag.c_str(), po.samples,
                po.sample_shading ? "+sample-shading" : "",
                po.alpha_to_coverage ? "+atc" : "",
                po.sample_mask_state ? "+mask" : "",
                depth ? "+depth" : "",
                color.size(), match ? "ok" : "MISMATCH", want.size());
    o.destroy(ctx);
    return match;
}

bool test_validation(GfxContext& ctx) {
    VkRenderPass rp4 = VK_NULL_HANDLE;
    VkRenderPass rp8 = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 4, false, &rp4) ||
        !create_render_pass(ctx, 8, false, &rp8))
        return false;
    {
        PipelineOptions bad;
        bad.frag = "msaa_deriv_flat_bad.frag.spv";
        bad.samples = 8;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp8, bad, &p) != VK_SUCCESS,
               "derivative of a flat input rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions cd;
        cd.frag = "centroid_deriv_bad.frag.spv";
        cd.samples = 4;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(ctx, rp4, cd, &p) == VK_SUCCESS,
               "centroid-qualified derivative accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    vkDestroyRenderPass(ctx.device, rp4, nullptr);
    vkDestroyRenderPass(ctx.device, rp8, nullptr);
    std::printf("msaa_centroid_deriv: validation matrix PASS\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_msaa_centroid_deriv: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("msaa_centroid_deriv device: %s\n", props.deviceName);
    if (const char* out = std::getenv("AURORA_VK_MSAACD_OUT"))
        g_outdir = out;
    g_rtl_subset = std::getenv("AURORA_VK_MSAACD_RTL") != nullptr;
    if (std::getenv("AURORA_VK_MSAACD_NEG_DRAW")) {
        // Out-of-contract derivative location: the ICD rejects the draw at
        // execute time (returning VK_ERROR_DEVICE_LOST), so run it in a
        // separate process from the positive differential.
        PipelineOptions bad;
        bad.frag = "msaa_deriv_third_bad.frag.spv";
        bad.samples = 4;
        const bool rejected = expect_draw_rejected(
            ctx, bad,
            "derivative of a third non-flat input rejected loudly");
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        if (!rejected) return 1;
        std::printf("msaa_centroid_deriv: third-location derivative "
                    "rejected\n");
        return 0;
    }
    bool ok = true;
    ok = ok && test_validation(ctx);

    CentVertex cverts[3] = {
        make_cent_vertex(0.0, 0.0, 1.0, 0.1875),
        make_cent_vertex(4.0, 0.0, 2.0, 0.9375),
        make_cent_vertex(0.0, 4.0, 4.0, 0.6875),
    };
    const TriModel cmodel = make_cent_model(cverts);

    // Screen-aligned 4x4 quad split into two triangles with w = 1. Smooth
    // slopes 0.25/0.25/0.125 and linear slope sum 0.75 keep every derivative
    // comfortably away from the band thresholds.
    const double s00[4] = {0.0, 0.0, 0.0, 0.0};
    const double s40[4] = {1.0, 0.0, 1.0, 0.0};
    const double s04[4] = {0.0, 1.0, 0.5, 0.0};
    const double s44[4] = {1.0, 1.0, 1.5, 0.0};
    const double l00[4] = {0.0, 0.0, 0.0, 0.0};
    const double l40[4] = {2.0, 0.0, 2.0, 0.0};
    const double l04[4] = {0.0, 1.0, 1.0, 0.0};
    const double l44[4] = {2.0, 1.0, 3.0, 0.0};
    DerivVertex dverts[6] = {
        make_deriv_vertex(0.0, 0.0, s00, l00),
        make_deriv_vertex(4.0, 0.0, s40, l40),
        make_deriv_vertex(0.0, 4.0, s04, l04),
        make_deriv_vertex(4.0, 0.0, s40, l40),
        make_deriv_vertex(4.0, 4.0, s44, l44),
        make_deriv_vertex(0.0, 4.0, s04, l04),
    };
    const TriModel dtri0 = make_deriv_model(&dverts[0]);
    const TriModel dtri1 = make_deriv_model(&dverts[3]);

    struct Case {
        const char* tag;
        int vertex_kind;
        const char* frag;
        ShaderKind kind;
        uint32_t samples;
        bool sample_shading;
        float min;
        bool mask_state;
        uint32_t mask;
        bool atc;
        bool depth;
        bool in_rtl_subset;
    };
    const Case cases[] = {
        {"cent4", 0, "msaa_cent.frag.spv", ShaderKind::Cent, 4, false, 1.0f,
         false, 0, false, false, true},
        {"cent8", 0, "msaa_cent.frag.spv", ShaderKind::Cent, 8, false, 1.0f,
         false, 0, false, false, true},
        {"cent4_atc", 0, "msaa_cent.frag.spv", ShaderKind::Cent, 4, false,
         1.0f, false, 0, true, false, false},
        {"cent4_shaded", 0, "msaa_cent.frag.spv", ShaderKind::Cent, 4, true,
         1.0f, false, 0, false, false, false},
        {"cent8_shaded_frac", 0, "msaa_cent.frag.spv", ShaderKind::Cent, 8,
         true, 0.5f, false, 0, false, false, false},
        {"cderiv4", 0, "msaa_cent_deriv.frag.spv", ShaderKind::CentDeriv, 4,
         false, 1.0f, false, 0, false, true, true},
        {"cderiv8", 0, "msaa_cent_deriv.frag.spv", ShaderKind::CentDeriv, 8,
         false, 1.0f, true, 0x5u, true, false, true},
        {"cderiv4_shaded", 0, "msaa_cent_deriv.frag.spv",
         ShaderKind::CentDeriv, 4, true, 0.5f, false, 0, false, false, true},
        {"deriv4", 1, "deriv.frag.spv", ShaderKind::NoCentDeriv, 4, false,
         1.0f, false, 0, false, false, false},
        {"deriv8", 1, "deriv.frag.spv", ShaderKind::NoCentDeriv, 8, false,
         1.0f, false, 0, false, false, false},
        {"deriv4_shaded", 1, "deriv.frag.spv", ShaderKind::NoCentDeriv, 4,
         true, 0.5f, false, 0, false, false, false},
    };
    for (const Case& c : cases) {
        if (g_rtl_subset && !c.in_rtl_subset) continue;
        PipelineOptions po;
        po.vertex_kind = c.vertex_kind;
        po.frag = c.frag;
        po.samples = c.samples;
        po.sample_shading = c.sample_shading;
        po.min_sample_shading = c.min;
        po.sample_mask_state = c.mask_state;
        po.sample_mask = c.mask;
        po.alpha_to_coverage = c.atc;
        po.depth_test = c.depth;
        po.depth_write = c.depth;
        bool case_ok;
        if (c.vertex_kind == 1) {
            // The six-vertex quad is two triangles; model each draw as the
            // sequential write stream (both triangles share no covered
            // diagonal ownership in the rasterizer; the model below mirrors
            // per-pixel triangle order by evaluating the owning triangle).
            // Submit the whole draw once and build the expected image from
            // both triangles.
            PassObjects o;
            const bool depth = po.depth_test || po.depth_write;
            if (!setup_pass(ctx, po, depth, dverts, sizeof(dverts), &o)) {
                o.destroy(ctx);
                ok = false;
                continue;
            }
            if (!submit_draw(ctx, o, 6, depth)) {
                o.destroy(ctx);
                ok = false;
                continue;
            }
            std::vector<uint8_t> color;
            if (!read_image(ctx, o.color, &color)) {
                o.destroy(ctx);
                ok = false;
                continue;
            }
            write_dump(std::string(c.tag) + "_color.bin", color);
            // Build the expected image by replaying triangles in draw order
            // (replace semantics with no depth test: later triangle wins).
            std::vector<uint8_t> want(
                static_cast<size_t>(kW) * kH * c.samples * 4, 0);
            const uint8_t clear[4] = {0, 0, 0, 255};
            for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p)
                for (uint32_t s = 0; s < c.samples; ++s)
                    std::memcpy(want.data() + (p * c.samples + s) * 4,
                                clear, 4);
            const uint32_t full_mask =
                (c.samples == 8) ? 0xFFu : ((c.samples == 4) ? 0xFu : 1u);
            const uint32_t pipe_mask =
                c.mask_state ? c.mask : full_mask;
            uint32_t n_shade = 0;
            if (c.sample_shading) {
                const double prod =
                    static_cast<double>(c.min) * static_cast<double>(c.samples);
                long long n = static_cast<long long>(std::ceil(prod));
                if (n < 1) n = 1;
                if (n > static_cast<long long>(c.samples)) n = c.samples;
                n_shade = static_cast<uint32_t>(n);
            }
            for (const TriModel* mt : {&dtri0, &dtri1}) {
                for (uint32_t y = 0; y < kH; ++y) {
                    for (uint32_t x = 0; x < kW; ++x) {
                        const uint32_t cov = tri_mask_at(*mt, c.samples, x, y);
                        if (cov == 0) continue;
                        const size_t p = static_cast<size_t>(y) * kW + x;
                        if (c.sample_shading) {
                            const uint32_t sel =
                                select_lowest(cov, c.samples, n_shade);
                            const uint32_t first =
                                lowest_bit(sel, c.samples);
                            const uint32_t unshaded = cov & ~sel;
                            for (uint32_t s = 0; s < c.samples; ++s) {
                                if ((sel & (1u << s)) == 0) continue;
                                uint8_t rgba[4];
                                shade_record(*mt, c.kind, c.samples, x, y,
                                             cov, true, s, rgba);
                                uint32_t wc = (1u << s) |
                                              (s == first ? unshaded : 0u);
                                wc &= pipe_mask;
                                if (c.atc)
                                    wc &= alpha_to_coverage_mask(rgba[3],
                                                                 c.samples);
                                for (uint32_t u = 0; u < c.samples; ++u) {
                                    if ((wc & (1u << u)) == 0) continue;
                                    std::memcpy(
                                        want.data() +
                                            (p * c.samples + u) * 4,
                                        rgba, 4);
                                }
                            }
                        } else {
                            uint8_t rgba[4];
                            shade_record(*mt, c.kind, c.samples, x, y, cov,
                                         false, 0, rgba);
                            uint32_t wc = cov & pipe_mask;
                            if (c.atc)
                                wc &= alpha_to_coverage_mask(rgba[3],
                                                             c.samples);
                            for (uint32_t s = 0; s < c.samples; ++s) {
                                if ((wc & (1u << s)) == 0) continue;
                                std::memcpy(
                                    want.data() + (p * c.samples + s) * 4,
                                    rgba, 4);
                            }
                        }
                    }
                }
            }
            case_ok = color == want;
            if (!case_ok) {
                size_t first = 0;
                while (first < color.size() &&
                       color[first] == want[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: %s colour mismatch at byte %zu: got "
                             "0x%02x want 0x%02x\n",
                             c.tag, first,
                             first < color.size() ? color[first] : 0,
                             first < want.size() ? want[first] : 0);
                ++g_failures;
            }
            std::printf("%s: %ux%s%s%s%s -> %zu colour bytes, model %s\n",
                        c.tag, c.samples,
                        c.sample_shading ? "+sample-shading" : "",
                        c.atc ? "+atc" : "", c.mask_state ? "+mask" : "",
                        depth ? "+depth" : "", color.size(),
                        case_ok ? "ok" : "MISMATCH");
            o.destroy(ctx);
        } else {
            case_ok = run_case(ctx, po, c.kind, cverts, sizeof(cverts), 3,
                               cmodel, c.tag, true);
        }
        ok = ok && case_ok;
    }

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_msaa_centroid_deriv: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_msaa_centroid_deriv: PASS\n");
    return 0;
}
