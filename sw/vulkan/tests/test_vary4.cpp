// G6.2e four RTL-interpolated varying locations (host + RTL differential).
//
// Covers:
//   * 3 and 4 non-flat fragment input locations (smooth, noperspective,
//     centroid smooth, centroid noperspective) plus a flat provoking value at
//     1x, 4x and 8x on a bounded 4x4 target;
//   * an independent double-precision per-triangle model for perspective /
//     screen-linear / averaged-centroid / flat evaluation, with fixed-point
//     friendly band thresholds;
//   * loud validation: 5 non-flat locations and 64-bit (double) precision
//     rejected at pipeline creation; derivative of the fourth non-flat
//     location rejected at draw validation (separate process mode because the
//     rejection loses the device).
//
// When AURORA_VK_VARY4_OUT is set every colour attachment is dumped for the
// RefBackend-vs-RTL byte-exact differential driver.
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
    const uint32_t n = samples == 8 ? 8u : 4u;
    uint64_t sx = 0, sy = 0;
    uint32_t count = 0;
    for (uint32_t s = 0; s < n; ++s) {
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
    return (v > 0.25f ? 0.25f : 0.0f) + (v > 0.50f ? 0.25f : 0.0f) +
           (v > 0.75f ? 0.25f : 0.0f);
}

std::string g_outdir;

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

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    return samples == 8 ? VK_SAMPLE_COUNT_8_BIT
                        : (samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                        : VK_SAMPLE_COUNT_1_BIT);
}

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

struct VaryVertex {
    float pos[4];
    float attr[4];
};

struct PipelineOptions {
    std::string vert = "vary4.vert.spv";
    std::string frag = "vary4.frag.spv";
    uint32_t samples = 1;
    bool depth = false;
};

VkResult create_pipeline(GfxContext& ctx, VkRenderPass rp,
                         const PipelineOptions& o, VkPipeline* out) {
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
    VkVertexInputBindingDescription binding{
        0, sizeof(VaryVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16};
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth ? VK_TRUE : VK_FALSE;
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
    ci.pDepthStencilState = o.depth ? &ds : nullptr;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return r;
}

struct Pass {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImage depth_image = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    uint32_t samples = 1;
    bool depth = false;

    void destroy(GfxContext& ctx) {
        if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
        if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        if (view) vkDestroyImageView(ctx.device, view, nullptr);
        if (image) vkDestroyImage(ctx.device, image, nullptr);
        if (image_mem) vkFreeMemory(ctx.device, image_mem, nullptr);
        if (depth_view)
            vkDestroyImageView(ctx.device, depth_view, nullptr);
        if (depth_image) vkDestroyImage(ctx.device, depth_image, nullptr);
        if (depth_mem) vkFreeMemory(ctx.device, depth_mem, nullptr);
        *this = Pass{};
    }
};

bool setup_pass(GfxContext& ctx, const PipelineOptions& po,
                const void* vb_data, size_t vb_bytes, Pass* o) {
    o->samples = po.samples;
    o->depth = po.depth;
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sample_bits(po.samples);
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    if (po.depth) {
        att[1].format = VK_FORMAT_D32_SFLOAT;
        att[1].samples = sample_bits(po.samples);
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    if (po.depth) sub.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = po.depth ? 2u : 1u;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &o->rp));
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = sample_bits(po.samples);
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &o->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, o->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &o->image_mem));
    VK_CHECK(vkBindImageMemory(ctx.device, o->image, o->image_mem, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = o->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &o->view));
    if (po.depth) {
        VkImageCreateInfo di = ii;
        di.format = VK_FORMAT_D32_SFLOAT;
        di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VK_CHECK(vkCreateImage(ctx.device, &di, nullptr, &o->depth_image));
        VkMemoryRequirements dreq{};
        vkGetImageMemoryRequirements(ctx.device, o->depth_image, &dreq);
        VkMemoryAllocateInfo dmai{};
        dmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        dmai.allocationSize = dreq.size;
        dmai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &dmai, nullptr,
                                  &o->depth_mem));
        VK_CHECK(vkBindImageMemory(ctx.device, o->depth_image,
                                   o->depth_mem, 0));
        VkImageViewCreateInfo dvi{};
        dvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        dvi.image = o->depth_image;
        dvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        dvi.format = VK_FORMAT_D32_SFLOAT;
        dvi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(ctx.device, &dvi, nullptr,
                                   &o->depth_view));
    }
    VkImageView views[2] = {o->view, o->depth_view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = o->rp;
    fbi.attachmentCount = po.depth ? 2u : 1u;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &o->fb));
    if (create_pipeline(ctx, o->rp, po, &o->pipeline) != VK_SUCCESS)
        return false;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = vb_bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &o->vb));
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(ctx.device, o->vb, &breq);
    VkMemoryAllocateInfo bmai{};
    bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bmai.allocationSize = breq.size;
    bmai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &bmai, nullptr, &o->vb_mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, o->vb, o->vb_mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, o->vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    std::memcpy(mapped, vb_data, vb_bytes);
    vkUnmapMemory(ctx.device, o->vb_mem);
    return true;
}

bool submit_draw(GfxContext& ctx, const Pass& o) {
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
    rbi.clearValueCount = o.depth ? 2u : 1u;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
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
    VaryVertex cv[3] = {};
    for (int i = 0; i < 3; ++i) {
        const float attr = i == 0 ? 0.1875f : (i == 1 ? 0.9375f : 0.6875f);
        const float w = i == 0 ? 1.0f : (i == 1 ? 2.0f : 4.0f);
        const float sx = i == 1 ? 4.0f : 0.0f;
        const float sy = i == 2 ? 4.0f : 0.0f;
        cv[i].pos[0] = (sx / (kW * 0.5f) - 1.0f) * w;
        cv[i].pos[1] = (sy / (kH * 0.5f) - 1.0f) * w;
        cv[i].pos[2] = 0.5f * w;
        cv[i].pos[3] = w;
        for (int c = 0; c < 4; ++c) cv[i].attr[c] = attr;
    }
    Pass o;
    if (!setup_pass(ctx, po, cv, sizeof cv, &o)) {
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
    const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    const bool rejected = r != VK_SUCCESS;
    if (!rejected) {
        vkQueueWaitIdle(ctx.queue);
        std::fprintf(stderr, "FAIL: %s (draw unexpectedly succeeded)\n", what);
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

struct VaryModel {
    double sx[3] = {0, 0, 0};
    double sy[3] = {0, 0, 0};
    double w[3] = {1, 1, 1};
    double attr[3] = {0, 0, 0};
    double area = 0.0;
};

VaryModel make_model(const VaryVertex v[3]) {
    VaryModel t;
    for (int i = 0; i < 3; ++i) {
        t.w[i] = static_cast<double>(v[i].pos[3]);
        const double nx = static_cast<double>(v[i].pos[0]) / t.w[i];
        const double ny = static_cast<double>(v[i].pos[1]) / t.w[i];
        t.sx[i] = (nx * 0.5 + 0.5) * static_cast<double>(kW);
        t.sy[i] = (ny * 0.5 + 0.5) * static_cast<double>(kH);
        t.attr[i] = static_cast<double>(v[i].attr[0]);
    }
    t.area = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], t.sx[2], t.sy[2]);
    return t;
}

uint32_t mask_at(const VaryModel& t, uint32_t samples, uint32_t x,
                 uint32_t y) {
    if (samples == 1) {
        return point_in_tri(t.sx, t.sy, t.area, static_cast<double>(x) + 0.5,
                            static_cast<double>(y) + 0.5)
                   ? 1u
                   : 0u;
    }
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        double ox = 0, oy = 0;
        sample_pos(samples, s, &ox, &oy);
        if (point_in_tri(t.sx, t.sy, t.area, static_cast<double>(x) + ox,
                         static_cast<double>(y) + oy))
            mask |= 1u << s;
    }
    return mask;
}

double eval_block(const VaryModel& t, bool noperspective, double px,
                  double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    const double l0 = e0 / t.area;
    const double l1 = e1 / t.area;
    const double l2 = e2 / t.area;
    if (noperspective)
        return l0 * t.attr[0] + l1 * t.attr[1] + l2 * t.attr[2];
    const double den = l0 / t.w[0] + l1 / t.w[1] + l2 / t.w[2];
    if (std::fabs(den) < 1e-12) return 0.0;
    return (l0 * t.attr[0] / t.w[0] + l1 * t.attr[1] / t.w[1] +
            l2 * t.attr[2] / t.w[2]) /
           den;
}

std::vector<uint8_t> expected_color(const VaryModel& t, bool four_locs,
                                    uint32_t samples) {
    const size_t pixels = static_cast<size_t>(kW) * kH;
    std::vector<uint8_t> out(pixels * samples * 4, 0);
    const uint8_t clear[4] = {0, 0, 0, 255};
    for (size_t p = 0; p < pixels; ++p)
        for (uint32_t s = 0; s < samples; ++s)
            std::memcpy(out.data() + (p * samples + s) * 4, clear, 4);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t cov = mask_at(t, samples, x, y);
            if (cov == 0) continue;
            double cx = static_cast<double>(x) + 0.5;
            double cy = static_cast<double>(y) + 0.5;
            if (samples > 1) {
                double ox = 0.5, oy = 0.5;
                averaged_centroid(samples, cov, &ox, &oy);
                cx = static_cast<double>(x) + ox;
                cy = static_cast<double>(y) + oy;
            }
            const double centre_x = static_cast<double>(x) + 0.5;
            const double centre_y = static_cast<double>(y) + 0.5;
            const float smooth_v = static_cast<float>(
                eval_block(t, false, centre_x, centre_y));
            const float linear_v = static_cast<float>(
                eval_block(t, true, centre_x, centre_y));
            const float cent_smooth_v = static_cast<float>(
                eval_block(t, false, cx, cy));
            const float cent_lin_v = static_cast<float>(
                eval_block(t, true, cx, cy));
            // Core default LAST_VERTEX on a triangle list selects the third
            // vertex of the primitive (public test geometry follows the
            // published indexing; keep this independent-model contract in
            // sync with the topologies exercised by test_provoking_vertex).
            const float flat_add = t.attr[2] > 0.5 ? 0.125f : 0.0f;
            const float flat_a = t.attr[2] > 0.5 ? 0.5f : 0.0f;
            uint8_t rgba[4];
            rgba[0] = unorm8f(band25(smooth_v) + flat_add);
            rgba[1] = unorm8f(band25(linear_v));
            rgba[2] = unorm8f(band25(cent_smooth_v));
            rgba[3] = four_locs ? unorm8f(band25(cent_lin_v))
                                : unorm8f(flat_a);
            const size_t p = static_cast<size_t>(y) * kW + x;
            for (uint32_t s = 0; s < samples; ++s) {
                if ((cov & (1u << s)) == 0) continue;
                std::memcpy(out.data() + (p * samples + s) * 4, rgba, 4);
            }
        }
    }
    return out;
}

bool test_validation(GfxContext& ctx) {
    VkRenderPass rp1 = VK_NULL_HANDLE;
    VkRenderPass rp4 = VK_NULL_HANDLE;
    {
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference cref{0,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp1));
        att.samples = VK_SAMPLE_COUNT_4_BIT;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp4));
    }
    {
        PipelineOptions bad;
        bad.vert = "vary5.vert.spv";
        bad.frag = "vary5_bad.frag.spv";
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipeline(ctx, rp1, bad, &p) != VK_SUCCESS,
               "5 non-flat varying locations rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    {
        PipelineOptions bad;
        bad.frag = "vary_bad_type.frag.spv";
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipeline(ctx, rp1, bad, &p) != VK_SUCCESS,
               "64-bit varying precision rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    vkDestroyRenderPass(ctx.device, rp1, nullptr);
    vkDestroyRenderPass(ctx.device, rp4, nullptr);
    std::printf("vary4: validation matrix PASS\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_vary4: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("test_vary4 device: %s\n", props.deviceName);
    if (const char* out = std::getenv("AURORA_VK_VARY4_OUT"))
        g_outdir = out;
    if (std::getenv("AURORA_VK_VARY4_NEG_DRAW")) {
        PipelineOptions bad;
        bad.frag = "vary4_deriv_bad.frag.spv";
        bad.samples = 4;
        const bool rejected = expect_draw_rejected(
            ctx, bad, "derivative of a fourth non-flat input rejected");
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (negative draw)");
        if (!rejected) return 1;
        std::printf("test_vary4: fourth-location derivative rejected\n");
        return 0;
    }
    bool ok = test_validation(ctx);

    VaryVertex verts[3] = {};
    for (int i = 0; i < 3; ++i) {
        const float attr = i == 0 ? 0.1875f : (i == 1 ? 0.9375f : 0.6875f);
        const float w = i == 0 ? 1.0f : (i == 1 ? 2.0f : 4.0f);
        const float sx = i == 1 ? 4.0f : 0.0f;
        const float sy = i == 2 ? 4.0f : 0.0f;
        verts[i].pos[0] = (sx / (kW * 0.5f) - 1.0f) * w;
        verts[i].pos[1] = (sy / (kH * 0.5f) - 1.0f) * w;
        verts[i].pos[2] = 0.5f * w;
        verts[i].pos[3] = w;
        for (int c = 0; c < 4; ++c) verts[i].attr[c] = attr;
    }
    const VaryModel model = make_model(verts);

    struct Case {
        const char* tag;
        bool four_locs;
        uint32_t samples;
        bool depth;
    } cases[] = {
        {"vary3_s1", false, 1, false},
        {"vary3_s4", false, 4, false},
        {"vary3_s8", false, 8, false},
        {"vary4_s1", true, 1, false},
        {"vary4_s4", true, 4, false},
        {"vary4_s8", true, 8, false},
        {"vary4_s4_depth", true, 4, true},
    };
    for (const Case& c : cases) {
        PipelineOptions po;
        po.frag = c.four_locs ? "vary4.frag.spv" : "vary3.frag.spv";
        po.samples = c.samples;
        po.depth = c.depth;
        Pass o;
        if (!setup_pass(ctx, po, verts, sizeof verts, &o)) {
            o.destroy(ctx);
            std::fprintf(stderr, "FAIL: %s setup/pipeline\n", c.tag);
            ok = false;
            continue;
        }
        if (!submit_draw(ctx, o)) {
            o.destroy(ctx);
            ok = false;
            continue;
        }
        std::vector<uint8_t> color(static_cast<size_t>(kW) * kH * c.samples *
                                   4);
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, o.image_mem, 0, VK_WHOLE_SIZE, 0,
                        &mapped) != VK_SUCCESS) {
            o.destroy(ctx);
            ok = false;
            continue;
        }
        std::memcpy(color.data(), mapped, color.size());
        vkUnmapMemory(ctx.device, o.image_mem);
        const std::vector<uint8_t> want =
            expected_color(model, c.four_locs, c.samples);
        const bool match = color == want;
        if (!match) {
            size_t first = 0;
            while (first < color.size() && color[first] == want[first])
                ++first;
            std::fprintf(stderr,
                         "FAIL: %s colour mismatch at byte %zu: got 0x%02x "
                         "want 0x%02x\n",
                         c.tag, first,
                         first < color.size() ? color[first] : 0,
                         first < want.size() ? want[first] : 0);
            ++g_failures;
        }
        write_dump(std::string(c.tag) + "_color.bin", color);
        std::printf("%s: %ux colour %s (%zu bytes)\n", c.tag, c.samples,
                    match ? "ok" : "MISMATCH", color.size());
        ok = ok && match;
        o.destroy(ctx);
    }
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_vary4: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_vary4: PASS\n");
    return 0;
}
