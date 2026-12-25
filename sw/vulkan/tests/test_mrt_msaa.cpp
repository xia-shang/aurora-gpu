// G6.12 MRT + MSAA tests for the Aurora host RefBackend / ICD.
//
// Runs 2 and 4 RGBA8 colour attachments at 4x and 8x with a shared D32 depth
// attachment, per-attachment resolves, per-target clear/blend/mask and a
// depth-tested near/far edge pair. The test self-checks per-sample depth,
// per-sample colour, exact Nx->1x averages and the fixed sample split, then
// dumps every attachment for the RefBackend-vs-RTL differential driver.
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
// Screen edge x = 4.5 for an 8-pixel viewport.
constexpr float kEdgeNdc = 0.125f;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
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
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    switch (samples) {
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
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
    VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
    if (r != VK_SUCCESS) return false;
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
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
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
    const size_t bytes =
        static_cast<size_t>(kW) * kH * 4ull * img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

void write_dump(const std::string& dir, const std::string& name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

VkShaderModule make_module(GfxContext& ctx, const std::string& path) {
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &si, nullptr, &m);
    EXPECT(r == VK_SUCCESS, ("vkCreateShaderModule " + path).c_str());
    return m;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kRectVerts = 6;
const Vertex3 kFarRect[kRectVerts] = {
    {{-1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
};
const Vertex3 kNearRect[kRectVerts] = {
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
};

struct TargetState {
    VkBlendFactor src;
    VkBlendFactor dst;
    VkBlendOp op;
    VkColorComponentFlags mask;
};

// Target 0: replace, full mask. Target 1: src-alpha, RGB only. Target 2:
// additive, R/G/A (blue keeps destination). Target 3: min, R/B only.
const TargetState kTargets[4] = {
    {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xF},
    {VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
     VK_BLEND_OP_ADD, 0x7},
    {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 0xB},
    {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_MIN, 0x5},
};

const float kClears[4][4] = {
    {0.25f, 0.50f, 0.75f, 1.0f},
    {0.20f, 0.40f, 0.60f, 0.80f},
    {0.10f, 0.30f, 0.50f, 0.70f},
    {0.90f, 0.20f, 0.40f, 0.60f},
};

uint8_t u8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

bool run_combo(GfxContext& ctx, uint32_t samples, uint32_t color_count,
               const std::string& outdir) {
    bool ok = true;
    Image colors[4], resolves[4], depth;
    for (uint32_t t = 0; t < color_count; ++t) {
        ok = create_image(ctx, &colors[t], VK_FORMAT_R8G8B8A8_UNORM, samples,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT) && ok;
        ok = create_image(ctx, &resolves[t], VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT) && ok;
    }
    ok = create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT) && ok;
    if (!ok) return false;

    const uint32_t attachments = color_count * 2 + 1;
    std::vector<VkAttachmentDescription> att(attachments);
    for (uint32_t t = 0; t < color_count; ++t) {
        att[t].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[t].samples = sample_bits(samples);
        att[t].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[t].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[t].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[t].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[t].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[t].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        const uint32_t r = color_count + 1 + t;
        att[r].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[r].samples = VK_SAMPLE_COUNT_1_BIT;
        att[r].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[r].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[r].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[r].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[r].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[r].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    const uint32_t d = color_count;
    att[d].format = VK_FORMAT_D32_SFLOAT;
    att[d].samples = sample_bits(samples);
    att[d].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[d].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[d].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[d].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[d].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[d].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    std::vector<VkAttachmentReference> cref(color_count), rref(color_count);
    for (uint32_t t = 0; t < color_count; ++t) {
        cref[t] = {t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        rref[t] = {color_count + 1 + t,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference dref{d,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = color_count;
    sub.pColorAttachments = cref.data();
    sub.pResolveAttachments = rref.data();
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = attachments;
    rpi.pAttachments = att.data();
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) == VK_SUCCESS,
           "MRT MSAA render pass with per-attachment resolves created");

    std::vector<VkImageView> views;
    for (uint32_t t = 0; t < color_count; ++t) views.push_back(colors[t].view);
    views.push_back(depth.view);
    for (uint32_t t = 0; t < color_count; ++t)
        views.push_back(resolves[t].view);
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = static_cast<uint32_t>(views.size());
    fbi.pAttachments = views.data();
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) == VK_SUCCESS,
           "MRT MSAA framebuffer created");

    VkShaderModule vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/mrt_depth.frag.spv");
    if (!vs || !fs) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(Vertex3),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2]{};
    vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex3, pos))};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex3, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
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
    ms.rasterizationSamples = sample_bits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (uint32_t t = 0; t < color_count; ++t) {
        const TargetState& st = kTargets[t];
        const bool blend = t != 0;
        cba[t].blendEnable = blend ? VK_TRUE : VK_FALSE;
        cba[t].srcColorBlendFactor = blend ? st.src : VK_BLEND_FACTOR_ONE;
        cba[t].dstColorBlendFactor = blend ? st.dst : VK_BLEND_FACTOR_ZERO;
        cba[t].colorBlendOp = blend ? st.op : VK_BLEND_OP_ADD;
        cba[t].srcAlphaBlendFactor = cba[t].srcColorBlendFactor;
        cba[t].dstAlphaBlendFactor = cba[t].dstColorBlendFactor;
        cba[t].alphaBlendOp = cba[t].colorBlendOp;
        cba[t].colorWriteMask = st.mask;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = color_count;
    cbs.pAttachments = cba;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cbs;
    gp.layout = layout;
    gp.renderPass = rp;
    gp.subpass = 0;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gp, nullptr, &pipe);
    EXPECT(pr == VK_SUCCESS, "MRT MSAA pipeline created");

    const size_t vb_bytes = sizeof(kFarRect) + sizeof(kNearRect);
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    if (pr == VK_SUCCESS) {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = vb_bytes;
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &vb));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, vb, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &vb_mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        std::memcpy(mapped, kFarRect, sizeof(kFarRect));
        std::memcpy(static_cast<uint8_t*>(mapped) + sizeof(kFarRect),
                    kNearRect, sizeof(kNearRect));
        vkUnmapMemory(ctx.device, vb_mem);

        VkCommandBufferBeginInfo bi2{};
        bi2.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi2));
        std::vector<VkClearValue> clears(attachments);
        for (uint32_t t = 0; t < color_count; ++t)
            for (int c = 0; c < 4; ++c)
                clears[t].color.float32[c] = kClears[t][c];
        clears[d].depthStencil.depth = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = d + 1;  // color + depth; resolves are DONT_CARE
        rbi.pClearValues = clears.data();
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        // One draw containing far then near rectangles keeps the RTL staging
        // and simulator invocations bounded while preserving draw order and
        // the per-sample depth/colour result.
        vkCmdDraw(ctx.cb, kRectVerts * 2, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
    }

    if (pr == VK_SUCCESS) {
        const std::string tag =
            "s" + std::to_string(samples) + "_t" + std::to_string(color_count);
        std::vector<std::vector<uint8_t>> px(color_count);
        std::vector<uint8_t> dpx;
        for (uint32_t t = 0; t < color_count; ++t)
            ok = read_image(ctx, colors[t], &px[t]) && ok;
        ok = read_image(ctx, depth, &dpx) && ok;
        if (ok) write_dump(outdir, tag + "_depth.bin", dpx);
        for (uint32_t t = 0; t < color_count; ++t) {
            if (!ok) break;
            write_dump(outdir, tag + "_color" + std::to_string(t) + ".bin",
                       px[t]);
            std::vector<uint8_t> res;
            ok = read_image(ctx, resolves[t], &res) && ok;
            if (!ok) break;
            write_dump(outdir, tag + "_resolve" + std::to_string(t) + ".bin",
                       res);
            // Exact average over the N samples for every target pixel.
            uint32_t avg_bad = 0;
            for (uint32_t p = 0; p < kW * kH; ++p) {
                for (int c = 0; c < 4; ++c) {
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < samples; ++s)
                        sum += px[t][(p * samples + s) * 4 + c];
                    const uint8_t want = static_cast<uint8_t>(
                        (sum + samples / 2) / samples);
                    if (res[p * 4 + c] != want) ++avg_bad;
                }
            }
            EXPECT(avg_bad == 0,
                   ("MRT MSAA resolve is the exact Nx->1x average for target " +
                    std::to_string(t)).c_str());
            if (t == 0) {
                // Target 0 uses replace blending: check the fixed sample split
                // at the edge and pure near/far interiors.
                const uint8_t green[4] = {0, 255, 0, 255};
                const uint8_t red[4] = {255, 0, 0, 255};
                for (uint32_t y : {0u, kH / 2, kH - 1}) {
                    const uint32_t p_in = (y * kW + 3) * 4;
                    const uint32_t p_edge = (y * kW + 4) * 4;
                    const uint32_t p_out = (y * kW + 5) * 4;
                    EXPECT(std::memcmp(res.data() + p_in, green, 4) == 0,
                           "target 0 near interior resolves green");
                    EXPECT(std::memcmp(res.data() + p_out, red, 4) == 0,
                           "target 0 far exterior resolves red");
                    EXPECT(res[p_edge + 0] == 128 && res[p_edge + 1] == 128 &&
                               res[p_edge + 2] == 0 &&
                               res[p_edge + 3] == 255,
                           "target 0 edge resolves 2:2 / 4:4 to "
                           "(128,128,0,255)");
                    for (uint32_t s = 0; s < samples; ++s) {
                        const float* dp = reinterpret_cast<const float*>(
                            dpx.data() +
                            ((y * kW + 4) * samples + s) * 4);
                        // Fixed patterns: near sample positions are x<0.5.
                        static const float ox4[4] = {0.375f, 0.875f,
                                                     0.125f, 0.625f};
                        static const float ox8[8] = {0.5625f, 0.4375f,
                                                     0.8125f, 0.3125f,
                                                     0.1875f, 0.0625f,
                                                     0.6875f, 0.9375f};
                        const float ox = samples == 8 ? ox8[s] : ox4[s];
                        const float want_d = ox < 0.5f ? 0.625f : 0.875f;
                        EXPECT(std::fabs(*dp - want_d) < 1e-5f,
                               "per-sample depth follows the fixed edge split");
                    }
                }
            }
            // Per-target write masks: disabled destination channels survive.
            if (t == 1) {
                const uint8_t want_a = u8(kClears[1][3]);
                for (uint32_t s = 0; s < samples; ++s) {
                    const uint32_t p = (((kH / 2) * kW + 4) * samples + s) * 4;
                    EXPECT(px[t][p + 3] == want_a,
                           "target 1 alpha mask preserves destination alpha");
                }
            }
            if (t == 2) {
                const uint8_t want_b = u8(kClears[2][2]);
                for (uint32_t s = 0; s < samples; ++s) {
                    const uint32_t p = (((kH / 2) * kW + 4) * samples + s) * 4;
                    EXPECT(px[t][p + 2] == want_b,
                           "target 2 blue mask preserves destination B");
                }
            }
            if (t == 3) {
                const uint8_t want_g = u8(kClears[3][1]);
                const uint8_t want_a = u8(kClears[3][3]);
                for (uint32_t s = 0; s < samples; ++s) {
                    const uint32_t p = (((kH / 2) * kW + 4) * samples + s) * 4;
                    EXPECT(px[t][p + 1] == want_g &&
                               px[t][p + 3] == want_a,
                           "target 3 G/A mask preserves destination G and A");
                }
            }
        }
    }

    if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
    if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    for (uint32_t t = 0; t < color_count; ++t) {
        destroy_image(ctx, &resolves[t]);
        destroy_image(ctx, &colors[t]);
    }
    return ok;
}

bool test_validation(GfxContext& ctx) {
    // G6.5c: non-RGBA8 colour MSAA images/passes are supported for RGB10A2,
    // sRGB8_ALPHA8 and RGBA16 (attachment 0 only); other combinations stay
    // loud (sampled/transfer MSAA usage, RGBA16 at a secondary target).
    for (VkFormat f : {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                       VK_FORMAT_R8G8B8A8_SRGB,
                       VK_FORMAT_R16G16B16A16_UNORM}) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = f;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "4x MSAA non-RGBA8 colour image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "4x MSAA non-RGBA8 colour with transfer usage rejected");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }
    {
        VkAttachmentDescription att[2]{};
        for (int i = 0; i < 2; ++i) {
            att[i].format = i == 0 ? VK_FORMAT_R8G8B8A8_UNORM
                                   : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            att[i].samples = VK_SAMPLE_COUNT_4_BIT;
            att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference ref[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 2;
        sub.pColorAttachments = ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) ==
                   VK_SUCCESS,
               "MRT 4x MSAA render pass with RGB10A2 secondary target "
               "accepted");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        att[1].format = VK_FORMAT_R16G16B16A16_UNORM;
        rp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "MRT 4x MSAA RGBA16 secondary target rejected");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    std::printf("mrt_msaa: validation: non-RGBA8 4x MSAA targets accepted; "
                "RGBA16 secondary and MSAA transfer usage rejected\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_mrt_msaa: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("mrt_msaa device: %s\n", props.deviceName);
    const char* out_env = std::getenv("AURORA_VK_MRT_MSAA_OUT");
    const std::string outdir = out_env ? out_env : "";
    bool ok = true;
    ok = ok && run_combo(ctx, 4, 2, outdir);
    ok = ok && run_combo(ctx, 8, 2, outdir);
    ok = ok && run_combo(ctx, 4, 4, outdir);
    ok = ok && run_combo(ctx, 8, 4, outdir);
    ok = ok && test_validation(ctx);

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_mrt_msaa: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_mrt_msaa: PASS\n");
    return 0;
}
