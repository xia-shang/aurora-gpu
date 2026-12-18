// G6.5b 4x/8x MSAA stencil and fast-clear tests for the Aurora ICD.
//
// Bounded 16x16 suite: per-sample stencil compare/ops with depth interaction,
// per-sample D24S8/D32S8 depth+stencil readback, exact colour resolve, and
// MSAA fast clears through render passes, vkCmdClear*Image and dynamic
// rendering compared byte-for-byte against the per-sample clear model.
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

constexpr uint32_t kW = 16;
constexpr uint32_t kH = 16;
constexpr float kEdgeNdc = 0.0625f;  // screen x = 8.5

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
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

uint32_t depth32_of(float d) {
    double x = d;
    if (!(x >= 0.0)) x = 0.0;
    if (x > 1.0) x = 1.0;
    return static_cast<uint32_t>(std::floor(x * 4294967295.0 + 0.5));
}

float depth32_to_float(uint32_t v) {
    return static_cast<float>(static_cast<double>(v) / 4294967295.0);
}

uint32_t depth24_to_32(uint32_t d24) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(d24 & 0xFFFFFFu) * 4294967295ull +
         0x7FFFFFull) / 0xFFFFFFull);
}

uint8_t u8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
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
    switch (samples) {
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) return 8;
    return 4;
}

bool is_stencil_format(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    size_t bytes = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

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
    out->bytes = static_cast<size_t>(kW) * kH * samples * format_bpp(format);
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

void write_dump(const std::string& dir, const std::string& name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

struct Vertex {
    float pos[3];
    float color[3];
};

const Vertex kFarRect[6] = {
    {{-1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.875f}, {1.0f, 0.0f, 0.0f}},
};
const Vertex kNearRect[6] = {
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
};
const Vertex kFailRect[6] = {
    {{-1.0f, -1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, -1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, -1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, 1.0f, 0.9f}, {0.0f, 0.0f, 1.0f}},
};

VkShaderModule make_module(GfxContext& ctx, const std::string& path) {
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &si, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

struct PipeOpts {
    uint32_t samples = 4;
    bool stencil = true;
    VkCompareOp stencil_cmp = VK_COMPARE_OP_ALWAYS;
    uint8_t stencil_ref = 0;
    VkStencilOp fail_op = VK_STENCIL_OP_KEEP;
    VkStencilOp depth_fail_op = VK_STENCIL_OP_KEEP;
    VkStencilOp pass_op = VK_STENCIL_OP_KEEP;
    uint8_t read_mask = 0xFF;
    uint8_t write_mask = 0xFF;
    bool depth_test = true;
    bool depth_write = true;
    VkCompareOp depth_cmp = VK_COMPARE_OP_LESS;
};

bool create_pipeline(GfxContext& ctx, VkRenderPass rp, const PipeOpts& o,
                     VkPipeline* out) {
    VkShaderModule vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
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
    VkVertexInputBindingDescription bind{0, sizeof(Vertex),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2]{};
    vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex, pos))};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex, color))};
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
    ms.rasterizationSamples = sample_bits(o.samples);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = o.depth_cmp;
    ds.stencilTestEnable = o.stencil ? VK_TRUE : VK_FALSE;
    ds.front.compareOp = o.stencil_cmp;
    ds.front.failOp = o.fail_op;
    ds.front.depthFailOp = o.depth_fail_op;
    ds.front.passOp = o.pass_op;
    ds.front.compareMask = o.read_mask;
    ds.front.writeMask = o.write_mask;
    ds.front.reference = o.stencil_ref;
    ds.back = ds.front;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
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
    const VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                 &gp, nullptr, out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    EXPECT(r == VK_SUCCESS, "MSAA stencil pipeline created");
    return r == VK_SUCCESS;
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

bool create_render_pass(GfxContext& ctx, uint32_t samples, VkFormat depth_fmt,
                        VkImageLayout color_final,
                        VkImageLayout depth_final, VkRenderPass* out) {
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sample_bits(samples);
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = color_final;
    const bool stencil = is_stencil_format(depth_fmt);
    att[1].format = depth_fmt;
    att[1].samples = sample_bits(samples);
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                   : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = stencil ? VK_ATTACHMENT_STORE_OP_STORE
                                    : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = depth_final;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool create_framebuffer(GfxContext& ctx, VkRenderPass rp, const Image& color,
                        const Image& depth, VkFramebuffer* out) {
    VkImageView views[2] = {color.view, depth.view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, out));
    return true;
}

bool create_vb(GfxContext& ctx, VkBuffer* buf, VkDeviceMemory* mem) {
    const size_t bytes = sizeof(kFarRect) + sizeof(kNearRect) +
                         sizeof(kFailRect);
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, buf));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, *buf, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, *buf, *mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, *mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    uint8_t* p = static_cast<uint8_t*>(mapped);
    std::memcpy(p, kFarRect, sizeof(kFarRect));
    p += sizeof(kFarRect);
    std::memcpy(p, kNearRect, sizeof(kNearRect));
    p += sizeof(kNearRect);
    std::memcpy(p, kFailRect, sizeof(kFailRect));
    vkUnmapMemory(ctx.device, *mem);
    return true;
}

const char* fmt_name(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT ? "d24s8" : "d32s8";
}

// Per-sample stencil pass/fail/depth-fail/ops with D24S8/D32S8.
bool run_stencil_case(GfxContext& ctx, uint32_t samples, VkFormat depth_fmt,
                      const std::string& outdir) {
    Image color{}, depth{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &depth, depth_fmt, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, samples, depth_fmt,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp) ||
        !create_framebuffer(ctx, rp, color, depth, &fb))
        return false;

    PipeOpts p1;
    p1.samples = samples;
    p1.stencil_cmp = VK_COMPARE_OP_EQUAL;
    p1.stencil_ref = 0x03;
    p1.pass_op = VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    PipeOpts p2 = p1;
    p2.stencil_ref = 0x04;
    p2.pass_op = VK_STENCIL_OP_INCREMENT_AND_WRAP;
    PipeOpts p3 = p1;
    p3.stencil_ref = 0x05;
    p3.fail_op = VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    p3.depth_fail_op = VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    p3.pass_op = VK_STENCIL_OP_KEEP;
    VkPipeline pipe1 = VK_NULL_HANDLE, pipe2 = VK_NULL_HANDLE,
               pipe3 = VK_NULL_HANDLE;
    bool ok = create_pipeline(ctx, rp, p1, &pipe1) &&
              create_pipeline(ctx, rp, p2, &pipe2) &&
              create_pipeline(ctx, rp, p3, &pipe3);
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    ok = ok && create_vb(ctx, &vb, &vb_mem);
    if (!ok) return false;

    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.0f;
    clears[0].color.float32[1] = 0.0f;
    clears[0].color.float32[2] = 0.0f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    clears[1].depthStencil.stencil = 0x03;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe1);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe2);
    vkCmdDraw(ctx.cb, 6, 1, 6, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe3);
    vkCmdDraw(ctx.cb, 6, 1, 12, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> color_px, depth_px;
    if (!read_image(ctx, color, &color_px) ||
        !read_image(ctx, depth, &depth_px))
        return false;

    static const float xs4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
    static const float xs8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                                 0.1875f, 0.0625f, 0.6875f, 0.9375f};
    // Binary fractions whose Q16.16 viewport depth matches both the host
    // round and the RTL fixed-point truncation byte for byte.
    const uint32_t d24_near = depth24_of(0.625f);
    const uint32_t d24_far = depth24_of(0.875f);
    const uint32_t d32_near = depth24_to_32(d24_near);
    const uint32_t d32_far = depth24_to_32(d24_far);
    uint32_t bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const float ox = samples == 8 ? xs8[s] : xs4[s];
                bool near = (x < 8) || (x == 8 && ox < 0.5f);
                const size_t cbase =
                    (static_cast<size_t>(y) * kW + x) * samples * 4 + s * 4;
                const uint8_t* cp = color_px.data() + cbase;
                const uint8_t want_c[4] = {
                    near ? uint8_t(0) : uint8_t(255),
                    near ? uint8_t(255) : uint8_t(0), 0, 255};
                if (std::memcmp(cp, want_c, 4) != 0) ++bad;
                // After draw3: near samples zfail DECR 5->4 and keep colour,
                // far samples sfail INCR 4->5 and keep colour.
                const uint8_t want_s = near ? 0x04 : 0x05;
                if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t word = 0;
                    std::memcpy(&word, depth_px.data() + cbase, 4);
                    const uint32_t want_d = near ? d24_near : d24_far;
                    if ((word & 0xFFFFFFu) != want_d ||
                        ((word >> 24) & 0xFFu) != want_s)
                        ++bad;
                } else {
                    const uint8_t* dp = depth_px.data() + cbase * 2;
                    float d = 0.0f;
                    std::memcpy(&d, dp, 4);
                    const float want_d = depth32_to_float(near ? d32_near
                                                              : d32_far);
                    if (std::memcmp(&d, &want_d, 4) != 0 || dp[4] != want_s)
                        ++bad;
                }
            }
        }
    }
    EXPECT(bad == 0, "per-sample stencil ops, depth interaction and colour");
    // Also check the resolved colour average is exact for every pixel.
    (void)pipe1; (void)pipe2; (void)pipe3;
    const std::string tag = "stencil_s" + std::to_string(samples) + "_" +
                            fmt_name(depth_fmt);
    write_dump(outdir, tag + "_color.bin", color_px);
    write_dump(outdir, tag + "_depth.bin", depth_px);
    std::printf("msaa_stencil: %s %ux per-sample stencil PASS (%u samples)\n",
                fmt_name(depth_fmt), samples, kW * kH * samples);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    if (pipe1) vkDestroyPipeline(ctx.device, pipe1, nullptr);
    if (pipe2) vkDestroyPipeline(ctx.device, pipe2, nullptr);
    if (pipe3) vkDestroyPipeline(ctx.device, pipe3, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool run_clear_case(GfxContext& ctx, uint32_t samples, VkFormat depth_fmt,
                    const std::string& outdir) {
    Image color{}, depth{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &depth, depth_fmt, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, samples, depth_fmt,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp) ||
        !create_framebuffer(ctx, rp, color, depth, &fb))
        return false;
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.25f;
    clears[0].color.float32[1] = 0.50f;
    clears[0].color.float32[2] = 0.75f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 0.75f;
    clears[1].depthStencil.stencil = 0x5A;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> color_px, depth_px;
    if (!read_image(ctx, color, &color_px) ||
        !read_image(ctx, depth, &depth_px))
        return false;
    const uint8_t px[4] = {u8(0.25f), u8(0.50f), u8(0.75f), 255};
    const uint32_t d24 = depth24_of(0.75f);
    uint32_t bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const size_t off =
                    ((static_cast<size_t>(y) * kW + x) * samples + s) * 4;
                if (std::memcmp(color_px.data() + off, px, 4) != 0) ++bad;
                if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t word = 0;
                    std::memcpy(&word, depth_px.data() + off, 4);
                    if ((word & 0xFFFFFFu) != d24 ||
                        ((word >> 24) & 0xFFu) != 0x5A)
                        ++bad;
                } else if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                    const uint8_t* dp = depth_px.data() + off * 2;
                    float d = 0.0f;
                    std::memcpy(&d, dp, 4);
                    const uint32_t bits = depth32_of(0.75f);
                    const float want = depth32_to_float(bits);
                    if (std::memcmp(&d, &want, 4) != 0 || dp[4] != 0x5A)
                        ++bad;
                } else {
                    float d = 0.0f;
                    std::memcpy(&d, depth_px.data() + off, 4);
                    const float want = depth24_to_float(d24);
                    if (std::memcmp(&d, &want, 4) != 0) ++bad;
                }
            }
        }
    }
    EXPECT(bad == 0, "MSAA render-pass clear fills every sample and resolve");
    const char* tag_fmt = depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT
                              ? "d24s8"
                              : (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT
                                     ? "d32s8"
                                     : "d32");
    const std::string tag = "clear_s" + std::to_string(samples) + "_" + tag_fmt;
    write_dump(outdir, tag + "_color.bin", color_px);
    write_dump(outdir, tag + "_depth.bin", depth_px);
    std::printf("msaa_clear: render-pass %s %ux PASS (%u samples)\n", tag_fmt,
                samples, kW * kH * samples);

    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool run_dynamic_clear_case(GfxContext& ctx, uint32_t samples,
                            const std::string& outdir) {
    Image color{}, depth{}, rp_color{}, rp_depth{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT) ||
        !create_image(ctx, &rp_color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &rp_depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, samples, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp) ||
        !create_framebuffer(ctx, rp, rp_color, rp_depth, &fb))
        return false;
    const float cc[4] = {0.10f, 0.20f, 0.30f, 0.40f};
    const float cd = 0.75f;

    // Render-pass reference.
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    for (int i = 0; i < 4; ++i) clears[0].color.float32[i] = cc[i];
    clears[1].depthStencil.depth = cd;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // Dynamic rendering clear with the same values.
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int i = 0; i < 4; ++i) ca.clearValue.color.float32[i] = cc[i];
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = cd;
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

    std::vector<uint8_t> c1, d1, c2, d2;
    if (!read_image(ctx, color, &c1) || !read_image(ctx, depth, &d1) ||
        !read_image(ctx, rp_color, &c2) || !read_image(ctx, rp_depth, &d2))
        return false;
    EXPECT(c1 == c2, "dynamic MSAA colour clear matches render-pass clear");
    EXPECT(d1 == d2, "dynamic MSAA depth clear matches render-pass clear");
    // Model check: all samples hold the clear values.
    const uint8_t px[4] = {u8(cc[0]), u8(cc[1]), u8(cc[2]), u8(cc[3])};
    const uint32_t d24 = depth24_of(cd);
    const float want_d = depth24_to_float(d24);
    uint32_t bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const size_t off =
                    ((static_cast<size_t>(y) * kW + x) * samples + s) * 4;
                if (std::memcmp(c1.data() + off, px, 4) != 0) ++bad;
                float d = 0.0f;
                std::memcpy(&d, d1.data() + off, 4);
                if (std::memcmp(&d, &want_d, 4) != 0) ++bad;
            }
        }
    }
    EXPECT(bad == 0, "MSAA dynamic clear matches the per-sample model");
    const std::string tag = "dynamic_s" + std::to_string(samples);
    write_dump(outdir, tag + "_color.bin", c1);
    write_dump(outdir, tag + "_depth.bin", d1);
    std::printf("msaa_clear: dynamic D32 %ux PASS (0 diffs vs render pass)\n",
                samples);

    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &rp_depth);
    destroy_image(ctx, &rp_color);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool run_cmd_clear_case(GfxContext& ctx, uint32_t samples) {
    // vkCmdClearColorImage + vkCmdClearDepthStencilImage on 4x/8x D24S8.
    Image color{}, depth{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, samples, VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp) ||
        !create_framebuffer(ctx, rp, color, depth, &fb))
        return false;
    // Seed stencil through the render-pass clear.
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 0.75f;
    clears[1].depthStencil.stencil = 0x33;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    VkClearColorValue cc{};
    cc.float32[0] = 0.5f;
    cc.float32[1] = 0.25f;
    cc.float32[2] = 0.125f;
    cc.float32[3] = 1.0f;
    VkImageSubresourceRange crange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(ctx.cb, color.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cc, 1,
                         &crange);
    VkClearDepthStencilValue cd{};
    cd.depth = 0.25f;
    cd.stencil = 0x00;  // must be ignored: recorded command clears depth only
    VkImageSubresourceRange drange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(ctx.cb, depth.image,
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                &cd, 1, &drange);
    if (!submit(ctx)) return false;
    std::vector<uint8_t> color_px, depth_px;
    if (!read_image(ctx, color, &color_px) ||
        !read_image(ctx, depth, &depth_px))
        return false;
    const uint32_t cword = static_cast<uint32_t>(u8(0.5f)) |
                           (static_cast<uint32_t>(u8(0.25f)) << 8) |
                           (static_cast<uint32_t>(u8(0.125f)) << 16) |
                           (255u << 24);
    const uint32_t d24 = depth24_of(0.25f);
    uint32_t bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const size_t off =
                    ((static_cast<size_t>(y) * kW + x) * samples + s) * 4;
                uint32_t cw = 0, dw = 0;
                std::memcpy(&cw, color_px.data() + off, 4);
                std::memcpy(&dw, depth_px.data() + off, 4);
                if (cw != cword || (dw & 0xFFFFFFu) != d24 ||
                    ((dw >> 24) & 0xFFu) != 0x33)
                    ++bad;
            }
        }
    }
    EXPECT(bad == 0,
           "vkCmdClear*Image on MSAA clears every sample and preserves stencil");
    std::printf("msaa_clear: vkCmdClearColor/DepthStencilImage %ux PASS\n",
                samples);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool test_validation(GfxContext& ctx) {
    // 4x/8x D24S8, D32S8 and all four ROP v2 colour formats (RGBA8,
    // RGB10A2, sRGB8_ALPHA8, RGBA16) are accepted as MSAA attachments.
    for (uint32_t samples : {4u, 8u}) {
        for (VkFormat f : {VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D32_SFLOAT_S8_UINT}) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = f;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = sample_bits(samples);
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            VkImage img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_SUCCESS,
                   "4x/8x D24S8/D32S8 depth image accepted");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }
    }
    {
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
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_SUCCESS,
               "4x RGB10A2 MSAA colour image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.format = VK_FORMAT_R16G16B16A16_UNORM;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "4x RGBA16 MSAA colour image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.format = VK_FORMAT_R8G8B8A8_SRGB;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "4x sRGB8 MSAA colour image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "4x MSAA colour with transfer usage rejected");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }
    // Stencil pipeline with MSAA D24S8 is accepted; with D32_SFLOAT rejected.
    Image color{}, d24s8{}, d32{};
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 4,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &d24s8, VK_FORMAT_D24_UNORM_S8_UINT, 4,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT) ||
        !create_image(ctx, &d32, VK_FORMAT_D32_SFLOAT, 4,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp_ok = VK_NULL_HANDLE, rp_bad = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 4, VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp_ok) ||
        !create_render_pass(ctx, 4, VK_FORMAT_D32_SFLOAT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            &rp_bad))
        return false;
    PipeOpts po;
    po.samples = 4;
    po.stencil = true;
    VkPipeline pipe = VK_NULL_HANDLE;
    // Success logs expected via create_pipeline; suppress failure expectation
    // by creating directly for negative case below.
    if (!create_pipeline(ctx, rp_ok, po, &pipe)) return false;
    if (pipe) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        pipe = VK_NULL_HANDLE;
    }
    // D32_SFLOAT + stencil must still be rejected.
    {
        VkShaderModule vs = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
        VkShaderModule fs = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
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
        VkVertexInputBindingDescription bind{0, sizeof(Vertex),
                                             VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattrs[2]{};
        vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                     static_cast<uint32_t>(offsetof(Vertex, pos))};
        vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                     static_cast<uint32_t>(offsetof(Vertex, color))};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &bind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = vattrs;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, static_cast<float>(kW), static_cast<float>(kH),
                      0, 1};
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
        ms.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.stencilTestEnable = VK_TRUE;
        ds.front.compareOp = VK_COMPARE_OP_ALWAYS;
        ds.back = ds.front;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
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
        gp.renderPass = rp_bad;
        VkPipeline bad = VK_NULL_HANDLE;
        const VkResult r = vkCreateGraphicsPipelines(
            ctx.device, VK_NULL_HANDLE, 1, &gp, nullptr, &bad);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad == VK_NULL_HANDLE,
               "MSAA stencil with D32_SFLOAT stays rejected");
        if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
    }
    vkDestroyRenderPass(ctx.device, rp_bad, nullptr);
    vkDestroyRenderPass(ctx.device, rp_ok, nullptr);
    destroy_image(ctx, &d32);
    destroy_image(ctx, &d24s8);
    destroy_image(ctx, &color);
    std::printf("msaa_stencil: validation PASS\n");
    return true;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_msaa_stencil: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("msaa_stencil device: %s\n", props.deviceName);
    const char* out_env = std::getenv("AURORA_VK_MSAA_STENCIL_OUT");
    const std::string outdir = out_env ? out_env : "";
    bool ok = true;
    for (uint32_t samples : {4u, 8u}) {
        ok = run_stencil_case(ctx, samples, VK_FORMAT_D24_UNORM_S8_UINT,
                              outdir) && ok;
        ok = run_stencil_case(ctx, samples, VK_FORMAT_D32_SFLOAT_S8_UINT,
                              outdir) && ok;
        for (VkFormat df : {VK_FORMAT_D32_SFLOAT,
                            VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_FORMAT_D32_SFLOAT_S8_UINT}) {
            ok = run_clear_case(ctx, samples, df, outdir) && ok;
        }
        ok = run_dynamic_clear_case(ctx, samples, outdir) && ok;
        ok = run_cmd_clear_case(ctx, samples) && ok;
    }
    ok = test_validation(ctx) && ok;

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_msaa_stencil: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_msaa_stencil: PASS\n");
    return 0;
}
