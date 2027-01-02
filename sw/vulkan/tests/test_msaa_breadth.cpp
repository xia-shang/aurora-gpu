// G6.5c 4x/8x MSAA breadth tests for the Aurora host RefBackend / ICD.
//
// Bounded 8x4 attachments covering:
//   * RGB10A2, sRGB8_ALPHA8 and RGBA16 per-sample colour storage in one
//     mixed-format MRT pass (RGBA16 target 0, 32-bit formats targets 1..3),
//     edge/interior coverage, per-sample depth test/write, additive blending
//     with distinct per-target write masks, render-pass fast clear and exact
//     per-format colour resolves;
//   * render-pass depth/stencil resolve attachments (VkSubpassDescription
//     DepthStencilResolve via vkCreateRenderPass2) for D24S8/D32S8/D32_FLOAT
//     at 4x/8x with SAMPLE_ZERO/AVERAGE/MIN/MAX depth modes and
//     SAMPLE_ZERO/MIN/MAX stencil modes;
//   * dynamic-rendering depth resolve (VkRenderingAttachmentInfo resolveMode/
//     resolveImageView) on a D32_FLOAT 4x attachment;
//   * a loud validation matrix for unsupported modes, format/usage mismatches
//     and bad resolve attachments.
//
// Every attachment dump is written to AURORA_VK_MSAA_BREADTH_OUT for the
// RefBackend-vs-RTL byte-exact differential driver.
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
// Screen-space vertical edge x = 4.5 for an 8-pixel viewport.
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

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    switch (samples) {
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_R16G16B16A16_UNORM) return 8;
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) return 8;
    return 4;
}

bool is_depth_fmt(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool is_stencil_fmt(VkFormat f) {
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
};

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage,
                  const VkImageStencilUsageCreateInfo* stencil_usage =
                      nullptr) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.pNext = stencil_usage;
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
        is_depth_fmt(format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                             : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) !=
        VK_SUCCESS)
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

bool read_image(GfxContext& ctx, const Image& img,
                std::vector<uint8_t>* out) {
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

VkShaderModule make_module(GfxContext& ctx, const std::string& path) {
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
        VK_SUCCESS)
        return VK_NULL_HANDLE;
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, *mem);
    return buf;
}

bool make_pipeline(GfxContext& ctx, VkRenderPass rp, uint32_t samples,
                   uint32_t color_count, const VkFormat* formats,
                   const bool* additive, const VkColorComponentFlags* masks,
                   const char* fs_name, bool depth_test, bool stencil,
                   uint8_t stencil_ref, VkPipeline* out) {
    VkShaderModule vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/" + fs_name);
    if (!vs || !fs) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) return false;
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
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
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
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    ds.stencilTestEnable = stencil ? VK_TRUE : VK_FALSE;
    ds.front.compareOp = VK_COMPARE_OP_ALWAYS;
    ds.front.passOp = VK_STENCIL_OP_REPLACE;
    ds.front.compareMask = 0xFF;
    ds.front.writeMask = 0xFF;
    ds.front.reference = stencil_ref;
    ds.back = ds.front;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (uint32_t t = 0; t < color_count; ++t) {
        const bool blend = additive ? additive[t] : false;
        cba[t].blendEnable = blend ? VK_TRUE : VK_FALSE;
        cba[t].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba[t].dstColorBlendFactor =
            blend ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
        cba[t].colorBlendOp = VK_BLEND_OP_ADD;
        cba[t].srcAlphaBlendFactor = cba[t].srcColorBlendFactor;
        cba[t].dstAlphaBlendFactor = cba[t].dstColorBlendFactor;
        cba[t].alphaBlendOp = VK_BLEND_OP_ADD;
        cba[t].colorWriteMask = masks ? masks[t] : 0xF;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = color_count;
    cbs.pAttachments = cba;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = color_count;
    pri.pColorAttachmentFormats = formats;
    pri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.pNext = rp ? nullptr : &pri;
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
    ci.subpass = 0;
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    EXPECT(r == VK_SUCCESS, "breadth pipeline created");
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

struct Word {
    uint32_t lo = 0;
    uint32_t hi = 0;
};

Word pack_color(VkFormat fmt, float r, float g, float b, float a) {
    Word w{};
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        w.lo = u16(r) | (u16(g) << 16);
        w.hi = u16(b) | (u16(a) << 16);
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        w.lo = u10(r) | (u10(g) << 10) | (u10(b) << 20) | (u2(a) << 30);
    } else if (fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        // Test colours are endpoints 0/1, for which linear and sRGB bytes
        // are both 0/255; alpha is linear.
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
        // Endpoint source codes: additive in 16-bit linear is identity on dst
        // for a 0 source code and saturating white for 255.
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
    for (const Word& w : samples) {
        for (int c = 0; c < 4; ++c)
            ch[c].push_back((w.lo >> (8 * c)) & 0xFFu);
    }
    out.lo = avg(ch[0]) | (avg(ch[1]) << 8) | (avg(ch[2]) << 16) |
             (avg(ch[3]) << 24);
    return out;
}

float depth_from_24(uint32_t q) {
    return static_cast<float>(static_cast<double>(q & 0xFFFFFFu) /
                              16777215.0);
}
uint32_t depth24_of(float d) {
    double x = d;
    if (!(x >= 0.0)) x = 0.0;
    if (x > 1.0) x = 1.0;
    return static_cast<uint32_t>(std::floor(x * 16777215.0 + 0.5));
}
uint32_t depth24_to_32(uint32_t d24) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(d24 & 0xFFFFFFu) * 4294967295ull +
         0x7FFFFFull) / 0xFFFFFFull);
}
float depth_from_32(uint32_t d32) {
    return static_cast<float>(static_cast<double>(d32) / 4294967295.0);
}

// Sample positions in pixel space (same fixed patterns as docs/05).
bool sample_near(uint32_t samples, uint32_t s) {
    static const float xs4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
    static const float xs8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                                 0.1875f, 0.0625f, 0.6875f, 0.9375f};
    const float ox = samples == 8 ? xs8[s] : xs4[s];
    return ox < 0.5f;  // pixel x=4 only; handled by caller for x
}

// ---------------------------------------------------------------------------
// Mixed-format MRT + MSAA (RGBA16 target 0, RGB10A2/sRGB8/RGBA8 targets 1..3)
// ---------------------------------------------------------------------------
bool run_mix_case(GfxContext& ctx, uint32_t samples,
                  const std::string& outdir) {
    const VkFormat fmts[4] = {VK_FORMAT_R16G16B16A16_UNORM,
                              VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                              VK_FORMAT_R8G8B8A8_SRGB,
                              VK_FORMAT_R8G8B8A8_UNORM};
    const bool blend[4] = {true, true, true, true};
    const VkColorComponentFlags masks[4] = {0x7, 0xB, 0xE, 0x3};
    // Clear colours (linear float inputs): black alpha1, blue alpha1,
    // red alpha0, red alpha0.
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

    VkAttachmentDescription att[9]{};
    for (uint32_t t = 0; t < 4; ++t) {
        att[t].format = fmts[t];
        att[t].samples = sample_bits(samples);
        att[t].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[t].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[t].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[t].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[t].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[t].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    att[4].format = VK_FORMAT_D32_SFLOAT;
    att[4].samples = sample_bits(samples);
    att[4].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[4].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[4].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[4].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[4].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[4].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t r = 5 + t;
        att[r].format = fmts[t];
        att[r].samples = VK_SAMPLE_COUNT_1_BIT;
        att[r].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[r].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[r].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[r].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[r].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[r].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkAttachmentReference cref[4], rref[4];
    for (uint32_t t = 0; t < 4; ++t) {
        cref[t] = {t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        rref[t] = {5 + t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference dref{4,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 4;
    sub.pColorAttachments = cref;
    sub.pResolveAttachments = rref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 9;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) != VK_SUCCESS) {
        EXPECT(false, "mixed MRT MSAA render pass created");
        return false;
    }
    VkImageView views[9];
    for (uint32_t t = 0; t < 4; ++t) views[t] = colors[t].view;
    views[4] = depth.view;
    for (uint32_t t = 0; t < 4; ++t) views[5 + t] = resolves[t].view;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 9;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) != VK_SUCCESS) {
        EXPECT(false, "mixed MRT MSAA framebuffer created");
        return false;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    bool ok = make_pipeline(ctx, rp, samples, 4, fmts, blend, masks,
                            "mrt_depth.frag.spv", true, false, 0, &pipe);
    std::vector<Vertex3> vbverts(sizeof(kFarRect) / sizeof(kFarRect[0]) +
                                 sizeof(kNearRect) / sizeof(kNearRect[0]));
    std::memcpy(vbverts.data(), kFarRect, sizeof(kFarRect));
    std::memcpy(vbverts.data() + 6, kNearRect, sizeof(kNearRect));
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = create_buffer(ctx, vbverts.data(),
                                vbverts.size() * sizeof(Vertex3), &vb_mem);
    if (!ok || !vb) return false;

    if (!begin(ctx)) return false;
    VkClearValue cvals[5]{};
    for (uint32_t t = 0; t < 4; ++t)
        for (int c = 0; c < 4; ++c)
            cvals[t].color.float32[c] = clears[t][c];
    cvals[4].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 5;
    rbi.pClearValues = cvals;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 12, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // Build the independent per-sample model.
    std::vector<uint8_t> want_color[4], want_depth, want_res[4];
    for (uint32_t t = 0; t < 4; ++t) {
        const size_t n = static_cast<size_t>(kW) * kH * samples;
        want_color[t].resize(n * format_bpp(fmts[t]));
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
    // D32_SFLOAT MSAA draws store the 24-bit quantised depth (format 0 path).
    const float d32_far = depth_from_24(q_far);
    const float d32_near = depth_from_24(q_near);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            std::vector<Word> per_target[4];
            for (uint32_t t = 0; t < 4; ++t) per_target[t].reserve(samples);
            for (uint32_t s = 0; s < samples; ++s) {
                const bool near_cov =
                    (x < 4) || (x == 4 && sample_near(samples, s));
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
                std::memcpy(want_depth.data() +
                                (pix * samples + s) * 4, &d, 4);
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
           "mixed MRT depth: per-sample near/far depths and edge split match");
    const std::string tag = "mix_s" + std::to_string(samples);
    write_dump(outdir, tag + "_depth.bin", got_depth);
    for (uint32_t t = 0; t < 4; ++t) {
        std::vector<uint8_t> got, got_res;
        if (!read_image(ctx, colors[t], &got) ||
            !read_image(ctx, resolves[t], &got_res))
            return false;
        EXPECT(got == want_color[t],
               "mixed MRT per-sample colour matches the format model");
        EXPECT(got_res == want_res[t],
               "mixed MRT per-target resolve matches exact field average");
        write_dump(outdir, tag + "_color" + std::to_string(t) + ".bin", got);
        write_dump(outdir, tag + "_resolve" + std::to_string(t) + ".bin",
                   got_res);
    }
    std::printf("msaa_breadth: mixed MRT RGBA16/RGB10A2/sRGB8/RGBA8 %ux PASS "
                "(%zu samples)\n", samples, static_cast<size_t>(kW) * kH *
                samples);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    for (uint32_t t = 0; t < 4; ++t) {
        destroy_image(ctx, &resolves[t]);
        destroy_image(ctx, &colors[t]);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Depth/stencil resolve via render-pass resolve attachment (vkCreateRenderPass2)
// ---------------------------------------------------------------------------
bool create_ds_resolve_pass(GfxContext& ctx, uint32_t samples,
                            VkFormat depth_fmt, VkResolveModeFlagBits depth_mode,
                            VkResolveModeFlagBits stencil_mode,
                            VkRenderPass* out) {
    VkAttachmentDescription2 att[3]{};
    for (int i = 0; i < 3; ++i) {
        att[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    }
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sample_bits(samples);
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const bool stencil = is_stencil_fmt(depth_fmt);
    att[1].format = depth_fmt;
    att[1].samples = sample_bits(samples);
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp =
        stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp =
        stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    att[2].format = depth_fmt;
    att[2].samples = VK_SAMPLE_COUNT_1_BIT;
    att[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[2].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 cref{};
    cref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    cref.attachment = 0;
    cref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 dref{};
    dref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    dref.attachment = 1;
    dref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 rref{};
    rref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    rref.attachment = 2;
    rref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkSubpassDescriptionDepthStencilResolve dsr{};
    dsr.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE;
    dsr.depthResolveMode = depth_mode;
    dsr.stencilResolveMode = stencil_mode;
    dsr.pDepthStencilResolveAttachment = &rref;
    VkSubpassDescription2 sub{};
    sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
    sub.pNext = &dsr;
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo2 rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
    rpi.attachmentCount = 3;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    return vkCreateRenderPass2(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

bool run_renderpass_resolve_case(GfxContext& ctx, uint32_t samples,
                                 VkFormat depth_fmt, VkResolveModeFlagBits dmode,
                                 VkResolveModeFlagBits smode,
                                 const std::string& tag,
                                 const std::string& outdir) {
    Image color{}, depth{}, resolve{};
    VkImageStencilUsageCreateInfo su{};
    su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    const VkImageStencilUsageCreateInfo* sup =
        is_stencil_fmt(depth_fmt) ? &su : nullptr;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, depth_fmt, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, sup) ||
        !create_image(ctx, &resolve, depth_fmt, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, sup))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_ds_resolve_pass(ctx, samples, depth_fmt, dmode, smode, &rp)) {
        EXPECT(false, "depth/stencil resolve render pass created");
        return false;
    }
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
    bool ok = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) ==
              VK_SUCCESS;
    VkPipeline near_pipe = VK_NULL_HANDLE;
    const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    ok = ok && make_pipeline(ctx, rp, samples, 1, &color_fmt, nullptr, nullptr,
                             "triangle.frag.spv", true, is_stencil_fmt(depth_fmt),
                             0x22, &near_pipe);
    VkDeviceMemory near_mem = VK_NULL_HANDLE;
    Vertex3 near_green[6];
    std::memcpy(near_green, kNearRect, sizeof(kNearRect));
    VkBuffer near_vb = create_buffer(ctx, near_green, sizeof(near_green),
                                     &near_mem);
    if (!ok || !near_vb) return false;

    if (!begin(ctx)) return false;
    // Depth clear is the far value 0.875; the single near draw writes 0.625
    // and stencil 0x22 only to samples it covers, giving the per-sample
    // near/far split in one staged draw per resolve case.
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.25f;
    clears[0].color.float32[1] = 0.5f;
    clears[0].color.float32[2] = 0.75f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 0.875f;
    clears[1].depthStencil.stencil = 0x11;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &near_vb, &off);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, near_pipe);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    const uint32_t q_near = depth24_of(0.625f);
    const uint32_t q_far = depth24_of(0.875f);
    auto near_count_at = [samples](uint32_t x) -> uint32_t {
        if (x < 4) return samples;
        if (x > 4) return 0;
        uint32_t k = 0;
        for (uint32_t s = 0; s < samples; ++s)
            if (sample_near(samples, s)) ++k;
        return k;
    };
    std::vector<uint8_t> got_res, got_depth;
    if (!read_image(ctx, resolve, &got_res) ||
        !read_image(ctx, depth, &got_depth))
        return false;
    bool match = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t k = near_count_at(x);
            const uint32_t near_total = k;
            const uint32_t far_total = samples - k;
            uint32_t q_out = 0;
            uint8_t st_out = 0;
            if (dmode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) {
                const bool s0_near = k == samples ||
                    (x == 4 && k > 0 && sample_near(samples, 0));
                q_out = s0_near ? q_near : q_far;
            } else if (dmode == VK_RESOLVE_MODE_AVERAGE_BIT) {
                q_out = (near_total * q_near + far_total * q_far +
                         samples / 2) / samples;
            } else if (dmode == VK_RESOLVE_MODE_MIN_BIT) {
                q_out = near_total > 0 ? q_near : q_far;
            } else {
                q_out = far_total > 0 ? q_far : q_near;
            }
            if (is_stencil_fmt(depth_fmt)) {
                if (smode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) {
                    const bool s0_near = k == samples ||
                        (x == 4 && k > 0 && sample_near(samples, 0));
                    st_out = s0_near ? 0x22 : 0x11;
                } else if (smode == VK_RESOLVE_MODE_MIN_BIT) {
                    st_out = near_total == samples ? 0x22 : 0x11;
                } else {
                    st_out = near_total > 0 ? 0x22 : 0x11;
                }
            }
            const size_t p = static_cast<size_t>(y) * kW + x;
            if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                uint32_t w = 0;
                std::memcpy(&w, got_res.data() + 4ull * p, 4);
                const uint32_t want = q_out | (static_cast<uint32_t>(st_out) << 24);
                if (w != want) match = false;
            } else if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                float d = 0.0f;
                std::memcpy(&d, got_res.data() + 8ull * p, 4);
                const float want = depth_from_24(q_out);
                const uint8_t* b = got_res.data() + 8ull * p;
                if (std::memcmp(&d, &want, 4) != 0 || b[4] != st_out)
                    match = false;
            } else {
                float d = 0.0f;
                std::memcpy(&d, got_res.data() + 4ull * p, 4);
                const float want = depth_from_24(q_out);
                if (std::memcmp(&d, &want, 4) != 0) match = false;
            }
        }
    }
    EXPECT(match, "depth/stencil resolve output matches the exact sample "
                  "model (24-bit depth quantization, 8-bit stencil)");
    // Per-sample source depth/stencil check at the edge pixel x=4.
    for (uint32_t s = 0; s < samples; ++s) {
        const bool near_cov = sample_near(samples, s);
        const uint32_t want_q = near_cov ? q_near : q_far;
        const uint8_t want_st = near_cov ? 0x22 : 0x11;
        const size_t pix = static_cast<size_t>(1) * kW + 4;
        const size_t idx = pix * samples + s;
        if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            uint32_t w = 0;
            std::memcpy(&w, got_depth.data() + idx * 4, 4);
            if ((w & 0xFFFFFFu) != want_q || (w >> 24) != want_st)
                match = false;
        } else if (depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            const uint8_t* b = got_depth.data() + idx * 8;
            float d = 0.0f;
            std::memcpy(&d, b, 4);
            const float want_d =
                depth_from_32(depth24_to_32(want_q));
            if (std::memcmp(&d, &want_d, 4) != 0 || b[4] != want_st)
                match = false;
        } else {
            float d = 0.0f;
            std::memcpy(&d, got_depth.data() + idx * 4, 4);
            const float want_d = depth_from_24(want_q);
            if (std::memcmp(&d, &want_d, 4) != 0) match = false;
        }
    }
    EXPECT(match, "per-sample source depth/stencil edge pattern matches");
    write_dump(outdir, tag + "_resolve.bin", got_res);
    std::printf("msaa_breadth: %s %ux render-pass resolve PASS\n", tag.c_str(),
                samples);
    vkDestroyBuffer(ctx.device, near_vb, nullptr);
    vkFreeMemory(ctx.device, near_mem, nullptr);
    if (near_pipe) vkDestroyPipeline(ctx.device, near_pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &resolve);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Dynamic-rendering depth resolve (D32_FLOAT 4x average)
// ---------------------------------------------------------------------------
bool run_dynamic_depth_resolve(GfxContext& ctx, const std::string& outdir) {
    const uint32_t samples = 4;
    Image color{}, depth{}, resolve{};
    const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    if (!create_image(ctx, &color, color_fmt, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx, &resolve, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    bool ok = make_pipeline(ctx, VK_NULL_HANDLE, samples, 1, &color_fmt,
                            nullptr, nullptr, "triangle.frag.spv", true, false,
                            0, &pipe);
    VkDeviceMemory near_mem = VK_NULL_HANDLE;
    Vertex3 near_green[6];
    std::memcpy(near_green, kNearRect, sizeof(kNearRect));
    VkBuffer near_vb =
        create_buffer(ctx, near_green, sizeof(near_green), &near_mem);
    if (!ok || !near_vb) return false;

    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[0] = 0.0f;
    ca.clearValue.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    da.resolveImageView = resolve.view;
    da.resolveImageLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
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
    VkDeviceSize off = 0;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &near_vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    const uint32_t q_near = depth24_of(0.625f);
    const uint32_t q_far = depth24_of(0.875f);
    std::vector<uint8_t> got;
    if (!read_image(ctx, resolve, &got)) return false;
    bool match = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            uint32_t k = 0;
            if (x < 4) k = samples;
            else if (x == 4)
                for (uint32_t s = 0; s < samples; ++s)
                    if (sample_near(samples, s)) ++k;
            const uint32_t q_avg =
                (k * q_near + (samples - k) * q_far + samples / 2) / samples;
            const float want = depth_from_24(q_avg);
            const size_t p = static_cast<size_t>(y) * kW + x;
            float d = 0.0f;
            std::memcpy(&d, got.data() + 4ull * p, 4);
            if (std::memcmp(&d, &want, 4) != 0) match = false;
        }
    }
    EXPECT(match, "dynamic depth resolve average matches 24-bit exact model");
    write_dump(outdir, "dyn_d32_s4_resolve.bin", got);
    std::printf("msaa_breadth: dynamic D32 4x depth resolve PASS\n");
    vkDestroyBuffer(ctx.device, near_vb, nullptr);
    vkFreeMemory(ctx.device, near_mem, nullptr);
    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &resolve);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

// ---------------------------------------------------------------------------
// Negative validation matrix
// ---------------------------------------------------------------------------
void test_validation(GfxContext& ctx) {
    // Render-pass depth/stencil resolve mode/format validation.
    auto expect_pass_create = [&](uint32_t samples, VkFormat fmt,
                                  VkResolveModeFlagBits dm,
                                  VkResolveModeFlagBits sm, bool valid,
                                  const char* label) {
        VkRenderPass rp = VK_NULL_HANDLE;
        // Build manually so we can also mutate attachments for negative cases;
        // create_ds_resolve_pass tests the common mode matrix.
        VkAttachmentDescription2 att[3]{};
        for (int i = 0; i < 3; ++i)
            att[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        const bool stencil = is_stencil_fmt(fmt);
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[0].samples = sample_bits(samples);
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].format = fmt;
        att[1].samples = sample_bits(samples);
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                       : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = stencil ? VK_ATTACHMENT_STORE_OP_STORE
                                        : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        att[2].format = fmt;
        att[2].samples = VK_SAMPLE_COUNT_1_BIT;
        att[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[2].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 cref{};
        cref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        cref.attachment = 0;
        cref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 dref{};
        dref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        dref.attachment = 1;
        dref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 rref{};
        rref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        rref.attachment = 2;
        rref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkSubpassDescriptionDepthStencilResolve dsr{};
        dsr.sType =
            VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE;
        dsr.depthResolveMode = dm;
        dsr.stencilResolveMode = sm;
        dsr.pDepthStencilResolveAttachment = &rref;
        VkSubpassDescription2 sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sub.pNext = &dsr;
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = 3;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        const VkResult r = vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp);
        if (valid)
            EXPECT(r == VK_SUCCESS, label);
        else
            EXPECT(r != VK_SUCCESS, label);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    };
    expect_pass_create(4, VK_FORMAT_D32_SFLOAT,
                       VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_NONE,
                       true, "D32 depth-only average resolve accepted");
    expect_pass_create(4, VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_RESOLVE_MODE_AVERAGE_BIT,
                       VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, true,
                       "D24S8 depth average + stencil sample-zero accepted");
    expect_pass_create(4, VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_RESOLVE_MODE_NONE, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                       true, "stencil-only resolve with NONE depth accepted");
    expect_pass_create(4, VK_FORMAT_D32_SFLOAT,
                       VK_RESOLVE_MODE_NONE, VK_RESOLVE_MODE_NONE,
                       false, "both resolve modes NONE rejected");
    expect_pass_create(4, VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_RESOLVE_MODE_AVERAGE_BIT,
                       VK_RESOLVE_MODE_AVERAGE_BIT, false,
                       "stencil AVERAGE resolve mode rejected");
    expect_pass_create(4, VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_NONE,
                       true, "depth-only D24S8 resolve with NONE stencil "
                       "accepted (stencil preserved)");
    expect_pass_create(4, VK_FORMAT_D32_SFLOAT,
                       VK_RESOLVE_MODE_AVERAGE_BIT,
                       VK_RESOLVE_MODE_MAX_BIT, true,
                       "stencil mode on depth-only D32 accepted (no stencil "
                       "aspect, stencil resolve ignored)");
    expect_pass_create(1, VK_FORMAT_D32_SFLOAT,
                       VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_NONE,
                       false, "depth resolve on 1x depth attachment rejected");
    expect_pass_create(4, VK_FORMAT_D32_SFLOAT,
                       static_cast<VkResolveModeFlagBits>(
                           VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                           VK_RESOLVE_MODE_AVERAGE_BIT),
                       VK_RESOLVE_MODE_NONE, false,
                       "unsupported depth resolve mode rejected");

    // Resolve attachment format/sample mismatches and bad usage.
    {
        VkAttachmentDescription2 att[3]{};
        for (int i = 0; i < 3; ++i)
            att[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[0].samples = VK_SAMPLE_COUNT_4_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].format = VK_FORMAT_D32_SFLOAT;
        att[1].samples = VK_SAMPLE_COUNT_4_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        att[2].format = VK_FORMAT_D32_SFLOAT;
        att[2].samples = VK_SAMPLE_COUNT_1_BIT;
        att[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[2].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 cref{};
        cref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        cref.attachment = 0;
        cref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 dref{};
        dref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        dref.attachment = 1;
        dref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 rref{};
        rref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        rref.attachment = 2;
        rref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkSubpassDescriptionDepthStencilResolve dsr{};
        dsr.sType =
            VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE;
        dsr.depthResolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        dsr.stencilResolveMode = VK_RESOLVE_MODE_NONE;
        dsr.pDepthStencilResolveAttachment = &rref;
        VkSubpassDescription2 sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sub.pNext = &dsr;
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = 3;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        att[2].format = VK_FORMAT_D24_UNORM_S8_UINT;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) !=
                   VK_SUCCESS,
               "depth resolve attachment format mismatch rejected");
        att[2].format = VK_FORMAT_D32_SFLOAT;
        att[2].samples = VK_SAMPLE_COUNT_4_BIT;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) !=
                   VK_SUCCESS,
               "depth resolve attachment must be 1x");
        att[2].samples = VK_SAMPLE_COUNT_1_BIT;
        rref.attachment = 1;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) !=
                   VK_SUCCESS,
               "depth resolve reference must target the appended attachment");
        // Bad MSAA colour usage / sample counts.
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R16G16B16A16_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "MSAA RGBA16 with transfer usage accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.format = VK_FORMAT_R16_UNORM;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "unsupported MSAA colour format rejected");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }
    std::printf("msaa_breadth: validation matrix PASS\n");
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_msaa_breadth: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("msaa_breadth device: %s\n", props.deviceName);
    const char* out_env = std::getenv("AURORA_VK_MSAA_BREADTH_OUT");
    const std::string outdir = out_env ? out_env : "";
    bool ok = true;
    ok = run_mix_case(ctx, 4, outdir) && ok;
    ok = run_mix_case(ctx, 8, outdir) && ok;
    ok = run_renderpass_resolve_case(
             ctx, 4, VK_FORMAT_D24_UNORM_S8_UINT,
             VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_MAX_BIT,
             "rp_d24s8_s4_avg_max", outdir) && ok;
    ok = run_renderpass_resolve_case(
             ctx, 8, VK_FORMAT_D24_UNORM_S8_UINT,
             VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, VK_RESOLVE_MODE_MIN_BIT,
             "rp_d24s8_s8_zero_min", outdir) && ok;
    ok = run_renderpass_resolve_case(
             ctx, 4, VK_FORMAT_D32_SFLOAT_S8_UINT,
             VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
             "rp_d32s8_s4_min_zero", outdir) && ok;
    ok = run_renderpass_resolve_case(
             ctx, 8, VK_FORMAT_D32_SFLOAT,
             VK_RESOLVE_MODE_MAX_BIT, VK_RESOLVE_MODE_NONE,
             "rp_d32_s8_max", outdir) && ok;
    ok = run_dynamic_depth_resolve(ctx, outdir) && ok;
    test_validation(ctx);

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_msaa_breadth: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_msaa_breadth: PASS\n");
    return 0;
}
