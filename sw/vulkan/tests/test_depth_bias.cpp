// Focused Vulkan depth-bias slope tests (host RefBackend + RTL SimBackend).
//
// Covers static and dynamic depth-bias slope factors, combined clamp with the
// constant term, depth bounds, early-Z/Hi-Z occlusion, rotated/sloped
// triangles and every supported 1x depth format (D32_SFLOAT, D24S8, D32S8,
// D16_UNORM, X8_D24). Negative cases reject non-finite factors, S8 stencil-only
// bias, point/line slope factors and non-zero clamp without the depthBiasClamp
// feature. With AURORA_VK_DEPTH_BIAS_OUT set, it dumps every scenario's colour
// and depth attachments for the RefBackend-vs-RTL differential runner.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,       \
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
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};

    bool init(bool depth_bias_clamp = true) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.depthClamp = VK_TRUE;
        feat.depthBiasClamp = depth_bias_clamp ? VK_TRUE : VK_FALSE;
        feat.fillModeNonSolid = VK_TRUE;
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
    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        *this = Ctx{};
    }
    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags props) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags & props) == props)
                return i;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if (type_bits & (1u << i)) return i;
        return 0;
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    size_t bytes = 0;
};

uint32_t depth_bpp(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
            return 2;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 8;
        case VK_FORMAT_S8_UINT:
            return 1;
        default:
            return 4;
    }
}

bool create_image(Ctx& ctx, VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect, size_t bytes, Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->bytes = bytes;
    return true;
}

bool create_color(Ctx& ctx, Image* out) {
    return create_image(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        static_cast<size_t>(kW) * kH * 4, out);
}

bool create_depth(Ctx& ctx, VkFormat format, Image* out) {
    const VkImageAspectFlags aspect =
        format == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT
                                    : VK_IMAGE_ASPECT_DEPTH_BIT;
    return create_image(ctx, format,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        aspect,
                        static_cast<size_t>(kW) * kH * depth_bpp(format),
                        out);
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

std::vector<uint8_t> read_raw(Ctx& ctx, const Image& img) {
    std::vector<uint8_t> out(img.bytes, 0);
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return out;
    }
    std::memcpy(out.data(), mapped, img.bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return out;
}

// Return the stored depth normalized to [0,1] for the attachment's linear
// storage layout.
double stored_depth(const std::vector<uint8_t>& raw, VkFormat fmt, uint32_t x,
                    uint32_t y) {
    const size_t pix = static_cast<size_t>(y) * kW + x;
    switch (fmt) {
        case VK_FORMAT_D32_SFLOAT: {
            float d = 0.0f;
            std::memcpy(&d, raw.data() + pix * 4, 4);
            return d;
        }
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32: {
            uint32_t w = 0;
            std::memcpy(&w, raw.data() + pix * 4, 4);
            return static_cast<double>(w & 0xFFFFFFu) / 16777215.0;
        }
        case VK_FORMAT_D32_SFLOAT_S8_UINT: {
            float d = 0.0f;
            std::memcpy(&d, raw.data() + pix * 8, 4);
            return d;
        }
        case VK_FORMAT_D16_UNORM: {
            uint16_t v = 0;
            std::memcpy(&v, raw.data() + pix * 2, 2);
            return static_cast<double>(v) / 65535.0;
        }
        default:
            return 0.0;
    }
}

std::vector<uint8_t> read_color_pixel(const std::vector<uint8_t>& raw,
                                      uint32_t x, uint32_t y) {
    std::vector<uint8_t> p(4);
    const size_t off = (static_cast<size_t>(y) * kW + x) * 4;
    std::memcpy(p.data(), raw.data() + off, 4);
    return p;
}

bool is_color(const std::vector<uint8_t>& raw, uint32_t x, uint32_t y,
              uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    auto p = read_color_pixel(raw, x, y);
    return p[0] == r && p[1] == g && p[2] == b && p[3] == a;
}

struct Vtx {
    float pos[3];
    float color[3];
};

// Full-viewport quad (two triangles) with plane z(screen) = base + dx*x +
// dy*y in framebuffer pixels and NDC clip z = same (w=1 viewport [0,1]).
std::vector<Vtx> sloped_quad(float base, float dx, float dy,
                             const float color[3]) {
    const float z00 = base;
    const float z10 = base + dx * kW;
    const float z11 = base + dx * kW + dy * kH;
    const float z01 = base + dy * kH;
    const float xs[2] = {-1.0f, 1.0f};
    const float ys[2] = {-1.0f, 1.0f};
    const float zz[2][2] = {{z00, z10}, {z01, z11}};
    auto v = [&](int xi, int yi) {
        Vtx t{};
        t.pos[0] = xs[xi];
        t.pos[1] = ys[yi];
        t.pos[2] = zz[yi][xi];
        for (int c = 0; c < 3; ++c) t.color[c] = color[c];
        return t;
    };
    return {v(0, 0), v(1, 0), v(0, 1), v(1, 0), v(1, 1), v(0, 1)};
}

struct PipeCfg {
    VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
    VkFormat stencil_fmt = VK_FORMAT_UNDEFINED;
    bool depth_test = true;
    bool depth_write = true;
    VkCompareOp cmp = VK_COMPARE_OP_ALWAYS;
    bool bounds = false;
    float bounds_min = 0.0f;
    float bounds_max = 1.0f;
    bool bias_enable = true;
    float constant = 0.0f;
    float clamp = 0.0f;
    float slope = 0.0f;
    bool dyn_bias = false;
    bool dyn_topology = false;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool depth_clamp = false;
};

VkPipeline create_pipe(Ctx& ctx, const PipeCfg& cfg, VkResult* result_out) {
    const std::string spv = AURORA_SPV_DIR;
    auto mod = [&](const char* name, VkShaderModule* out) -> bool {
        auto blob = read_file(spv + "/" + name);
        if (blob.empty()) return false;
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = blob.size();
        si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        return vkCreateShaderModule(ctx.device, &si, nullptr, out) ==
               VK_SUCCESS;
    };
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    if (!mod("depth_tri.vert.spv", &vs) ||
        !mod("depth_tri.frag.spv", &fs)) {
        if (result_out) *result_out = VK_ERROR_INITIALIZATION_FAILED;
        return VK_NULL_HANDLE;
    }
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(Vtx),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = cfg.topology;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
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
    rs.depthClampEnable = cfg.depth_clamp ? VK_TRUE : VK_FALSE;
    rs.depthBiasEnable = cfg.bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = cfg.constant;
    rs.depthBiasClamp = cfg.clamp;
    rs.depthBiasSlopeFactor = cfg.slope;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = cfg.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = cfg.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = cfg.cmp;
    ds.depthBoundsTestEnable = cfg.bounds ? VK_TRUE : VK_FALSE;
    ds.minDepthBounds = cfg.bounds_min;
    ds.maxDepthBounds = cfg.bounds_max;
    std::vector<VkDynamicState> dyn;
    if (cfg.dyn_bias) {
        dyn.push_back(VK_DYNAMIC_STATE_DEPTH_BIAS);
        dyn.push_back(VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE);
    }
    if (cfg.dyn_topology)
        dyn.push_back(VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY);
    VkPipelineDynamicStateCreateInfo dsi{};
    dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsi.dynamicStateCount = static_cast<uint32_t>(dyn.size());
    dsi.pDynamicStates = dyn.empty() ? nullptr : dyn.data();
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &color_fmt;
    pri.depthAttachmentFormat = cfg.depth_fmt;
    pri.stencilAttachmentFormat = cfg.stencil_fmt;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = &pri;
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cbs;
    gp.pDynamicState = dyn.empty() ? nullptr : &dsi;
    gp.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &pipe);
    if (result_out) *result_out = r;
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r == VK_SUCCESS ? pipe : VK_NULL_HANDLE;
}

struct Output {
    std::vector<uint8_t> color;
    std::vector<uint8_t> depth;
    VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
};

void maybe_dump(const char* outdir, const char* name, const Output& out) {
    if (!outdir || !outdir[0]) return;
    {
        std::ofstream f(std::string(outdir) + "/color_" + name + ".bin",
                        std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.color.data()),
                static_cast<std::streamsize>(out.color.size()));
    }
    {
        std::ofstream f(std::string(outdir) + "/depth_" + name + ".bin",
                        std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.depth.data()),
                static_cast<std::streamsize>(out.depth.size()));
    }
}

Output render(Ctx& ctx, const PipeCfg& cfg, const std::vector<Vtx>& verts,
              float clear_depth, const uint8_t clear_color[4],
              const std::function<void(VkCommandBuffer)>& pre_draw = nullptr,
              const char* outdir = nullptr, const char* name = nullptr,
              bool expect_success = true) {
    Output out;
    Image color, depth;
    if (!create_color(ctx, &color)) return out;
    const bool has_depth = cfg.depth_fmt != VK_FORMAT_UNDEFINED;
    const bool has_stencil = cfg.stencil_fmt != VK_FORMAT_UNDEFINED;
    if (has_depth || has_stencil) {
        const VkFormat fmt =
            has_depth ? cfg.depth_fmt : cfg.stencil_fmt;
        if (!create_depth(ctx, fmt, &depth)) {
            destroy_image(ctx, &color);
            return out;
        }
    }
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = verts.size() * sizeof(Vtx);
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &vb));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, vb, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_mem(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &vb_mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        std::memcpy(mapped, verts.data(), verts.size() * sizeof(Vtx));
        vkUnmapMemory(ctx.device, vb_mem);
    }
    VkResult pipe_res = VK_SUCCESS;
    VkPipeline pipe = create_pipe(ctx, cfg, &pipe_res);
    if (!pipe) {
        if (expect_success) {
            std::fprintf(stderr, "pipeline creation failed: %d\n", (int)pipe_res);
            ++g_failures;
        }
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        destroy_image(ctx, &color);
        if (depth.image) destroy_image(ctx, &depth);
        return out;
    }
    vkResetCommandBuffer(ctx.cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int i = 0; i < 4; ++i)
        ca.clearValue.color.float32[i] = clear_color[i] / 255.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = clear_depth;
    da.clearValue.depthStencil.stencil = 0;
    VkRenderingAttachmentInfo sa = da;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    if (has_depth) ri.pDepthAttachment = &da;
    if (has_stencil) ri.pStencilAttachment = &sa;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    if (pre_draw) pre_draw(ctx.cb);
    if (!verts.empty()) vkCmdDraw(ctx.cb, static_cast<uint32_t>(verts.size()),
                                  1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (vkEndCommandBuffer(ctx.cb) == VK_SUCCESS) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (sr == VK_SUCCESS) (void)vkQueueWaitIdle(ctx.queue);
    }
    out.color = read_raw(ctx, color);
    if (depth.image) out.depth = read_raw(ctx, depth);
    out.depth_fmt = has_depth ? cfg.depth_fmt : VK_FORMAT_UNDEFINED;
    maybe_dump(outdir, name, out);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    destroy_image(ctx, &color);
    if (depth.image) destroy_image(ctx, &depth);
    return out;
}

bool near(double got, double want, double tol) {
    return std::fabs(got - want) <= tol;
}

void test_static_and_dynamic(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
    cfg.slope = 1.0f;
    // At pixel (4,4), x=4.5: z = 0.25 + 0.0625*4.5 = 0.53125; slope bias
    // = 0.0625 => 0.59375.
    Output st = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                       "static_slope_d32");
    EXPECT(is_color(st.color, 4, 4, 0, 255, 0, 255),
           "static nonzero slope draw writes colour over clear");
    double d = stored_depth(st.depth, cfg.depth_fmt, 4, 4);
    EXPECT(near(d, 0.59375, 3e-4),
           "static slope bias applies m*slopeFactor at pixel centre");
    EXPECT(is_color(st.color, 0, 0, 0, 255, 0, 255),
           "clear color is replaced across the sloped quad");

    PipeCfg dc = cfg;
    dc.dyn_bias = true;
    dc.bias_enable = false;
    dc.slope = 0.0f;
    Output dy = render(
        ctx, dc, quad, 0.95f, clear_c,
        [](VkCommandBuffer cb) {
            vkCmdSetDepthBias(cb, 0.0f, 0.0f, 1.0f);
            vkCmdSetDepthBiasEnable(cb, VK_TRUE);
        },
        outdir, "dynamic_slope_d32");
    const bool same = st.color == dy.color && st.depth == dy.depth;
    EXPECT(same, "dynamic slope bias matches the static pipeline byte-exactly");
    EXPECT(near(stored_depth(dy.depth, cfg.depth_fmt, 4, 4), 0.59375, 3e-4),
           "dynamic vkCmdSetDepthBias applies slope bias");
}

void test_clamp(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    // Pixel (4,4): z=0.53125, m=0.0625. Constant raw 200000 on D24 is
    // 0.011921; slope term is 0.0625 -> sum 0.074421.
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.stencil_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.slope = 1.0f;
    cfg.constant = 200000.0f;
    cfg.clamp = 0.02f;
    Output lo = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                       "clamp002_d24s8");
    EXPECT(near(stored_depth(lo.depth, cfg.depth_fmt, 4, 4), 0.53125 + 0.02,
                4e-4),
           "depthBiasClamp limits combined slope+constant bias");
    cfg.clamp = 0.10f;
    Output hi = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                       "clamp010_d24s8");
    const double hi_bias = 0.0625 + 200000.0 / 16777215.0;
    EXPECT(near(stored_depth(hi.depth, cfg.depth_fmt, 4, 4),
                0.53125 + hi_bias, 4e-4),
           "larger depthBiasClamp lets the unclamped sum through");
}

void test_bounds(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.stencil_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.slope = 1.0f;
    cfg.cmp = VK_COMPARE_OP_LESS;
    cfg.bounds = true;
    // Biased pixel depths at x=4 are 0.59375; bias moves fragments into the
    // [0.58, 0.61] window while x=0 (0.34375) and x=7 (0.78125) fail bounds.
    cfg.bounds_min = 0.58f;
    cfg.bounds_max = 0.61f;
    Output out = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                        "bounds_d24s8");
    EXPECT(is_color(out.color, 4, 4, 0, 255, 0, 255),
           "biased depth inside inclusive depth bounds passes");
    EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.59375, 4e-4),
           "depth-write value matches biased bounds-tested depth");
    EXPECT(is_color(out.color, 0, 0, 32, 64, 96, 255),
           "biased depth outside depth bounds is rejected");
    EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 0, 0), 0.95, 4e-4),
           "rejected fragment leaves clear depth untouched");
}

void test_rotated(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    // dz/dx = 1/64, dz/dy = 3/64 => m = 3/64 = 0.046875 (max, not sum or
    // euclidean). At pixel (4,4): z = 0.125 + (4/64)*4.5 = 0.40625;
    // biased = 0.453125.
    const auto quad = sloped_quad(0.125f, 1.0f / 64.0f, 3.0f / 64.0f,
                                  green);
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.stencil_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.slope = 1.0f;
    Output out = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                        "rotated_d24s8");
    EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.453125,
                5e-4),
           "rotated triangle uses m=max(|dz/dx|,|dz/dy|)");
}

void test_formats(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    struct FmtCase {
        const char* name;
        VkFormat fmt;
        VkFormat stencil;
    };
    const FmtCase cases[] = {
        {"d32_sfloat", VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED},
        {"d24s8", VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT},
        {"d32s8", VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_FORMAT_D32_SFLOAT_S8_UINT},
        {"d16", VK_FORMAT_D16_UNORM, VK_FORMAT_UNDEFINED},
        {"x8d24", VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_UNDEFINED},
    };
    for (const auto& fc : cases) {
        PipeCfg cfg;
        cfg.depth_fmt = fc.fmt;
        cfg.stencil_fmt = fc.stencil;
        cfg.slope = 1.0f;
        Output out = render(ctx, cfg, quad, 0.95f, clear_c, nullptr, outdir,
                            (std::string("fmt_") + fc.name).c_str());
        EXPECT(is_color(out.color, 4, 4, 0, 255, 0, 255),
               (std::string("slope draw writes colour on ") + fc.name).c_str());
        const double tol = fc.fmt == VK_FORMAT_D16_UNORM ? 4.0 / 65535.0
                                                         : 4.0 / 16777215.0;
        EXPECT(near(stored_depth(out.depth, fc.fmt, 4, 4), 0.59375, tol),
               (std::string("slope bias matches attachment domain on ") +
                fc.name)
                   .c_str());
    }
}

void test_depth_clamp_slope(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    // In-range sloped quad with depthClampEnable true: m = 0.0625 still
    // applies identically.
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.stencil_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.depth_clamp = true;
    cfg.slope = 1.0f;
    Output out = render(ctx, cfg, quad, 0.5f, clear_c, nullptr, outdir,
                        "depth_clamp_d24s8");
    EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.59375,
                4e-4),
           "depthClamp + slope bias applies the in-range depth slope");
    EXPECT(is_color(out.color, 4, 4, 0, 255, 0, 255),
           "depthClamp + slope bias writes colour");
    // Flat far-out depth clamps to 1.0; a flat polygon has m=0 so slope bias
    // adds nothing.
    const float blue[3] = {0.0f, 0.0f, 1.0f};
    const auto far = sloped_quad(1.5f, 0.0f, 0.0f, blue);
    Output fout = render(ctx, cfg, far, 0.5f, clear_c);
    EXPECT(near(stored_depth(fout.depth, cfg.depth_fmt, 4, 4), 1.0, 2e-4),
           "depthClamp + zero-slope bias clamps far depth to 1.0");
    EXPECT(is_color(fout.color, 4, 4, 0, 0, 255, 255),
           "depthClamp far draw writes colour");
}

void test_earlyz_hiz(Ctx& ctx, const char* outdir) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const float red[3] = {1.0f, 0.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    // Near quad z = 0.203125..0.453125, far quad z = 0.6015625..0.8515625
    // (exact 16.16/binary32 values); slope 0.03125 and slopeFactor 2 adds
    // 0.0625 to both, so the far draw remains entirely behind the near draw
    // and must be rejected by early-Z/Hi-Z. At pixel (4,4): near biased
    // depth = 0.203125 + 0.03125*4.5 + 0.0625 = 0.40625.
    const auto near_verts = sloped_quad(0.203125f, 0.03125f, 0.0f, green);
    const auto far_verts = sloped_quad(0.6015625f, 0.03125f, 0.0f, red);
    std::vector<Vtx> both = near_verts;
    both.insert(both.end(), far_verts.begin(), far_verts.end());
    Image color, depth;
    if (!create_color(ctx, &color) ||
        !create_depth(ctx, VK_FORMAT_D24_UNORM_S8_UINT, &depth))
        return;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = both.size() * sizeof(Vtx);
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &vb));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, vb, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_mem(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &vb_mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        std::memcpy(mapped, both.data(), both.size() * sizeof(Vtx));
        vkUnmapMemory(ctx.device, vb_mem);
    }
    PipeCfg cfg;
    cfg.depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.stencil_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    cfg.cmp = VK_COMPARE_OP_LESS;
    cfg.slope = 2.0f;
    VkPipeline pipe = create_pipe(ctx, cfg, nullptr);
    if (!pipe) return;
    vkResetCommandBuffer(ctx.cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int i = 0; i < 4; ++i)
        ca.clearValue.color.float32[i] = clear_c[i] / 255.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    da.clearValue.depthStencil.stencil = 0;
    VkRenderingAttachmentInfo sa = da;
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
    vkCmdDraw(ctx.cb, 6, 1, 6, 0);
    vkCmdEndRendering(ctx.cb);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    Output out;
    out.color = read_raw(ctx, color);
    out.depth = read_raw(ctx, depth);
    out.depth_fmt = cfg.depth_fmt;
    maybe_dump(outdir, "earlyz_hiz_d24s8", out);
    EXPECT(is_color(out.color, 4, 4, 0, 255, 0, 255),
           "early-Z/Hi-Z slope-biased occluded draw keeps the near colour");
    EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.40625,
                4e-4),
           "early-Z/Hi-Z slope-biased near depth is written");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    destroy_image(ctx, &color);
    destroy_image(ctx, &depth);
}

void test_negative(Ctx& ctx) {
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    // Invalid non-finite pipeline factors reject loudly.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.slope = std::nanf("");
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "non-finite static depthBiasSlopeFactor rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        cfg.slope = 1.0f;
        cfg.clamp = std::nanf("");
        r = VK_SUCCESS;
        p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "non-finite depthBiasClamp rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        cfg.clamp = 0.0f;
        cfg.constant = std::numeric_limits<float>::infinity();
        r = VK_SUCCESS;
        p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "non-finite depthBiasConstantFactor rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Point/line topology rejects a non-zero slope factor loudly.
    for (VkPrimitiveTopology topo :
         {VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
          VK_PRIMITIVE_TOPOLOGY_LINE_LIST}) {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.topology = topo;
        cfg.slope = 1.0f;
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "static point/line non-zero slope factor rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Dynamic topology switching to lines with a non-zero dynamic slope is
    // rejected loudly at draw record time and leaves the clear attachments.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.bias_enable = false;
        cfg.dyn_bias = true;
        cfg.dyn_topology = true;
        Output out = render(
            ctx, cfg, quad, 0.95f, clear_c,
            [](VkCommandBuffer cb) {
                vkCmdSetPrimitiveTopology(
                    cb, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
                vkCmdSetDepthBias(cb, 0.0f, 0.0f, 1.0f);
                vkCmdSetDepthBiasEnable(cb, VK_TRUE);
            });
        EXPECT(is_color(out.color, 4, 4, 32, 64, 96, 255),
               "dynamic line topology + slope rejection leaves clear colour");
        EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.95,
                    4e-4),
               "dynamic line topology + slope rejection leaves clear depth");
    }
    // S8_UINT stencil-only attachment rejects depth bias at creation.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_UNDEFINED;
        cfg.stencil_fmt = VK_FORMAT_S8_UINT;
        cfg.slope = 1.0f;
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "S8_UINT stencil-only depth bias rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
}

void test_clamp_feature_gate() {
    Ctx ctx;
    if (!ctx.init(false)) return;
    const float green[3] = {0.0f, 1.0f, 0.0f};
    const uint8_t clear_c[4] = {32, 64, 96, 255};
    const auto quad = sloped_quad(0.25f, 0.0625f, 0.0f, green);
    // Slope alone does not require depthBiasClamp.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.slope = 1.0f;
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(ctx, cfg, &r);
        EXPECT(p != VK_NULL_HANDLE && r == VK_SUCCESS,
               "slope factor accepted without depthBiasClamp feature");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Non-zero clamp requires the feature.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.slope = 1.0f;
        cfg.clamp = 0.05f;
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(ctx, cfg, &r);
        EXPECT(p == VK_NULL_HANDLE && r == VK_ERROR_FEATURE_NOT_PRESENT,
               "non-zero depthBiasClamp still gated by feature");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Dynamic clamp setter on a feature-less device is ignored, so the
    // required dynamic bias value stays missing and the draw rejects loudly.
    {
        PipeCfg cfg;
        cfg.depth_fmt = VK_FORMAT_D32_SFLOAT;
        cfg.bias_enable = false;
        cfg.dyn_bias = true;
        Output out = render(
            ctx, cfg, quad, 0.95f, clear_c,
            [](VkCommandBuffer cb) {
                vkCmdSetDepthBias(cb, 0.0f, 0.05f, 0.0f);
                vkCmdSetDepthBiasEnable(cb, VK_TRUE);
            });
        EXPECT(is_color(out.color, 4, 4, 32, 64, 96, 255),
               "clamped dynamic bias without feature leaves clear colour");
        EXPECT(near(stored_depth(out.depth, cfg.depth_fmt, 4, 4), 0.95,
                    4e-4),
               "clamped dynamic bias without feature leaves clear depth");
    }
    ctx.destroy();
}

}  // namespace

int main() {
    const char* outdir = std::getenv("AURORA_VK_DEPTH_BIAS_OUT");
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with no live objects");
    Ctx ctx;
    if (!ctx.init(true)) return 1;
    test_static_and_dynamic(ctx, outdir);
    test_clamp(ctx, outdir);
    test_bounds(ctx, outdir);
    test_rotated(ctx, outdir);
    test_formats(ctx, outdir);
    test_depth_clamp_slope(ctx, outdir);
    test_earlyz_hiz(ctx, outdir);
    test_negative(ctx);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD releases all objects");
    test_clamp_feature_gate();
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD releases all objects after clamp feature gate");
    if (g_failures) {
        std::fprintf(stderr, "test_depth_bias: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_depth_bias: PASS\n");
    return 0;
}
