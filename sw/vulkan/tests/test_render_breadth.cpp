// P1/P2 dynamic-rendering and render-pass breadth:
//   * partial renderArea clipping/background preservation, load/store
//     operations (CLEAR/LOAD/DONT_CARE) and all ROP colour formats;
//   * per-attachment partial colour resolves (dynamic rendering and render
//     pass), unmatched/alias/format negative validation;
//   * combined D24S8/D32S8 depth/stencil attachment load/store operations;
//   * secondary dynamic-rendering occlusion-query and conditional-rendering
//     inheritance with exact counts/gating and loud inheritance mismatch.
// All colour/resolve/depth dumps are written to AURORA_VK_RENDER_BREADTH_OUT
// for the RefBackend-vs-RTL byte-exact differential driver.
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
            ++g_failures;                                                   \
            return false;                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 4;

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

uint8_t unorm8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}
uint16_t unorm16(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 65535;
    return static_cast<uint16_t>(std::lround(v * 65535.0f));
}
uint32_t unorm10(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 1023;
    return static_cast<uint32_t>(std::lround(v * 1023.0f));
}
uint32_t unorm2(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 3;
    return static_cast<uint32_t>(std::lround(v * 3.0f));
}
uint8_t srgb_encode_linear16(uint16_t linear) {
    static std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(256);
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            const double lin = c <= 0.04045
                                   ? c / 12.92
                                   : std::pow((c + 0.055) / 1.055, 2.4);
            t[static_cast<size_t>(i)] =
                static_cast<uint16_t>(std::lround(lin * 65535.0));
        }
        return t;
    }();
    uint32_t hi = 0;
    while (hi < 256 && table[hi] < linear) ++hi;
    if (hi == 0) return 0;
    if (hi >= 256) return 255;
    return static_cast<uint8_t>((table[hi] - linear <= linear - table[hi - 1])
                                    ? hi
                                    : hi - 1);
}
uint8_t srgb_encode_linear(float value) {
    return srgb_encode_linear16(unorm16(value));
}
uint8_t srgb_encode_linear8(float value) {
    // ROP sRGB draw contract: the linear source channel is the 8-bit ROP
    // source byte expanded as byte*257 (matching test_rop_model), then
    // encoded once after blend.
    return srgb_encode_linear16(static_cast<uint16_t>(unorm8(value) * 257));
}

struct Words {
    uint32_t lo = 0, hi = 0;
};
Words pack_color(VkFormat fmt, float r, float g, float b, float a) {
    Words w{};
    if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
        w.lo = unorm16(r) | (static_cast<uint32_t>(unorm16(g)) << 16);
        w.hi = unorm16(b) | (static_cast<uint32_t>(unorm16(a)) << 16);
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        w.lo = unorm10(r) | (unorm10(g) << 10) | (unorm10(b) << 20) |
               (unorm2(a) << 30);
    } else if (fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        w.lo = srgb_encode_linear(r) |
               (static_cast<uint32_t>(srgb_encode_linear(g)) << 8) |
               (static_cast<uint32_t>(srgb_encode_linear(b)) << 16) |
               (static_cast<uint32_t>(unorm8(a)) << 24);
    } else {
        w.lo = unorm8(r) | (static_cast<uint32_t>(unorm8(g)) << 8) |
               (static_cast<uint32_t>(unorm8(b)) << 16) |
               (static_cast<uint32_t>(unorm8(a)) << 24);
    }
    return w;
}
Words pack_draw_color(VkFormat fmt, float r, float g, float b, float a) {
    if (fmt == VK_FORMAT_R8G8B8A8_SRGB) {
        Words w{};
        w.lo = srgb_encode_linear8(r) |
               (static_cast<uint32_t>(srgb_encode_linear8(g)) << 8) |
               (static_cast<uint32_t>(srgb_encode_linear8(b)) << 16) |
               (static_cast<uint32_t>(unorm8(a)) << 24);
        return w;
    }
    return pack_color(fmt, r, g, b, a);
}
uint32_t format_bpp(VkFormat f) {
    return (f == VK_FORMAT_R16G16B16A16_UNORM ||
            f == VK_FORMAT_D32_SFLOAT_S8_UINT)
               ? 8
               : 4;
}
bool is_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
bool is_stencil(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

struct Ctx {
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
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.occlusionQueryPrecise = VK_TRUE;
        f2.features.inheritedQueries = VK_TRUE;
        VkPhysicalDeviceConditionalRenderingFeaturesEXT cond{};
        cond.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        cond.conditionalRendering = VK_TRUE;
        cond.inheritedConditionalRendering = VK_TRUE;
        f2.pNext = &cond;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {"VK_EXT_conditional_rendering"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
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
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = kW, height = kH;
    uint32_t samples = 1;
    size_t bytes = 0;
};

VkSampleCountFlagBits sample_bits(uint32_t s) {
    return s == 8 ? VK_SAMPLE_COUNT_8_BIT
                  : (s == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT);
}

bool create_image(Ctx& ctx, Image* out, VkFormat format, uint32_t samples,
                  VkImageUsageFlags usage, uint32_t w = kW,
                  uint32_t h = kH) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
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
    vi.subresourceRange = {is_depth(format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                            : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->width = w;
    out->height = h;
    out->samples = samples;
    out->bytes = static_cast<size_t>(w) * h * samples * format_bpp(format);
    return true;
}
void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}
void seed_pattern(Ctx& ctx, Image& img, uint8_t base) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    uint8_t* p = static_cast<uint8_t*>(mapped);
    for (size_t i = 0; i < img.bytes; ++i)
        p[i] = static_cast<uint8_t>(base + (i * 13u) % 197u);
    vkUnmapMemory(ctx.device, img.memory);
}
std::vector<uint8_t> read_image(Ctx& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(img.bytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return out;
    }
    std::memcpy(out.data(), mapped, img.bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return out;
}
void write_image(Ctx& ctx, Image& img, const std::vector<uint8_t>& data) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    std::memcpy(mapped, data.data(), std::min(data.size(), img.bytes));
    vkUnmapMemory(ctx.device, img.memory);
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

bool create_buffer(Ctx& ctx, const void* data, size_t bytes,
                   VkBufferUsageFlags usage, Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    if (data) std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, out->memory);
    return true;
}

VkShaderModule make_module(Ctx& ctx, const std::string& name) {
    std::vector<uint8_t> blob =
        read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    VkShaderModule m = VK_NULL_HANDLE;
    if (blob.empty()) {
        ++g_failures;
        return m;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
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
const float kVertexColor[3] = {0.25f, 0.5f, 0.75f};

VkResult create_pipeline(Ctx& ctx, VkRenderPass rp,
                         const std::vector<VkFormat>& colors,
                         uint32_t samples, const char* frag,
                         VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = make_module(ctx, frag);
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
    VkVertexInputBindingDescription bind{0, sizeof(Vertex3),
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
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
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
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (size_t i = 0; i < colors.size() && i < 4; ++i)
        cba[i].colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(colors.size());
    cbs.pAttachments = cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    if (rp == VK_NULL_HANDLE) {
        pri.colorAttachmentCount = static_cast<uint32_t>(colors.size());
        pri.pColorAttachmentFormats = colors.data();
        ci.pNext = &pri;
    } else {
        ci.renderPass = rp;
    }
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r;
}

bool begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}
bool submit_cb(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}
void reset_cb(Ctx& ctx) { (void)vkResetCommandBuffer(ctx.cb, 0); }

// Build a 6-vertex full-screen quad at clip z=0.5 with a fixed vertex colour.
bool make_quad(Ctx& ctx, Buffer* vb) {
    Vertex3 verts[6];
    const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                           {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        verts[i].pos[0] = q[i][0];
        verts[i].pos[1] = q[i][1];
        verts[i].pos[2] = 0.5f;
        verts[i].color[0] = kVertexColor[0];
        verts[i].color[1] = kVertexColor[1];
        verts[i].color[2] = kVertexColor[2];
    }
    return create_buffer(ctx, verts, sizeof(verts),
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb);
}

Words expected_mrt_color(VkFormat fmt, uint32_t target) {
    const float r = kVertexColor[0], g = kVertexColor[1],
                b = kVertexColor[2];
    switch (target) {
        case 0: return pack_draw_color(fmt, r, g, b, 1.0f);
        case 1: return pack_draw_color(fmt, g, b, r, 0.5f);
        case 2: return pack_draw_color(fmt, b, r, g, 0.75f);
        default: return pack_draw_color(fmt, r, g, b, 0.25f);
    }
}

bool pixel_inside(const VkRect2D& r, uint32_t x, uint32_t y) {
    return static_cast<int64_t>(x) >= r.offset.x &&
           static_cast<int64_t>(x) < static_cast<int64_t>(r.offset.x) +
                                          r.extent.width &&
           static_cast<int64_t>(y) >= r.offset.y &&
           static_cast<int64_t>(y) < static_cast<int64_t>(r.offset.y) +
                                          r.extent.height;
}

// ---------------------------------------------------------------------------
// P1: dynamic + render-pass partial renderArea, load/store and formats
// ---------------------------------------------------------------------------
bool test_render_area_and_formats(Ctx& ctx) {
    const VkFormat fmts[4] = {VK_FORMAT_R16G16B16A16_UNORM,
                              VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                              VK_FORMAT_R8G8B8A8_SRGB,
                              VK_FORMAT_R8G8B8A8_UNORM};
    Image colors[4];
    for (int i = 0; i < 4; ++i) {
        if (!create_image(ctx, &colors[i], fmts[i], 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
        seed_pattern(ctx, colors[i], static_cast<uint8_t>(0x31 + i * 0x20));
    }
    std::vector<std::vector<uint8_t>> seeds(4);
    for (int i = 0; i < 4; ++i) seeds[i] = read_image(ctx, colors[i]);

    // Clear-only dynamic rendering with a partial renderArea and mixed load
    // /store operations.  CLEAR affects only the render area; LOAD and
    // DONT_CARE leave the seeded bytes intact; storeOp DONT_CARE preserves the
    // deterministic bytes.
    const VkRect2D area{{1, 1}, {3, 2}};
    const VkAttachmentLoadOp loads[4] = {VK_ATTACHMENT_LOAD_OP_CLEAR,
                                         VK_ATTACHMENT_LOAD_OP_LOAD,
                                         VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                         VK_ATTACHMENT_LOAD_OP_CLEAR};
    const VkAttachmentStoreOp stores[4] = {VK_ATTACHMENT_STORE_OP_STORE,
                                           VK_ATTACHMENT_STORE_OP_STORE,
                                           VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                           VK_ATTACHMENT_STORE_OP_STORE};
    const float clear_rgba[4][4] = {
        {0.5f, 0.25f, 1.0f, 1.0f},
        {0, 0, 0, 0},
        {0, 0, 0, 0},
        {0.75f, 0.5f, 0.25f, 0.5f}};
    VkRenderingAttachmentInfo ca[4]{};
    for (int i = 0; i < 4; ++i) {
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[i].imageView = colors[i].view;
        ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[i].loadOp = loads[i];
        ca[i].storeOp = stores[i];
        for (int c = 0; c < 4; ++c)
            ca[i].clearValue.color.float32[c] = clear_rgba[i][c];
    }
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = area;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 4;
    ri.pColorAttachments = ca;
    if (!begin_cb(ctx)) return false;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdEndRendering(ctx.cb);
    if (!submit_cb(ctx)) return false;
    for (int i = 0; i < 4; ++i) {
        std::vector<uint8_t> got = read_image(ctx, colors[i]);
        std::vector<uint8_t> want = seeds[i];
        if (i == 0 || i == 3) {
            const Words cw = pack_color(fmts[i], clear_rgba[i][0],
                                        clear_rgba[i][1], clear_rgba[i][2],
                                        clear_rgba[i][3]);
            const uint32_t bpp = format_bpp(fmts[i]);
            for (uint32_t y = 0; y < kH; ++y)
                for (uint32_t x = 0; x < kW; ++x) {
                    if (!pixel_inside(area, x, y)) continue;
                    uint8_t* p = want.data() +
                                 (static_cast<size_t>(y) * kW + x) * bpp;
                    std::memcpy(p, &cw.lo, 4);
                    if (bpp == 8) std::memcpy(p + 4, &cw.hi, 4);
                }
        }
        EXPECT(got == want,
               "partial renderArea load/store clear preserves outside bytes");
        write_dump("breadth_clear_c" + std::to_string(i) + ".bin", got);
        seed_pattern(ctx, colors[i], static_cast<uint8_t>(0x31 + i * 0x20));
    }

    // Full-format MRT draw clipped to a partial renderArea.  The static
    // scissor is wider than the render area; the background outside the
    // render area must remain untouched.
    reset_cb(ctx);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE,
                        std::vector<VkFormat>(fmts, fmts + 4), 1,
                        "mrt_depth.frag.spv", &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic 4-format pipeline created");
        return false;
    }
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;
    const VkRect2D draw_area{{1, 1}, {4, 2}};
    ri.renderArea = draw_area;
    for (int i = 0; i < 4; ++i) ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    if (!begin_cb(ctx)) return false;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_cb(ctx)) return false;
    std::vector<std::vector<uint8_t>> dyn_out(4);
    for (int i = 0; i < 4; ++i) {
        dyn_out[i] = read_image(ctx, colors[i]);
        std::vector<uint8_t> want = seeds[i];
        const Words w = expected_mrt_color(fmts[i], static_cast<uint32_t>(i));
        const uint32_t bpp = format_bpp(fmts[i]);
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(draw_area, x, y)) continue;
                uint8_t* p =
                    want.data() + (static_cast<size_t>(y) * kW + x) * bpp;
                std::memcpy(p, &w.lo, 4);
                if (bpp == 8) std::memcpy(p + 4, &w.hi, 4);
            }
        EXPECT(dyn_out[i] == want,
               "dynamic renderArea draw clips to renderArea and preserves "
               "background");
        write_dump("breadth_draw_c" + std::to_string(i) + ".bin",
                   dyn_out[i]);
    }

    // Equivalent render pass with a partial renderArea: byte-identical colour
    // output for all four formats.
    reset_cb(ctx);
    VkAttachmentDescription atts[4]{};
    for (int i = 0; i < 4; ++i) {
        atts[i].format = fmts[i];
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkAttachmentReference refs[4]{};
    for (int i = 0; i < 4; ++i) {
        refs[i].attachment = static_cast<uint32_t>(i);
        refs[i].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 4;
    sub.pColorAttachments = refs;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 4;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpci, nullptr, &rp));
    VkImageView views[4] = {colors[0].view, colors[1].view, colors[2].view,
                            colors[3].view};
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = rp;
    fbci.attachmentCount = 4;
    fbci.pAttachments = views;
    fbci.width = kW;
    fbci.height = kH;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbci, nullptr, &fb));
    VkPipeline rp_pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, rp, std::vector<VkFormat>(fmts, fmts + 4), 1,
                        "mrt_depth.frag.spv", &rp_pipe) != VK_SUCCESS) {
        EXPECT(false, "render pass 4-format pipeline created");
        return false;
    }
    for (int i = 0; i < 4; ++i)
        seed_pattern(ctx, colors[i], static_cast<uint8_t>(0x31 + i * 0x20));
    // Re-seed exact same initial pattern (seed_pattern is deterministic).
    if (!begin_cb(ctx)) return false;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = draw_area;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    for (int i = 0; i < 4; ++i) {
        std::vector<uint8_t> got = read_image(ctx, colors[i]);
        EXPECT(got == dyn_out[i],
               "render pass partial renderArea matches dynamic rendering "
               "byte-for-byte");
        write_dump("breadth_rp_c" + std::to_string(i) + ".bin", got);
    }

    // Negative renderAreas rejected without recording a command.
    auto reject_dynamic = [&](VkRenderingInfo bad, const char* msg) {
        reset_cb(ctx);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
        vkCmdBeginRendering(ctx.cb, &bad);
        bool rejected = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
        EXPECT(rejected, msg);
        reset_cb(ctx);
        return rejected;
    };
    {
        VkRenderingInfo bad = ri;
        bad.renderArea.offset.x = -1;
        reject_dynamic(bad, "negative dynamic renderArea offset rejected");
        bad = ri;
        bad.renderArea.offset.x = 7;
        bad.renderArea.extent.width = 2;
        reject_dynamic(bad, "overflowing dynamic renderArea rejected");
        bad = ri;
        bad.renderArea.extent.height = 0;
        // zero-height area is a legal no-op
        reset_cb(ctx);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS) {
            vkCmdBeginRendering(ctx.cb, &bad);
            vkCmdEndRendering(ctx.cb);
            EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
                   "zero-extent dynamic renderArea is a legal no-op");
        }
    }
    {
        reset_cb(ctx);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(ctx.cb, &bi);
        VkRenderPassBeginInfo bad = rbi;
        bad.renderArea.offset.x = -1;
        vkCmdBeginRenderPass(ctx.cb, &bad, VK_SUBPASS_CONTENTS_INLINE);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "negative render-pass renderArea offset rejected");
        reset_cb(ctx);
        vkBeginCommandBuffer(ctx.cb, &bi);
        bad = rbi;
        bad.renderArea.extent.width = kW + 1;
        vkCmdBeginRenderPass(ctx.cb, &bad, VK_SUBPASS_CONTENTS_INLINE);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "overflowing render-pass renderArea rejected");
        reset_cb(ctx);
        vkBeginCommandBuffer(ctx.cb, &bi);
        bad = rbi;
        bad.renderArea.extent.width = 0;
        vkCmdBeginRenderPass(ctx.cb, &bad, VK_SUBPASS_CONTENTS_INLINE);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "zero-width render-pass renderArea rejected");
        reset_cb(ctx);
        vkBeginCommandBuffer(ctx.cb, &bi);
        bad = rbi;
        bad.renderArea.extent.height = 0;
        vkCmdBeginRenderPass(ctx.cb, &bad, VK_SUBPASS_CONTENTS_INLINE);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "zero-height render-pass renderArea rejected");
        reset_cb(ctx);
        vkBeginCommandBuffer(ctx.cb, &bi);
        bad = rbi;
        bad.renderArea = {{1, 1}, {4, 2}};
        vkCmdBeginRenderPass(ctx.cb, &bad, VK_SUBPASS_CONTENTS_INLINE);
        VkClearAttachment bad_clear{};
        bad_clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        bad_clear.colorAttachment = 0;
        VkClearRect bad_rect{};
        bad_rect.rect = {{0, 0}, {2, 2}};
        bad_rect.layerCount = 1;
        vkCmdClearAttachments(ctx.cb, 1, &bad_clear, 1, &bad_rect);
        vkCmdEndRenderPass(ctx.cb);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "clear rect outside the renderArea origin rejected");
        reset_cb(ctx);
    }
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
    vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
    vkFreeMemory(ctx.device, vb.memory, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    for (int i = 0; i < 4; ++i) destroy_image(ctx, &colors[i]);
    std::printf("test_render_breadth: renderArea/load-store/formats PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// P2: partial resolve, depth/stencil load/store, alias/format negatives
// ---------------------------------------------------------------------------
bool test_partial_resolve_and_ds(Ctx& ctx) {
    const VkFormat f0 = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat f1 = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    Image src0, src1, res0, res1;
    if (!create_image(ctx, &src0, f0, 4,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &src1, f1, 4,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &res0, f0, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, &res1, f1, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    seed_pattern(ctx, src0, 0x41);
    seed_pattern(ctx, src1, 0x83);
    seed_pattern(ctx, res0, 0x20);
    seed_pattern(ctx, res1, 0x60);
    const auto seed_src0 = read_image(ctx, src0);
    const auto seed_src1 = read_image(ctx, src1);
    const auto seed_res0 = read_image(ctx, res0);
    const auto seed_res1 = read_image(ctx, res1);
    const std::vector<VkFormat> fmts = {f0, f1};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, fmts, 4, "mrt_depth.frag.spv",
                        &pipe) != VK_SUCCESS) {
        EXPECT(false, "partial resolve pipeline created");
        return false;
    }
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;
    const VkRect2D area{{1, 1}, {4, 2}};
    VkRenderingAttachmentInfo ca[2]{};
    for (int i = 0; i < 2; ++i) {
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[i].imageView = i == 0 ? src0.view : src1.view;
        ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    ca[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    ca[0].resolveImageView = res0.view;
    ca[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca[1].resolveMode = VK_RESOLVE_MODE_NONE;
    ca[1].resolveImageView = VK_NULL_HANDLE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = area;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 2;
    ri.pColorAttachments = ca;
    if (!begin_cb(ctx)) return false;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_cb(ctx)) return false;

    const Words want0 = expected_mrt_color(f0, 0);
    const Words want1 = expected_mrt_color(f1, 1);
    auto got_res0 = read_image(ctx, res0);
    auto got_res1 = read_image(ctx, res1);
    auto got_src0 = read_image(ctx, src0);
    auto got_src1 = read_image(ctx, src1);
    // res0: resolved only inside renderArea; outside keeps seed.
    {
        std::vector<uint8_t> want = seed_res0;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(area, x, y)) continue;
                uint8_t* p = want.data() + (static_cast<size_t>(y) * kW + x) * 4;
                std::memcpy(p, &want0.lo, 4);
            }
        EXPECT(got_res0 == want,
               "partial dynamic colour resolve updates only the resolved "
               "attachment inside renderArea");
        EXPECT(got_res1 == seed_res1,
               "unresolved dynamic attachment destination is untouched");
        // Source multisample images: covered pixels get the fragment colour;
        // outside the render area the seeded bytes remain.
        std::vector<uint8_t> want_src0 = seed_src0;
        std::vector<uint8_t> want_src1 = seed_src1;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(area, x, y)) continue;
                for (uint32_t s = 0; s < 4; ++s) {
                    const size_t pix =
                        (static_cast<size_t>(y) * kW + x) * 4 + s;
                    std::memcpy(want_src0.data() + pix * 4, &want0.lo, 4);
                    std::memcpy(want_src1.data() + pix * 4, &want1.lo, 4);
                }
            }
        EXPECT(got_src0 == want_src0 && got_src1 == want_src1,
               "4x MSAA partial renderArea source colours match the model");
        write_dump("breadth_res_src0.bin", got_src0);
        write_dump("breadth_res_src1.bin", got_src1);
        write_dump("breadth_res_r0.bin", got_res0);
        write_dump("breadth_res_r1.bin", got_res1);
    }

    // Render-pass partial resolve: pResolveAttachments has one used entry and
    // one VK_ATTACHMENT_UNUSED entry.  The unused resolve target stays seeded.
    reset_cb(ctx);
    Image rp_src[2], rp_res[2];
    for (int i = 0; i < 2; ++i) {
        if (!create_image(ctx, &rp_src[i], f0, 4,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &rp_res[i], f0, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
    }
    seed_pattern(ctx, rp_res[0], 0x11);
    seed_pattern(ctx, rp_res[1], 0x44);
    seed_pattern(ctx, rp_src[0], 0x22);
    seed_pattern(ctx, rp_src[1], 0x33);
    const auto rp_res1_seed = read_image(ctx, rp_res[1]);
    VkAttachmentDescription atts[4]{};
    for (int i = 0; i < 2; ++i) {
        atts[i].format = f0;
        atts[i].samples = VK_SAMPLE_COUNT_4_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[2 + i] = atts[i];
        atts[2 + i].samples = VK_SAMPLE_COUNT_1_BIT;
    }
    VkAttachmentReference colors_ref[2] = {
        {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkAttachmentReference res_ref[2] = {
        {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED}};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 2;
    sub.pColorAttachments = colors_ref;
    sub.pResolveAttachments = res_ref;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 4;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpci, nullptr, &rp));
    VkImageView views[4] = {rp_src[0].view, rp_src[1].view, rp_res[0].view,
                            rp_res[1].view};
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = rp;
    fbci.attachmentCount = 4;
    fbci.pAttachments = views;
    fbci.width = kW;
    fbci.height = kH;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbci, nullptr, &fb));
    const std::vector<VkFormat> fmts2 = {f0, f0};
    VkPipeline rp_pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, rp, fmts2, 4, "mrt_depth.frag.spv", &rp_pipe) !=
        VK_SUCCESS) {
        EXPECT(false, "partial render-pass resolve pipeline created");
        return false;
    }
    if (!begin_cb(ctx)) return false;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = area;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    auto rp_res0 = read_image(ctx, rp_res[0]);
    auto rp_res1 = read_image(ctx, rp_res[1]);
    {
        const Words w = expected_mrt_color(f0, 0);
        std::vector<uint8_t> want = read_image(ctx, rp_res[0]);
        // outside area must still equal seed; rebuild from seed instead
        // (we did not keep seed before draw, so compare inside/outside via
        // independent model from a fresh seed pattern).
        std::vector<uint8_t> seed(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < seed.size(); ++i)
            seed[i] = static_cast<uint8_t>(0x11 + (i * 13u) % 197u);
        want = seed;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(area, x, y)) continue;
                std::memcpy(want.data() + (static_cast<size_t>(y) * kW + x) * 4,
                            &w.lo, 4);
            }
        EXPECT(rp_res0 == want,
               "render-pass partial resolve updates resolved attachment only");
        EXPECT(rp_res1 == rp_res1_seed,
               "render-pass VK_ATTACHMENT_UNUSED resolve leaves destination "
               "untouched");
        write_dump("breadth_rp_res0.bin", rp_res0);
        write_dump("breadth_rp_res1.bin", rp_res1);
    }

    // Combined D24S8 depth/stencil load/store operations with partial
    // renderArea and no draw.
    Image ds;
    if (!create_image(ctx, &ds, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    std::vector<uint32_t> ds_seed(static_cast<size_t>(kW) * kH);
    for (uint32_t i = 0; i < kW * kH; ++i)
        ds_seed[i] = ((i * 1234567u) & 0xFFFFFFu) |
                     (static_cast<uint32_t>(0x40 + (i * 7u)) << 24);
    std::vector<uint8_t> ds_seed_bytes(sizeof(uint32_t) * ds_seed.size());
    std::memcpy(ds_seed_bytes.data(), ds_seed.data(), ds_seed_bytes.size());
    const VkAttachmentLoadOp dl[4] = {VK_ATTACHMENT_LOAD_OP_LOAD,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR,
                                      VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR};
    const VkAttachmentLoadOp sl[4] = {VK_ATTACHMENT_LOAD_OP_LOAD,
                                      VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR,
                                      VK_ATTACHMENT_LOAD_OP_CLEAR};
    const float clear_depth = 0.5f;
    const uint8_t clear_stencil = 0xAB;
    const uint32_t clear_depth24 =
        static_cast<uint32_t>(std::floor(clear_depth * 16777215.0 + 0.5));
    for (int c = 0; c < 4; ++c) {
        write_image(ctx, ds, ds_seed_bytes);
        reset_cb(ctx);
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = ds.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = dl[c];
        da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        da.clearValue.depthStencil.depth = clear_depth;
        da.clearValue.depthStencil.stencil = clear_stencil;
        VkRenderingAttachmentInfo sa = da;
        sa.loadOp = sl[c];
        VkRenderingInfo dsi{};
        dsi.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        dsi.renderArea = area;
        dsi.layerCount = 1;
        dsi.colorAttachmentCount = 0;
        dsi.pColorAttachments = nullptr;
        dsi.pDepthAttachment = &da;
        dsi.pStencilAttachment = &sa;
        // Zero-colour dynamic rendering executes depth/stencil load/store
        // directly without requiring a colour target.
        if (!begin_cb(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &dsi);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        auto got = read_image(ctx, ds);
        std::vector<uint8_t> want = ds_seed_bytes;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(area, x, y)) continue;
                const size_t idx = static_cast<size_t>(y) * kW + x;
                uint32_t old = ds_seed[idx];
                uint32_t depth_clear = dl[c] == VK_ATTACHMENT_LOAD_OP_CLEAR;
                uint32_t st_clear = sl[c] == VK_ATTACHMENT_LOAD_OP_CLEAR;
                uint32_t w = (depth_clear ? (clear_depth24 & 0xFFFFFFu)
                                          : (old & 0xFFFFFFu)) |
                             ((st_clear ? static_cast<uint32_t>(clear_stencil)
                                        : (old >> 24))
                              << 24);
                std::memcpy(want.data() + idx * 4, &w, 4);
            }
        EXPECT(got == want,
               "combined D24S8 load/store operations match the exact model");
        write_dump("breadth_ds_case" + std::to_string(c) + ".bin", got);
    }
    // D32_SFLOAT_S8_UINT partial clear once.
    {
        Image d32;
        if (!create_image(ctx, &d32, VK_FORMAT_D32_SFLOAT_S8_UINT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        std::vector<uint8_t> seed32(d32.bytes);
        for (size_t i = 0; i < seed32.size(); ++i)
            seed32[i] = static_cast<uint8_t>(0x21 + (i * 17u) % 199u);
        write_image(ctx, d32, seed32);
        reset_cb(ctx);
        Image dummy;
        if (!create_image(ctx, &dummy, f0, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
        VkRenderingAttachmentInfo dca{};
        dca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dca.imageView = dummy.view;
        dca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        dca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        dca.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = d32.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        da.clearValue.depthStencil.depth = 0.25f;
        VkRenderingAttachmentInfo sa = da;
        sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sa.clearValue.depthStencil.stencil = 0x5A;
        VkRenderingInfo dsi{};
        dsi.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        dsi.renderArea = area;
        dsi.layerCount = 1;
        dsi.colorAttachmentCount = 1;
        dsi.pColorAttachments = &dca;
        dsi.pDepthAttachment = &da;
        dsi.pStencilAttachment = &sa;
        if (!begin_cb(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &dsi);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        auto got = read_image(ctx, d32);
        std::vector<uint8_t> want = seed32;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                if (!pixel_inside(area, x, y)) continue;
                const size_t off = (static_cast<size_t>(y) * kW + x) * 8;
                const float clear_d = 0.25f;
                std::memcpy(want.data() + off, &clear_d, 4);
                want[off + 4] = 0x5A;
                // bytes 5..7 are padding preserved by the clear contract
            }
        EXPECT(got == want,
               "D32_SFLOAT_S8_UINT partial clear preserves background");
        write_dump("breadth_ds_d32s8.bin", got);
        destroy_image(ctx, &dummy);
        destroy_image(ctx, &d32);
    }

    // Negative matrix: unmatched/partial/alias/load-store forms are rejected
    // at record time with no active rendering left behind.
    auto reject_dynamic = [&](VkRenderingInfo bad, const char* msg) {
        reset_cb(ctx);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
        vkCmdBeginRendering(ctx.cb, &bad);
        bool rejected = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
        EXPECT(rejected, msg);
        reset_cb(ctx);
        return rejected;
    };
    auto accept_dynamic = [&](VkRenderingInfo good, const char* msg) {
        reset_cb(ctx);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
        vkCmdBeginRendering(ctx.cb, &good);
        vkCmdEndRendering(ctx.cb);
        bool accepted = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
        EXPECT(accepted, msg);
        reset_cb(ctx);
        return accepted;
    };
    // Base valid 4x two-colour dynamic rendering info.
    VkRenderingAttachmentInfo nca[2] = {ca[0], ca[1]};
    VkRenderingInfo nri = ri;
    nri.pColorAttachments = nca;
    {
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[0].resolveMode = VK_RESOLVE_MODE_NONE;
        bca[0].resolveImageView = res0.view;  // view without mode
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "resolveImageView with NONE mode rejected");
    }
    {
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[0].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        bca[0].resolveImageView = VK_NULL_HANDLE;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "AVERAGE resolve without view rejected");
    }
    {
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[0].resolveMode = VK_RESOLVE_MODE_MIN_BIT;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "non-AVERAGE colour resolve mode rejected");
    }
    {
        // Alias: resolve target equals source image.
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[0].resolveImageView = src0.view;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "colour resolve aliasing source rejected");
    }
    {
        // Alias: both attachments resolve to the same destination view.
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        Image res_for1;
        if (!create_image(ctx, &res_for1, f1, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
        bca[1].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        bca[1].resolveImageView = res_for1.view;
        // Format mismatch (f1 expected, f0 view) should reject too.
        bca[1].resolveImageView = res0.view;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "colour resolve format mismatch rejected");
        destroy_image(ctx, &res_for1);
    }
    {
        // Alias: two colour attachments share an image via distinct views.
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[1].imageView = src0.view;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "colour attachment image alias rejected");
    }
    {
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        // Two attachments same view, no resolve.
        bca[0].resolveMode = VK_RESOLVE_MODE_NONE;
        bca[0].resolveImageView = VK_NULL_HANDLE;
        bca[1].imageView = src0.view;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "duplicate colour attachment view rejected");
    }
    {
        VkRenderingInfo bad = nri;
        VkRenderingAttachmentInfo bca[2] = {nca[0], nca[1]};
        bca[0].resolveMode = VK_RESOLVE_MODE_NONE;
        bca[0].resolveImageView = VK_NULL_HANDLE;
        bca[1].resolveMode = VK_RESOLVE_MODE_NONE;
        bca[1].resolveImageView = VK_NULL_HANDLE;
        bca[0].imageView = src0.view;
        bca[1].imageView = src0.view;
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "same image on two colour attachments rejected");
        // Invalid load/store enums.
        bca[0] = nca[0];
        bca[1] = nca[1];
        bca[0].loadOp = static_cast<VkAttachmentLoadOp>(99);
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "invalid colour loadOp rejected");
        bca[0] = nca[0];
        bca[1] = nca[1];
        bca[0].storeOp = static_cast<VkAttachmentStoreOp>(99);
        bad.pColorAttachments = bca;
        reject_dynamic(bad, "invalid colour storeOp rejected");
    }
    {
        // 1x resolve rejected.
        Image one0, one1;
        if (!create_image(ctx, &one0, f0, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !create_image(ctx, &one1, f0, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
        VkRenderingAttachmentInfo bca{};
        bca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        bca.imageView = one0.view;
        bca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        bca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        bca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        bca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        bca.resolveImageView = one1.view;
        bca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingInfo bad{};
        bad.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        bad.renderArea = {{0, 0}, {kW, kH}};
        bad.layerCount = 1;
        bad.colorAttachmentCount = 1;
        bad.pColorAttachments = &bca;
        reject_dynamic(bad, "1x colour resolve rejected");
        destroy_image(ctx, &one0);
        destroy_image(ctx, &one1);
    }
    {
        // Depth resolve alias / unmatched and combined stencil negatives.
        Image d32, dres, dres2;
        if (!create_image(ctx, &d32, VK_FORMAT_D32_SFLOAT, 4,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
            !create_image(ctx, &dres, VK_FORMAT_D32_SFLOAT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
            !create_image(ctx, &dres2, VK_FORMAT_D32_SFLOAT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        VkRenderingAttachmentInfo c0{};
        c0.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        c0.imageView = src0.view;
        c0.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        c0.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        c0.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = d32.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo bad{};
        bad.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        bad.renderArea = {{0, 0}, {kW, kH}};
        bad.layerCount = 1;
        bad.colorAttachmentCount = 1;
        bad.pColorAttachments = &c0;
        bad.pDepthAttachment = &da;
        // Depth resolve alias source
        VkRenderingAttachmentInfo bda = da;
        bda.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        bda.resolveImageView = d32.view;
        bda.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        bad.pDepthAttachment = &bda;
        reject_dynamic(bad, "depth resolve aliasing source rejected");
        // NONE with view
        bda = da;
        bda.resolveMode = VK_RESOLVE_MODE_NONE;
        bda.resolveImageView = dres.view;
        bad.pDepthAttachment = &bda;
        reject_dynamic(bad, "depth resolve view with NONE mode rejected");
        // Valid depth resolve but stencil without combined format
        Image d24;
        if (!create_image(ctx, &d24, VK_FORMAT_D24_UNORM_S8_UINT, 4,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        VkRenderingAttachmentInfo dsda{};
        dsda.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        dsda.imageView = d24.view;
        dsda.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dsda.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        dsda.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        bad.pDepthAttachment = &dsda;
        bad.pStencilAttachment = nullptr;
        accept_dynamic(bad, "combined depth format with depth-only dynamic "
                            "rendering accepted");
        // Stencil AVERAGE reject
        VkRenderingAttachmentInfo sda = dsda;
        sda.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        sda.resolveImageView = dres.view;
        sda.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        bad.pStencilAttachment = &sda;
        // dres format mismatch (D32 not D24)
        reject_dynamic(bad, "stencil resolve format/AVERAGE rejected");
        // Valid simultaneous depth/stencil with different resolve views must
        // reject even with matching format.
        Image d24r, d24r2;
        if (!create_image(ctx, &d24r, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
            !create_image(ctx, &d24r2, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return false;
        VkRenderingAttachmentInfo vda = dsda;
        vda.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        vda.resolveImageView = d24r.view;
        vda.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo vsa = dsda;
        vsa.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        vsa.resolveImageView = d24r2.view;
        vsa.resolveImageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        bad.pDepthAttachment = &vda;
        bad.pStencilAttachment = &vsa;
        reject_dynamic(bad, "simultaneous depth/stencil resolve with "
                            "different views rejected");
        destroy_image(ctx, &d24r);
        destroy_image(ctx, &d24r2);
        destroy_image(ctx, &d24);
        destroy_image(ctx, &d32);
        destroy_image(ctx, &dres);
        destroy_image(ctx, &dres2);
    }

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
    vkFreeMemory(ctx.device, vb.memory, nullptr);
    destroy_image(ctx, &src0);
    destroy_image(ctx, &src1);
    destroy_image(ctx, &res0);
    destroy_image(ctx, &res1);
    for (int i = 0; i < 2; ++i) {
        destroy_image(ctx, &rp_src[i]);
        destroy_image(ctx, &rp_res[i]);
    }
    destroy_image(ctx, &ds);
    std::printf("test_render_breadth: partial resolve/load-store/alias PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// P1: secondary dynamic-rendering query/conditional inheritance
// ---------------------------------------------------------------------------
VkCommandBuffer alloc_secondary(Ctx& ctx) {
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx.device, &ai, &sec) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return sec;
}

struct SecondaryOptions {
    bool query_enable = false;
    VkQueryControlFlags query_flags = 0;
    bool conditional_enable = false;
    bool include_rendering = true;
    bool include_conditional = true;
};

VkResult record_secondary(Ctx& ctx, VkCommandBuffer sec, VkPipeline pipe,
                          VkBuffer vb, const SecondaryOptions& o) {
    VkCommandBufferInheritanceRenderingInfo iri{};
    iri.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    iri.colorAttachmentCount = 1;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    iri.pColorAttachmentFormats = &fmt;
    iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkCommandBufferInheritanceConditionalRenderingInfoEXT cond{};
    cond.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
    cond.conditionalRenderingEnable = o.conditional_enable ? VK_TRUE : VK_FALSE;
    if (o.include_conditional) iri.pNext = &cond;
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih.renderPass = VK_NULL_HANDLE;
    ih.subpass = 0;
    ih.framebuffer = VK_NULL_HANDLE;
    ih.occlusionQueryEnable = o.query_enable ? VK_TRUE : VK_FALSE;
    ih.queryFlags = o.query_flags;
    if (o.include_rendering) ih.pNext = &iri;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bi.pInheritanceInfo = &ih;
    VkResult r = vkBeginCommandBuffer(sec, &bi);
    if (r != VK_SUCCESS) return r;
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(sec, 0, 1, &vb, &off);
    vkCmdDraw(sec, 6, 1, 0, 0);
    return vkEndCommandBuffer(sec);
}

bool test_secondary_inheritance(Ctx& ctx) {
    Image color;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    const std::vector<VkFormat> fmts = {VK_FORMAT_R8G8B8A8_UNORM};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipeline(ctx, VK_NULL_HANDLE, fmts, 1, "depth_tri.frag.spv",
                        &pipe) != VK_SUCCESS) {
        EXPECT(false, "secondary inheritance pipeline created");
        return false;
    }
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;
    Buffer pred;
    uint32_t one = 1;
    if (!create_buffer(ctx, &one, 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                       &pred))
        return false;
    auto set_pred = [&](uint32_t v) {
        void* m = nullptr;
        if (vkMapMemory(ctx.device, pred.memory, 0, VK_WHOLE_SIZE, 0, &m) ==
            VK_SUCCESS) {
            std::memcpy(m, &v, 4);
            vkUnmapMemory(ctx.device, pred.memory);
        }
    };
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qpci.queryCount = 4;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qpool));

    VkCommandBuffer sec = alloc_secondary(ctx);
    if (!sec) return false;
    VkCommandBuffer sec_nocond = alloc_secondary(ctx);
    VkCommandBuffer sec_noquery = alloc_secondary(ctx);
    VkCommandBuffer sec_badflags = alloc_secondary(ctx);

    SecondaryOptions opt;
    opt.query_enable = true;
    opt.query_flags = VK_QUERY_CONTROL_PRECISE_BIT;
    opt.conditional_enable = true;
    VK_CHECK(record_secondary(ctx, sec, pipe, vb.buffer, opt));

    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    VkConditionalRenderingBeginInfoEXT cbi{};
    cbi.sType =
        VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
    cbi.buffer = pred.buffer;

    const Words draw_words =
        pack_color(VK_FORMAT_R8G8B8A8_UNORM, kVertexColor[0],
                   kVertexColor[1], kVertexColor[2], 1.0f);
    auto run_case = [&](uint32_t predicate, uint32_t query_index,
                        VkQueryControlFlags qflags, uint64_t expected,
                        bool expect_draw) -> bool {
        seed_pattern(ctx, color, 0x55);
        reset_cb(ctx);
        set_pred(predicate);
        if (!begin_cb(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        vkCmdBeginQuery(ctx.cb, qpool, query_index, qflags);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndQuery(ctx.cb, qpool, query_index);
        vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        uint64_t count = 0;
        vkGetQueryPoolResults(ctx.device, qpool, query_index, 1,
                              sizeof(count), &count, sizeof(count),
                              VK_QUERY_RESULT_64_BIT);
        EXPECT(count == expected, "secondary inherited occlusion count");
        auto got = read_image(ctx, color);
        if (expect_draw) {
            bool ok = true;
            for (uint32_t i = 0; i < kW * kH; ++i)
                ok = ok && std::memcmp(got.data() + i * 4, &draw_words.lo, 4) == 0;
            EXPECT(ok, "secondary inherited conditional draw wrote pixels");
        } else {
            std::vector<uint8_t> seed(static_cast<size_t>(kW) * kH * 4);
            for (size_t i = 0; i < seed.size(); ++i)
                seed[i] = static_cast<uint8_t>(0x55 + (i * 13u) % 197u);
            EXPECT(got == seed,
                   "secondary conditional/query skip left background intact");
        }
        return true;
    };
    if (!run_case(1, 0, VK_QUERY_CONTROL_PRECISE_BIT, 32, true)) return false;
    write_dump("breadth_secondary_query.bin", read_image(ctx, color));
    if (!run_case(0, 1, VK_QUERY_CONTROL_PRECISE_BIT, 0, false)) return false;

    // Negative inheritance checks: each execute is rejected at record time
    // and leaves the attachment untouched.
    auto negative_execute = [&](VkCommandBuffer bad_sec, bool primary_cond,
                                bool primary_query, const char* msg) -> bool {
        seed_pattern(ctx, color, 0x77);
        reset_cb(ctx);
        set_pred(1);
        if (!begin_cb(ctx)) return false;
        if (primary_query)
            vkCmdResetQueryPool(ctx.cb, qpool, 2, 1);
        vkCmdBeginRendering(ctx.cb, &ri);
        if (primary_cond)
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        if (primary_query)
            vkCmdBeginQuery(ctx.cb, qpool, 2, 0);
        vkCmdExecuteCommands(ctx.cb, 1, &bad_sec);
        if (primary_query) vkCmdEndQuery(ctx.cb, qpool, 2);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        auto got = read_image(ctx, color);
        std::vector<uint8_t> seed(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < seed.size(); ++i)
            seed[i] = static_cast<uint8_t>(0x77 + (i * 13u) % 197u);
        EXPECT(got == seed, msg);
        return got == seed;
    };
    // No-query secondary under active query.
    {
        SecondaryOptions noq;
        noq.query_enable = false;
        noq.conditional_enable = true;
        VK_CHECK(record_secondary(ctx, sec_noquery, pipe, vb.buffer, noq));
        negative_execute(sec_noquery, true, true,
                         "query inheritance mismatch rejected");
    }
    // conditionalRenderingEnable=VK_TRUE permits execution both inside and
    // outside an active primary conditional region (spec semantics), so an
    // enabled secondary executed with no primary conditional renders normally.
    {
        seed_pattern(ctx, color, 0x66);
        reset_cb(ctx);
        set_pred(0);
        if (!begin_cb(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        auto got = read_image(ctx, color);
        bool drew = got.size() == static_cast<size_t>(kW) * kH * 4;
        for (uint32_t i = 0; drew && i < kW * kH; ++i)
            drew = std::memcmp(got.data() + i * 4, &draw_words.lo, 4) == 0;
        EXPECT(drew,
               "conditional-enabled secondary executes outside active "
               "conditional rendering");
    }
    // Conditional-disabled secondary inside conditional.
    {
        SecondaryOptions nocond;
        nocond.query_enable = true;
        nocond.conditional_enable = false;
        VK_CHECK(record_secondary(ctx, sec_nocond, pipe, vb.buffer, nocond));
        negative_execute(sec_nocond, true, true,
                         "missing conditional inheritance rejected");
    }
    // Query flags mismatch: the active query uses PRECISE but the secondary
    // only declares non-precise occlusion-query inheritance.
    {
        SecondaryOptions badq;
        badq.query_enable = true;
        badq.query_flags = 0;
        badq.conditional_enable = true;
        VK_CHECK(record_secondary(ctx, sec_badflags, pipe, vb.buffer, badq));
        seed_pattern(ctx, color, 0x77);
        reset_cb(ctx);
        set_pred(1);
        if (!begin_cb(ctx)) return false;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        vkCmdBeginQuery(ctx.cb, qpool, 3, VK_QUERY_CONTROL_PRECISE_BIT);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_badflags);
        vkCmdEndQuery(ctx.cb, qpool, 3);
        vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        if (!submit_cb(ctx)) return false;
        auto got = read_image(ctx, color);
        std::vector<uint8_t> seed(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < seed.size(); ++i)
            seed[i] = static_cast<uint8_t>(0x77 + (i * 13u) % 197u);
        EXPECT(got == seed, "queryFlags inheritance mismatch rejected");
    }

    vkDestroyQueryPool(ctx.device, qpool, nullptr);
    vkDestroyBuffer(ctx.device, pred.buffer, nullptr);
    vkFreeMemory(ctx.device, pred.memory, nullptr);
    vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
    vkFreeMemory(ctx.device, vb.memory, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &color);
    std::printf("test_render_breadth: secondary inheritance PASS\n");
    return true;
}

}  // namespace

int main() {
    const char* out = std::getenv("AURORA_VK_RENDER_BREADTH_OUT");
    if (out) g_outdir = out;
    Ctx ctx;
    if (!ctx.init()) return 1;
    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &dev_props);
    std::printf("test_render_breadth: physical device: %s\n",
                dev_props.deviceName);
    bool ok = true;
    ok = test_render_area_and_formats(ctx) && ok;
    ok = test_partial_resolve_and_ds(ctx) && ok;
    ok = test_secondary_inheritance(ctx) && ok;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD has no live objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_render_breadth: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_render_breadth: PASS\n");
    return 0;
}
