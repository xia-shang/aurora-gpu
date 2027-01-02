// Hardware-first RTL graphics coverage for:
//   * fragment shader gl_FragDepth writes reaching the RTL ROP depth test/write
//     (late-Z, depth compare directions, discard-by-depth and EarlyFragmentTests);
//   * zero-colour dynamic-rendering and render-pass attachment configurations;
//   * standalone depth-only X8_D24_UNORM_PACK32, stencil-only S8_UINT and
//     aspect-selective D24S8/D32 clears/loads/stores with no colour writes;
//   * loud negative configurations.
// Every attachment dump is written to AURORA_VK_FRAGDEPTH_OUT for the
// RefBackend-vs-RTL differential driver.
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

#include "spirv13_modules.hpp"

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

uint32_t depth24_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 16777215.0 + 0.5));
}
float depth_from_24(uint32_t q) {
    return static_cast<float>(static_cast<double>(q & 0xFFFFFFu) /
                              16777215.0);
}
uint32_t rgba8_word(float r, float g, float b, float a) {
    auto u = [](float v) -> uint32_t {
        if (!(v > 0.0f)) return 0;
        if (v >= 1.0f) return 255;
        return static_cast<uint32_t>(std::lround(v * 255.0f));
    };
    return u(r) | (u(g) << 8) | (u(b) << 16) | (u(a) << 24);
}

bool format_has_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM ||
           f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_X8_D24_UNORM_PACK32;
}
bool format_has_stencil(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
}
uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_R16G16B16A16_UNORM ||
        f == VK_FORMAT_D32_SFLOAT_S8_UINT)
        return 8;
    if (f == VK_FORMAT_S8_UINT) return 1;
    if (f == VK_FORMAT_D16_UNORM) return 2;
    return 4;
}
VkSampleCountFlagBits sample_bits(uint32_t s) {
    return s == 8 ? VK_SAMPLE_COUNT_8_BIT
                  : (s == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT);
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    bool init(bool enable_depth_clamp_zero_one = false,
              bool enable_depth_clamp_control = false) {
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
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo{};
        dczo.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        dczo.depthClampZeroOne =
            enable_depth_clamp_zero_one ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceDepthClampControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        dcc.depthClampControl =
            enable_depth_clamp_control ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.features.depthClamp = VK_TRUE;
        void* feature_head = nullptr;
        if (enable_depth_clamp_control) feature_head = &dcc;
        if (enable_depth_clamp_zero_one) {
            dczo.pNext = feature_head;
            feature_head = &dczo;
        }
        feat2.pNext = feature_head;
        const char* enabled[3] = {"VK_EXT_shader_stencil_export",
                                  "VK_EXT_depth_clamp_zero_one", ""};
        uint32_t enabled_count = 2;
        if (enable_depth_clamp_control) {
            enabled[2] = "VK_EXT_depth_clamp_control";
            enabled_count = 3;
        }
        dci.enabledExtensionCount = enabled_count;
        dci.ppEnabledExtensionNames = enabled;
        if (enable_depth_clamp_zero_one || enable_depth_clamp_control)
            dci.pNext = &feat2;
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
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &layout));
        return true;
    }
    void destroy() {
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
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
    uint32_t width = kW, height = kH, samples = 1;
    size_t bytes = 0;
};

bool create_image(Ctx& ctx, Image* out, VkFormat format, uint32_t samples,
                  uint32_t w = kW, uint32_t h = kH) {
    *out = Image{};
    out->format = format;
    out->width = w;
    out->height = h;
    out->samples = samples;
    out->bytes = static_cast<size_t>(w) * h * samples * format_bpp(format);
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = sample_bits(samples);
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    const bool ds = format_has_depth(format) || format_has_stencil(format);
    ii.usage = ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                  : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
    if (r != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory) !=
        VK_SUCCESS)
        return false;
    if (vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
        VK_SUCCESS)
        return false;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (format == VK_FORMAT_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
    } else if (format == VK_FORMAT_D32_SFLOAT ||
               format == VK_FORMAT_D16_UNORM ||
               format == VK_FORMAT_X8_D24_UNORM_PACK32) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    } else if (format == VK_FORMAT_D24_UNORM_S8_UINT ||
               format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    return true;
}
void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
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
bool write_image(Ctx& ctx, Image& img, const std::vector<uint8_t>& data) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    std::memcpy(mapped, data.data(), std::min(data.size(), img.bytes));
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}
bool fill_words(Ctx& ctx, Image& img, const std::vector<uint32_t>& words) {
    std::vector<uint8_t> bytes(img.bytes, 0);
    std::memcpy(bytes.data(), words.data(),
                std::min(words.size() * 4, img.bytes));
    return write_image(ctx, img, bytes);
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
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

VkShaderModule make_module_blob(Ctx& ctx, const std::vector<uint8_t>& blob) {
    if (blob.empty()) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

bool create_rp(Ctx& ctx, VkFormat color_fmt, VkFormat ds_fmt,
               VkAttachmentLoadOp color_load, VkAttachmentStoreOp color_store,
               VkAttachmentLoadOp depth_load, VkAttachmentStoreOp depth_store,
               VkAttachmentLoadOp stencil_load,
               VkAttachmentStoreOp stencil_store, VkRenderPass* out) {
    *out = VK_NULL_HANDLE;
    VkAttachmentDescription att[2]{};
    uint32_t n = 0;
    const uint32_t color_count = color_fmt == VK_FORMAT_UNDEFINED ? 0 : 1;
    if (color_count) {
        att[n].format = color_fmt;
        att[n].samples = VK_SAMPLE_COUNT_1_BIT;
        att[n].loadOp = color_load;
        att[n].storeOp = color_store;
        att[n].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[n].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[n].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[n].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ++n;
    }
    const bool has_ds = ds_fmt != VK_FORMAT_UNDEFINED;
    if (has_ds) {
        att[n].format = ds_fmt;
        att[n].samples = VK_SAMPLE_COUNT_1_BIT;
        att[n].loadOp = depth_load;
        att[n].storeOp = depth_store;
        att[n].stencilLoadOp = stencil_load;
        att[n].stencilStoreOp = stencil_store;
        att[n].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[n].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++n;
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{color_count,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = color_count;
    sub.pColorAttachments = color_count ? &cref : nullptr;
    sub.pDepthStencilAttachment = has_ds ? &dref : nullptr;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = n;
    rpi.pAttachments = n ? att : nullptr;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};
struct VertexFd {
    float pos[3];
    float color[3];
    float depth;
};
float clip_z_for_depth(float depth) { return depth; }

bool make_pipeline(Ctx& ctx, VkRenderPass rp,
                   const std::vector<VkFormat>& color_formats,
                   VkFormat depth_format, VkFormat stencil_format,
                   uint32_t samples, const char* vert, const char* frag,
                   bool fd_vertex, bool depth_test, bool depth_write,
                   VkCompareOp compare, bool stencil_test,
                   const VkStencilOpState& stencil, VkPipeline* out,
                   const std::vector<uint8_t>* inline_frag = nullptr,
                   bool depth_clamp = false,
                   const VkViewport* override_vp = nullptr,
                   const VkPipelineViewportDepthClampControlCreateInfoEXT* dcc =
                       nullptr,
                   const std::vector<VkDynamicState>* dyn_states = nullptr) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(ctx, vert);
    VkShaderModule fs = inline_frag ? make_module_blob(ctx, *inline_frag)
                                    : make_module(ctx, frag);
    if (!vs || !fs) return false;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription bind{
        0, static_cast<uint32_t>(fd_vertex ? sizeof(VertexFd)
                                           : sizeof(Vertex3)),
        VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[3] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
        {2, 0, VK_FORMAT_R32_SFLOAT, 24}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = fd_vertex ? 3u : 2u;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport vp =
        override_vp ? *override_vp
                    : VkViewport{0, 0, static_cast<float>(kW),
                                 static_cast<float>(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.pNext = dcc;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineDynamicStateCreateInfo dsi{};
    dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    if (dyn_states && !dyn_states->empty()) {
        dsi.dynamicStateCount =
            static_cast<uint32_t>(dyn_states->size());
        dsi.pDynamicStates = dyn_states->data();
    }
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    rs.depthClampEnable = depth_clamp ? VK_TRUE : VK_FALSE;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = sample_bits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = compare;
    ds.stencilTestEnable = stencil_test ? VK_TRUE : VK_FALSE;
    ds.front = stencil;
    ds.back = stencil;
    std::vector<VkPipelineColorBlendAttachmentState> cba(color_formats.size());
    for (auto& a : cba) {
        a.blendEnable = VK_FALSE;
        a.colorWriteMask = 0xF;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(cba.size());
    cbs.pAttachments = cba.empty() ? nullptr : cba.data();
    VkPipelineRenderingCreateInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ri.colorAttachmentCount = static_cast<uint32_t>(color_formats.size());
    ri.pColorAttachmentFormats =
        color_formats.empty() ? nullptr : color_formats.data();
    ri.depthAttachmentFormat = depth_format;
    ri.stencilAttachmentFormat = stencil_format;
    VkGraphicsPipelineCreateInfo gpi{};
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.pNext = rp == VK_NULL_HANDLE ? &ri : nullptr;
    gpi.stageCount = 2;
    gpi.pStages = stages;
    gpi.pVertexInputState = &vis;
    gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps;
    gpi.pRasterizationState = &rs;
    gpi.pMultisampleState = &ms;
    gpi.pDepthStencilState = &ds;
    gpi.pColorBlendState = cba.empty() ? nullptr : &cbs;
    gpi.pDynamicState =
        (dyn_states && !dyn_states->empty()) ? &dsi : nullptr;
    gpi.layout = ctx.layout;
    gpi.renderPass = rp;
    gpi.subpass = 0;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gpi, nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r == VK_SUCCESS;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};
bool create_buffer(Ctx& ctx, const void* data, size_t bytes, Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory) != VK_SUCCESS)
        return false;
    if (vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0) !=
        VK_SUCCESS)
        return false;
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    if (data) std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, out->memory);
    return true;
}
void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}
bool submit(Ctx& ctx, const std::function<void(VkCommandBuffer)>& record) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    record(ctx.cb);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

std::vector<VertexFd> fd_vertices(float clip_z, float frag_depth, float r,
                                  float g, float b) {
    return {
        {{-1.0f, -1.0f, clip_z}, {r, g, b}, frag_depth},
        {{1.0f, -1.0f, clip_z}, {r, g, b}, frag_depth},
        {{1.0f, 1.0f, clip_z}, {r, g, b}, frag_depth},
        {{-1.0f, -1.0f, clip_z}, {r, g, b}, frag_depth},
        {{1.0f, 1.0f, clip_z}, {r, g, b}, frag_depth},
        {{-1.0f, 1.0f, clip_z}, {r, g, b}, frag_depth}};
}
std::vector<Vertex3> depth_vertices(float depth, float r, float g, float b) {
    const float z = clip_z_for_depth(depth);
    return {
        {{-1.0f, -1.0f, z}, {r, g, b}},
        {{1.0f, -1.0f, z}, {r, g, b}},
        {{1.0f, 1.0f, z}, {r, g, b}},
        {{-1.0f, -1.0f, z}, {r, g, b}},
        {{1.0f, 1.0f, z}, {r, g, b}},
        {{-1.0f, 1.0f, z}, {r, g, b}}};
}

bool render_pass_draw(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                      VkPipeline pipe, VkBuffer vb,
                      const VkClearValue* clears, uint32_t clear_count,
                      VkRect2D area, uint32_t vertex_count) {
    return submit(ctx, [&](VkCommandBuffer cb) {
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = rp;
        bi.framebuffer = fb;
        bi.renderArea = area;
        bi.clearValueCount = clear_count;
        bi.pClearValues = clear_count ? clears : nullptr;
        vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        if (pipe && vertex_count) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb, &offset);
            vkCmdDraw(cb, vertex_count, 1, 0, 0);
        }
        vkCmdEndRenderPass(cb);
    });
}

bool make_framebuffer(Ctx& ctx, VkRenderPass rp, VkImageView color,
                      VkImageView depth, VkFramebuffer* out) {
    VkImageView views[2]{};
    uint32_t n = 0;
    if (color) views[n++] = color;
    if (depth) views[n++] = depth;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = n;
    fbi.pAttachments = n ? views : nullptr;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    return vkCreateFramebuffer(ctx.device, &fbi, nullptr, out) == VK_SUCCESS;
}

VkStencilOpState stencil_state(VkCompareOp cmp, uint32_t ref,
                               uint32_t read_mask, uint32_t write_mask,
                               VkStencilOp fail, VkStencilOp zfail,
                               VkStencilOp pass) {
    VkStencilOpState s{};
    s.failOp = fail;
    s.passOp = pass;
    s.depthFailOp = zfail;
    s.compareOp = cmp;
    s.compareMask = read_mask;
    s.writeMask = write_mask;
    s.reference = ref;
    return s;
}

// ---------------------------------------------------------------- gl_FragDepth
bool case_fragdepth(Ctx& ctx) {
    Image color, depth;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1) ||
        !create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_D24_UNORM_S8_UINT,
                   VK_ATTACHMENT_LOAD_OP_CLEAR,
                   VK_ATTACHMENT_STORE_OP_STORE,
                   VK_ATTACHMENT_LOAD_OP_CLEAR,
                   VK_ATTACHMENT_STORE_OP_STORE,
                   VK_ATTACHMENT_LOAD_OP_CLEAR,
                   VK_ATTACHMENT_STORE_OP_STORE, &rp))
        return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!make_framebuffer(ctx, rp, color.view, depth.view, &fb)) return false;
    VkStencilOpState keep =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);
    VkPipeline late = VK_NULL_HANDLE, early = VK_NULL_HANDLE;
    if (!make_pipeline(ctx, rp, {VK_FORMAT_R8G8B8A8_UNORM},
                       VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_FORMAT_D24_UNORM_S8_UINT, 1, "fd_write.vert.spv",
                       "fd_write.frag.spv", true, true, true,
                       VK_COMPARE_OP_LESS, false, keep, &late) ||
        !make_pipeline(ctx, rp, {VK_FORMAT_R8G8B8A8_UNORM},
                       VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_FORMAT_D24_UNORM_S8_UINT, 1, "fd_write.vert.spv",
                       "fd_early.frag.spv", true, true, true,
                       VK_COMPARE_OP_LESS, false, keep, &early))
        return false;
    VkRect2D area{{0, 0}, {kW, kH}};
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 0.5f;
    clears[1].depthStencil.stencil = 0x5A;

    auto dump = [&](const std::string& tag) {
        write_dump("fd_" + tag + "_color.bin", read_image(ctx, color));
        write_dump("fd_" + tag + "_depth.bin", read_image(ctx, depth));
    };
    auto expect_depth = [&](const std::string& tag, uint32_t raw_lo24,
                            uint8_t stencil, int tol = 0) {
        auto d = read_image(ctx, depth);
        bool ok = d.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && ok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + i * 4, 4);
            const int delta = static_cast<int>(w & 0xFFFFFFu) -
                              static_cast<int>(raw_lo24);
            if (delta < -tol || delta > tol || (w >> 24) != stencil)
                ok = false;
        }
        EXPECT(ok, (tag + " depth/stencil exact").c_str());
    };
    auto expect_color = [&](const std::string& tag, uint32_t word) {
        auto c = read_image(ctx, color);
        bool ok = c.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && ok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + i * 4, 4);
            if (w != word) ok = false;
        }
        EXPECT(ok, (tag + " colour exact").c_str());
    };
    const uint32_t red = rgba8_word(1, 0, 0, 1);
    const uint32_t blue = rgba8_word(0, 0, 1, 1);
    const uint32_t black = rgba8_word(0, 0, 0, 1);

    // Pass A: clipped 0.9 but shader writes 0.25 (passes LESS vs 0.5).
    {
        Buffer vb{};
        auto v = fd_vertices(0.9f, 0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, rp, fb, late, vb.buffer, clears, 2, area, 6))
            return false;
        expect_color("late_override", red);
        expect_depth("late_override", depth24_from_float(0.25f), 0x5A);
        dump("late_override");
        destroy_buffer(ctx, &vb);
    }
    // Pass B: clipped 0.1 but shader writes 0.75 (fails LESS vs 0.5).
    {
        Buffer vb{};
        auto v = fd_vertices(0.1f, 0.75f, 0, 1, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, rp, fb, late, vb.buffer, clears, 2, area, 6))
            return false;
        expect_color("late_reject", black);
        expect_depth("late_reject", depth24_from_float(0.5f), 0x5A);
        dump("late_reject");
        destroy_buffer(ctx, &vb);
    }
    // Pass C: clipped 0.9 (would fail early-Z) but shader writes 0.25.
    {
        Buffer vb{};
        auto v = fd_vertices(0.9f, 0.25f, 0, 0, 1);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, rp, fb, late, vb.buffer, clears, 2, area,
                              6))
            return false;
        expect_color("late_no_earlyz", blue);
        expect_depth("late_no_earlyz", depth24_from_float(0.25f), 0x5A);
        dump("late_no_earlyz");
        destroy_buffer(ctx, &vb);
    }
    // Pass D: EarlyFragmentTests tests/writes the interpolated 0.25 and
    // ignores the shader's 0.75.
    {
        Buffer vb{};
        auto v = fd_vertices(0.25f, 0.75f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, rp, fb, early, vb.buffer, clears, 2, area,
                              6))
            return false;
        expect_color("early_ignore", red);
        expect_depth("early_ignore", depth24_from_float(0.25f), 0x5A, 1);
        dump("early_ignore");
        destroy_buffer(ctx, &vb);
    }
    // Pass E: same shader/pipeline without EarlyFragmentTests fails on 0.75.
    {
        Buffer vb{};
        auto v = fd_vertices(0.25f, 0.75f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, rp, fb, late, vb.buffer, clears, 2, area, 6))
            return false;
        expect_color("late_after_early", black);
        expect_depth("late_after_early", depth24_from_float(0.5f), 0x5A);
        dump("late_after_early");
        destroy_buffer(ctx, &vb);
    }
    // Same pass chain: first draw writes 0.25, second draw shader depth 0.5
    // fails against 0.25 despite clip depth 0.1.
    {
        Buffer vb1{}, vb2{};
        auto v1 = fd_vertices(0.9f, 0.25f, 1, 0, 0);
        auto v2 = fd_vertices(0.1f, 0.5f, 0, 1, 0);
        if (!create_buffer(ctx, v1.data(), v1.size() * sizeof(VertexFd),
                           &vb1) ||
            !create_buffer(ctx, v2.data(), v2.size() * sizeof(VertexFd),
                           &vb2))
            return false;
        bool ok = submit(ctx, [&](VkCommandBuffer cb) {
            VkRenderPassBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            bi.renderPass = rp;
            bi.framebuffer = fb;
            bi.renderArea = area;
            bi.clearValueCount = 2;
            bi.pClearValues = clears;
            vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, late);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb1.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdBindVertexBuffers(cb, 0, 1, &vb2.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRenderPass(cb);
        });
        if (!ok) return false;
        expect_color("late_compare", red);
        expect_depth("late_compare", depth24_from_float(0.25f), 0x5A);
        dump("late_compare");
        destroy_buffer(ctx, &vb1);
        destroy_buffer(ctx, &vb2);
    }
    // 4x MSAA late gl_FragDepth: every sample takes the shader depth.
    {
        Image mcolor, mdepth;
        if (!create_image(ctx, &mcolor, VK_FORMAT_R8G8B8A8_UNORM, 4) ||
            !create_image(ctx, &mdepth, VK_FORMAT_D24_UNORM_S8_UINT, 4))
            return false;
        VkRenderPass mrp = VK_NULL_HANDLE;
        VkFramebuffer mfb = VK_NULL_HANDLE;
        VkPipeline mpipe = VK_NULL_HANDLE;
        VkAttachmentDescription mat[2]{};
        mat[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        mat[0].samples = VK_SAMPLE_COUNT_4_BIT;
        mat[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        mat[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        mat[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        mat[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        mat[1].format = VK_FORMAT_D24_UNORM_S8_UINT;
        mat[1].samples = VK_SAMPLE_COUNT_4_BIT;
        mat[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        mat[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference mref[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription msub{};
        msub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        msub.colorAttachmentCount = 1;
        msub.pColorAttachments = &mref[0];
        msub.pDepthStencilAttachment = &mref[1];
        VkRenderPassCreateInfo mrpi{};
        mrpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        mrpi.attachmentCount = 2;
        mrpi.pAttachments = mat;
        mrpi.subpassCount = 1;
        mrpi.pSubpasses = &msub;
        if (vkCreateRenderPass(ctx.device, &mrpi, nullptr, &mrp) != VK_SUCCESS)
            return false;
        if (!make_framebuffer(ctx, mrp, mcolor.view, mdepth.view, &mfb))
            return false;
        if (!make_pipeline(ctx, mrp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D24_UNORM_S8_UINT, 4,
                           "fd_write.vert.spv", "fd_write.frag.spv", true,
                           true, true, VK_COMPARE_OP_LESS, false, keep, &mpipe))
            return false;
        Buffer vb{};
        auto v = fd_vertices(0.9f, 0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd), &vb) ||
            !render_pass_draw(ctx, mrp, mfb, mpipe, vb.buffer, clears, 2, area,
                              6))
            return false;
        auto c = read_image(ctx, mcolor);
        auto d = read_image(ctx, mdepth);
        bool cok = true, dok = true;
        for (uint32_t i = 0; i < kW * kH * 4; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + i * 4, 4);
            if (w != red) cok = false;
        }
        for (uint32_t i = 0; i < kW * kH * 4; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + i * 4, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.25f) ||
                (w >> 24) != 0x5A)
                dok = false;
        }
        EXPECT(cok, "4x MSAA gl_FragDepth colour exact");
        EXPECT(dok, "4x MSAA gl_FragDepth sample depth exact");
        write_dump("fd_msaa_color.bin", c);
        write_dump("fd_msaa_depth.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, mpipe, nullptr);
        vkDestroyFramebuffer(ctx.device, mfb, nullptr);
        vkDestroyRenderPass(ctx.device, mrp, nullptr);
        destroy_image(ctx, &mcolor);
        destroy_image(ctx, &mdepth);
    }
    vkDestroyPipeline(ctx.device, late, nullptr);
    vkDestroyPipeline(ctx.device, early, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &color);
    destroy_image(ctx, &depth);
    return true;
}

// -------------------------------------- zero-colour dynamic depth rendering
bool case_zero_color_dynamic(Ctx& ctx) {
    VkStencilOpState keep =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);
    // D32_SFLOAT depth-only dynamic rendering with 0 colour attachments.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, 1)) return false;
        std::vector<VkFormat> no_colors;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, VK_NULL_HANDLE, no_colors,
                           VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1,
                           "depth_tri.vert.spv", "depth_tri.frag.spv", false,
                           true, true, VK_COMPARE_OP_LESS, false, keep, &pipe))
            return false;
        Buffer vb{};
        auto v = depth_vertices(0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb))
            return false;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 0.5f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 0;
        ri.pColorAttachments = nullptr;
        ri.pDepthAttachment = &da;
        bool ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto d = read_image(ctx, depth);
        bool exact = d.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && exact; ++i) {
            float f = 0.0f;
            std::memcpy(&f, d.data() + i * 4, 4);
            uint32_t q = static_cast<uint32_t>(
                std::floor(static_cast<double>(f) * 16777215.0 + 0.5));
            const int delta = static_cast<int>(q) -
                              static_cast<int>(depth24_from_float(0.25f));
            if (delta < -1 || delta > 1) exact = false;
        }
        EXPECT(exact, "zero-colour dynamic D32 clear+draw depth exact");
        write_dump("zd_dyn_d32_depth.bin", d);
        // LOAD + failing depth draw: seed 0.25, draw clip 0.75 LESS -> fail.
        std::vector<uint32_t> seed(kW * kH);
        uint32_t q = depth24_from_float(0.25f);
        float seeded = depth_from_24(q);
        for (uint32_t i = 0; i < kW * kH; ++i) {
            std::memcpy(&seed[i], &seeded, 4);
        }
        if (!fill_words(ctx, depth, seed)) return false;
        const auto seed_bytes = read_image(ctx, depth);
        auto vfail = depth_vertices(0.75f, 0, 1, 0);
        destroy_buffer(ctx, &vb);
        if (!create_buffer(ctx, vfail.data(), vfail.size() * sizeof(Vertex3),
                           &vb))
            return false;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto loaded = read_image(ctx, depth);
        bool preserved = loaded == seed_bytes;
        EXPECT(preserved, "zero-colour dynamic LOAD failing draw preserves depth");
        write_dump("zd_dyn_d32_load.bin", loaded);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        // Zero-colour dynamic pass with gl_FragDepth late override.
        VkPipeline fdpipe = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, VK_NULL_HANDLE, no_colors,
                           VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1,
                           "fd_write.vert.spv", "fd_write.frag.spv", true,
                           true, true, VK_COMPARE_OP_LESS, false, keep,
                           &fdpipe))
            return false;
        auto fdv = fd_vertices(0.9f, 0.25f, 1, 0, 0);
        if (!create_buffer(ctx, fdv.data(), fdv.size() * sizeof(VertexFd),
                           &vb))
            return false;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.clearValue.depthStencil.depth = 0.5f;
        ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, fdpipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto fdd = read_image(ctx, depth);
        bool fdok = fdd.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && fdok; ++i) {
            float f = 0.0f;
            std::memcpy(&f, fdd.data() + i * 4, 4);
            uint32_t q = static_cast<uint32_t>(
                std::floor(static_cast<double>(f) * 16777215.0 + 0.5));
            if (q != depth24_from_float(0.25f)) fdok = false;
        }
        EXPECT(fdok, "zero-colour dynamic gl_FragDepth depth exact");
        write_dump("zd_dyn_fragdepth_depth.bin", fdd);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, fdpipe, nullptr);
        destroy_image(ctx, &depth);
    }
    // Combined D24S8 zero-colour dynamic depth-only pass preserves stencil.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1))
            return false;
        std::vector<uint32_t> seed(kW * kH);
        for (uint32_t i = 0; i < kW * kH; ++i)
            seed[i] = (depth24_from_float(0.5f) & 0xFFFFFFu) | (0x5Au << 24);
        if (!fill_words(ctx, depth, seed)) return false;
        VkPipeline pipe = VK_NULL_HANDLE;
        std::vector<VkFormat> no_colors;
        if (!make_pipeline(ctx, VK_NULL_HANDLE, no_colors,
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D24_UNORM_S8_UINT, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_LESS, false, keep, &pipe))
            return false;
        Buffer vb{};
        auto v = depth_vertices(0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb))
            return false;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 0.5f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 0;
        ri.pDepthAttachment = &da;
        bool ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto d = read_image(ctx, depth);
        bool exact = d.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && exact; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + i * 4, 4);
            const int delta = static_cast<int>(w & 0xFFFFFFu) -
                              static_cast<int>(depth24_from_float(0.25f));
            if (delta < -1 || delta > 1 || (w >> 24) != 0x5A)
                exact = false;
        }
        EXPECT(exact, "zero-colour dynamic D24S8 preserves stencil");
        write_dump("zd_dyn_d24s8_depth.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx, &depth);
    }
    // Zero attachments is rejected loudly; no attachment is cleared.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, 1)) return false;
        std::vector<uint32_t> seed_words(kW * kH, 0x3f000000u);  // 0.5f
        if (!fill_words(ctx, depth, seed_words)) return false;
        const auto seed_bytes = read_image(ctx, depth);
        VkRenderingInfo bad{};
        bad.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        bad.renderArea = {{0, 0}, {kW, kH}};
        bad.layerCount = 1;
        bad.colorAttachmentCount = 0;
        bool ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &bad);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto after = read_image(ctx, depth);
        EXPECT(after == seed_bytes,
               "zero-attachment dynamic begin rejected without side effects");
        // Five colour attachments is rejected as well; verify a valid clear
        // still works afterwards.
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 0.25f;
        VkRenderingInfo good{};
        good.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        good.renderArea = {{0, 0}, {kW, kH}};
        good.layerCount = 1;
        good.colorAttachmentCount = 0;
        good.pDepthAttachment = &da;
        ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &good);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto cleared = read_image(ctx, depth);
        bool qok = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            float f = 0.0f;
            std::memcpy(&f, cleared.data() + i * 4, 4);
            uint32_t q = static_cast<uint32_t>(
                std::floor(static_cast<double>(f) * 16777215.0 + 0.5));
            if (q != depth24_from_float(0.25f)) qok = false;
        }
        EXPECT(qok, "zero-colour dynamic clear works after rejected begin");
        destroy_image(ctx, &depth);
    }
    return true;
}

// -------------------------- depth-only render-pass attachments and aspect clears
bool case_depth_only_renderpass(Ctx& ctx) {
    VkStencilOpState keep =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);
    // D32 depth-only zero-colour render pass CLEAR/STORE + draw.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, 1)) return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, depth.view, &fb) ||
            !make_pipeline(ctx, rp, {}, VK_FORMAT_D32_SFLOAT,
                           VK_FORMAT_UNDEFINED, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_LESS, false, keep, &pipe))
            return false;
        VkClearValue cv{};
        cv.depthStencil.depth = 0.5f;
        Buffer vb{};
        auto v = depth_vertices(0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, &cv, 1,
                              {{0, 0}, {kW, kH}}, 6))
            return false;
        auto d = read_image(ctx, depth);
        bool exact = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            float f = 0.0f;
            std::memcpy(&f, d.data() + i * 4, 4);
            uint32_t q = static_cast<uint32_t>(
                std::floor(static_cast<double>(f) * 16777215.0 + 0.5));
            const int delta = static_cast<int>(q) -
                              static_cast<int>(depth24_from_float(0.25f));
            if (delta < -1 || delta > 1) exact = false;
        }
        EXPECT(exact, "depth-only render-pass D32 clear+draw exact");
        write_dump("rp_depth_d32_clear.bin", d);
        // LOAD + failing draw must preserve seeded depth values.
        std::vector<uint8_t> seed(depth.bytes);
        for (uint32_t i = 0; i < kW * kH; ++i) {
            float f = depth_from_24(depth24_from_float(0.25f));
            std::memcpy(seed.data() + i * 4, &f, 4);
        }
        if (!write_image(ctx, depth, seed)) return false;
        const auto load_seed = read_image(ctx, depth);
        VkRenderPass lrp = VK_NULL_HANDLE;
        VkFramebuffer lfb = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_LOAD,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE, &lrp) ||
            !make_framebuffer(ctx, lrp, VK_NULL_HANDLE, depth.view, &lfb))
            return false;
        destroy_buffer(ctx, &vb);
        auto vf = depth_vertices(0.75f, 0, 1, 0);
        if (!create_buffer(ctx, vf.data(), vf.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, lrp, lfb, pipe, vb.buffer, nullptr, 0,
                              {{0, 0}, {kW, kH}}, 6))
            return false;
        auto loaded = read_image(ctx, depth);
        bool preserve = loaded == load_seed;
        EXPECT(preserve, "depth-only render-pass LOAD/failing draw preserves depth");
        write_dump("rp_depth_d32_load.bin", loaded);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyFramebuffer(ctx.device, lfb, nullptr);
        vkDestroyRenderPass(ctx.device, lrp, nullptr);
        destroy_image(ctx, &depth);
    }
    // X8_D24 depth-only render pass preserves the padding byte across clear
    // and draw.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_X8_D24_UNORM_PACK32, 1))
            return false;
        std::vector<uint32_t> seed(kW * kH);
        for (uint32_t i = 0; i < kW * kH; ++i)
            seed[i] = (depth24_from_float(0.5f) & 0xFFFFFFu) | 0xAB000000u;
        if (!fill_words(ctx, depth, seed)) return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED,
                       VK_FORMAT_X8_D24_UNORM_PACK32,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, depth.view, &fb) ||
            !make_pipeline(ctx, rp, {}, VK_FORMAT_X8_D24_UNORM_PACK32,
                           VK_FORMAT_UNDEFINED, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_LESS, false, keep, &pipe))
            return false;
        VkClearValue cv{};
        cv.depthStencil.depth = 0.5f;
        Buffer vb{};
        auto v = depth_vertices(0.25f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, &cv, 1,
                              {{0, 0}, {kW, kH}}, 6))
            return false;
        auto d = read_image(ctx, depth);
        bool exact = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + i * 4, 4);
            const int delta = static_cast<int>(w & 0xFFFFFFu) -
                              static_cast<int>(depth24_from_float(0.25f));
            if (delta < -1 || delta > 1 || (w >> 24) != 0xAB)
                exact = false;
        }
        EXPECT(exact, "X8_D24 depth-only clear+draw preserves padding byte");
        write_dump("rp_x8_depth.bin", d);
        // vkCmdClearDepthStencilImage depth aspect preserves X8 padding and
        // writes the quantised 24-bit depth.
        if (!submit(ctx, [&](VkCommandBuffer cb) {
                VkClearDepthStencilValue c{};
                c.depth = 0.75f;
                VkImageSubresourceRange rr{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0,
                                           1};
                vkCmdClearDepthStencilImage(
                    cb, depth.image,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, &c, 1,
                    &rr);
            }))
            return false;
        auto xc = read_image(ctx, depth);
        bool xok = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, xc.data() + i * 4, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.75f) ||
                (w >> 24) != 0xAB)
                xok = false;
        }
        EXPECT(xok, "X8 vkCmdClearDepthStencilImage preserves padding");
        write_dump("x8_clear_image.bin", xc);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &depth);
    }
    // D24S8 aspect-selective clear/load/store in zero-colour passes.
    {
        Image depth;
        if (!create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1))
            return false;
        VkRenderPass rp = VK_NULL_HANDLE, rp2 = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE, fb2 = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED,
                       VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_LOAD,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, depth.view, &fb) ||
            !create_rp(ctx, VK_FORMAT_UNDEFINED,
                       VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_LOAD,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp2) ||
            !make_framebuffer(ctx, rp2, VK_NULL_HANDLE, depth.view, &fb2))
            return false;
        std::vector<uint32_t> seed(kW * kH);
        for (uint32_t i = 0; i < kW * kH; ++i)
            seed[i] = (depth24_from_float(0.2f) & 0xFFFFFFu) | (0x5Au << 24);
        if (!fill_words(ctx, depth, seed)) return false;
        VkClearValue cv{};
        cv.depthStencil.depth = 0.5f;
        cv.depthStencil.stencil = 0x33;
        if (!render_pass_draw(ctx, rp, fb, VK_NULL_HANDLE, VK_NULL_HANDLE, &cv,
                              1, {{0, 0}, {kW, kH}}, 0))
            return false;
        auto after1 = read_image(ctx, depth);
        bool ok1 = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, after1.data() + i * 4, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.5f) ||
                (w >> 24) != 0x5A)
                ok1 = false;
        }
        EXPECT(ok1, "zero-colour D24S8 depth-only clear preserves stencil");
        write_dump("rp_d24s8_depth_clear.bin", after1);
        if (!render_pass_draw(ctx, rp2, fb2, VK_NULL_HANDLE, VK_NULL_HANDLE,
                              &cv, 1, {{0, 0}, {kW, kH}}, 0))
            return false;
        auto after2 = read_image(ctx, depth);
        bool ok2 = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, after2.data() + i * 4, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.5f) ||
                (w >> 24) != 0x33)
                ok2 = false;
        }
        EXPECT(ok2, "zero-colour D24S8 stencil-only clear preserves depth");
        write_dump("rp_d24s8_stencil_clear.bin", after2);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyFramebuffer(ctx.device, fb2, nullptr);
        vkDestroyRenderPass(ctx.device, rp2, nullptr);
        destroy_image(ctx, &depth);
    }
    return true;
}

// ------------------------------------------ stencil-only S8 render-pass/dynamic
bool case_stencil_only(Ctx& ctx) {
    Image s8;
    if (!create_image(ctx, &s8, VK_FORMAT_S8_UINT, 1)) return false;
    VkStencilOpState replace =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0xA5, 0xFF, 0xFF,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_REPLACE);
    // Render-pass zero-colour stencil-only CLEAR with no draw.
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, s8.view, &fb))
            return false;
        VkClearValue cv{};
        cv.depthStencil.stencil = 0x66;
        if (!render_pass_draw(ctx, rp, fb, VK_NULL_HANDLE, VK_NULL_HANDLE, &cv,
                              1, {{0, 0}, {kW, kH}}, 0))
            return false;
        auto got = read_image(ctx, s8);
        bool ok = got.size() == kW * kH;
        for (uint8_t b : got)
            if (b != 0x66) ok = false;
        EXPECT(ok, "S8 render-pass zero-colour stencil clear exact");
        write_dump("s8_rp_clear.bin", got);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    // S8 render-pass stencil draw LOAD/STORE (REPLACE 0xA5).
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_LOAD,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, s8.view, &fb) ||
            !make_pipeline(ctx, rp, {}, VK_FORMAT_S8_UINT,
                           VK_FORMAT_S8_UINT, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, replace, &pipe))
            return false;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, nullptr, 0,
                              {{0, 0}, {kW, kH}}, 6))
            return false;
        auto got = read_image(ctx, s8);
        bool ok = got.size() == kW * kH;
        for (uint8_t b : got)
            if (b != 0xA5) ok = false;
        EXPECT(ok, "S8 render-pass stencil REPLACE draw exact");
        write_dump("s8_rp_draw.bin", got);
        // Clear via vkCmdClearDepthStencilImage stencil aspect only.
        if (!submit(ctx, [&](VkCommandBuffer cb) {
                VkClearDepthStencilValue c{};
                c.stencil = 0x33;
                VkImageSubresourceRange rr{VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1,
                                           0, 1};
                vkCmdClearDepthStencilImage(
                    cb, s8.image,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, &c, 1,
                    &rr);
            }))
            return false;
        auto cleared = read_image(ctx, s8);
        bool cok = cleared.size() == kW * kH;
        for (uint8_t b : cleared)
            if (b != 0x33) cok = false;
        EXPECT(cok, "S8 vkCmdClearDepthStencilImage stencil clear exact");
        write_dump("s8_clear_image.bin", cleared);
        // Compare-fail pipeline leaves the stencil unchanged.
        VkStencilOpState keepfail =
            stencil_state(VK_COMPARE_OP_EQUAL, 0x11, 0xFF, 0xFF,
                          VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_REPLACE);
        destroy_buffer(ctx, &vb);
        std::vector<uint8_t> seed(kW * kH, 0x33);
        if (!write_image(ctx, s8, seed)) return false;
        VkPipeline failpipe = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, rp, {}, VK_FORMAT_S8_UINT,
                           VK_FORMAT_S8_UINT, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, keepfail, &failpipe))
            return false;
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, failpipe, vb.buffer, nullptr, 0,
                              {{0, 0}, {kW, kH}}, 6))
            return false;
        auto preserved = read_image(ctx, s8);
        EXPECT(preserved == seed, "S8 stencil compare-fail preserves stencil");
        write_dump("s8_rp_compare_fail.bin", preserved);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, failpipe, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    // S8 dynamic-rendering stencil-only clear/draw with zero colours.
    {
        VkPipeline pipe = VK_NULL_HANDLE;
        std::vector<VkFormat> no_colors;
        if (!make_pipeline(ctx, VK_NULL_HANDLE, no_colors,
                           VK_FORMAT_UNDEFINED, VK_FORMAT_S8_UINT, 1,
                           "depth_tri.vert.spv", "depth_tri.frag.spv", false,
                           false, false, VK_COMPARE_OP_ALWAYS, true, replace,
                           &pipe))
            return false;
        VkRenderingAttachmentInfo sa{};
        sa.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        sa.imageView = s8.view;
        sa.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sa.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        sa.clearValue.depthStencil.stencil = 0x44;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 0;
        ri.pDepthAttachment = nullptr;
        ri.pStencilAttachment = &sa;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb))
            return false;
        bool ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto got = read_image(ctx, s8);
        bool exact = got.size() == kW * kH;
        for (uint8_t b : got)
            if (b != 0xA5) exact = false;
        EXPECT(exact, "S8 dynamic zero-colour stencil clear+draw exact");
        write_dump("s8_dyn_draw.bin", got);
        // Clear-only dynamic S8 pass.
        sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sa.clearValue.depthStencil.stencil = 0x22;
        ok = submit(ctx, [&](VkCommandBuffer cb) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdEndRendering(cb);
        });
        if (!ok) return false;
        auto cleared = read_image(ctx, s8);
        bool cok = cleared.size() == kW * kH;
        for (uint8_t b : cleared)
            if (b != 0x22) cok = false;
        EXPECT(cok, "S8 dynamic zero-colour stencil clear exact");
        write_dump("s8_dyn_clear.bin", cleared);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
    }
    // Combined D24S8 dynamic zero-colour stencil-only clear preserves depth.
    {
        Image ds;
        if (!create_image(ctx, &ds, VK_FORMAT_D24_UNORM_S8_UINT, 1))
            return false;
        std::vector<uint32_t> seed(kW * kH);
        for (uint32_t i = 0; i < kW * kH; ++i)
            seed[i] = (depth24_from_float(0.2f) & 0xFFFFFFu) | (0x5Au << 24);
        if (!fill_words(ctx, ds, seed)) return false;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = ds.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo sa = da;
        sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        sa.clearValue.depthStencil.stencil = 0x66;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 0;
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        if (!submit(ctx, [&](VkCommandBuffer cb) {
                vkCmdBeginRendering(cb, &ri);
                vkCmdEndRendering(cb);
            }))
            return false;
        auto got = read_image(ctx, ds);
        bool ok = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, got.data() + i * 4, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.2f) ||
                (w >> 24) != 0x66)
                ok = false;
        }
        EXPECT(ok, "dynamic zero-colour D24S8 stencil-only clear preserves depth");
        write_dump("ds_dyn_stencil_clear.bin", got);
        destroy_image(ctx, &ds);
    }
    destroy_image(ctx, &s8);
    return true;
}


// SPV_EXT_shader_stencil_export: FragStencilRefEXT writes replace the
// stencil reference used by late-Z stencil test/ops on D24S8, D32S8 and S8.
bool case_stencil_export(Ctx& ctx) {
    using aurora_spirv13_test::StencilExportOptions;
    using aurora_spirv13_test::stencil_export_module;
    const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
    const VkRect2D area{{0, 0}, {kW, kH}};
    const uint32_t red = rgba8_word(1, 0, 0, 1);

    // D24S8 late-Z stencil compare/op using the shader-exported reference:
    // exported 0xA5 passes EQUAL against 0xA5 and INCR_SAT -> 0xA6; the
    // pipeline reference 0x11 would fail, apply failOp REPLACE (0x11) and
    // skip the colour write, so colour+stencil distinguish the two.
    {
        Image color, depth;
        if (!create_image(ctx, &color, cfmt, 1) ||
            !create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1))
            return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, cfmt, VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, color.view, depth.view, &fb))
            return false;
        StencilExportOptions opt;
        opt.ref_value = 0xA5u;
        const std::vector<uint8_t> fs = stencil_export_module(opt);
        VkStencilOpState st =
            stencil_state(VK_COMPARE_OP_EQUAL, 0x11, 0xFF, 0xFF,
                          VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_INCREMENT_AND_CLAMP);
        if (!make_pipeline(ctx, rp, {cfmt}, VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D24_UNORM_S8_UINT, 1,
                           "depth_tri.vert.spv", "", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, st, &pipe, &fs))
            return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 0.25f;
        clears[1].depthStencil.stencil = 0xA5u;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, clears, 2, area,
                              6))
            return false;
        auto c = read_image(ctx, color);
        auto d = read_image(ctx, depth);
        bool cok = c.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && cok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + 4 * i, 4);
            if (w != red) cok = false;
        }
        bool dok = d.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && dok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + 4 * i, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.25f) ||
                (w >> 24) != 0xA6u)
                dok = false;
        }
        EXPECT(cok, "stencil export D24S8 compare/pass colour exact");
        EXPECT(dok, "stencil export D24S8 exported ref test/INCR_SAT exact");
        write_dump("se_color_d24s8.bin", c);
        write_dump("se_depth_d24s8.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        // Write-mask case: exported 0x5A, REPLACE under writeMask 0x0F over
        // old 0xA0 -> 0xAA, and colour green proves the test passed.
        opt.ref_value = 0x5Au;
        const std::vector<uint8_t> fs2 = stencil_export_module(opt);
        st = stencil_state(VK_COMPARE_OP_ALWAYS, 0x00, 0xFF, 0x0F,
                           VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                           VK_STENCIL_OP_REPLACE);
        VkPipeline pipe2 = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, rp, {cfmt}, VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D24_UNORM_S8_UINT, 1,
                           "depth_tri.vert.spv", "", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, st, &pipe2, &fs2))
            return false;
        clears[1].depthStencil.stencil = 0xA0u;
        v = depth_vertices(0.75f, 0, 1, 0);
        destroy_buffer(ctx, &vb);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe2, vb.buffer, clears, 2, area,
                              6))
            return false;
        c = read_image(ctx, color);
        d = read_image(ctx, depth);
        cok = c.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && cok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + 4 * i, 4);
            if (w != red) cok = false;
        }
        dok = d.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && dok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + 4 * i, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.25f) ||
                (w >> 24) != 0xAAu)
                dok = false;
        }
        EXPECT(cok, "stencil export write-mask colour exact");
        EXPECT(dok, "stencil export write-mask merged stencil exact");
        write_dump("se_color_write_mask.bin", c);
        write_dump("se_depth_write_mask.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe2, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &color);
        destroy_image(ctx, &depth);
    }

    // D32_SFLOAT_S8_UINT: separate stencil scratch path with exported 0x3C.
    {
        Image color, depth;
        if (!create_image(ctx, &color, cfmt, 1) ||
            !create_image(ctx, &depth, VK_FORMAT_D32_SFLOAT_S8_UINT, 1))
            return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, cfmt, VK_FORMAT_D32_SFLOAT_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, color.view, depth.view, &fb))
            return false;
        StencilExportOptions opt;
        opt.ref_value = 0x3Cu;
        const std::vector<uint8_t> fs = stencil_export_module(opt);
        VkStencilOpState st =
            stencil_state(VK_COMPARE_OP_EQUAL, 0x00, 0xFF, 0xFF,
                          VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_INCREMENT_AND_WRAP);
        if (!make_pipeline(ctx, rp, {cfmt},
                           VK_FORMAT_D32_SFLOAT_S8_UINT,
                           VK_FORMAT_D32_SFLOAT_S8_UINT, 1,
                           "depth_tri.vert.spv", "", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, st, &pipe, &fs))
            return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 0.5f;
        clears[1].depthStencil.stencil = 0x3Cu;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 1, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, clears, 2, area,
                              6))
            return false;
        auto c = read_image(ctx, color);
        auto d = read_image(ctx, depth);
        bool cok = c.size() == kW * kH * 4;
        for (uint32_t i = 0; i < kW * kH && cok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + 4 * i, 4);
            if (w != red) cok = false;
        }
        bool dok = d.size() == kW * kH * 8;
        for (uint32_t i = 0; i < kW * kH && dok; ++i) {
            float f = 0.0f;
            std::memcpy(&f, d.data() + 8 * i, 4);
            const int delta =
                static_cast<int>(std::floor(
                    static_cast<double>(f) * 16777215.0 + 0.5)) -
                static_cast<int>(depth24_from_float(0.5f));
            if (delta < -1 || delta > 1 || d[8 * i + 4] != 0x3Du) dok = false;
        }
        EXPECT(cok, "stencil export D32S8 colour exact");
        EXPECT(dok, "stencil export D32S8 separate stencil INCR_WRAP exact");
        write_dump("se_color_d32s8.bin", c);
        write_dump("se_depth_d32s8.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &color);
        destroy_image(ctx, &depth);
    }

    // S8_UINT stencil-only zero-colour pass with exported 0x77 -> DECR_SAT.
    {
        Image s8;
        if (!create_image(ctx, &s8, VK_FORMAT_S8_UINT, 1)) return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, VK_NULL_HANDLE, s8.view, &fb))
            return false;
        StencilExportOptions opt;
        opt.ref_value = 0x77u;
        opt.with_color = false;
        const std::vector<uint8_t> fs = stencil_export_module(opt);
        VkStencilOpState st =
            stencil_state(VK_COMPARE_OP_EQUAL, 0x00, 0xFF, 0xFF,
                          VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_DECREMENT_AND_CLAMP);
        if (!make_pipeline(ctx, rp, {}, VK_FORMAT_UNDEFINED,
                           VK_FORMAT_S8_UINT, 1, "depth_tri.vert.spv", "",
                           false, false, false, VK_COMPARE_OP_ALWAYS, true,
                           st, &pipe, &fs))
            return false;
        VkClearValue cv{};
        cv.depthStencil.stencil = 0x77u;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, &cv, 1, area, 6))
            return false;
        auto got = read_image(ctx, s8);
        bool ok = got.size() == kW * kH;
        for (uint8_t b : got)
            if (b != 0x76u) ok = false;
        EXPECT(ok, "stencil export S8_UINT exported ref DECR_SAT exact");
        write_dump("se_s8_stencil.bin", got);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &s8);
    }

    // 4x MSAA D24S8: the exported reference applies to every covered sample.
    {
        Image mcolor, mdepth;
        if (!create_image(ctx, &mcolor, cfmt, 4) ||
            !create_image(ctx, &mdepth, VK_FORMAT_D24_UNORM_S8_UINT, 4))
            return false;
        VkAttachmentDescription mat[2]{};
        mat[0].format = cfmt;
        mat[0].samples = VK_SAMPLE_COUNT_4_BIT;
        mat[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        mat[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        mat[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        mat[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        mat[1].format = VK_FORMAT_D24_UNORM_S8_UINT;
        mat[1].samples = VK_SAMPLE_COUNT_4_BIT;
        mat[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mat[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        mat[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        mat[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference mref[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription msub{};
        msub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        msub.colorAttachmentCount = 1;
        msub.pColorAttachments = &mref[0];
        msub.pDepthStencilAttachment = &mref[1];
        VkRenderPassCreateInfo mrpi{};
        mrpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        mrpi.attachmentCount = 2;
        mrpi.pAttachments = mat;
        mrpi.subpassCount = 1;
        mrpi.pSubpasses = &msub;
        VkRenderPass mrp = VK_NULL_HANDLE;
        VkFramebuffer mfb = VK_NULL_HANDLE;
        VkPipeline mpipe = VK_NULL_HANDLE;
        if (vkCreateRenderPass(ctx.device, &mrpi, nullptr, &mrp) !=
                VK_SUCCESS ||
            !make_framebuffer(ctx, mrp, mcolor.view, mdepth.view, &mfb))
            return false;
        StencilExportOptions opt;
        opt.ref_value = 0x22u;
        const std::vector<uint8_t> fs = stencil_export_module(opt);
        VkStencilOpState st =
            stencil_state(VK_COMPARE_OP_EQUAL, 0x00, 0xFF, 0xFF,
                          VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_INCREMENT_AND_CLAMP);
        if (!make_pipeline(ctx, mrp, {cfmt},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_D24_UNORM_S8_UINT, 4,
                           "depth_tri.vert.spv", "", false, false, false,
                           VK_COMPARE_OP_ALWAYS, true, st, &mpipe, &fs))
            return false;
        VkClearValue mclears[2]{};
        mclears[0].color.float32[3] = 1.0f;
        mclears[1].depthStencil.depth = 0.5f;
        mclears[1].depthStencil.stencil = 0x22u;
        Buffer vb{};
        auto v = depth_vertices(0.5f, 1, 0, 0);
        if (!create_buffer(ctx, v.data(), v.size() * sizeof(Vertex3), &vb) ||
            !render_pass_draw(ctx, mrp, mfb, mpipe, vb.buffer, mclears, 2,
                              area, 6))
            return false;
        auto c = read_image(ctx, mcolor);
        auto d = read_image(ctx, mdepth);
        bool cok = c.size() == kW * kH * 4 * 4;
        for (uint32_t i = 0; i < kW * kH * 4 && cok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, c.data() + 4 * i, 4);
            if (w != red) cok = false;
        }
        bool dok = d.size() == kW * kH * 4 * 4;
        for (uint32_t i = 0; i < kW * kH * 4 && dok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, d.data() + 4 * i, 4);
            if ((w & 0xFFFFFFu) != depth24_from_float(0.5f) ||
                (w >> 24) != 0x23u)
                dok = false;
        }
        EXPECT(cok, "stencil export 4x MSAA colour exact");
        EXPECT(dok, "stencil export 4x MSAA per-sample stencil exact");
        write_dump("se_color_msaa.bin", c);
        write_dump("se_depth_msaa.bin", d);
        destroy_buffer(ctx, &vb);
        vkDestroyPipeline(ctx.device, mpipe, nullptr);
        vkDestroyFramebuffer(ctx.device, mfb, nullptr);
        vkDestroyRenderPass(ctx.device, mrp, nullptr);
        destroy_image(ctx, &mcolor);
        destroy_image(ctx, &mdepth);
    }
    return true;
}

// VK_EXT_depth_clamp_zero_one enabled: out-of-range FragDepth is clamped to
// [0,1] for all bounded depth formats, and depthClampEnable's viewport clamp
// is composed before the [0,1] clamp.
bool case_depth_clamp_zero_one() {
    Ctx ctx;
    if (!ctx.init(true)) return false;
    const VkFormat formats[] = {VK_FORMAT_D16_UNORM,
                                VK_FORMAT_D24_UNORM_S8_UINT,
                                VK_FORMAT_X8_D24_UNORM_PACK32,
                                VK_FORMAT_D32_SFLOAT,
                                VK_FORMAT_D32_SFLOAT_S8_UINT};
    const char* tags[] = {"d16", "d24s8", "x8_d24", "d32", "d32s8"};
    VkStencilOpState keep =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);
    const uint32_t red = rgba8_word(1, 0, 0, 1);
    const uint32_t blue = rgba8_word(0, 0, 1, 1);
    bool ok = true;
    for (size_t fi = 0; fi < sizeof(formats) / sizeof(formats[0]); ++fi) {
        const VkFormat fmt = formats[fi];
        const char* tag = tags[fi];
        Image color{}, depth{};
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1) ||
            !create_image(ctx, &depth, fmt, 1) ||
            !create_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM, fmt,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, color.view, depth.view, &fb) ||
            !make_pipeline(ctx, rp, {VK_FORMAT_R8G8B8A8_UNORM}, fmt,
                           format_has_stencil(fmt) ? fmt
                                                   : VK_FORMAT_UNDEFINED,
                           1, "fd_write.vert.spv", "fd_write.frag.spv", true,
                           true, true, VK_COMPARE_OP_ALWAYS, false, keep,
                           &pipe)) {
            if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
            if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
            if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
            destroy_image(ctx, &color);
            destroy_image(ctx, &depth);
            ok = false;
            break;
        }
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 0.5f;
        clears[1].depthStencil.stencil = 0x5A;
        const float values[2] = {1.5f, -0.5f};
        const float expects[2] = {1.0f, 0.0f};
        const char* signs[2] = {"p", "n"};
        const uint32_t colors[2] = {red, blue};
        for (int vi = 0; vi < 2 && ok; ++vi) {
            Buffer vb{};
            auto v = fd_vertices(0.25f, values[vi], vi ? 0.0f : 1.0f,
                                 0.0f, vi ? 1.0f : 0.0f);
            if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd),
                               &vb) ||
                !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, clears, 2,
                                  {{0, 0}, {kW, kH}}, 6)) {
                ok = false;
                destroy_buffer(ctx, &vb);
                break;
            }
            auto cbytes = read_image(ctx, color);
            auto dbytes = read_image(ctx, depth);
            bool cok = cbytes.size() == static_cast<size_t>(kW) * kH * 4;
            for (size_t i = 0; i < kW * kH && cok; ++i) {
                uint32_t w = 0;
                std::memcpy(&w, cbytes.data() + i * 4, 4);
                if (w != colors[vi]) cok = false;
            }
            bool dok = false;
            if (fmt == VK_FORMAT_D16_UNORM) {
                dok = dbytes.size() == static_cast<size_t>(kW) * kH * 2;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    uint16_t q = 0;
                    std::memcpy(&q, dbytes.data() + i * 2, 2);
                    if (q != (vi ? 0u : 0xFFFFu)) dok = false;
                }
            } else if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                dok = dbytes.size() == static_cast<size_t>(kW) * kH * 4;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    uint32_t q = 0;
                    std::memcpy(&q, dbytes.data() + i * 4, 4);
                    if ((q & 0xFFFFFFu) != (vi ? 0u : 0xFFFFFFu) ||
                        (q >> 24) != 0x5A)
                        dok = false;
                }
            } else if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32) {
                dok = dbytes.size() == static_cast<size_t>(kW) * kH * 4;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    uint32_t q = 0;
                    std::memcpy(&q, dbytes.data() + i * 4, 4);
                    if ((q & 0xFFFFFFu) != (vi ? 0u : 0xFFFFFFu))
                        dok = false;
                }
            } else if (fmt == VK_FORMAT_D32_SFLOAT) {
                dok = dbytes.size() == static_cast<size_t>(kW) * kH * 4;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    float f = 0.0f;
                    std::memcpy(&f, dbytes.data() + i * 4, 4);
                    if (f != expects[vi]) dok = false;
                }
            } else {
                dok = dbytes.size() == static_cast<size_t>(kW) * kH * 8;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    float f = 0.0f;
                    std::memcpy(&f, dbytes.data() + i * 8, 4);
                    if (f != expects[vi] || dbytes[i * 8 + 4] != 0x5A)
                        dok = false;
                }
            }
            EXPECT(cok, (std::string("depth_clamp_zero_one colour ") + tag +
                         signs[vi])
                            .c_str());
            EXPECT(dok, (std::string("depth_clamp_zero_one depth ") + tag +
                         signs[vi])
                            .c_str());
            write_dump(std::string("dczo_") + tag + "_" + signs[vi] +
                           "_color.bin",
                       cbytes);
            write_dump(std::string("dczo_") + tag + "_" + signs[vi] +
                           "_depth.bin",
                       dbytes);
            destroy_buffer(ctx, &vb);
        }
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &color);
        destroy_image(ctx, &depth);
        if (!ok) break;
    }
    // depthClampEnable=true clamps FragDepth to the sorted viewport depth
    // range before the zero-one clamp: viewport [0.25,0.75] maps +1.5 to 0.75
    // and -0.5 to 0.25.
    if (ok) {
        Image color{}, depth{};
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkViewport vp{0, 0, static_cast<float>(kW),
                            static_cast<float>(kH), 0.25f, 0.75f};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1) ||
            !create_image(ctx, &depth, VK_FORMAT_D24_UNORM_S8_UINT, 1) ||
            !create_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                       VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE, &rp) ||
            !make_framebuffer(ctx, rp, color.view, depth.view, &fb) ||
            !make_pipeline(ctx, rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_UNDEFINED,
                           1, "fd_write.vert.spv", "fd_write.frag.spv", true,
                           true, true, VK_COMPARE_OP_ALWAYS, false, keep,
                           &pipe, nullptr, true, &vp)) {
            ok = false;
        } else {
            VkClearValue clears[2]{};
            clears[0].color.float32[3] = 1.0f;
            clears[1].depthStencil.depth = 0.5f;
            clears[1].depthStencil.stencil = 0x5A;
            const float values[2] = {1.5f, -0.5f};
            const uint32_t raws[2] = {0xC00000u, 0x400000u};  // 0.75, 0.25
            for (int vi = 0; vi < 2 && ok; ++vi) {
                Buffer vb{};
                auto v = fd_vertices(0.25f, values[vi],
                                     vi ? 0.0f : 1.0f, 0.0f,
                                     vi ? 1.0f : 0.0f);
                if (!create_buffer(ctx, v.data(), v.size() * sizeof(VertexFd),
                                   &vb) ||
                    !render_pass_draw(ctx, rp, fb, pipe, vb.buffer, clears,
                                      2, {{0, 0}, {kW, kH}}, 6)) {
                    ok = false;
                    destroy_buffer(ctx, &vb);
                    break;
                }
                auto dbytes = read_image(ctx, depth);
                auto cbytes = read_image(ctx, color);
                bool dok = dbytes.size() == static_cast<size_t>(kW) * kH * 4;
                for (size_t i = 0; i < kW * kH && dok; ++i) {
                    uint32_t q = 0;
                    std::memcpy(&q, dbytes.data() + i * 4, 4);
                    const int delta = static_cast<int>(q & 0xFFFFFFu) -
                                      static_cast<int>(raws[vi]);
                    if (delta < -1 || delta > 1 || (q >> 24) != 0x5A)
                        dok = false;
                }
                EXPECT(dok, vi ? "depth_clamp_zero_one viewport clamp -0.5 "
                                 "-> 0.25"
                               : "depth_clamp_zero_one viewport clamp +1.5 "
                                 "-> 0.75");
                write_dump(std::string("dczo_vp_clamp_") +
                               (vi ? "n" : "p") + "_color.bin",
                           cbytes);
                write_dump(std::string("dczo_vp_clamp_") +
                               (vi ? "n" : "p") + "_depth.bin",
                           dbytes);
                destroy_buffer(ctx, &vb);
            }
            vkDestroyPipeline(ctx.device, pipe, nullptr);
        }
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &color);
        destroy_image(ctx, &depth);
    }
    ctx.destroy();
    if (ok) EXPECT(aurora_icd_live_objects() == 0,
                   "depth_clamp_zero_one ICD live objects zero");
    return ok;
}

// VK_EXT_depth_clamp_control: static/dynamic user-defined ranges, the
// viewport-range default, FragDepth composition with depthClampEnable and
// depth_clamp_zero_one, and the ignored-when-disabled rule.
bool case_depth_clamp_control() {
    bool ok = true;
    const uint32_t red = rgba8_word(1, 0, 0, 1);
    const uint32_t green = rgba8_word(0, 1, 0, 1);
    VkStencilOpState keep =
        stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);

    struct Scene {
        Image color;
        Image depth;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
    };
    auto make_scene = [&](Ctx& ctx, Scene* s) -> bool {
        *s = Scene{};
        return create_image(ctx, &s->color, VK_FORMAT_R8G8B8A8_UNORM, 1) &&
               create_image(ctx, &s->depth,
                            VK_FORMAT_D24_UNORM_S8_UINT, 1) &&
               create_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                         VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_ATTACHMENT_LOAD_OP_CLEAR,
                         VK_ATTACHMENT_STORE_OP_STORE,
                         VK_ATTACHMENT_LOAD_OP_CLEAR,
                         VK_ATTACHMENT_STORE_OP_STORE,
                         VK_ATTACHMENT_LOAD_OP_CLEAR,
                         VK_ATTACHMENT_STORE_OP_STORE, &s->rp) &&
               make_framebuffer(ctx, s->rp, s->color.view, s->depth.view,
                                &s->fb);
    };
    auto destroy_scene = [&](Ctx& ctx, Scene* s) {
        if (s->fb) vkDestroyFramebuffer(ctx.device, s->fb, nullptr);
        if (s->rp) vkDestroyRenderPass(ctx.device, s->rp, nullptr);
        destroy_image(ctx, &s->color);
        destroy_image(ctx, &s->depth);
        *s = Scene{};
    };
    auto expect_color = [&](const std::vector<uint8_t>& bytes, uint32_t word,
                            const char* tag) {
        bool cok = bytes.size() == static_cast<size_t>(kW) * kH * 4;
        for (size_t i = 0; i < kW * kH && cok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, bytes.data() + i * 4, 4);
            if (w != word) cok = false;
        }
        EXPECT(cok, tag);
    };
    auto expect_depth = [&](const std::vector<uint8_t>& bytes, float value,
                            uint8_t stencil, const char* tag) {
        const uint32_t want = depth24_from_float(value);
        bool dok = bytes.size() == static_cast<size_t>(kW) * kH * 4;
        for (size_t i = 0; i < kW * kH && dok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, bytes.data() + i * 4, 4);
            const int delta = static_cast<int>(w & 0xFFFFFFu) -
                              static_cast<int>(want);
            if (delta < -1 || delta > 1 || (w >> 24) != stencil) dok = false;
        }
        EXPECT(dok, tag);
    };
    auto dump = [&](const std::string& base, const std::vector<uint8_t>& c,
                    const std::vector<uint8_t>& d) {
        write_dump(base + "_color.bin", c);
        write_dump(base + "_depth.bin", d);
    };
    auto render_with =
        [&](Ctx& ctx, Scene& s, VkPipeline pipe, VkBuffer vb,
            const std::function<void(VkCommandBuffer)>& pre) -> bool {
        return submit(ctx, [&](VkCommandBuffer cb) {
            if (pre) pre(cb);
            VkClearValue clears[2]{};
            clears[0].color.float32[0] = 1.0f;
            clears[0].color.float32[3] = 1.0f;
            clears[1].depthStencil.depth = 0.5f;
            clears[1].depthStencil.stencil = 0x5A;
            VkRenderPassBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            bi.renderPass = s.rp;
            bi.framebuffer = s.fb;
            bi.renderArea = {{0, 0}, {kW, kH}};
            bi.clearValueCount = 2;
            bi.pClearValues = clears;
            vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &vb, &off);
            vkCmdDraw(cb, 6, 1, 0, 0);
            vkCmdEndRenderPass(cb);
        });
    };

    // 1. Static USER_DEFINED_RANGE_EXT vs VIEWPORT_RANGE_EXT rasterized depth.
    {
        Ctx ctx;
        if (!ctx.init(false, true)) return false;
        Scene s;
        if (!make_scene(ctx, &s)) return false;
        const VkViewport vp{0, 0, static_cast<float>(kW),
                            static_cast<float>(kH), 0.0f, 1.0f};
        const VkDepthClampRangeEXT urange{0.25f, 0.75f};
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc_user{};
        dcc_user.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc_user.depthClampMode =
            VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        dcc_user.pDepthClampRange = &urange;
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc_view{};
        dcc_view.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc_view.depthClampMode = VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
        VkPipeline p_user = VK_NULL_HANDLE, p_view = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_user,
                           nullptr, true, &vp, &dcc_user) ||
            !make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_view,
                           nullptr, true, &vp, &dcc_view)) {
            ok = false;
        }
        const float zs[2] = {1.5f, -1.5f};
        const char* tags[2] = {"p", "n"};
        for (int zi = 0; zi < 2 && ok; ++zi) {
            Buffer vb{};
            auto verts = depth_vertices(zs[zi], 0.0f, 1.0f, 0.0f);
            if (!create_buffer(ctx, verts.data(),
                               verts.size() * sizeof(Vertex3), &vb))
                return false;
            if (!render_with(ctx, s, p_user, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             (std::string("depth_clamp_control user "
                                          "raster colour ") + tags[zi])
                                 .c_str());
                expect_depth(d, zi == 0 ? 0.75f : 0.25f, 0x5A,
                             (std::string("depth_clamp_control user "
                                          "raster depth ") + tags[zi])
                                 .c_str());
                dump(std::string("dcc_user_") + tags[zi], c, d);
            }
            if (!render_with(ctx, s, p_view, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             (std::string("depth_clamp_control viewport "
                                          "raster colour ") + tags[zi])
                                 .c_str());
                expect_depth(d, zi == 0 ? 1.0f : 0.0f, 0x5A,
                             (std::string("depth_clamp_control viewport "
                                          "raster depth ") + tags[zi])
                                 .c_str());
                dump(std::string("dcc_view_") + tags[zi], c, d);
            }
            destroy_buffer(ctx, &vb);
        }
        if (p_user) vkDestroyPipeline(ctx.device, p_user, nullptr);
        if (p_view) vkDestroyPipeline(ctx.device, p_view, nullptr);
        destroy_scene(ctx, &s);
        ctx.destroy();
    }

    // 2. FragDepth user-defined clamp, plus ignored range when depthClampEnable
    //    is false (feature-off legacy drop for out-of-[0,1] FragDepth).
    {
        Ctx ctx;
        if (!ctx.init(false, true)) return false;
        Scene s;
        if (!make_scene(ctx, &s)) return false;
        const VkDepthClampRangeEXT urange{0.25f, 0.75f};
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc_user{};
        dcc_user.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc_user.depthClampMode =
            VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        dcc_user.pDepthClampRange = &urange;
        VkPipeline p_clamp = VK_NULL_HANDLE, p_noclamp = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "fd_write.vert.spv",
                           "fd_write.frag.spv", true, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_clamp,
                           nullptr, true, nullptr, &dcc_user) ||
            !make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "fd_write.vert.spv",
                           "fd_write.frag.spv", true, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_noclamp,
                           nullptr, false, nullptr, &dcc_user)) {
            ok = false;
        }
        const float fd_vals[2] = {1.5f, -0.5f};
        const char* fd_tags[2] = {"p", "n"};
        for (int vi = 0; vi < 2 && ok; ++vi) {
            Buffer vb{};
            auto verts = fd_vertices(0.5f, fd_vals[vi], 0.0f, 1.0f, 0.0f);
            if (!create_buffer(ctx, verts.data(),
                               verts.size() * sizeof(VertexFd), &vb))
                return false;
            if (!render_with(ctx, s, p_clamp, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             (std::string("depth_clamp_control fd clamp "
                                          "colour ") + fd_tags[vi])
                                 .c_str());
                expect_depth(d, vi == 0 ? 0.75f : 0.25f, 0x5A,
                             (std::string("depth_clamp_control fd clamp "
                                          "depth ") + fd_tags[vi])
                                 .c_str());
                dump(std::string("dcc_fd_") + fd_tags[vi], c, d);
            }
            destroy_buffer(ctx, &vb);
        }
        // depthClampEnable=false ignores the user range: FragDepth 0.5 is in
        // [0,1] and survives unmodified; FragDepth 1.5 is legacy-dropped.
        {
            Buffer vb{};
            auto verts = fd_vertices(0.5f, 0.5f, 0.0f, 1.0f, 0.0f);
            if (!create_buffer(ctx, verts.data(),
                               verts.size() * sizeof(VertexFd), &vb))
                return false;
            if (!render_with(ctx, s, p_noclamp, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green, "depth_clamp_control no-clamp fd 0.5 "
                                       "draws");
                expect_depth(d, 0.5f, 0x5A,
                             "depth_clamp_control no-clamp fd 0.5 depth");
                dump("dcc_noclamp_in", c, d);
            }
            destroy_buffer(ctx, &vb);
        }
        {
            Buffer vb{};
            auto verts = fd_vertices(0.5f, 1.5f, 0.0f, 1.0f, 0.0f);
            if (!create_buffer(ctx, verts.data(),
                               verts.size() * sizeof(VertexFd), &vb))
                return false;
            if (!render_with(ctx, s, p_noclamp, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, red,
                             "depth_clamp_control no-clamp fd 1.5 dropped");
                expect_depth(d, 0.5f, 0x5A,
                             "depth_clamp_control no-clamp fd 1.5 keeps "
                             "clear depth");
                dump("dcc_noclamp_out", c, d);
            }
            destroy_buffer(ctx, &vb);
        }
        if (p_clamp) vkDestroyPipeline(ctx.device, p_clamp, nullptr);
        if (p_noclamp) vkDestroyPipeline(ctx.device, p_noclamp, nullptr);
        destroy_scene(ctx, &s);
        ctx.destroy();
    }

    // 3. Composition with depth_clamp_zero_one: user clamp first then [0,1],
    //    and range ignored when depthClampEnable is false.
    {
        Ctx ctx;
        if (!ctx.init(true, true)) return false;
        Scene s;
        if (!make_scene(ctx, &s)) return false;
        const VkDepthClampRangeEXT urange{0.2f, 0.8f};
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc_user{};
        dcc_user.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc_user.depthClampMode =
            VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        dcc_user.pDepthClampRange = &urange;
        VkPipeline p_clamp = VK_NULL_HANDLE, p_noclamp = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "fd_write.vert.spv",
                           "fd_write.frag.spv", true, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_clamp,
                           nullptr, true, nullptr, &dcc_user) ||
            !make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "fd_write.vert.spv",
                           "fd_write.frag.spv", true, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_noclamp,
                           nullptr, false, nullptr, &dcc_user)) {
            ok = false;
        }
        const float fd_vals[2] = {1.5f, -0.5f};
        const char* fd_tags[2] = {"p", "n"};
        for (int vi = 0; vi < 2 && ok; ++vi) {
            Buffer vb{};
            auto verts = fd_vertices(0.5f, fd_vals[vi], 0.0f, 1.0f, 0.0f);
            if (!create_buffer(ctx, verts.data(),
                               verts.size() * sizeof(VertexFd), &vb))
                return false;
            if (!render_with(ctx, s, p_clamp, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             (std::string("depth_clamp_control dczo clamp "
                                          "colour ") + fd_tags[vi])
                                 .c_str());
                expect_depth(d, vi == 0 ? 0.8f : 0.2f, 0x5A,
                             (std::string("depth_clamp_control dczo clamp "
                                          "depth ") + fd_tags[vi])
                                 .c_str());
                dump(std::string("dcc_dczo_") + fd_tags[vi], c, d);
            }
            if (!render_with(ctx, s, p_noclamp, vb.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             (std::string("depth_clamp_control dczo "
                                          "no-clamp colour ") + fd_tags[vi])
                                 .c_str());
                expect_depth(d, vi == 0 ? 1.0f : 0.0f, 0x5A,
                             (std::string("depth_clamp_control dczo "
                                          "no-clamp depth ") + fd_tags[vi])
                                 .c_str());
                dump(std::string("dcc_dczo_nc_") + fd_tags[vi], c, d);
            }
            destroy_buffer(ctx, &vb);
        }
        if (p_clamp) vkDestroyPipeline(ctx.device, p_clamp, nullptr);
        if (p_noclamp) vkDestroyPipeline(ctx.device, p_noclamp, nullptr);
        destroy_scene(ctx, &s);
        ctx.destroy();
    }

    // 4. Dynamic state: vkCmdSetDepthClampRangeEXT overrides the ignored
    //    static struct, VUID-vkCmdDraw-None-09650 rejects an unset state,
    //    invalid commands are atomic, and VIEWPORT_RANGE restores viewport
    //    clamping.
    {
        Ctx ctx;
        if (!ctx.init(false, true)) return false;
        Scene s;
        if (!make_scene(ctx, &s)) return false;
        const VkDepthClampRangeEXT static_range{0.4f, 0.6f};
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc_static{};
        dcc_static.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc_static.depthClampMode =
            VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        dcc_static.pDepthClampRange = &static_range;
        const std::vector<VkDynamicState> dyn = {
            VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT};
        VkPipeline p_dyn = VK_NULL_HANDLE;
        if (!make_pipeline(ctx, s.rp, {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_FORMAT_D24_UNORM_S8_UINT,
                           VK_FORMAT_UNDEFINED, 1, "depth_tri.vert.spv",
                           "depth_tri.frag.spv", false, true, true,
                           VK_COMPARE_OP_ALWAYS, false, keep, &p_dyn,
                           nullptr, true, nullptr, &dcc_static, &dyn)) {
            ok = false;
        }
        Buffer vb_pos{}, vb_neg{};
        auto vpos = depth_vertices(1.5f, 0.0f, 1.0f, 0.0f);
        auto vneg = depth_vertices(-1.5f, 0.0f, 1.0f, 0.0f);
        if (ok && (!create_buffer(ctx, vpos.data(),
                                  vpos.size() * sizeof(Vertex3), &vb_pos) ||
                   !create_buffer(ctx, vneg.data(),
                                  vneg.size() * sizeof(Vertex3), &vb_neg)))
            ok = false;
        // Missing dynamic state: draw is rejected at record time and leaves
        // the clear values untouched.
        if (ok) {
            if (!render_with(ctx, s, p_dyn, vb_pos.buffer, nullptr)) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, red,
                             "depth_clamp_control dynamic unset draw "
                             "rejected");
                expect_depth(d, 0.5f, 0x5A,
                             "depth_clamp_control dynamic unset keeps clear");
                dump("dcc_dyn_unset", c, d);
            }
        }
        // Valid USER_DEFINED command.
        const VkDepthClampRangeEXT good{0.25f, 0.75f};
        if (ok) {
            if (!render_with(ctx, s, p_dyn, vb_pos.buffer,
                             [&](VkCommandBuffer cb) {
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &good);
                             })) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             "depth_clamp_control dynamic user positive "
                             "draws");
                expect_depth(d, 0.75f, 0x5A,
                             "depth_clamp_control dynamic user positive "
                             "depth");
                dump("dcc_dyn_pos", c, d);
            }
        }
        // Invalid commands after a valid set must not mutate the state.
        if (ok) {
            if (!render_with(ctx, s, p_dyn, vb_pos.buffer,
                             [&](VkCommandBuffer cb) {
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &good);
                                 const VkDepthClampRangeEXT inv{0.8f, 0.2f};
                                 const VkDepthClampRangeEXT below{-0.1f,
                                                                 0.5f};
                                 const VkDepthClampRangeEXT above{0.5f,
                                                                 1.1f};
                                 const VkDepthClampRangeEXT nan_range{
                                     std::numeric_limits<float>::quiet_NaN(),
                                     0.5f};
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     static_cast<VkDepthClampModeEXT>(99),
                                     &good);
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     nullptr);
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &inv);
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &below);
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &above);
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &nan_range);
                             })) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             "depth_clamp_control invalid dynamic commands "
                             "preserve state colour");
                expect_depth(d, 0.75f, 0x5A,
                             "depth_clamp_control invalid dynamic commands "
                             "preserve state depth");
                dump("dcc_dyn_atomic", c, d);
            }
        }
        // VIEWPORT_RANGE dynamic command restores viewport clamping.
        if (ok) {
            if (!render_with(ctx, s, p_dyn, vb_pos.buffer,
                             [&](VkCommandBuffer cb) {
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT,
                                     nullptr);
                             })) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             "depth_clamp_control dynamic viewport mode "
                             "draws");
                expect_depth(d, 1.0f, 0x5A,
                             "depth_clamp_control dynamic viewport mode "
                             "depth");
                dump("dcc_dyn_view", c, d);
            }
        }
        // USER_DEFINED dynamic command with negative clip z clamps low.
        if (ok) {
            if (!render_with(ctx, s, p_dyn, vb_neg.buffer,
                             [&](VkCommandBuffer cb) {
                                 vkCmdSetDepthClampRangeEXT(
                                     cb,
                                     VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT,
                                     &good);
                             })) {
                ok = false;
            } else {
                auto c = read_image(ctx, s.color);
                auto d = read_image(ctx, s.depth);
                expect_color(c, green,
                             "depth_clamp_control dynamic user negative "
                             "draws");
                expect_depth(d, 0.25f, 0x5A,
                             "depth_clamp_control dynamic user negative "
                             "depth");
                dump("dcc_dyn_neg", c, d);
            }
        }
        destroy_buffer(ctx, &vb_pos);
        destroy_buffer(ctx, &vb_neg);
        if (p_dyn) vkDestroyPipeline(ctx.device, p_dyn, nullptr);
        destroy_scene(ctx, &s);
        ctx.destroy();
    }

    if (ok) EXPECT(aurora_icd_live_objects() == 0,
                   "depth_clamp_control ICD live objects zero");
    return ok;
}

// ----------------------------------------------------------- loud negatives
bool case_negatives(Ctx& ctx) {
    auto try_pipe = [&](const std::vector<VkFormat>& colors, VkFormat df,
                        VkFormat sf, bool want_ok, const char* what) -> bool {
        VkPipeline p = VK_NULL_HANDLE;
        VkStencilOpState keep =
            stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF,
                          VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_KEEP);
        bool made = make_pipeline(ctx, VK_NULL_HANDLE, colors, df, sf, 1,
                                  "depth_tri.vert.spv", "depth_tri.frag.spv",
                                  false, false, false, VK_COMPARE_OP_ALWAYS,
                                  false, keep, &p);
        EXPECT(made == want_ok, what);
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        return true;
    };
    // Combined dynamic depth format requires matching stencil format.
    try_pipe({}, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_UNDEFINED, false,
             "dynamic D24S8 without matching stencil rejected");
    try_pipe({}, VK_FORMAT_X8_D24_UNORM_PACK32,
             VK_FORMAT_D24_UNORM_S8_UINT, false,
             "dynamic depth-only X8 with stencil format rejected");
    try_pipe({}, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT, false,
             "dynamic depth-only D32 with stencil format rejected");
    try_pipe({}, VK_FORMAT_S8_UINT, VK_FORMAT_S8_UINT, false,
             "S8 in depthAttachmentFormat rejected");
    try_pipe({}, VK_FORMAT_UNDEFINED, VK_FORMAT_D24_UNORM_S8_UINT, false,
             "depth-less D24S8 stencil format rejected");
    try_pipe({}, VK_FORMAT_UNDEFINED, VK_FORMAT_S8_UINT, true,
             "zero-colour depth-less S8 pipeline accepted");
    try_pipe({}, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_UNDEFINED, true,
             "zero-colour X8 depth-only pipeline accepted");
    // MSAA X8/S8 images are rejected loudly at creation.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.extent = {kW, kH, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        for (VkFormat f : {VK_FORMAT_X8_D24_UNORM_PACK32,
                           VK_FORMAT_S8_UINT}) {
            ii.format = f;
            VkImage img = VK_NULL_HANDLE;
            VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(r != VK_SUCCESS, "MSAA X8/S8 image creation rejected");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }
    }
    // Render-pass stencil state on a depth-only D32 and depth bounds on S8.
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        if (!create_rp(ctx, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       VK_ATTACHMENT_LOAD_OP_CLEAR,
                       VK_ATTACHMENT_STORE_OP_STORE,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                       VK_ATTACHMENT_STORE_OP_DONT_CARE, &rp))
            return false;
        // Build a pipeline with stencilTestEnable on the depth-only render pass
        // by reusing make_pipeline (stencil state enabled).
        VkStencilOpState keep =
            stencil_state(VK_COMPARE_OP_ALWAYS, 0, 0xFF, 0xFF,
                          VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_KEEP);
        VkPipeline p = VK_NULL_HANDLE;
        bool made = make_pipeline(ctx, rp, {}, VK_FORMAT_UNDEFINED,
                                  VK_FORMAT_UNDEFINED, 1,
                                  "depth_tri.vert.spv", "depth_tri.frag.spv",
                                  false, false, false, VK_COMPARE_OP_ALWAYS,
                                  true, keep, &p);
        // Depth-only D32 has no stencil aspect; stencil test state is
        // accepted and ignored when there is no stencil attachment.
        EXPECT(made, "render-pass stencil test on depth-only D32 accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    // Invalid dynamic begin (5 colour attachments / no attachment) must not
    // mutate the seeded target and subsequent valid rendering works.
    {
        Image color;
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1))
            return false;
        std::vector<uint8_t> seed(color.bytes, 0x5C);
        if (!write_image(ctx, color, seed)) return false;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 1.0f;
        VkRenderingAttachmentInfo ca5[5] = {ca, ca, ca, ca, ca};
        VkRenderingInfo bad{};
        bad.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        bad.renderArea = {{0, 0}, {kW, kH}};
        bad.layerCount = 1;
        bad.colorAttachmentCount = 5;
        bad.pColorAttachments = ca5;
        if (!submit(ctx, [&](VkCommandBuffer cb) {
                vkCmdBeginRendering(cb, &bad);
                vkCmdEndRendering(cb);
            }))
            return false;
        auto after = read_image(ctx, color);
        EXPECT(after == seed, "invalid dynamic begin leaves colour untouched");
        destroy_image(ctx, &color);
    }
    return true;
}

}  // namespace

int main() {
    const char* out = std::getenv("AURORA_VK_FRAGDEPTH_OUT");
    if (out) g_outdir = out;
    const char* only = std::getenv("AURORA_VK_FRAGDEPTH_CASE");
    auto want = [&](const char* name) {
        return !only || only[0] == '\0' || std::strcmp(only, name) == 0;
    };
    Ctx ctx;
    bool ok = ctx.init();
    if (ok && want("fragdepth")) ok = case_fragdepth(ctx);
    if (ok && want("zero_color")) ok = case_zero_color_dynamic(ctx);
    if (ok && want("depth_only")) ok = case_depth_only_renderpass(ctx);
    if (ok && want("stencil_only")) ok = case_stencil_only(ctx);
    if (ok && want("stencil_export")) ok = case_stencil_export(ctx);
    if (ok && want("negatives")) ok = case_negatives(ctx);
    ctx.destroy();
    if (ok && want("depth_clamp_zero_one"))
        ok = case_depth_clamp_zero_one();
    if (ok && want("depth_clamp_control"))
        ok = case_depth_clamp_control();
    if (ok) EXPECT(aurora_icd_live_objects() == 0, "ICD live objects zero");
    if (!ok || g_failures) {
        std::fprintf(stderr, "fragdepth_attachments: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("fragdepth_attachments: PASS\n");
    return 0;
}
