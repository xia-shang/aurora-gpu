// VK_EXT_provoking_vertex host + RefBackend/RTL shared test.
//
// Exercises extension enumeration, VkPhysicalDeviceProvokingVertexFeaturesEXT
// / PropertiesEXT queries and loud feature gating (including the unsupported
// transform-feedback preservation flags), VkPipelineRasterizationProvoking
// VertexStateCreateInfoEXT validation and per-pipeline/dynamic mode snapshots,
// and flat varying output for FIRST vs LAST across triangle lists, strips,
// fans, adjacency strips, lines, polygon LINE/POINT modes and pipeline switches
// within one render pass.  Positive targets are dumped when
// AURORA_VK_PROVOKING_OUT is set for the RefBackend-vs-RTL differential.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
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
#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,      \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)
#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d: %s\n",        \
                         static_cast<int>(r_), __FILE__, __LINE__, #expr);   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;

struct Color {
    uint8_t r, g, b, a;
};
constexpr Color kRed{255, 0, 0, 255};
constexpr Color kGreen{0, 255, 0, 255};
constexpr Color kBlue{0, 0, 255, 255};
constexpr Color kYellow{255, 255, 0, 255};
constexpr Color kCyan{0, 255, 255, 255};
constexpr Color kMagenta{255, 0, 255, 255};
constexpr Color kWhite{255, 255, 255, 255};

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mem{};
std::string g_outdir;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

void write_dump(const char* name, const std::vector<uint8_t>& px) {
    if (g_outdir.empty() || px.size() != kImageBytes) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(px.data()),
            static_cast<std::streamsize>(px.size()));
}

VkShaderModule make_module(VkDevice dev, const char* name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::vector<uint8_t> code = read_file(path.c_str());
    if (code.empty() || (code.size() % 4) != 0) {
        std::fprintf(stderr, "cannot read shader %s\n", path.c_str());
        std::exit(1);
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &ci, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule(%s) -> %d\n", name,
                     static_cast<int>(r));
        std::exit(1);
    }
    return m;
}

uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (g_mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    }
    std::fprintf(stderr, "no suitable memory type\n");
    std::exit(1);
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Target {
    Image color;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    Buffer readback;
};

struct Vertex {
    float pos[4];
    float color[4];
};

Vertex V(float x, float y, Color c) {
    Vertex v{};
    v.pos[0] = x;
    v.pos[1] = y;
    v.pos[2] = 0.0f;
    v.pos[3] = 1.0f;
    v.color[0] = static_cast<float>(c.r) / 255.0f;
    v.color[1] = static_cast<float>(c.g) / 255.0f;
    v.color[2] = static_cast<float>(c.b) / 255.0f;
    v.color[3] = static_cast<float>(c.a) / 255.0f;
    return v;
}

// Render pass for an 8x8 RGBA8 target ending in TRANSFER_SRC_OPTIMAL.
VkRenderPass make_render_pass(VkDevice device) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &rp));
    return rp;
}

struct Ctx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    void attach(VkDevice dev) {
        device = dev;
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
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &layout));
    }

    void destroy_objects() {
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        layout = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
        Buffer b;
        b.size = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &b.buffer));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex =
            find_mem(req.memoryTypeBits,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        return b;
    }

    Buffer upload_buffer(VkBufferUsageFlags usage, const void* data,
                         VkDeviceSize bytes) {
        Buffer b = make_buffer(bytes, usage);
        std::memcpy(b.mapped, data, static_cast<size_t>(bytes));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }
};

struct PipelineDesc {
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon = VK_POLYGON_MODE_FILL;
    bool use_provoking = false;
    VkProvokingVertexModeEXT mode =
        VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    bool duplicate_provoking = false;
    bool dynamic_provoking = false;
};

VkResult make_pipeline_raw(VkDevice device, VkPipelineLayout layout,
                           VkRenderPass rp, const PipelineDesc& d,
                           VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(device, "provoking.vert.spv");
    VkShaderModule fs = make_module(device, "provoking.frag.spv");
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{
        0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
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
    ias.topology = d.topology;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv[2]{};
    for (auto& p : pv) {
        p.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT;
        p.provokingVertexMode = d.mode;
    }
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    if (d.use_provoking) {
        if (d.duplicate_provoking)
            pv[0].pNext = &pv[1];
        rs.pNext = &pv[0];
    }
    rs.polygonMode = d.polygon;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkDynamicState dyn_state = VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT;
    VkPipelineDynamicStateCreateInfo pds{};
    pds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    pds.dynamicStateCount = d.dynamic_provoking ? 1u : 0u;
    pds.pDynamicStates = d.dynamic_provoking ? &dyn_state : nullptr;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = d.dynamic_provoking ? &pds : nullptr;
    ci.layout = layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci,
                                            nullptr, out);
    vkDestroyShaderModule(device, vs, nullptr);
    vkDestroyShaderModule(device, fs, nullptr);
    return r;
}

VkResult make_main_pipeline(Ctx& c, Target& t, const PipelineDesc& d,
                            VkPipeline* out) {
    return make_pipeline_raw(c.device, c.layout, t.rp, d, out);
}

void begin_clear_pass(Ctx& c, const Target& t) {
    VkClearValue cv{};
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = t.rp;
    bi.framebuffer = t.fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = 1;
    bi.pClearValues = &cv;
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
}

void record_readback(Ctx& c, const Target& t) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(c.cb, t.color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           t.readback.buffer, 1, &region);
}

std::vector<uint8_t> finish_readback(Ctx& c, Target& t) {
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    return px;
}

bool make_target(Ctx& c, Target* out) {
    *out = Target{};
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &out->color.image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(c.device, out->color.image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem(req.memoryTypeBits, 0);
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &out->color.memory));
    VK_CHECK(vkBindImageMemory(c.device, out->color.image,
                               out->color.memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->color.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &out->color.view));
    out->rp = make_render_pass(c.device);
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = out->rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &out->color.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &out->fb));
    out->readback =
        c.make_buffer(kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    return true;
}

void destroy_target(Ctx& c, Target& t) {
    c.destroy_buffer(t.readback);
    if (t.fb) vkDestroyFramebuffer(c.device, t.fb, nullptr);
    if (t.rp) vkDestroyRenderPass(c.device, t.rp, nullptr);
    if (t.color.view) vkDestroyImageView(c.device, t.color.view, nullptr);
    if (t.color.image) vkDestroyImage(c.device, t.color.image, nullptr);
    if (t.color.memory) vkFreeMemory(c.device, t.color.memory, nullptr);
    t = Target{};
}

std::vector<uint8_t> draw_single(Ctx& c, Target& t, VkPipeline pipe,
                                 Buffer& vb, uint32_t count,
                                 const char* dump_name,
                                 const VkProvokingVertexModeEXT* dyn_mode,
                                 bool call_invalid_setter = false) {
    c.begin();
    begin_clear_pass(c, t);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    if (dyn_mode) vkCmdSetProvokingVertexModeEXT(c.cb, *dyn_mode);
    if (call_invalid_setter)
        vkCmdSetProvokingVertexModeEXT(
            c.cb, static_cast<VkProvokingVertexModeEXT>(2));
    vkCmdDraw(c.cb, count, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    std::vector<uint8_t> px = finish_readback(c, t);
    if (dump_name) write_dump(dump_name, px);
    return px;
}

bool pixel_is(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
              Color c) {
    if (px.size() != kImageBytes) return false;
    const uint8_t* p = px.data() + (static_cast<size_t>(y) * kW + x) * 4;
    return p[0] == c.r && p[1] == c.g && p[2] == c.b && p[3] == c.a;
}

bool all_lit_color(const std::vector<uint8_t>& px, Color c,
                   uint32_t* lit_count) {
    if (px.size() != kImageBytes) return false;
    uint32_t lit = 0;
    bool ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p =
                px.data() + (static_cast<size_t>(y) * kW + x) * 4;
            const bool clear = p[0] == 0 && p[1] == 0 && p[2] == 0 &&
                               p[3] == 0;
            if (clear) continue;
            ++lit;
            if (p[0] != c.r || p[1] != c.g || p[2] != c.b ||
                p[3] != c.a)
                ok = false;
        }
    }
    if (lit_count) *lit_count = lit;
    return ok && lit > 0;
}

VkResult create_probe_device(bool ext, bool use_features, bool features2,
                             bool provoking_last, bool xfb,
                             VkDevice* out, bool eds3_ext = false,
                             bool eds3_feature = false) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* ext_names[2] = {"VK_EXT_provoking_vertex",
                                "VK_EXT_extended_dynamic_state3"};
    uint32_t ext_count = 0;
    if (ext) ext_names[ext_count++] = "VK_EXT_provoking_vertex";
    if (eds3_ext) ext_names[ext_count++] = "VK_EXT_extended_dynamic_state3";
    VkPhysicalDeviceProvokingVertexFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT;
    feat.provokingVertexLast = provoking_last ? VK_TRUE : VK_FALSE;
    feat.transformFeedbackPreservesProvokingVertex = xfb ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT ed3{};
    ed3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    ed3.extendedDynamicState3ProvokingVertexMode =
        eds3_feature ? VK_TRUE : VK_FALSE;
    feat.pNext = eds3_feature ? &ed3 : nullptr;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    f2.features.fillModeNonSolid = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ext_count;
    dci.ppEnabledExtensionNames = ext_count ? ext_names : nullptr;
    if (use_features) dci.pNext = features2 ? static_cast<void*>(&f2)
                                            : static_cast<void*>(&feat);
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

bool probe_pipeline_result(VkDevice dev, bool use_rp, const PipelineDesc& pd,
                           bool expect_success) {
    VkRenderPass rp = make_render_pass(dev);
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkResult r = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) {
        vkDestroyRenderPass(dev, rp, nullptr);
        return false;
    }
    VkPipeline p = VK_NULL_HANDLE;
    r = make_pipeline_raw(dev, layout, use_rp ? rp : VK_NULL_HANDLE, pd, &p);
    if (r == VK_SUCCESS && p) {
        vkDestroyPipeline(dev, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyRenderPass(dev, rp, nullptr);
    return expect_success ? (r == VK_SUCCESS) : (r != VK_SUCCESS);
}

bool test_contract() {
    uint32_t count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &count,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(count);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &count,
                                                  exts.data()));
    bool found = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_provoking_vertex") == 0) {
            found = true;
            EXPECT(e.specVersion == 1, "provoking vertex spec version 1");
        }
    EXPECT(found, "VK_EXT_provoking_vertex advertised");
    VkPhysicalDeviceProvokingVertexFeaturesEXT f{};
    f.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2);
    EXPECT(f.provokingVertexLast == VK_TRUE,
           "provokingVertexLast feature advertised");
    EXPECT(f.transformFeedbackPreservesProvokingVertex == VK_FALSE,
           "transformFeedbackPreservesProvokingVertex honestly false");
    VkPhysicalDeviceProvokingVertexPropertiesEXT props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(g_phys, &p2);
    EXPECT(props.provokingVertexModePerPipeline == VK_TRUE,
           "provokingVertexModePerPipeline advertised");
    EXPECT(props.transformFeedbackPreservesTriangleFanProvokingVertex ==
               VK_FALSE,
           "transformFeedbackPreservesTriangleFanProvokingVertex false");
    std::printf("provoking vertex extension/properties contract PASS\n");
    return true;
}

bool test_negative() {
    // Device-create feature gating.
    VkDevice d = VK_NULL_HANDLE;
    VkResult r = create_probe_device(false, true, false, true, false, &d);
    EXPECT(r != VK_SUCCESS && d == VK_NULL_HANDLE,
           "provokingVertexLast without extension rejected");
    d = VK_NULL_HANDLE;
    r = create_probe_device(true, true, false, false, true, &d);
    EXPECT(r != VK_SUCCESS && d == VK_NULL_HANDLE,
           "transformFeedbackPreservesProvokingVertex rejected loudly");
    d = VK_NULL_HANDLE;
    r = create_probe_device(true, true, true, true, false, &d);
    EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
           "features2 chain enables provokingVertexLast");
    if (d) {
        vkDestroyDevice(d, nullptr);
        d = VK_NULL_HANDLE;
    }

    // Extension not enabled: pipeline pNext rejected.
    r = create_probe_device(false, false, false, false, false, &d);
    EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
           "plain device without provoking extension created");
    if (d) {
        PipelineDesc pd;
        pd.use_provoking = true;
        pd.mode = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "rasterization provoking pNext requires extension");
        pd.use_provoking = false;
        pd.dynamic_provoking = true;
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "dynamic provoking state requires extension");
        vkDestroyDevice(d, nullptr);
        d = VK_NULL_HANDLE;
    }

    // Extension enabled but provokingVertexLast feature not requested:
    // FIRST works, LAST is rejected (VUID 04883), dynamic LAST setter rejects.
    r = create_probe_device(true, false, false, false, false, &d);
    EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
           "extension-only device created without feature struct");
    if (d) {
        PipelineDesc pd;
        pd.use_provoking = true;
        pd.mode = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
        EXPECT(probe_pipeline_result(d, true, pd, true),
               "FIRST provoking pipeline needs only extension");
        pd.mode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "LAST provoking pipeline requires provokingVertexLast");
        pd.use_provoking = false;
        pd.dynamic_provoking = true;
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "dynamic provoking pipeline requires EDS3 extension/feature");
        vkDestroyDevice(d, nullptr);
        d = VK_NULL_HANDLE;
    }

    // Invalid enum and duplicate pNext on the main device.
    r = create_probe_device(true, true, false, true, false, &d);
    EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
           "main-like probe device created");
    if (d) {
        PipelineDesc pd;
        pd.use_provoking = true;
        pd.mode = static_cast<VkProvokingVertexModeEXT>(2);
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "invalid provokingVertexMode rejected loudly");
        pd.mode = static_cast<VkProvokingVertexModeEXT>(0x7FFFFFFF);
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "MAX_ENUM provokingVertexMode rejected loudly");
        pd.mode = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
        pd.duplicate_provoking = true;
        EXPECT(probe_pipeline_result(d, true, pd, false),
               "duplicate provoking state struct rejected");
        vkDestroyDevice(d, nullptr);
    }
    std::printf("provoking vertex negative matrix PASS\n");
    return true;
}

bool test_positive() {
    VkDevice main_dev = VK_NULL_HANDLE;
    VkResult r = create_probe_device(true, true, true, true, false,
                                     &main_dev, true, true);
    EXPECT(r == VK_SUCCESS && main_dev != VK_NULL_HANDLE,
           "main provoking device created");
    if (!main_dev) return false;
    Ctx c;
    c.attach(main_dev);
    Target t;
    make_target(c, &t);

    // Vertex geometries with distinct vertex colours.
    const Vertex list_verts[6] = {
        V(-1, -1, kRed), V(1, -1, kGreen), V(1, 1, kBlue),
        V(-1, -1, kYellow), V(1, 1, kCyan), V(-1, 1, kMagenta)};
    const Vertex strip_verts[4] = {
        V(-1, -1, kRed), V(1, -1, kGreen),
        V(-1, 1, kBlue), V(1, 1, kYellow)};
    const Vertex fan_verts[4] = {
        V(-1, -1, kRed), V(1, -1, kGreen),
        V(1, 1, kBlue), V(-1, 1, kYellow)};
    const Vertex adj_strip_verts[8] = {
        V(-1, -1, kRed), V(0, 0, kWhite), V(1, -1, kGreen),
        V(0, 0, kWhite), V(-1, 1, kBlue), V(0, 0, kWhite),
        V(1, 1, kYellow), V(0, 0, kWhite)};
    const Vertex line_verts[2] = {
        V(-0.875f, -0.125f, kRed), V(0.875f, -0.125f, kGreen)};
    const Vertex poly_verts[3] = {
        V(-0.875f, -0.875f, kRed), V(0.875f, -0.875f, kGreen),
        V(-0.875f, 0.875f, kBlue)};

    Buffer vb_list = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                     list_verts, sizeof list_verts);
    Buffer vb_strip = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      strip_verts, sizeof strip_verts);
    Buffer vb_fan = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    fan_verts, sizeof fan_verts);
    Buffer vb_adj = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    adj_strip_verts,
                                    sizeof adj_strip_verts);
    Buffer vb_line = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                     line_verts, sizeof line_verts);
    Buffer vb_poly = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                     poly_verts, sizeof poly_verts);

    auto make_pair = [&](VkPrimitiveTopology topo, VkPolygonMode poly,
                         VkPipeline* first, VkPipeline* last) {
        PipelineDesc pd;
        pd.topology = topo;
        pd.polygon = poly;
        pd.use_provoking = true;
        pd.mode = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
        VK_CHECK(make_main_pipeline(c, t, pd, first));
        pd.mode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
        VK_CHECK(make_main_pipeline(c, t, pd, last));
    };

    // Triangle list FIRST/LAST.
    VkPipeline list_first, list_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
              &list_first, &list_last);
    std::vector<uint8_t> px =
        draw_single(c, t, list_first, vb_list, 6, "list_first.bin", nullptr);
    EXPECT(pixel_is(px, 6, 1, kRed) && pixel_is(px, 1, 6, kYellow),
           "triangle list FIRST forwards v0 of each triangle");
    px = draw_single(c, t, list_last, vb_list, 6, "list_last.bin", nullptr);
    EXPECT(pixel_is(px, 6, 1, kBlue) && pixel_is(px, 1, 6, kMagenta),
           "triangle list LAST forwards v2 of each triangle");

    // Triangle strip FIRST/LAST (odd triangle FIRST is window v1).
    VkPipeline strip_first, strip_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_POLYGON_MODE_FILL,
              &strip_first, &strip_last);
    px = draw_single(c, t, strip_first, vb_strip, 4, "strip_first.bin",
                     nullptr);
    EXPECT(pixel_is(px, 1, 1, kRed) && pixel_is(px, 6, 6, kGreen),
           "triangle strip FIRST: even v0, odd window v1");
    px = draw_single(c, t, strip_last, vb_strip, 4, "strip_last.bin", nullptr);
    EXPECT(pixel_is(px, 1, 1, kBlue) && pixel_is(px, 6, 6, kYellow),
           "triangle strip LAST: even v2, odd v3");

    // Triangle fan FIRST/LAST (FIRST is rim v_{i+1}).
    VkPipeline fan_first, fan_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_POLYGON_MODE_FILL,
              &fan_first, &fan_last);
    px = draw_single(c, t, fan_first, vb_fan, 4, "fan_first.bin", nullptr);
    EXPECT(pixel_is(px, 6, 1, kGreen) && pixel_is(px, 1, 6, kBlue),
           "triangle fan FIRST uses rim v1/v2");
    px = draw_single(c, t, fan_last, vb_fan, 4, "fan_last.bin", nullptr);
    EXPECT(pixel_is(px, 6, 1, kBlue) && pixel_is(px, 1, 6, kYellow),
           "triangle fan LAST uses v2/v3");

    // Triangle strip with adjacency FIRST/LAST (odd LAST is window slot 4).
    VkPipeline adj_first, adj_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
              VK_POLYGON_MODE_FILL, &adj_first, &adj_last);
    px = draw_single(c, t, adj_first, vb_adj, 8, "adj_strip_first.bin",
                     nullptr);
    EXPECT(pixel_is(px, 1, 1, kRed) && pixel_is(px, 6, 6, kGreen),
           "adjacency strip FIRST main p0/p2");
    px = draw_single(c, t, adj_last, vb_adj, 8, "adj_strip_last.bin",
                     nullptr);
    EXPECT(pixel_is(px, 1, 1, kBlue) && pixel_is(px, 6, 6, kYellow),
           "adjacency strip LAST main p4/p6 on even/odd");

    // Line list FIRST/LAST (flat from first/second endpoint).
    VkPipeline line_first, line_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_POLYGON_MODE_FILL,
              &line_first, &line_last);
    px = draw_single(c, t, line_first, vb_line, 2, "line_first.bin", nullptr);
    uint32_t lit = 0;
    EXPECT(all_lit_color(px, kRed, &lit), "line FIRST forwards v0");
    px = draw_single(c, t, line_last, vb_line, 2, "line_last.bin", nullptr);
    lit = 0;
    EXPECT(all_lit_color(px, kGreen, &lit), "line LAST forwards v1");

    // Polygon LINE mode flat from original primitive provoker.
    VkPipeline poly_line_first, poly_line_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_LINE,
              &poly_line_first, &poly_line_last);
    px = draw_single(c, t, poly_line_first, vb_poly, 3,
                     "poly_line_first.bin", nullptr);
    lit = 0;
    EXPECT(all_lit_color(px, kRed, &lit),
           "polygon LINE FIRST forwards primitive v0");
    px = draw_single(c, t, poly_line_last, vb_poly, 3,
                     "poly_line_last.bin", nullptr);
    lit = 0;
    EXPECT(all_lit_color(px, kBlue, &lit),
           "polygon LINE LAST forwards primitive v2");

    // Polygon POINT mode flat from original primitive provoker.
    VkPipeline poly_point_first, poly_point_last;
    make_pair(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_POINT,
              &poly_point_first, &poly_point_last);
    px = draw_single(c, t, poly_point_first, vb_poly, 3,
                     "poly_point_first.bin", nullptr);
    lit = 0;
    EXPECT(all_lit_color(px, kRed, &lit) && lit == 3,
           "polygon POINT FIRST forwards primitive v0 to 3 vertices");
    px = draw_single(c, t, poly_point_last, vb_poly, 3,
                     "poly_point_last.bin", nullptr);
    lit = 0;
    EXPECT(all_lit_color(px, kBlue, &lit) && lit == 3,
           "polygon POINT LAST forwards primitive v2 to 3 vertices");

    // Dynamic provoking vertex mode on one pipeline with invalid setter after
    // valid set (invalid enum is ignored and retains LAST).
    PipelineDesc dyn;
    dyn.dynamic_provoking = true;
    VkPipeline dynamic_pipe = VK_NULL_HANDLE;
    VK_CHECK(make_main_pipeline(c, t, dyn, &dynamic_pipe));
    px = draw_single(c, t, dynamic_pipe, vb_list, 6, nullptr, nullptr);
    bool all_clear = true;
    for (uint8_t b : px)
        if (b != 0) all_clear = false;
    EXPECT(all_clear,
           "dynamic provoking draw without setter rejected with no pixels");
    VkProvokingVertexModeEXT mode =
        VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
    px = draw_single(c, t, dynamic_pipe, vb_list, 6, "dynamic_first.bin",
                     &mode);
    EXPECT(pixel_is(px, 6, 1, kRed) && pixel_is(px, 1, 6, kYellow),
           "dynamic FIRST produces FIRST colours");
    mode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    px = draw_single(c, t, dynamic_pipe, vb_list, 6, "dynamic_last.bin",
                     &mode, true);
    EXPECT(pixel_is(px, 6, 1, kBlue) && pixel_is(px, 1, 6, kMagenta),
           "dynamic LAST plus ignored invalid setter keeps LAST colours");

    // Per-pipeline modes in the same render pass: pipeline FIRST draws the
    // upper-right triangle (red at sample (6,1)), pipeline LAST draws the
    // lower-left triangle (magenta at sample (1,6)).
    c.begin();
    begin_clear_pass(c, t);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb_list.buffer, &off);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, list_first);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, list_last);
    vkCmdDraw(c.cb, 3, 1, 3, 0);
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    px = finish_readback(c, t);
    write_dump("per_pipeline.bin", px);
    EXPECT(pixel_is(px, 6, 1, kRed) && pixel_is(px, 1, 6, kMagenta),
           "per-pipeline FIRST/LAST modes coexist in one render pass");

    // Clean up positive objects.
    for (VkPipeline p : {list_first, list_last, strip_first, strip_last,
                         fan_first, fan_last, adj_first, adj_last,
                         line_first, line_last, poly_line_first,
                         poly_line_last, poly_point_first, poly_point_last,
                         dynamic_pipe})
        if (p) vkDestroyPipeline(c.device, p, nullptr);
    c.destroy_buffer(vb_list);
    c.destroy_buffer(vb_strip);
    c.destroy_buffer(vb_fan);
    c.destroy_buffer(vb_adj);
    c.destroy_buffer(vb_line);
    c.destroy_buffer(vb_poly);
    destroy_target(c, t);
    c.destroy_objects();
    vkDestroyDevice(main_dev, nullptr);
    std::printf("provoking vertex positive matrix PASS\n");
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &g_instance));
    uint32_t count = 1;
    VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    EXPECT(count == 1, "exactly one physical device");
    vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem);
    if (const char* out = std::getenv("AURORA_VK_PROVOKING_OUT"))
        g_outdir = out;

    bool ok = test_contract();
    ok = test_negative() && ok;
    ok = test_positive() && ok;

    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_provoking_vertex: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_provoking_vertex: PASS\n");
    return 0;
}
