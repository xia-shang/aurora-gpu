// Core shaderClipDistance / shaderCullDistance tests.
//
// Covers feature/limit advertisement (8 clip, 8 cull, 8 combined), device
// gating and loud negative pipeline validation (feature disabled, combined
// array size >8, fragment gl_ClipDistance reads), plus user-defined clip/cull
// plane rendering: basic clip, multiple planes, interpolation across a
// clipped edge, cull discard and clip+cull together.  Positive colour targets
// are dumped to AURORA_VK_CLIP_DISTANCE_OUT for the RefBackend/RTL
// differential (run_clip_distance_rtl.py).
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

constexpr uint32_t kW = 16;
constexpr uint32_t kH = 16;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mem{};

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule make_module_from_bytes(VkDevice dev,
                                      const std::vector<uint8_t>& code) {
    VkShaderModule m = VK_NULL_HANDLE;
    if (code.empty() || (code.size() % 4) != 0) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    if (vkCreateShaderModule(dev, &ci, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

VkShaderModule make_module(VkDevice dev, const char* path) {
    std::vector<uint8_t> code = read_file(path);
    if (code.empty()) {
        std::fprintf(stderr, "cannot read shader %s\n", path);
        std::exit(1);
    }
    return make_module_from_bytes(dev, code);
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

struct Vtx {
    float pos[4];
    float color[4];
};
static_assert(offsetof(Vtx, pos) == 0, "pos");
static_assert(offsetof(Vtx, color) == 16, "color");
static_assert(sizeof(Vtx) == 32, "stride");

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

    void destroy() {
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        layout = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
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

    Buffer upload_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                         const void* data, VkDeviceSize data_size) {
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
        ai.memoryTypeIndex = find_mem(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0,
                             &b.mapped));
        std::memset(b.mapped, 0, static_cast<size_t>(size));
        if (data && data_size)
            std::memcpy(b.mapped, data, static_cast<size_t>(data_size));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }
};

VkResult create_device_probe(bool clip, bool cull, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures feats{};
    feats.shaderClipDistance = clip ? VK_TRUE : VK_FALSE;
    feats.shaderCullDistance = cull ? VK_TRUE : VK_FALSE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pEnabledFeatures = &feats;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

VkResult create_device_probe_features2(bool clip, bool cull, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features.shaderClipDistance = clip ? VK_TRUE : VK_FALSE;
    f2.features.shaderCullDistance = cull ? VK_TRUE : VK_FALSE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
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

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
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
    VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &out->rp));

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
        c.upload_buffer(kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        nullptr, 0);
    return true;
}

void destroy_target(Ctx& c, Target& t) {
    c.destroy_buffer(t.readback);
    if (t.fb) vkDestroyFramebuffer(c.device, t.fb, nullptr);
    if (t.rp) vkDestroyRenderPass(c.device, t.rp, nullptr);
    if (t.color.view)
        vkDestroyImageView(c.device, t.color.view, nullptr);
    if (t.color.image)
        vkDestroyImage(c.device, t.color.image, nullptr);
    if (t.color.memory)
        vkFreeMemory(c.device, t.color.memory, nullptr);
    t = Target{};
}

VkResult make_pipeline(Ctx& c, VkRenderPass rp, const char* vs_path,
                       const char* fs_path, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(c.device, vs_path);
    VkShaderModule fs = make_module(c.device, fs_path);
    if (!vs || !fs) {
        if (vs) vkDestroyShaderModule(c.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(c.device, fs, nullptr);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{0, sizeof(Vtx),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vtx, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vtx, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vpsci{};
    vpsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vpsci.viewportCount = 1;
    vpsci.pViewports = &vp;
    vpsci.scissorCount = 1;
    vpsci.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vpsci;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = c.layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    return r;
}

Vtx vtx(float x, float y, float r, float g, float b) {
    Vtx v{};
    v.pos[0] = x;
    v.pos[1] = y;
    v.pos[2] = 0.0f;
    v.pos[3] = 1.0f;
    v.color[0] = r;
    v.color[1] = g;
    v.color[2] = b;
    v.color[3] = 1.0f;
    return v;
}

std::vector<Vtx> fullscreen_quad(float r, float g, float b) {
    return {vtx(-1, -1, r, g, b), vtx(1, -1, r, g, b),
            vtx(1, 1, r, g, b), vtx(-1, -1, r, g, b),
            vtx(1, 1, r, g, b), vtx(-1, 1, r, g, b)};
}

std::vector<uint8_t> draw(Ctx& c, Target& t, VkPipeline pipe,
                          const std::vector<Vtx>& verts) {
    Buffer vb = c.upload_buffer(
        static_cast<VkDeviceSize>(verts.size() * sizeof(Vtx)),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts.data(),
        static_cast<VkDeviceSize>(verts.size() * sizeof(Vtx)));
    c.begin();
    VkClearValue cv{};
    cv.color.float32[0] = 0.0f;
    cv.color.float32[1] = 0.0f;
    cv.color.float32[2] = 0.0f;
    cv.color.float32[3] = 0.0f;
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = t.rp;
    bi.framebuffer = t.fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = 1;
    bi.pClearValues = &cv;
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, static_cast<uint32_t>(verts.size()), 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(c.cb, t.color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           t.readback.buffer, 1, &region);
    c.submit();
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    c.destroy_buffer(vb);
    return px;
}

bool expect_region(const std::vector<uint8_t>& px, const char* label,
                   bool (*pred)(uint32_t, uint32_t),
                   uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    if (px.size() != kImageBytes) return false;
    size_t bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = px.data() + (static_cast<size_t>(y) * kW + x) * 4;
            const uint8_t er = pred(x, y) ? r : 0;
            const uint8_t eg = pred(x, y) ? g : 0;
            const uint8_t eb = pred(x, y) ? b : 0;
            const uint8_t ea = pred(x, y) ? a : 0;
            if (p[0] != er || p[1] != eg || p[2] != eb || p[3] != ea) ++bad;
        }
    }
    if (bad)
        std::fprintf(stderr, "%s: %zu pixel mismatches\n", label, bad);
    return bad == 0;
}

void write_dump(const std::string& dir, const char* name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

bool pred_bottom(uint32_t x, uint32_t y) { (void)x; return y >= kH / 2; }
bool pred_bottomleft(uint32_t x, uint32_t y) {
    return x < kW / 2 && y >= kH / 2;
}
bool pred_right(uint32_t x, uint32_t y) {
    (void)y;
    return x >= kW / 2;
}

bool test_contract() {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_phys, &props);
    EXPECT(props.limits.maxClipDistances == 8,
           "maxClipDistances advertised as 8");
    EXPECT(props.limits.maxCullDistances == 8,
           "maxCullDistances advertised as 8");
    EXPECT(props.limits.maxCombinedClipAndCullDistances == 8,
           "maxCombinedClipAndCullDistances advertised as 8");
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(g_phys, &f);
    EXPECT(f.shaderClipDistance == VK_TRUE,
           "shaderClipDistance advertised");
    EXPECT(f.shaderCullDistance == VK_TRUE,
           "shaderCullDistance advertised");
    // Both features are core 1.0; requesting either at device creation is
    // accepted independently.
    for (int mask = 0; mask < 4; ++mask) {
        VkDevice d = VK_NULL_HANDLE;
        VkResult r = create_device_probe(mask & 1, mask & 2, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "device creation captures shaderClipDistance/"
               "shaderCullDistance from VkPhysicalDeviceFeatures");
        if (d) vkDestroyDevice(d, nullptr);
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        VkResult r = create_device_probe_features2(true, true, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "device creation captures shaderClipDistance/"
               "shaderCullDistance from VkPhysicalDeviceFeatures2");
        if (d) vkDestroyDevice(d, nullptr);
    }
    return true;
}

bool test_negative_pipelines() {
    // Device with both features disabled rejects clip and cull shaders.
    {
        VkDevice dev = VK_NULL_HANDLE;
        VK_CHECK(create_device_probe(false, false, &dev));
        Ctx c;
        c.attach(dev);
        Target t;
        make_target(c, &t);
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_basic.vert.spv",
                             AURORA_SPV_DIR "/core_rast.frag.spv",
                             &p) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "ClipDistance pipeline rejected without shaderClipDistance");
        EXPECT(make_pipeline(c, t.rp,
                             AURORA_SPV_DIR "/clip_cull_discard.vert.spv",
                             AURORA_SPV_DIR "/core_rast.frag.spv",
                             &p) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "CullDistance pipeline rejected without shaderCullDistance");
        EXPECT(make_pipeline(c, t.rp, AURORA_SPV_DIR "/core_rast.vert.spv",
                             AURORA_SPV_DIR "/core_rast.frag.spv",
                             &p) == VK_SUCCESS,
               "ordinary pipeline still created on feature-disabled device");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        destroy_target(c, t);
        c.destroy();
    }
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(true, true, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    VkPipeline p = VK_NULL_HANDLE;
    EXPECT(make_pipeline(c, t.rp,
                         AURORA_SPV_DIR "/clip_bad_combined.vert.spv",
                         AURORA_SPV_DIR "/core_rast.frag.spv",
                         &p) != VK_SUCCESS && p == VK_NULL_HANDLE,
           "combined ClipDistance+CullDistance >8 rejected loudly");
    EXPECT(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_basic.vert.spv",
                         AURORA_SPV_DIR "/clip_bad_frag.frag.spv",
                         &p) != VK_SUCCESS && p == VK_NULL_HANDLE,
           "fragment gl_ClipDistance input rejected loudly");
    destroy_target(c, t);
    c.destroy();
    return true;
}

bool test_rendering(const std::string& outdir) {
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(true, true, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    bool ok = true;
    const char* fs = AURORA_SPV_DIR "/core_rast.frag.spv";

    // Basic clip plane y >= 0: NDC y >= 0 keeps the bottom half, the top half clips.
    {
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_basic.vert.spv",
                               fs, &p));
        auto px = draw(c, t, p, fullscreen_quad(51 / 255.0f, 102 / 255.0f,
                                                153 / 255.0f));
        ok = expect_region(px, "clip_basic", pred_bottom, 51, 102, 153, 255) && ok;
        write_dump(outdir, "clip_basic.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }
    // Two clip planes y >= 0 and x <= 0: bottom-left quadrant kept.
    {
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_multi.vert.spv",
                               fs, &p));
        auto px = draw(c, t, p, fullscreen_quad(1.0f, 0.5f, 0.25f));
        ok = expect_region(px, "clip_multi", pred_bottomleft, 255, 128, 64,
                           255) && ok;
        write_dump(outdir, "clip_multi.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }
    // Clip+cull with positive cull distance: clip works, cull keeps it.
    {
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_cull.vert.spv",
                               fs, &p));
        auto px = draw(c, t, p, fullscreen_quad(0.25f, 0.75f, 0.5f));
        ok = expect_region(px, "clip_cull", pred_bottom, 64, 191, 128, 255) && ok;
        write_dump(outdir, "clipcull.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }
    // Negative cull distance discards the red left primitive; the green
    // right primitive has positive cull distance and survives.
    {
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp,
                               AURORA_SPV_DIR "/clip_cull_discard.vert.spv",
                               fs, &p));
        std::vector<Vtx> v = {
            vtx(-1, -1, 1, 0, 0), vtx(0, -1, 1, 0, 0), vtx(0, 1, 1, 0, 0),
            vtx(-1, -1, 1, 0, 0), vtx(0, 1, 1, 0, 0), vtx(-1, 1, 1, 0, 0),
            vtx(0, -1, 0, 1, 0), vtx(1, -1, 0, 1, 0), vtx(1, 1, 0, 1, 0),
            vtx(0, -1, 0, 1, 0), vtx(1, 1, 0, 1, 0), vtx(0, 1, 0, 1, 0)};
        auto px = draw(c, t, p, v);
        ok = expect_region(px, "clip_cull_discard", pred_right, 0, 255, 0,
                           255) && ok;
        write_dump(outdir, "cull_bar.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }
    // Clipping interpolates all attributes across the new edge: the colour
    // varies linearly with NDC position inside the clipped region.
    {
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, AURORA_SPV_DIR "/clip_interp.vert.spv",
                               fs, &p));
        auto px = draw(c, t, p, fullscreen_quad(1, 1, 1));
        size_t bad = 0;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                // Clip plane ndc_x + ndc_y - 0.25 >= 0 is x + y >= 17 for
                // pixel centres in a 16x16 target; avoid the boundary rows.
                const int sum = static_cast<int>(x) + static_cast<int>(y);
                const bool inside = sum >= 19;
                const bool outside = sum <= 14;
                if (!inside && !outside) continue;
                const uint8_t* q =
                    px.data() + (static_cast<size_t>(y) * kW + x) * 4;
                if (outside) {
                    if (q[0] || q[1] || q[2] || q[3]) ++bad;
                    continue;
                }
                const int er = static_cast<int>(
                    std::lround(((x + 0.5f) / kW) * 255.0f));
                const int eg = static_cast<int>(
                    std::lround(((y + 0.5f) / kH) * 255.0f));
                const int eb = 128;
                if (std::abs(int(q[0]) - er) > 4 ||
                    std::abs(int(q[1]) - eg) > 4 ||
                    std::abs(int(q[2]) - eb) > 4 || q[3] != 255)
                    ++bad;
            }
        }
        if (bad) std::fprintf(stderr, "clip_interp: %zu mismatches\n", bad);
        ok = bad == 0 && ok;
        write_dump(outdir, "clip_interp.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    destroy_target(c, t);
    c.destroy();
    return ok;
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
    const std::string outdir = [] {
        const char* s = std::getenv("AURORA_VK_CLIP_DISTANCE_OUT");
        return s ? std::string(s) : std::string();
    }();
    bool ok = test_contract();
    ok = test_negative_pipelines() && ok;
    ok = test_rendering(outdir) && ok;
    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_clip_distance: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_clip_distance: PASS\n");
    return 0;
}
