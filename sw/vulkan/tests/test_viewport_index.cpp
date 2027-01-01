// Core Vulkan 1.2 shaderOutputViewportIndex / multiViewport tests.
//
// Exercises extension/feature enumeration and device enablement, pipeline and
// shader validation gating (missing feature, unsupported fragment input/output
// builtins, declaration-only vertex output), static and dynamic-count
// viewport/scissor slot arrays, per-primitive BuiltIn ViewportIndex selection
// with provoking-vertex rules, out-of-range primitive discard, and all 16
// slots on both RefBackend and the RTL SimBackend.  Positive colour targets
// are dumped to AURORA_VK_VIEWPORT_INDEX_OUT for the byte-exact differential.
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
    int32_t vp;
    int32_t pad;
};
static_assert(offsetof(Vtx, pos) == 0, "pos");
static_assert(offsetof(Vtx, color) == 16, "color");
static_assert(offsetof(Vtx, vp) == 32, "vp");
static_assert(sizeof(Vtx) == 40, "stride");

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

    bool begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        return true;
    }

    bool submit() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        return true;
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

VkResult create_device_probe_full(bool multi_viewport, bool vp_index,
                                  bool layer, bool enable_ext,
                                  VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.shaderOutputViewportIndex = vp_index ? VK_TRUE : VK_FALSE;
    f12.shaderOutputLayer = layer ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features.multiViewport = multi_viewport ? VK_TRUE : VK_FALSE;
    f2.features.largePoints = VK_TRUE;
    f2.pNext = &f12;
    const char* exts[] = {"VK_EXT_shader_viewport_index_layer"};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (enable_ext) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
    }
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

VkResult create_device_probe(bool multi_viewport, bool vp_index,
                             bool layer, VkDevice* out) {
    return create_device_probe_full(multi_viewport, vp_index, layer, false,
                                    out);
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

struct PipeDesc {
    const char* vs_path = AURORA_SPV_DIR "/viewport_index.vert.spv";
    const char* fs_path = AURORA_SPV_DIR "/core_rast.frag.spv";
    std::vector<VkViewport> vps;
    std::vector<VkRect2D> scs;
    std::vector<VkDynamicState> dyn;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
};

VkResult make_pipeline(Ctx& c, VkRenderPass rp, const PipeDesc& d,
                       VkPipeline* out, std::string* err_note = nullptr) {
    (void)err_note;
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(c.device, d.vs_path);
    VkShaderModule fs = make_module(c.device, d.fs_path);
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
    VkVertexInputAttributeDescription attrs[3]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vtx, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vtx, color))};
    attrs[2] = {2, 0, VK_FORMAT_R32_SINT,
                static_cast<uint32_t>(offsetof(Vtx, vp))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 3;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = d.topology;

    bool dyn_vp_count = false, dyn_sc_count = false;
    for (VkDynamicState ds : d.dyn) {
        if (ds == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
            dyn_vp_count = true;
        if (ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
            dyn_sc_count = true;
    }
    std::vector<VkViewport> vps = d.vps;
    std::vector<VkRect2D> scs = d.scs;
    if (vps.empty()) vps.assign(1, VkViewport{0, 0, float(kW), float(kH), 0, 1});
    if (scs.empty()) scs.assign(1, VkRect2D{{0, 0}, {kW, kH}});
    VkPipelineViewportStateCreateInfo vpsci{};
    vpsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    // VUID-VkPipelineViewportStateCreateInfo-viewportCount/scissorCount-04135/
    // 04136: with the corresponding *_WITH_COUNT dynamic state the pipeline
    // static count must be zero and the pointer ignored.
    vpsci.viewportCount =
        dyn_vp_count ? 0u : static_cast<uint32_t>(vps.size());
    vpsci.pViewports = dyn_vp_count ? nullptr : vps.data();
    vpsci.scissorCount =
        dyn_sc_count ? 0u : static_cast<uint32_t>(scs.size());
    vpsci.pScissors = dyn_sc_count ? nullptr : scs.data();
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineDynamicStateCreateInfo dsi{};
    dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsi.dynamicStateCount = static_cast<uint32_t>(d.dyn.size());
    dsi.pDynamicStates = d.dyn.empty() ? nullptr : d.dyn.data();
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
    ci.pDynamicState = d.dyn.empty() ? nullptr : &dsi;
    ci.layout = c.layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    return r;
}

Vtx vertex(float x, float y, float r, float g, float b, int32_t vp) {
    Vtx v{};
    v.pos[0] = x;
    v.pos[1] = y;
    v.pos[2] = 0.0f;
    v.pos[3] = 1.0f;
    v.color[0] = r;
    v.color[1] = g;
    v.color[2] = b;
    v.color[3] = 1.0f;
    v.vp = vp;
    return v;
}

void append_quad(std::vector<Vtx>& out, float r, float g, float b, int32_t vp) {
    out.push_back(vertex(-1, -1, r, g, b, vp));
    out.push_back(vertex(1, -1, r, g, b, vp));
    out.push_back(vertex(1, 1, r, g, b, vp));
    out.push_back(vertex(-1, -1, r, g, b, vp));
    out.push_back(vertex(1, 1, r, g, b, vp));
    out.push_back(vertex(-1, 1, r, g, b, vp));
}

std::vector<uint8_t> draw_quad_prims(
    Ctx& c, Target& t, VkPipeline pipe, const std::vector<Vtx>& verts,
    const std::vector<VkDynamicState>& dyn, const VkViewport* dyn_vps,
    uint32_t dyn_vp_count, const VkRect2D* dyn_scs, uint32_t dyn_sc_count,
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) {
    (void)topology;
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
    for (VkDynamicState ds : dyn) {
        if (ds == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
            vkCmdSetViewportWithCount(c.cb, dyn_vp_count, dyn_vps);
        if (ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
            vkCmdSetScissorWithCount(c.cb, dyn_sc_count, dyn_scs);
    }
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

struct Cell {
    uint32_t x, y, w, h;
    uint8_t r, g, b, a;
};

bool check_cells(const std::vector<uint8_t>& px, const std::vector<Cell>& cells,
                 const char* label, bool all_other_zero) {
    std::vector<uint8_t> expect(kImageBytes, 0);
    for (const Cell& cell : cells) {
        for (uint32_t y = cell.y; y < cell.y + cell.h; ++y) {
            for (uint32_t x = cell.x; x < cell.x + cell.w; ++x) {
                uint8_t* p = expect.data() +
                             (static_cast<size_t>(y) * kW + x) * 4;
                p[0] = cell.r;
                p[1] = cell.g;
                p[2] = cell.b;
                p[3] = cell.a;
            }
        }
    }
    if (px.size() != expect.size()) {
        std::fprintf(stderr, "%s: bad image size %zu\n", label, px.size());
        return false;
    }
    if (all_other_zero && px == expect) return true;
    size_t mismatches = 0;
    size_t first = 0;
    for (size_t i = 0; i < px.size(); i += 4) {
        const uint32_t x = static_cast<uint32_t>((i / 4) % kW);
        const uint32_t y = static_cast<uint32_t>((i / 4) / kW);
        bool in_any = false;
        for (const Cell& cell : cells)
            if (x >= cell.x && x < cell.x + cell.w && y >= cell.y &&
                y < cell.y + cell.h)
                in_any = true;
        if (!in_any && !all_other_zero) continue;
        if (std::memcmp(px.data() + i, expect.data() + i, 4) != 0) {
            if (mismatches == 0) first = i / 4;
            ++mismatches;
        }
    }
    if (mismatches != 0)
        std::fprintf(stderr, "%s: %zu pixel mismatches, first (%zu,%zu)\n",
                     label, mismatches, first % kW, first / kW);
    return mismatches == 0;
}

void write_dump(const std::string& dir, const char* name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

std::vector<VkViewport> quad_viewports(bool full) {
    std::vector<VkViewport> v;
    if (full) {
        for (int i = 0; i < 4; ++i)
            v.push_back(VkViewport{0, 0, float(kW), float(kH), 0, 1});
    } else {
        v.push_back(VkViewport{0, 0, 8, 8, 0, 1});
        v.push_back(VkViewport{8, 0, 8, 8, 0, 1});
        v.push_back(VkViewport{0, 8, 8, 8, 0, 1});
        v.push_back(VkViewport{8, 8, 8, 8, 0, 1});
    }
    return v;
}

std::vector<VkRect2D> quadrant_scissors() {
    return {VkRect2D{{0, 0}, {8, 8}}, VkRect2D{{8, 0}, {8, 8}},
            VkRect2D{{0, 8}, {8, 8}}, VkRect2D{{8, 8}, {8, 8}}};
}

bool test_contract() {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  exts.data()));
    bool has_ext = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_shader_viewport_index_layer") == 0)
            has_ext = true;
    EXPECT(has_ext,
           "VK_EXT_shader_viewport_index_layer advertised with both features");

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2);
    EXPECT(f12.shaderOutputViewportIndex == VK_TRUE,
           "Vulkan 1.2 shaderOutputViewportIndex advertised");
    EXPECT(f12.shaderOutputLayer == VK_TRUE,
           "Vulkan 1.2 shaderOutputLayer advertised");
    EXPECT(f2.features.multiViewport == VK_TRUE,
           "multiViewport remains advertised");

    VkDevice d = VK_NULL_HANDLE;
    EXPECT(create_device_probe(true, true, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "device enables core Vulkan 1.2 shaderOutputViewportIndex");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe(true, true, true, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "device enables core Vulkan 1.2 shaderOutputLayer");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe(true, false, true, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "device enables shaderOutputLayer without shaderOutputViewportIndex");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe_full(true, false, false, true, &d) ==
               VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "VK_EXT_shader_viewport_index_layer enables both features");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe_full(false, false, false, true, &d) ==
               VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "extension enablement does not require multiViewport at device "
           "creation (extension requires the advertised feature)");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe(true, false, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "device without shader outputs created for negative pipeline tests");
    if (d) vkDestroyDevice(d, nullptr);
    return true;
}

bool test_negative_pipelines() {
    // Missing shaderOutputViewportIndex feature rejects a pipeline whose
    // vertex shader writes gl_ViewportIndex.
    {
        VkDevice dev = VK_NULL_HANDLE;
        VK_CHECK(create_device_probe(true, false, false, &dev));
        Ctx c;
        c.attach(dev);
        Target t;
        make_target(c, &t);
        PipeDesc d;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, d, &p);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && p == VK_NULL_HANDLE,
               "ViewportIndex pipeline rejected without feature");
        // A vertex-only shader without ViewportIndex still creates.
        PipeDesc ok;
        ok.vs_path = AURORA_SPV_DIR "/core_rast.vert.spv";
        ok.vps = quad_viewports(false);
        ok.scs = quadrant_scissors();
        VkPipeline p2 = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp, ok, &p2) == VK_SUCCESS,
               "ordinary pipeline still created on feature-disabled device");
        if (p2) vkDestroyPipeline(c.device, p2, nullptr);
        destroy_target(c, t);
        c.destroy();
    }

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(true, true, false, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    auto expect_reject = [&](const char* vs, const char* fs,
                             const char* label) {
        PipeDesc d;
        d.vs_path = vs;
        d.fs_path = fs;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, d, &p);
        EXPECT(r != VK_SUCCESS && p == VK_NULL_HANDLE, label);
        if (p) vkDestroyPipeline(c.device, p, nullptr);
    };
    expect_reject(AURORA_SPV_DIR "/viewport_index.vert.spv",
                  AURORA_SPV_DIR "/viewport_index_frag_in.frag.spv",
                  "fragment ViewportIndex input rejected loudly");
    expect_reject(AURORA_SPV_DIR "/viewport_index.vert.spv",
                  AURORA_SPV_DIR "/vp_index_frag_out.spv",
                  "fragment ViewportIndex output rejected loudly");
    expect_reject(AURORA_SPV_DIR "/vp_index_unwritten_vert.spv",
                  AURORA_SPV_DIR "/core_rast.frag.spv",
                  "vertex ViewportIndex declaration without write rejected");
    expect_reject(AURORA_SPV_DIR "/multiview_layer.vert.spv",
                  AURORA_SPV_DIR "/core_rast.frag.spv",
                  "gl_Layer output rejected without shaderOutputLayer");
    expect_reject(AURORA_SPV_DIR "/layer_unwritten_vert.spv",
                  AURORA_SPV_DIR "/core_rast.frag.spv",
                  "vertex Layer declaration without write rejected");
    expect_reject(AURORA_SPV_DIR "/layer_nocap_vert.spv",
                  AURORA_SPV_DIR "/core_rast.frag.spv",
                  "vertex Layer output without ShaderLayer capability rejected");
    expect_reject(AURORA_SPV_DIR "/core_rast.vert.spv",
                  AURORA_SPV_DIR "/layer_frag_out.spv",
                  "fragment Layer output rejected loudly");
    destroy_target(c, t);
    c.destroy();
    return true;
}

bool test_rendering(const std::string& outdir) {
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(true, true, false, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    bool ok = true;

    // 1: static 4 viewport + scissor slots, one primitive per slot.
    {
        PipeDesc d;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, d, &p));
        std::vector<Vtx> v;
        append_quad(v, 1, 0, 0, 0);
        append_quad(v, 0, 1, 0, 1);
        append_quad(v, 0, 0, 1, 2);
        append_quad(v, 1, 1, 0, 3);
        std::vector<uint8_t> px =
            draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
        std::vector<Cell> cells = {
            {0, 0, 8, 8, 255, 0, 0, 255},
            {8, 0, 8, 8, 0, 255, 0, 255},
            {0, 8, 8, 8, 0, 0, 255, 255},
            {8, 8, 8, 8, 255, 255, 0, 255}};
        ok = check_cells(px, cells, "static4", true) && ok;
        write_dump(outdir, "static4.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // 2: static 4 scissors with identical full-screen viewports: scissor-slot
    // selection independent of viewport transform.
    {
        PipeDesc d;
        d.vps = quad_viewports(true);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, d, &p));
        std::vector<Vtx> v;
        append_quad(v, 1, 0, 0, 0);
        append_quad(v, 0, 1, 0, 1);
        append_quad(v, 0, 0, 1, 2);
        append_quad(v, 1, 1, 0, 3);
        std::vector<uint8_t> px =
            draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
        std::vector<Cell> cells = {
            {0, 0, 8, 8, 255, 0, 0, 255},
            {8, 0, 8, 8, 0, 255, 0, 255},
            {0, 8, 8, 8, 0, 0, 255, 255},
            {8, 8, 8, 8, 255, 255, 0, 255}};
        ok = check_cells(px, cells, "scissor4", true) && ok;
        write_dump(outdir, "scissor4.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // 3: provoking-vertex selection. Two triangles with differing per-vertex
    // ViewportIndex values; Vulkan's default provoking vertex is the FIRST
    // vertex, so only that vertex's slot is used.
    {
        PipeDesc d;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, d, &p));
        std::vector<Vtx> v;
        const float pts[3][2] = {{-1, -1}, {1, -1}, {-1, 1}};
        const int32_t green_idx[3] = {0, 1, 2};  // provoking first -> slot 0
        for (int i = 0; i < 3; ++i)
            v.push_back(vertex(pts[i][0], pts[i][1], 0, 1, 0,
                               green_idx[i]));
        const int32_t red_idx[3] = {2, 1, 0};  // provoking first -> slot 2
        for (int i = 0; i < 3; ++i)
            v.push_back(vertex(pts[i][0], pts[i][1], 1, 0, 0,
                               red_idx[i]));
        std::vector<uint8_t> px =
            draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
        bool green_in0 = false, green_elsewhere = false;
        bool red_in2 = false, red_elsewhere = false;
        bool other_nonzero = false;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const uint8_t* q =
                    &px[(static_cast<size_t>(y) * kW + x) * 4];
                const bool is_green =
                    q[0] == 0 && q[1] == 255 && q[2] == 0 && q[3] == 255;
                const bool is_red =
                    q[0] == 255 && q[1] == 0 && q[2] == 0 && q[3] == 255;
                const bool is_zero =
                    q[0] == 0 && q[1] == 0 && q[2] == 0 && q[3] == 0;
                if (is_green) {
                    if (x < 8 && y < 8) green_in0 = true;
                    else green_elsewhere = true;
                } else if (is_red) {
                    if (x < 8 && y >= 8) red_in2 = true;
                    else red_elsewhere = true;
                } else if (!is_zero) {
                    other_nonzero = true;
                }
            }
        }
        EXPECT(green_in0 && red_in2 && !green_elsewhere && !red_elsewhere &&
                   !other_nonzero,
               "default first provoking vertex selects the viewport/scissor slot");
        write_dump(outdir, "provoking.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // 4: out-of-range (negative and >= viewportCount) primitives discarded;
    // valid slots around them still draw.
    {
        PipeDesc d;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, d, &p));
        std::vector<Vtx> v;
        append_quad(v, 0, 1, 0, 1);    // slot 1 green
        append_quad(v, 1, 0, 0, 4);    // out of range
        append_quad(v, 1, 0, 0, -1);   // negative
        append_quad(v, 1, 0, 0, 15);   // out of range
        append_quad(v, 0, 0, 1, 3);    // slot 3 blue
        std::vector<uint8_t> px =
            draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
        std::vector<Cell> cells = {
            {8, 0, 8, 8, 0, 255, 0, 255},
            {8, 8, 8, 8, 0, 0, 255, 255}};
        ok = check_cells(px, cells, "out_of_range", true) && ok;
        write_dump(outdir, "out_of_range.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // 5: all 16 viewport/scissor slots with distinct per-primitive colours.
    {
        PipeDesc d;
        for (int i = 0; i < 16; ++i) {
            d.vps.push_back(VkViewport{float((i % 4) * 4),
                                       float((i / 4) * 4), 4, 4, 0, 1});
            d.scs.push_back(
                VkRect2D{{static_cast<int32_t>((i % 4) * 4),
                          static_cast<int32_t>((i / 4) * 4)}, {4, 4}});
        }
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, d, &p));
        std::vector<Vtx> v;
        std::vector<Cell> cells;
        for (int i = 0; i < 16; ++i) {
            const float r = (i & 1) ? 1.0f : 0.0f;
            const float g = float((i >> 1) & 3) * (85.0f / 255.0f);
            const float b = (i >> 3) ? 1.0f : 0.0f;
            append_quad(v, r, g, b, i);
            cells.push_back({static_cast<uint32_t>((i % 4) * 4),
                             static_cast<uint32_t>((i / 4) * 4), 4, 4,
                             static_cast<uint8_t>(i & 1 ? 255 : 0),
                             static_cast<uint8_t>(((i >> 1) & 3) * 85),
                             static_cast<uint8_t>((i >> 3) ? 255 : 0), 255});
        }
        std::vector<uint8_t> px =
            draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
        ok = check_cells(px, cells, "slots16", true) && ok;
        write_dump(outdir, "slots16.bin", px);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // 5b: combined gl_PointSize + gl_ViewportIndex vertex output layout
    // (PointSize slot 16, ViewportIndex slot 32, varyings from 48), which
    // also exercises the trailing point-size + scissor record lines on RTL.
    {
        PipeDesc d;
        d.vs_path = AURORA_SPV_DIR "/viewport_index_pointsize.vert.spv";
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, d, &p);
        EXPECT(r == VK_SUCCESS, "PointSize+ViewportIndex pipeline created");
        if (r == VK_SUCCESS) {
            std::vector<Vtx> v;
            append_quad(v, 1, 0, 0, 0);
            append_quad(v, 0, 1, 0, 1);
            append_quad(v, 0, 0, 1, 2);
            append_quad(v, 1, 1, 0, 3);
            std::vector<uint8_t> px =
                draw_quad_prims(c, t, p, v, {}, nullptr, 0, nullptr, 0);
            std::vector<Cell> cells = {
                {0, 0, 8, 8, 255, 0, 0, 255},
                {8, 0, 8, 8, 0, 255, 0, 255},
                {0, 8, 8, 8, 0, 0, 255, 255},
                {8, 8, 8, 8, 255, 255, 0, 255}};
            ok = check_cells(px, cells, "pointsize_slots", true) && ok;
            write_dump(outdir, "pointsize_slots.bin", px);
            vkDestroyPipeline(c.device, p, nullptr);
        } else {
            ok = false;
        }
    }

    // 6: dynamic viewport/scissor WITH_COUNT forms on a pipeline with zero
    // static counts (VUID-04135/04136), selecting slots per primitive.
    {
        PipeDesc d;
        d.vps = quad_viewports(false);
        d.scs = quadrant_scissors();
        d.dyn = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                 VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, d, &p);
        EXPECT(r == VK_SUCCESS, "dynamic count pipeline created");
        if (r == VK_SUCCESS) {
            std::vector<Vtx> v;
            append_quad(v, 1, 0, 0, 0);
            append_quad(v, 0, 1, 0, 1);
            append_quad(v, 0, 0, 1, 2);
            append_quad(v, 1, 1, 0, 3);
            std::vector<VkViewport> vps = quad_viewports(false);
            std::vector<VkRect2D> scs = quadrant_scissors();
            std::vector<uint8_t> px =
                draw_quad_prims(c, t, p, v, d.dyn, vps.data(),
                                static_cast<uint32_t>(vps.size()),
                                scs.data(),
                                static_cast<uint32_t>(scs.size()));
            std::vector<Cell> cells = {
                {0, 0, 8, 8, 255, 0, 0, 255},
                {8, 0, 8, 8, 0, 255, 0, 255},
                {0, 8, 8, 8, 0, 0, 255, 255},
                {8, 8, 8, 8, 255, 255, 0, 255}};
            ok = check_cells(px, cells, "dynamic_count", true) && ok;
            write_dump(outdir, "dynamic_count.bin", px);
            vkDestroyPipeline(c.device, p, nullptr);
        } else {
            ok = false;
        }
    }

    // 7: VK_EXT_shader_viewport_index_layer device (extension name only,
    // no Vulkan 1.2 feature bits) renders a vertex Layer output through the
    // pre-1.2 SPV_EXT ShaderViewportIndexLayerEXT capability shader.
    {
        VkDevice ext_dev = VK_NULL_HANDLE;
        VK_CHECK(create_device_probe_full(true, false, false, true, &ext_dev));
        Ctx ec;
        ec.attach(ext_dev);
        Target et;
        make_target(ec, &et);
        PipeDesc d;
        d.vs_path = AURORA_SPV_DIR "/layer_ext.vert.spv";
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(ec, et.rp, d, &p);
        EXPECT(r == VK_SUCCESS, "extension-only device Layer pipeline created");
        if (r == VK_SUCCESS) {
            std::vector<Vtx> v;
            append_quad(v, 0, 1, 0, 0);
            std::vector<uint8_t> px =
                draw_quad_prims(ec, et, p, v, {}, nullptr, 0, nullptr, 0);
            std::vector<Cell> cells = {
                {0, 0, kW, kH, 0, 255, 0, 255}};
            ok = check_cells(px, cells, "layer_ext", true) && ok;
            write_dump(outdir, "layer_ext.bin", px);
            vkDestroyPipeline(ec.device, p, nullptr);
        } else {
            ok = false;
        }
        destroy_target(ec, et);
        ec.destroy();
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
        const char* s = std::getenv("AURORA_VK_VIEWPORT_INDEX_OUT");
        return s ? std::string(s) : std::string();
    }();
    bool ok = test_contract();
    ok = test_negative_pipelines() && ok;
    ok = test_rendering(outdir) && ok;
    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_viewport_index: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_viewport_index: PASS\n");
    return 0;
}
