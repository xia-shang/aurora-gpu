// Core Vulkan 1.1 shaderDrawParameters host + shared RefBackend/RTL test.
//
// Covers VK_KHR_shader_draw_parameters / VkPhysicalDeviceShaderDrawParametersFeatures
// enumeration, device enablement and loud feature gating, the compiler
// declaration/type/stage negative matrix through vkCreateGraphicsPipelines,
// and positive draws that encode gl_BaseVertex, gl_BaseInstance and
// gl_DrawIndex exactly as RGBA8 bytes:
//   * direct non-indexed (firstVertex / firstInstance / zero values);
//   * instanced draws (firstInstance stays constant across instances);
//   * direct indexed draws (vertexOffset negative/positive);
//   * indirect and *Count indirect draws, indexed and non-indexed;
//   * vkCmdDrawMultiEXT / vkCmdDrawMultiIndexedEXT (draw index, firstVertex,
//     pVertexOffset override);
//   * secondary command buffer draw execution.
// Positive targets are dumped to AURORA_VK_DRAW_PARAMS_OUT for the
// RefBackend-vs-RTL byte-exact differential runner.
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
std::string g_outdir;

std::vector<uint8_t> read_file(const std::string& path) {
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

struct V2 {
    float x;
    float y;
};

// Small centred quad; the pack/draw-index shaders scale it to 0.4 NDC and
// shift it to columns centred at pixels 2, 6, 10, 14 for draw indices 0..3.
const V2 kSmallQuad[6] = {
    {-0.8f, -0.8f}, {0.8f, -0.8f}, {0.8f, 0.8f},
    {-0.8f, -0.8f}, {0.8f, 0.8f},  {-0.8f, 0.8f},
};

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
        layout = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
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
        ai.memoryTypeIndex = find_mem(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0,
                             &b.mapped));
        std::memset(b.mapped, 0, static_cast<size_t>(size));
        return b;
    }

    Buffer upload(VkBufferUsageFlags usage, const void* data,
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
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &rp));
    return rp;
}

void make_target(Ctx& c, Target* out) {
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
    ii.usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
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

void record_readback(Ctx& c, const Target& t) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(c.cb, t.color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           t.readback.buffer, 1, &region);
}

std::vector<uint8_t> finish_readback(const Target& t) {
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    return px;
}

VkShaderModule make_module(VkDevice dev, const std::string& path) {
    const std::vector<uint8_t> code = read_file(path);
    if (code.empty() || (code.size() % 4) != 0) {
        std::fprintf(stderr, "cannot read shader %s\n", path.c_str());
        std::exit(1);
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    const VkResult r = vkCreateShaderModule(dev, &ci, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule(%s) -> %d\n",
                     path.c_str(), static_cast<int>(r));
        std::exit(1);
    }
    return m;
}

VkResult make_pipeline_raw(VkDevice device, VkPipelineLayout layout,
                           VkRenderPass rp, const std::string& vs_path,
                           const std::string& fs_path, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(device, vs_path);
    VkShaderModule fs = make_module(device, fs_path);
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
        0, sizeof(V2), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr{
        0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 1;
    vis.pVertexAttributeDescriptions = &attr;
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
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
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
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    const VkResult r = vkCreateGraphicsPipelines(
        device, VK_NULL_HANDLE, 1, &ci, nullptr, out);
    vkDestroyShaderModule(device, vs, nullptr);
    vkDestroyShaderModule(device, fs, nullptr);
    return r;
}

VkResult make_pipeline(Ctx& c, const Target& t, VkPipeline* out) {
    return make_pipeline_raw(c.device, c.layout, t.rp,
                             std::string(AURORA_SPV_DIR) +
                                 "/draw_params_pack.vert.spv",
                             std::string(AURORA_SPV_DIR) +
                                 "/draw_params_pack.frag.spv",
                             out);
}

void begin_clear_pass(Ctx& c, const Target& t,
                      VkSubpassContents contents = VK_SUBPASS_CONTENTS_INLINE) {
    VkClearValue cv{};
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = t.rp;
    bi.framebuffer = t.fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = 1;
    bi.pClearValues = &cv;
    vkCmdBeginRenderPass(c.cb, &bi, contents);
}

void bind_draw_state(Ctx& c, VkPipeline pipe, VkBuffer vb) {
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb, &off);
}

template <typename F>
std::vector<uint8_t> render_dump(Ctx& c, Target& t, const char* dump,
                                 F record) {
    c.begin();
    begin_clear_pass(c, t);
    record();
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    std::vector<uint8_t> px = finish_readback(t);
    write_dump(dump, px);
    return px;
}

bool pixel_is(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
              int bv, int bi, int di, const char* label) {
    if (px.size() != kImageBytes || x >= kW || y >= kH) return false;
    const uint8_t* p =
        px.data() + (static_cast<size_t>(y) * kW + x) * 4;
    const int flags =
        (bv < 0 ? 1 : 0) | (bi < 0 ? 2 : 0) | (di < 0 ? 4 : 0);
    const uint8_t want[4] = {
        static_cast<uint8_t>(bv & 255), static_cast<uint8_t>(bi & 255),
        static_cast<uint8_t>(di & 255), static_cast<uint8_t>(128 + flags)};
    if (p[0] == want[0] && p[1] == want[1] && p[2] == want[2] &&
        p[3] == want[3])
        return true;
    std::fprintf(stderr,
                 "FAIL: %s at (%u,%u): got %u,%u,%u,%u want baseVertex=%d "
                 "baseInstance=%d drawIndex=%d (%u,%u,%u,%u)\n",
                 label, x, y, p[0], p[1], p[2], p[3], bv, bi, di, want[0],
                 want[1], want[2], want[3]);
    ++g_failures;
    return false;
}

bool pixel_clear(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
                 const char* label) {
    if (px.size() != kImageBytes || x >= kW || y >= kH) return false;
    const uint8_t* p =
        px.data() + (static_cast<size_t>(y) * kW + x) * 4;
    if (p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0) return true;
    std::fprintf(stderr, "FAIL: %s at (%u,%u) not clear: %u,%u,%u,%u\n",
                 label, x, y, p[0], p[1], p[2], p[3]);
    ++g_failures;
    return false;
}

void expect_draw(const std::vector<uint8_t>& px, int di, int bv, int bi,
                 const char* label) {
    pixel_is(px, static_cast<uint32_t>(2 + 4 * di), 8, bv, bi, di, label);
}

// Device creation options for the contract/feature-gating matrix.
struct DeviceOpts {
    bool enable_ext = false;
    bool sdp_struct = false;
    bool sdp_struct_value = true;
    bool sdp_struct_bad_value = false;
    bool v11_struct = false;
    bool v11_value = true;
    bool multi_draw_ext = false;
    bool multi_draw_feature = false;
    bool multi_draw_indirect = false;
    bool draw_indirect_first_instance = false;
};

VkResult create_device_probe(const DeviceOpts& o, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceShaderDrawParametersFeatures sdp{};
    sdp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
    sdp.shaderDrawParameters =
        o.sdp_struct_bad_value
            ? static_cast<VkBool32>(2)
            : (o.sdp_struct_value ? VK_TRUE : VK_FALSE);
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.shaderDrawParameters = o.v11_value ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceMultiDrawFeaturesEXT md{};
    md.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT;
    md.multiDraw = o.multi_draw_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 pf2{};
    pf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    pf2.features.multiDrawIndirect =
        o.multi_draw_indirect ? VK_TRUE : VK_FALSE;
    pf2.features.drawIndirectFirstInstance =
        o.draw_indirect_first_instance ? VK_TRUE : VK_FALSE;
    const char* exts[2] = {"VK_KHR_shader_draw_parameters",
                           "VK_EXT_multi_draw"};
    uint32_t ext_count = 0;
    if (o.enable_ext) exts[ext_count++] = "VK_KHR_shader_draw_parameters";
    if (o.multi_draw_ext) exts[ext_count++] = "VK_EXT_multi_draw";
    VkBaseOutStructure* tail = nullptr;
    VkBaseOutStructure* head = nullptr;
    auto append = [&](VkBaseOutStructure* s) {
        s->pNext = nullptr;
        if (!head) head = s;
        else tail->pNext = s;
        tail = s;
    };
    append(reinterpret_cast<VkBaseOutStructure*>(&pf2));
    if (o.multi_draw_feature)
        append(reinterpret_cast<VkBaseOutStructure*>(&md));
    if (o.v11_struct) append(reinterpret_cast<VkBaseOutStructure*>(&v11));
    if (o.sdp_struct) append(reinterpret_cast<VkBaseOutStructure*>(&sdp));
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ext_count;
    dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
    dci.pNext = head;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

// Extension/feature advertisement and device enablement.
bool test_contract() {
    bool ok = true;
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_shader_draw_parameters") ==
            0) {
            found = true;
            EXPECT(e.specVersion == 1,
                   "VK_KHR_shader_draw_parameters spec version 1");
        }
    }
    EXPECT(found, "VK_KHR_shader_draw_parameters advertised");
    {
        VkPhysicalDeviceShaderDrawParametersFeatures sdp{};
        sdp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        sdp.pNext = &v11;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &sdp;
        vkGetPhysicalDeviceFeatures2(g_phys, &f2);
        EXPECT(sdp.shaderDrawParameters == VK_TRUE,
               "VkPhysicalDeviceShaderDrawParametersFeatures advertised true");
        EXPECT(v11.shaderDrawParameters == VK_TRUE,
               "VkPhysicalDeviceVulkan11Features::shaderDrawParameters "
               "advertised true");
    }
    {
        VkPhysicalDeviceFeatures f{};
        vkGetPhysicalDeviceFeatures(g_phys, &f);
        EXPECT(f.multiDrawIndirect == VK_TRUE,
               "multiDrawIndirect advertised for multi-draw indirect");
        EXPECT(f.drawIndirectFirstInstance == VK_TRUE,
               "drawIndirectFirstInstance advertised for indirect "
               "firstInstance");
    }
    VkDevice d = VK_NULL_HANDLE;
    {
        DeviceOpts o;
        o.enable_ext = true;
        VkResult r = create_device_probe(o, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "device enables VK_KHR_shader_draw_parameters extension");
        if (d) vkDestroyDevice(d, nullptr);
    }
    d = VK_NULL_HANDLE;
    {
        DeviceOpts o;
        o.sdp_struct = true;
        VkResult r = create_device_probe(o, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "device enables shaderDrawParameters feature struct");
        if (d) vkDestroyDevice(d, nullptr);
    }
    d = VK_NULL_HANDLE;
    {
        DeviceOpts o;
        o.v11_struct = true;
        VkResult r = create_device_probe(o, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "device enables promoted Vulkan 1.1 shaderDrawParameters");
        if (d) vkDestroyDevice(d, nullptr);
    }
    d = VK_NULL_HANDLE;
    {
        DeviceOpts o;
        o.sdp_struct = true;
        o.sdp_struct_bad_value = true;
        VkResult r = create_device_probe(o, &d);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && d == VK_NULL_HANDLE,
               "non-boolean shaderDrawParameters rejected loudly");
        if (d) vkDestroyDevice(d, nullptr);
    }
    d = VK_NULL_HANDLE;
    {
        DeviceOpts o;
        o.enable_ext = true;
        o.v11_struct = true;
        o.v11_value = false;
        VkResult r = create_device_probe(o, &d);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && d == VK_NULL_HANDLE,
               "extension plus Vulkan11 struct with false feature rejected");
        if (d) vkDestroyDevice(d, nullptr);
    }
    std::printf("draw parameters contract PASS\n");
    return ok && g_failures == 0;
}

bool test_negative_pipelines() {
    const std::string dir = AURORA_SPV_DIR;
    const std::string good_fs = dir + "/draw_params_pack.frag.spv";
    const std::string solid_fs = dir + "/draw_params_solid.frag.spv";
    const std::string good_vs = dir + "/draw_params_pack.vert.spv";
    int failures_before = g_failures;

    // Feature disabled: valid shader pipeline is refused with
    // VK_ERROR_FEATURE_NOT_PRESENT.
    {
        DeviceOpts o;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT(create_device_probe(o, &dev) == VK_SUCCESS && dev,
               "create feature-disabled device for gate test");
        if (dev) {
            Ctx c;
            c.attach(dev);
            Target t;
            make_target(c, &t);
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = make_pipeline_raw(dev, c.layout, t.rp, good_vs,
                                           good_fs, &p);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && p == VK_NULL_HANDLE,
                   "shaderDrawParameters pipeline rejected without feature");
            if (p) vkDestroyPipeline(dev, p, nullptr);
            for (const char* file : {"draw_params_cap_only.spv",
                                     "draw_params_ext_only.spv"}) {
                VkPipeline cp = VK_NULL_HANDLE;
                const std::string path = dir + "/" + file;
                VkResult cr = make_pipeline_raw(dev, c.layout, t.rp, path,
                                                solid_fs, &cp);
                EXPECT(cr == VK_ERROR_FEATURE_NOT_PRESENT &&
                           cp == VK_NULL_HANDLE,
                       (std::string(file) +
                        " pipeline rejected without shaderDrawParameters "
                        "feature").c_str());
                if (cp) vkDestroyPipeline(dev, cp, nullptr);
            }
            destroy_target(c, t);
            c.destroy();
            vkDestroyDevice(dev, nullptr);
        }
    }
    // Extension-only enables pipeline creation.
    {
        DeviceOpts o;
        o.enable_ext = true;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT(create_device_probe(o, &dev) == VK_SUCCESS && dev,
               "create extension-only device for gate test");
        if (dev) {
            Ctx c;
            c.attach(dev);
            Target t;
            make_target(c, &t);
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = make_pipeline_raw(dev, c.layout, t.rp, good_vs,
                                           good_fs, &p);
            EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
                   "extension-only device creates shaderDrawParameters "
                   "pipeline");
            if (p) vkDestroyPipeline(dev, p, nullptr);
            for (const char* file : {"draw_params_cap_only.spv",
                                     "draw_params_ext_only.spv"}) {
                VkPipeline cp = VK_NULL_HANDLE;
                const std::string path = dir + "/" + file;
                VkResult cr = make_pipeline_raw(dev, c.layout, t.rp, path,
                                                solid_fs, &cp);
                EXPECT(cr == VK_SUCCESS && cp != VK_NULL_HANDLE,
                       (std::string(file) +
                        " pipeline accepted with shaderDrawParameters "
                        "extension").c_str());
                if (cp) vkDestroyPipeline(dev, cp, nullptr);
            }
            destroy_target(c, t);
            c.destroy();
            vkDestroyDevice(dev, nullptr);
        }
    }

    // Enabled feature: every malformed declaration/type/stage module is
    // rejected loudly at pipeline creation.
    {
        DeviceOpts o;
        o.sdp_struct = true;
        o.multi_draw_ext = true;
        o.multi_draw_feature = true;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT(create_device_probe(o, &dev) == VK_SUCCESS && dev,
               "create shaderDrawParameters device for negative matrix");
        if (dev) {
            Ctx c;
            c.attach(dev);
            Target t;
            make_target(c, &t);
            struct Negative {
                const char* file;
                const char* label;
            };
            const Negative kNeg[] = {
                {"draw_params_bad_frag.spv",
                 "fragment BaseVertex input rejected"},
                {"draw_params_bad_compute.spv",
                 "compute BaseInstance input rejected"},
                {"draw_params_bad_frag_out.spv",
                 "fragment BaseVertex output rejected"},
                {"draw_params_bad_float.spv",
                 "float BaseVertex rejected"},
                {"draw_params_bad_vec.spv",
                 "vector BaseInstance rejected"},
                {"draw_params_bad_i64.spv",
                 "int64 DrawIndex rejected"},
                {"draw_params_bad_alias.spv",
                 "BaseVertex/Location alias rejected"},
                {"draw_params_bad_index.spv",
                 "DrawIndex/Index alias rejected"},
                {"draw_params_bad_interp.spv",
                 "BaseInstance interpolation qualifier rejected"},
                {"draw_params_bad_dup_var.spv",
                 "duplicate BaseVertex declarations rejected"},
                {"draw_params_bad_dup_deco.spv",
                 "duplicate BuiltIn decoration rejected"},
                {"draw_params_bad_struct.spv",
                 "struct-member BaseVertex rejected"},
                {"draw_params_bad_store.spv",
                 "store to BaseInstance input rejected"},
                {"draw_params_bad_nocap.spv",
                 "BaseVertex without DrawParameters capability rejected"},
                {"draw_params_bad_load_type.spv",
                 "malformed BaseVertex OpLoad result type rejected"},
                {"draw_params_bad_geom.spv",
                 "geometry-stage draw-parameter builtin rejected"},
                {"draw_params_bad_tesc.spv",
                 "tessellation-control draw-parameter builtin rejected"},
                {"draw_params_bad_tese.spv",
                 "tessellation-evaluation draw-parameter builtin rejected"},
                {"draw_params_bad_vindex_frag.spv",
                 "fragment VertexIndex rejected"},
                {"draw_params_bad_vindex_vec.spv",
                 "vector VertexIndex rejected"},
                {"draw_params_bad_iindex_type.spv",
                 "float InstanceIndex rejected"},
                {"draw_params_bad_vindex_loc.spv",
                 "VertexIndex/Location alias rejected"},
                {"draw_params_bad_iindex_store.spv",
                 "store to InstanceIndex input rejected"},
                {"draw_params_bad_vindex_dup.spv",
                 "duplicate VertexIndex declarations rejected"},
                {"draw_params_bad_iindex_struct.spv",
                 "struct-member InstanceIndex rejected"},
                {"draw_params_bad_vindex_interp.spv",
                 "VertexIndex interpolation qualifier rejected"},
            };
            for (const Negative& n : kNeg) {
                VkPipeline p = VK_NULL_HANDLE;
                const std::string vs = dir + "/" + n.file;
                VkResult r =
                    make_pipeline_raw(dev, c.layout, t.rp, vs, good_fs, &p);
                EXPECT(r != VK_SUCCESS && r != VK_ERROR_OUT_OF_HOST_MEMORY &&
                           r != VK_ERROR_OUT_OF_DEVICE_MEMORY &&
                           p == VK_NULL_HANDLE,
                       n.label);
                if (p) vkDestroyPipeline(dev, p, nullptr);
            }
            destroy_target(c, t);
            c.destroy();
            vkDestroyDevice(dev, nullptr);
        }
    }
    const bool ok = g_failures == failures_before;
    if (ok) std::printf("draw parameters negative matrix PASS\n");
    return ok;
}

void test_positive_draws() {
    DeviceOpts o;
    o.sdp_struct = true;
    o.multi_draw_ext = true;
    o.multi_draw_feature = true;
    o.multi_draw_indirect = true;
    o.draw_indirect_first_instance = true;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(o, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, t, &pipe));

    // Four repeated small quads at vertex starts 0, 6, 12, 18.
    std::vector<V2> verts;
    for (int k = 0; k < 4; ++k)
        verts.insert(verts.end(), kSmallQuad, kSmallQuad + 6);
    Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts.data(),
                         verts.size() * sizeof(V2));
    // Index sequences mapped by negative/positive vertex offsets to the quad
    // at effective indices 6..11.
    const uint16_t idx_neg5[6] = {11, 12, 13, 14, 15, 16};
    const uint16_t idx_pos3[6] = {3, 4, 5, 6, 7, 8};
    const uint16_t idx_combo[12] = {11, 12, 13, 14, 15, 16,
                                    3,  4,  5,  6,  7,  8};
    Buffer ib_neg5 = c.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx_neg5,
                              sizeof idx_neg5);
    Buffer ib_pos3 = c.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx_pos3,
                              sizeof idx_pos3);
    Buffer ib_combo = c.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx_combo,
                               sizeof idx_combo);

    // 1. Direct non-indexed zero values (non-indexed / non-instanced case).
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "direct_nonindexed_zero.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDraw(c.cb, 6, 1, 0, 0);
            });
        expect_draw(px, 0, 0, 0, "direct non-indexed zero");
    }
    // 2. Direct non-indexed firstVertex/firstInstance.
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "direct_nonindexed_first_vertex.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDraw(c.cb, 6, 1, 6, 3);
            });
        expect_draw(px, 0, 6, 3, "direct non-indexed firstVertex=6 "
                                 "firstInstance=3");
    }
    // 3. Instancing: gl_BaseInstance stays firstInstance across instances.
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "direct_instanced.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDraw(c.cb, 6, 2, 6, 4);
            });
        expect_draw(px, 0, 6, 4, "instanced draw BaseInstance constant");
    }
    // 4. Direct indexed negative vertexOffset, zero firstInstance.
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "direct_indexed_negative_offset.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdBindIndexBuffer(c.cb, ib_neg5.buffer, 0,
                                     VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(c.cb, 6, 1, 0, -5, 0);
            });
        expect_draw(px, 0, -5, 0, "direct indexed vertexOffset=-5");
    }
    // 5. Direct indexed positive vertexOffset and nonzero firstInstance.
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "direct_indexed_positive_offset.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdBindIndexBuffer(c.cb, ib_pos3.buffer, 0,
                                     VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(c.cb, 6, 1, 0, 3, 2);
            });
        expect_draw(px, 0, 3, 2, "direct indexed vertexOffset=3 "
                                 "firstInstance=2");
    }
    // 6. Indirect non-indexed, two commands at distinct DrawIndex columns.
    {
        VkDrawIndirectCommand cmds[2]{};
        cmds[0].vertexCount = 6;
        cmds[0].instanceCount = 1;
        cmds[0].firstVertex = 0;
        cmds[0].firstInstance = 1;
        cmds[1].vertexCount = 6;
        cmds[1].instanceCount = 2;
        cmds[1].firstVertex = 6;
        cmds[1].firstInstance = 2;
        Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                              sizeof cmds);
        std::vector<uint8_t> px =
            render_dump(c, t, "indirect_nonindexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDrawIndirect(c.cb, ind.buffer, 0, 2,
                                  sizeof(VkDrawIndirectCommand));
            });
        expect_draw(px, 0, 0, 1, "indirect non-indexed draw 0");
        expect_draw(px, 1, 6, 2, "indirect non-indexed draw 1");
        c.destroy_buffer(ind);
    }
    // 7. Indirect count non-indexed (count < maxDrawCount, 2 draws).
    {
        VkDrawIndirectCommand cmds[3]{};
        cmds[0].vertexCount = 6;
        cmds[0].instanceCount = 1;
        cmds[0].firstVertex = 6;
        cmds[0].firstInstance = 3;
        cmds[1].vertexCount = 6;
        cmds[1].instanceCount = 1;
        cmds[1].firstVertex = 0;
        cmds[1].firstInstance = 4;
        cmds[2].vertexCount = 6;
        cmds[2].instanceCount = 1;
        cmds[2].firstVertex = 12;
        cmds[2].firstInstance = 5;
        const uint32_t count = 2;
        Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                              sizeof cmds);
        Buffer cb = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &count,
                             sizeof count);
        std::vector<uint8_t> px =
            render_dump(c, t, "indirect_count_nonindexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDrawIndirectCount(c.cb, ind.buffer, 0, cb.buffer, 0, 3,
                                       sizeof(VkDrawIndirectCommand));
            });
        expect_draw(px, 0, 6, 3, "indirect count non-indexed draw 0");
        expect_draw(px, 1, 0, 4, "indirect count non-indexed draw 1");
        c.destroy_buffer(ind);
        c.destroy_buffer(cb);
    }
    // 7b. Indirect with a skipped zero-instance command before a live one:
    // gl_DrawIndex is the command's original array index (1), not the
    // compacted executed-draw ordinal.
    {
        VkDrawIndirectCommand cmds[2]{};
        cmds[0].vertexCount = 6;
        cmds[0].instanceCount = 0;
        cmds[0].firstVertex = 6;
        cmds[0].firstInstance = 5;
        cmds[1].vertexCount = 6;
        cmds[1].instanceCount = 1;
        cmds[1].firstVertex = 0;
        cmds[1].firstInstance = 2;
        Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                              sizeof cmds);
        std::vector<uint8_t> px =
            render_dump(c, t, "indirect_skipped.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDrawIndirect(c.cb, ind.buffer, 0, 2,
                                  sizeof(VkDrawIndirectCommand));
            });
        expect_draw(px, 1, 0, 2, "indirect skipped zero-instance command");
        pixel_clear(px, 2, 8, "indirect skipped command drew nothing");
        c.destroy_buffer(ind);
    }
    // 8. Indirect indexed, two commands with negative/positive offsets.
    {
        VkDrawIndexedIndirectCommand cmds[2]{};
        cmds[0].indexCount = 6;
        cmds[0].instanceCount = 1;
        cmds[0].firstIndex = 0;
        cmds[0].vertexOffset = -5;
        cmds[0].firstInstance = 1;
        cmds[1].indexCount = 6;
        cmds[1].instanceCount = 1;
        cmds[1].firstIndex = 6;
        cmds[1].vertexOffset = 3;
        cmds[1].firstInstance = 2;
        Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                              sizeof cmds);
        std::vector<uint8_t> px =
            render_dump(c, t, "indirect_indexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdBindIndexBuffer(c.cb, ib_combo.buffer, 0,
                                     VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexedIndirect(
                    c.cb, ind.buffer, 0, 2,
                    sizeof(VkDrawIndexedIndirectCommand));
            });
        expect_draw(px, 0, -5, 1, "indirect indexed draw 0");
        expect_draw(px, 1, 3, 2, "indirect indexed draw 1");
        c.destroy_buffer(ind);
    }
    // 9. Indirect count indexed (count=1 < maxDrawCount=2, second column
    // stays clear; DrawIndex of the executed command is zero).
    {
        VkDrawIndexedIndirectCommand cmds[2]{};
        cmds[0].indexCount = 6;
        cmds[0].instanceCount = 1;
        cmds[0].firstIndex = 0;
        cmds[0].vertexOffset = -5;
        cmds[0].firstInstance = 1;
        cmds[1].indexCount = 6;
        cmds[1].instanceCount = 1;
        cmds[1].firstIndex = 6;
        cmds[1].vertexOffset = 3;
        cmds[1].firstInstance = 2;
        const uint32_t count = 1;
        Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                              sizeof cmds);
        Buffer cb = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &count,
                             sizeof count);
        std::vector<uint8_t> px =
            render_dump(c, t, "indirect_count_indexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdBindIndexBuffer(c.cb, ib_combo.buffer, 0,
                                     VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexedIndirectCount(
                    c.cb, ind.buffer, 0, cb.buffer, 0, 2,
                    sizeof(VkDrawIndexedIndirectCommand));
            });
        expect_draw(px, 0, -5, 1, "indirect count indexed draw 0");
        pixel_clear(px, 6, 8, "indirect count indexed unexecuted draw 1");
        c.destroy_buffer(ind);
        c.destroy_buffer(cb);
    }
    // 10. vkCmdDrawMultiEXT: DrawIndex 0/1 plus firstVertex per command.
    {
        VkMultiDrawInfoEXT infos[2] = {{0, 6}, {6, 6}};
        std::vector<uint8_t> px =
            render_dump(c, t, "multi_nonindexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDrawMultiEXT(c.cb, 2, infos, 1, 2,
                                  sizeof(VkMultiDrawInfoEXT));
            });
        expect_draw(px, 0, 0, 2, "multi non-indexed draw 0");
        expect_draw(px, 1, 6, 2, "multi non-indexed draw 1");
    }
    // 11. vkCmdDrawMultiIndexedEXT with pVertexOffset overriding
    // info.vertexOffset.
    {
        VkMultiDrawIndexedInfoEXT infos[2] = {{0, 6, 0}, {6, 6, 0}};
        const int32_t offsets[2] = {-5, 3};
        std::vector<uint8_t> px =
            render_dump(c, t, "multi_indexed.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdBindIndexBuffer(c.cb, ib_combo.buffer, 0,
                                     VK_INDEX_TYPE_UINT16);
                vkCmdDrawMultiIndexedEXT(
                    c.cb, 2, infos, 1, 3,
                    sizeof(VkMultiDrawIndexedInfoEXT), offsets);
            });
        expect_draw(px, 0, -5, 3, "multi indexed draw 0");
        expect_draw(px, 1, 3, 3, "multi indexed draw 1");
    }
    // 12. Secondary command buffer draw retains draw parameters.
    {
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = c.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(c.device, &ai, &sec));
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = t.rp;
        ih.subpass = 0;
        ih.framebuffer = t.fb;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        VK_CHECK(vkBeginCommandBuffer(sec, &sbi));
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
        vkCmdDraw(sec, 6, 1, 6, 5);
        VK_CHECK(vkEndCommandBuffer(sec));
        c.begin();
        begin_clear_pass(c, t, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        vkCmdExecuteCommands(c.cb, 1, &sec);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, t);
        c.submit();
        std::vector<uint8_t> px = finish_readback(t);
        write_dump("secondary_draw.bin", px);
        expect_draw(px, 0, 6, 5, "secondary command buffer draw");
        vkFreeCommandBuffers(c.device, c.pool, 1, &sec);
    }

    vkDestroyPipeline(dev, pipe, nullptr);
    c.destroy_buffer(vb);
    c.destroy_buffer(ib_neg5);
    c.destroy_buffer(ib_pos3);
    c.destroy_buffer(ib_combo);
    destroy_target(c, t);
    c.destroy();
    vkDestroyDevice(dev, nullptr);
    std::printf("draw parameters positive matrix PASS\n");
}

// Core draw feature gating needed by the indirect/multi-draw
// shaderDrawParameters paths: multiDrawIndirect for drawCount > 1 in
// vkCmdDraw*Indirect, drawIndirectFirstInstance for non-zero firstInstance in
// indirect commands, and the VK_EXT_multi_draw multiDraw feature for
// vkCmdDrawMultiEXT/vkCmdDrawMultiIndexedEXT.
void test_draw_feature_gating() {
    DeviceOpts o;
    o.sdp_struct = true;
    o.multi_draw_ext = true;
    o.multi_draw_feature = false;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe(o, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, t, &pipe));
    Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kSmallQuad,
                         sizeof kSmallQuad);
    VkDrawIndirectCommand cmds[2]{};
    cmds[0].vertexCount = 6;
    cmds[0].instanceCount = 1;
    cmds[1].vertexCount = 6;
    cmds[1].instanceCount = 1;
    Buffer ind = c.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, cmds,
                          sizeof cmds);
    {
        std::vector<uint8_t> px =
            render_dump(c, t, "feature_gate_multidraw_rejected.bin", [&]() {
                bind_draw_state(c, pipe, vb.buffer);
                vkCmdDrawIndirect(c.cb, ind.buffer, 0, 2,
                                  sizeof(VkDrawIndirectCommand));
            });
        pixel_clear(px, 2, 8,
                    "drawIndirect drawCount>1 without multiDrawIndirect");
    }
    {
        VkMultiDrawInfoEXT infos[2] = {{0, 6}, {0, 6}};
        std::vector<uint8_t> px =
            render_dump(c, t, "feature_gate_multidrawext_rejected.bin",
                        [&]() {
                            bind_draw_state(c, pipe, vb.buffer);
                            vkCmdDrawMultiEXT(c.cb, 2, infos, 1, 0,
                                              sizeof(VkMultiDrawInfoEXT));
                        });
        pixel_clear(px, 2, 8,
                    "vkCmdDrawMultiEXT without the multiDraw feature");
    }
    {
        const uint16_t idx[6] = {0, 1, 2, 3, 4, 5};
        Buffer ib = c.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                             sizeof idx);
        VkMultiDrawIndexedInfoEXT infos[2] = {{0, 6, 0}, {0, 6, 0}};
        std::vector<uint8_t> px =
            render_dump(c, t, "feature_gate_multidrawext_indexed_rejected.bin",
                        [&]() {
                            bind_draw_state(c, pipe, vb.buffer);
                            vkCmdBindIndexBuffer(c.cb, ib.buffer, 0,
                                                 VK_INDEX_TYPE_UINT16);
                            vkCmdDrawMultiIndexedEXT(
                                c.cb, 2, infos, 1, 0,
                                sizeof(VkMultiDrawIndexedInfoEXT), nullptr);
                        });
        pixel_clear(px, 2, 8,
                    "vkCmdDrawMultiIndexedEXT without the multiDraw feature");
        c.destroy_buffer(ib);
    }
    vkDestroyPipeline(dev, pipe, nullptr);
    c.destroy_buffer(ind);
    c.destroy_buffer(vb);
    destroy_target(c, t);
    c.destroy();
    vkDestroyDevice(dev, nullptr);

    // Non-zero indirect firstInstance requires drawIndirectFirstInstance:
    // the argument block is read at submit time, so that submit must fail
    // with VK_ERROR_FEATURE_NOT_PRESENT.  Each failed submit marks the ICD
    // device lost, so each form gets a fresh device.
    auto expect_first_instance_rejected = [&](bool indexed, const char* label) {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_device_probe(o, &d) == VK_SUCCESS && d,
               "create device for indirect firstInstance gate");
        if (!d) return;
        Ctx dc;
        dc.attach(d);
        Target dt;
        make_target(dc, &dt);
        VkPipeline dp = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(dc, dt, &dp));
        Buffer dvb = dc.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kSmallQuad,
                               sizeof kSmallQuad);
        Buffer dib{};
        Buffer dind{};
        if (indexed) {
            const uint16_t idx[6] = {0, 1, 2, 3, 4, 5};
            dib = dc.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                            sizeof idx);
            VkDrawIndexedIndirectCommand fi{};
            fi.indexCount = 6;
            fi.instanceCount = 1;
            fi.firstInstance = 1;
            dind = dc.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &fi,
                             sizeof fi);
        } else {
            VkDrawIndirectCommand fi{};
            fi.vertexCount = 6;
            fi.instanceCount = 1;
            fi.firstInstance = 1;
            dind = dc.upload(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &fi,
                             sizeof fi);
        }
        dc.begin();
        begin_clear_pass(dc, dt);
        bind_draw_state(dc, dp, dvb.buffer);
        if (indexed) {
            vkCmdBindIndexBuffer(dc.cb, dib.buffer, 0,
                                 VK_INDEX_TYPE_UINT16);
            vkCmdDrawIndexedIndirect(
                dc.cb, dind.buffer, 0, 1,
                sizeof(VkDrawIndexedIndirectCommand));
        } else {
            vkCmdDrawIndirect(dc.cb, dind.buffer, 0, 1,
                              sizeof(VkDrawIndirectCommand));
        }
        vkCmdEndRenderPass(dc.cb);
        VK_CHECK(vkEndCommandBuffer(dc.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &dc.cb;
        VkResult r = vkQueueSubmit(dc.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT, label);
        dc.destroy_buffer(dind);
        if (indexed) dc.destroy_buffer(dib);
        dc.destroy_buffer(dvb);
        vkDestroyPipeline(d, dp, nullptr);
        destroy_target(dc, dt);
        dc.destroy();
        vkDestroyDevice(d, nullptr);
    };
    expect_first_instance_rejected(
        false, "indirect firstInstance without drawIndirectFirstInstance "
               "rejected at execution");
    expect_first_instance_rejected(
        true, "indexed indirect firstInstance without "
              "drawIndirectFirstInstance rejected at execution");
    std::printf("draw parameters draw-feature gating PASS\n");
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
    if (const char* out = std::getenv("AURORA_VK_DRAW_PARAMS_OUT"))
        g_outdir = out;

    test_contract();
    test_negative_pipelines();
    test_draw_feature_gating();
    test_positive_draws();

    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures) {
        std::fprintf(stderr, "test_draw_parameters: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_draw_parameters: PASS\n");
    return 0;
}
