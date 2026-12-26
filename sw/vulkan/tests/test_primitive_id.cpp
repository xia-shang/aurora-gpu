// Core fragment BuiltIn PrimitiveId (gl_PrimitiveID) host + RTL shared test.
//
// Exercises the bounded fragment PrimitiveId input end-to-end: compiler/ICD
// negative matrix (unsupported vertex/compute/geometry stages, fragment
// output, malformed/duplicate/alias/type/store declarations), and positive
// draws checking Vulkan semantics on both RefBackend and SimBackend:
//   * first primitive of each draw is 0, incrementing per input primitive;
//   * triangle list/strip/fan and adjacency strip, points, lines, polygon
//     LINE/POINT (increment once per original triangle, not per emitted
//     point/line);
//   * every instance resets PrimitiveId to zero (even with firstInstance != 0);
//   * primitive restart does not reset or skip the PrimitiveId counter;
//   * a second draw in the same render pass restarts at zero.
// Covered fragments encode the signed id as exact RGBA8 bytes (R=id&255,
// G=(id>>8)&255, B=(id>>16)&255, A=255) so RefBackend/RTL output is byte-exact
// and independently checked.  Positive targets are dumped when
// AURORA_VK_PRIMITIVE_ID_OUT is set for the differential runner.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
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

// Screen-space pixel coordinates (0..kW, 0..kH, y grows down) to clip-space
// x/y at z=0, w=1, matching the rasterizer viewport mapping.
V2 px(float x, float y) {
    return V2{x / (static_cast<float>(kW) * 0.5f) - 1.0f,
              y / (static_cast<float>(kH) * 0.5f) - 1.0f};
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

std::vector<uint8_t> finish_readback(Target& t) {
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    return px;
}

struct PipeDesc {
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon = VK_POLYGON_MODE_FILL;
    bool restart = false;
    bool instanced_vert = false;
};

VkResult make_pipeline_raw(VkDevice device, VkPipelineLayout layout,
                           VkRenderPass rp, const PipeDesc& d,
                           VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    const std::string vs_path =
        std::string(AURORA_SPV_DIR) +
        (d.instanced_vert ? "/primitive_id_instanced.vert.spv"
                          : "/primitive_id.vert.spv");
    VkShaderModule vs = make_module(device, vs_path);
    VkShaderModule fs =
        make_module(device, std::string(AURORA_SPV_DIR) +
                                "/primitive_id.frag.spv");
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
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = d.topology;
    ias.primitiveRestartEnable = d.restart ? VK_TRUE : VK_FALSE;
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
    rs.polygonMode = d.polygon;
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

VkPipeline make_pipeline(Ctx& c, Target& t, const PipeDesc& d) {
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline_raw(c.device, c.layout, t.rp, d, &p));
    return p;
}

// Decoded primitive id, or -1 for an untouched clear pixel (alpha == 0).
int pixel_id(const std::vector<uint8_t>& px, uint32_t x, uint32_t y) {
    if (px.size() != kImageBytes || x >= kW || y >= kH) return -1;
    const uint8_t* p = px.data() + (static_cast<size_t>(y) * kW + x) * 4;
    if (p[3] == 0) return -1;
    const uint32_t id = static_cast<uint32_t>(p[0]) |
                        (static_cast<uint32_t>(p[1]) << 8) |
                        (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<int>(id);
}

std::vector<uint8_t> draw_single(Ctx& c, Target& t, VkPipeline pipe,
                                 const Buffer& vb, uint32_t count,
                                 const char* dump_name,
                                 uint32_t instances = 1,
                                 uint32_t first_instance = 0) {
    c.begin();
    begin_clear_pass(c, t);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, count, instances, 0, first_instance);
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    std::vector<uint8_t> px = finish_readback(t);
    if (dump_name) write_dump(dump_name, px);
    return px;
}

std::vector<uint8_t> draw_indexed(Ctx& c, Target& t, VkPipeline pipe,
                                  const Buffer& vb, const Buffer& ib,
                                  uint32_t index_count,
                                  const char* dump_name) {
    c.begin();
    begin_clear_pass(c, t);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdBindIndexBuffer(c.cb, ib.buffer, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(c.cb, index_count, 1, 0, 0, 0);
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    std::vector<uint8_t> px = finish_readback(t);
    if (dump_name) write_dump(dump_name, px);
    return px;
}

// Probe a graphics pipeline with arbitrary shader module files and expect a
// loud creation failure without leaving a pipeline behind.
VkResult probe_graphics_modules(VkDevice device, VkPipelineLayout layout,
                                VkRenderPass rp, const std::string& vs_path,
                                const std::string& fs_path,
                                VkShaderStageFlagBits bad_stage,
                                VkShaderModule* bad_module_out) {
    VkPipeline p = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(device, vs_path);
    VkShaderModule fs = make_module(device, fs_path);
    VkPipelineShaderStageCreateInfo st[2]{};
    for (int i = 0; i < 2; ++i) {
        st[i].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[i].pName = "main";
    }
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[1].stage = bad_stage == VK_SHADER_STAGE_GEOMETRY_BIT
                      ? VK_SHADER_STAGE_GEOMETRY_BIT
                      : VK_SHADER_STAGE_FRAGMENT_BIT;
    // For geometry probes, use the vertex stage as the first stage and the
    // geometry module as the second; the ICD rejects the unsupported stage.
    st[0].module = vs;
    st[1].module = fs;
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
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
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
    cba.colorWriteMask = 0xF;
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
        device, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    if (p) vkDestroyPipeline(device, p, nullptr);
    vkDestroyShaderModule(device, vs, nullptr);
    vkDestroyShaderModule(device, fs, nullptr);
    (void)bad_module_out;
    return r;
}

void test_contract() {
    // gl_PrimitiveID is core Vulkan 1.0: no extension/feature gate is needed.
    VkPhysicalDeviceLimits limits{};
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_phys, &props);
    limits = props.limits;
    EXPECT(limits.maxFragmentInputComponents >= 16,
           "core fragment input limit available for PrimitiveId");
    std::printf("primitive id core fragment contract PASS\n");
}

bool test_negative_pipelines(Ctx& c, Target& t) {
    const std::string dir = AURORA_SPV_DIR;
    const std::string good_vs = dir + "/primitive_id.vert.spv";
    const std::string good_fs = dir + "/primitive_id.frag.spv";
    int failures_before = g_failures;

    struct Case {
        const char* file;
        bool put_in_vertex;
        const char* label;
    };
    const Case kFsNeg[] = {
        {"primitive_id_bad_frag_out.spv", false,
         "fragment PrimitiveId output rejected"},
        {"primitive_id_bad_dup_var.spv", false,
         "duplicate PrimitiveId variables rejected"},
        {"primitive_id_bad_dup_deco.spv", false,
         "duplicate BuiltIn PrimitiveId decoration rejected"},
        {"primitive_id_bad_alias.spv", false,
         "PrimitiveId/Location alias rejected"},
        {"primitive_id_bad_uint.spv", false,
         "unsigned PrimitiveId declaration rejected"},
        {"primitive_id_bad_store.spv", false,
         "store to PrimitiveId input rejected"},
        {"primitive_id_bad_vert.spv", true,
         "vertex PrimitiveId input rejected"},
    };
    for (const Case& n : kFsNeg) {
        const std::string bad = dir + "/" + n.file;
        const std::string vs = n.put_in_vertex ? bad : good_vs;
        const std::string fs = n.put_in_vertex ? good_fs : bad;
        const VkResult r = probe_graphics_modules(
            c.device, c.layout, t.rp, vs, fs,
            n.put_in_vertex ? VK_SHADER_STAGE_VERTEX_BIT
                            : VK_SHADER_STAGE_FRAGMENT_BIT,
            nullptr);
        EXPECT(r != VK_SUCCESS && r != VK_ERROR_OUT_OF_HOST_MEMORY &&
                   r != VK_ERROR_OUT_OF_DEVICE_MEMORY,
               n.label);
    }
    {
        // Geometry entrypoint/module as a graphics stage is unsupported.
        const VkResult r = probe_graphics_modules(
            c.device, c.layout, t.rp, good_vs,
            dir + "/primitive_id_bad_geom.spv",
            VK_SHADER_STAGE_GEOMETRY_BIT, nullptr);
        EXPECT(r != VK_SUCCESS, "geometry PrimitiveId stage rejected");
    }
    {
        // Compute pipeline with BuiltIn PrimitiveId rejected by the compiler.
        VkShaderModule m = make_module(
            c.device, dir + "/primitive_id_bad_compute.spv");
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = m;
        cpi.stage.pName = "main";
        cpi.layout = c.layout;
        VkPipeline p = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(
            c.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p);
        EXPECT(r != VK_SUCCESS, "compute PrimitiveId input rejected");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyShaderModule(c.device, m, nullptr);
    }
    // Valid pipeline still creates after the negative matrix.
    {
        VkPipeline p = VK_NULL_HANDLE;
        const VkResult r = make_pipeline_raw(c.device, c.layout, t.rp,
                                             PipeDesc{}, &p);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
               "valid PrimitiveId pipeline created after negatives");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
    }
    const bool ok = g_failures == failures_before;
    if (ok) std::printf("primitive id negative matrix PASS\n");
    return ok;
}

void test_positive(Ctx& c, Target& t) {
    VkPipeline pipe_list =
        make_pipeline(c, t, PipeDesc{});
    VkPipeline pipe_strip = make_pipeline(
        c, t, PipeDesc{VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP});
    VkPipeline pipe_fan = make_pipeline(
        c, t, PipeDesc{VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN});
    VkPipeline pipe_adj = make_pipeline(
        c, t,
        PipeDesc{VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY});
    VkPipeline pipe_points = make_pipeline(
        c, t, PipeDesc{VK_PRIMITIVE_TOPOLOGY_POINT_LIST});
    VkPipeline pipe_lines = make_pipeline(
        c, t, PipeDesc{VK_PRIMITIVE_TOPOLOGY_LINE_LIST});
    VkPipeline pipe_line_strip = make_pipeline(
        c, t, PipeDesc{VK_PRIMITIVE_TOPOLOGY_LINE_STRIP});
    PipeDesc poly_line;
    poly_line.polygon = VK_POLYGON_MODE_LINE;
    VkPipeline pipe_poly_line = make_pipeline(c, t, poly_line);
    PipeDesc poly_point;
    poly_point.polygon = VK_POLYGON_MODE_POINT;
    VkPipeline pipe_poly_point = make_pipeline(c, t, poly_point);
    PipeDesc inst_desc;
    inst_desc.instanced_vert = true;
    VkPipeline pipe_inst = make_pipeline(c, t, inst_desc);
    PipeDesc restart_desc;
    restart_desc.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    restart_desc.restart = true;
    VkPipeline pipe_restart = make_pipeline(c, t, restart_desc);

    // 1. Triangle list: three non-overlapping triangles receive IDs 0/1/2.
    {
        const V2 verts[9] = {
            px(1, 1), px(5, 1), px(1, 5),
            px(11, 1), px(15, 1), px(11, 5),
            px(1, 11), px(5, 11), px(1, 15)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_list, vb, 9, "tri_list.bin");
        EXPECT(pixel_id(px, 2, 2) == 0 &&
                   pixel_id(px, 12, 2) == 1 &&
                   pixel_id(px, 2, 12) == 2,
               "triangle list PrimitiveID starts at 0 and increments 0/1/2");
        EXPECT(pixel_id(px, 13, 13) == -1,
               "triangle list leaves uncovered pixels clear");
        c.destroy_buffer(vb);
    }

    // 2. Triangle strip: two triangles get IDs 0/1.
    {
        const V2 verts[4] = {px(4, 4), px(4, 12), px(12, 4),
                             px(12, 12)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_strip, vb, 4, "tri_strip.bin");
        EXPECT(pixel_id(px, 5, 5) == 0 && pixel_id(px, 11, 11) == 1,
               "triangle strip PrimitiveID 0/1");
        c.destroy_buffer(vb);
    }

    // 3. Triangle fan: two triangles get IDs 0/1.
    {
        const V2 verts[4] = {px(8, 8), px(2, 14), px(8, 14),
                             px(14, 14)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_fan, vb, 4, "tri_fan.bin");
        EXPECT(pixel_id(px, 5, 12) == 0 && pixel_id(px, 11, 12) == 1,
               "triangle fan PrimitiveID 0/1");
        c.destroy_buffer(vb);
    }

    // 4. Triangle strip with adjacency: main triangles get IDs 0/1.
    {
        const V2 verts[8] = {
            px(1, 1), px(8, 8), px(15, 1), px(8, 8),
            px(1, 15), px(8, 8), px(15, 15), px(8, 8)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_adj, vb, 8, "tri_adj_strip.bin");
        EXPECT(pixel_id(px, 3, 3) == 0 && pixel_id(px, 12, 12) == 1,
               "triangle strip adjacency PrimitiveID 0/1");
        c.destroy_buffer(vb);
    }

    // 5. Point list: three points get IDs 0/1/2 exactly once each.
    {
        const V2 verts[3] = {px(2.5f, 2.5f), px(8.5f, 8.5f),
                             px(13.5f, 13.5f)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_points, vb, 3, "point_list.bin");
        uint32_t lit = 0;
        for (const uint8_t* p = px.data(); p < px.data() + px.size();
             p += 4)
            if (p[3] != 0) ++lit;
        EXPECT(pixel_id(px, 2, 2) == 0 &&
                   pixel_id(px, 8, 8) == 1 &&
                   pixel_id(px, 13, 13) == 2 && lit == 3,
               "point list PrimitiveID 0/1/2 one pixel per point");
        c.destroy_buffer(vb);
    }

    // 6. Line list: two lines get IDs 0/1 (upper/lower).
    {
        const V2 verts[4] = {px(2.5f, 3.5f), px(13.5f, 3.5f),
                             px(2.5f, 12.5f), px(13.5f, 12.5f)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_lines, vb, 4, "line_list.bin");
        uint32_t top = 0, bottom = 0;
        bool ok = true;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const int id = pixel_id(px, x, y);
                if (id < 0) continue;
                if (y < 8) {
                    ++top;
                    if (id != 0) ok = false;
                } else {
                    ++bottom;
                    if (id != 1) ok = false;
                }
            }
        }
        EXPECT(ok && top > 0 && bottom > 0,
               "line list PrimitiveID 0 upper line, 1 lower line");
        c.destroy_buffer(vb);
    }

    // 7. Line strip: two segments get IDs 0/1.
    {
        const V2 verts[3] = {px(2.5f, 2.5f), px(8.5f, 12.5f),
                             px(13.5f, 2.5f)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_line_strip, vb, 3, "line_strip.bin");
        uint32_t c0 = 0, c1 = 0;
        bool ok = true;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const int id = pixel_id(px, x, y);
                if (id < 0) continue;
                if (id == 0) ++c0;
                else if (id == 1) ++c1;
                else ok = false;
            }
        }
        EXPECT(ok && c0 > 0 && c1 > 0,
               "line strip PrimitiveID values are exactly 0 and 1");
        c.destroy_buffer(vb);
    }

    // 8. Polygon LINE: each original triangle increments PrimitiveID once
    //    even though three line edges are rasterized per triangle.
    {
        const V2 verts[6] = {
            px(1, 1), px(6, 1), px(1, 6),
            px(9, 9), px(14, 9), px(9, 14)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_poly_line, vb, 6, "poly_line.bin");
        uint32_t top = 0, bottom = 0;
        bool ok = true;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const int id = pixel_id(px, x, y);
                if (id < 0) continue;
                if (x < 8 && y < 8) {
                    ++top;
                    if (id != 0) ok = false;
                } else if (x >= 8 && y >= 8) {
                    ++bottom;
                    if (id != 1) ok = false;
                } else {
                    ok = false;
                }
            }
        }
        EXPECT(ok && top > 0 && bottom > 0,
               "polygon LINE increments PrimitiveID once per triangle 0/1");
        c.destroy_buffer(vb);
    }

    // 9. Polygon POINT: each triangle's three vertices share one ID 0 or 1.
    {
        const V2 verts[6] = {
            px(2.5f, 2.5f), px(6.5f, 2.5f), px(2.5f, 6.5f),
            px(10.5f, 10.5f), px(14.5f, 10.5f), px(10.5f, 14.5f)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_poly_point, vb, 6, "poly_point.bin");
        uint32_t lit = 0;
        for (const uint8_t* p = px.data(); p < px.data() + px.size();
             p += 4)
            if (p[3] != 0) ++lit;
        EXPECT(pixel_id(px, 2, 2) == 0 && pixel_id(px, 6, 2) == 0 &&
                   pixel_id(px, 2, 6) == 0 &&
                   pixel_id(px, 10, 10) == 1 &&
                   pixel_id(px, 14, 10) == 1 &&
                   pixel_id(px, 10, 14) == 1 && lit == 6,
               "polygon POINT gives each triangle's points one ID");
        c.destroy_buffer(vb);
    }

    // 10. Draw reset: a second draw in the same render pass starts at ID 0.
    {
        const V2 verts[6] = {
            px(1, 1), px(5, 1), px(1, 5),
            px(11, 11), px(15, 11), px(11, 15)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        c.begin();
        begin_clear_pass(c, t);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_list);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdDraw(c.cb, 3, 1, 3, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, t);
        c.submit();
        std::vector<uint8_t> px = finish_readback(t);
        write_dump("draw_reset.bin", px);
        EXPECT(pixel_id(px, 2, 2) == 0 && pixel_id(px, 12, 12) == 0,
               "second draw in one render pass resets PrimitiveID to 0");
        c.destroy_buffer(vb);
    }

    // 11. Instancing: 3 instances, each resetting to IDs 0/1; firstInstance=2.
    {
        const V2 verts[6] = {
            px(6, 1), px(10, 1), px(6, 5),
            px(6, 11), px(10, 11), px(6, 15)};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        std::vector<uint8_t> px =
            draw_single(c, t, pipe_inst, vb, 6, "instance_reset.bin",
                        3, 2);
        EXPECT(pixel_id(px, 2, 1) == 0 && pixel_id(px, 7, 1) == 0 &&
                   pixel_id(px, 12, 1) == 0 &&
                   pixel_id(px, 2, 11) == 1 && pixel_id(px, 7, 11) == 1 &&
                   pixel_id(px, 12, 11) == 1,
               "instancing resets PrimitiveID 0/1 per instance, ignores "
               "firstInstance");
        c.destroy_buffer(vb);
    }

    // 12. Primitive restart: IDs continue across restart segments (0/1/2).
    {
        const V2 verts[7] = {
            px(1, 1), px(7, 1), px(1, 7),
            px(9, 8), px(9, 14), px(14, 8), px(14, 14)};
        const uint16_t indices[8] = {0, 1, 2, 0xFFFF, 3, 4, 5, 6};
        Buffer vb = c.upload(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
                             sizeof verts);
        Buffer ib = c.upload(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices,
                             sizeof indices);
        std::vector<uint8_t> px =
            draw_indexed(c, t, pipe_restart, vb, ib, 8,
                         "restart_strip.bin");
        EXPECT(pixel_id(px, 2, 2) == 0 && pixel_id(px, 10, 10) == 1 &&
                   pixel_id(px, 13, 13) == 2,
               "primitive restart does not reset or skip PrimitiveID "
               "(0/1/2)");
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
    }

    for (VkPipeline p : {pipe_list, pipe_strip, pipe_fan, pipe_adj,
                         pipe_points, pipe_lines, pipe_line_strip,
                         pipe_poly_line, pipe_poly_point, pipe_inst,
                         pipe_restart})
        if (p) vkDestroyPipeline(c.device, p, nullptr);
    std::printf("primitive id positive matrix PASS\n");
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
    if (const char* out = std::getenv("AURORA_VK_PRIMITIVE_ID_OUT"))
        g_outdir = out;

    test_contract();

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures features{};
    features.fillModeNonSolid = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &features;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(g_phys, &dci, nullptr, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);

    const bool neg_ok = test_negative_pipelines(c, t);
    test_positive(c, t);

    destroy_target(c, t);
    c.destroy();
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !neg_ok) {
        std::fprintf(stderr, "test_primitive_id: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_primitive_id: PASS\n");
    return 0;
}
