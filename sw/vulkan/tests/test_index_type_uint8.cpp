// VK_EXT_index_type_uint8 / VK_KHR_index_type_uint8 tests.
//
// Exercises extension/alias enumeration, feature query, device enablement via
// both VkDeviceCreateInfo.pNext forms, positive indexed triangle list/strip/
// fan draws with UINT8 indices (non-zero/unusual byte offset, firstIndex,
// vertexOffset, 0xFF primitive restart, instancing and indirect draws) with
// independent expected pixels/counts, and the loud negative matrix (feature
// disabled, extension missing, invalid/missing/misaligned/range index buffers,
// invalid index type and failed submit).  When AURORA_VK_INDEX_UINT8_OUT is set
// the positive target images are dumped for the RefBackend-vs-RTL runner.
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

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mem{};

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule make_module(VkDevice dev, const char* path) {
    std::vector<uint8_t> code = read_file(path);
    if (code.empty() || (code.size() % 4) != 0) {
        std::fprintf(stderr, "cannot read shader %s\n", path);
        std::exit(1);
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &ci, nullptr, &m));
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

struct V4PC {
    float p[4];
    float c[4];
};

struct Ctx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    bool attach(VkDevice dev) {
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
        return true;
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
            find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        return b;
    }

    // Upload raw bytes into a freshly created buffer.
    Buffer upload_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                         const void* data, VkDeviceSize data_size) {
        Buffer b = make_buffer(size, usage);
        std::memset(b.mapped, 0, static_cast<size_t>(size));
        if (data && data_size) std::memcpy(b.mapped, data,
                                           static_cast<size_t>(data_size));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }
};

struct FeatureMode {
    enum Kind {
        Absent,
        DirectFalse,
        DirectTrue,
        Features2True,
    };
};

VkResult create_device_probe(const std::vector<const char*>& exts,
                             FeatureMode::Kind mode, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    feat.indexTypeUint8 = mode == FeatureMode::DirectTrue ||
                                  mode == FeatureMode::DirectFalse ||
                                  mode == FeatureMode::Features2True
                              ? (mode == FeatureMode::DirectFalse ? VK_FALSE
                                                                  : VK_TRUE)
                              : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    if (mode == FeatureMode::Features2True) f2.pNext = &feat;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    if (mode == FeatureMode::DirectTrue || mode == FeatureMode::DirectFalse)
        dci.pNext = &feat;
    else if (mode == FeatureMode::Features2True)
        dci.pNext = &f2;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

VkResult make_pipeline(Ctx& c, VkRenderPass rp, VkPrimitiveTopology topology,
                       bool primitive_restart, bool instanced_shader,
                       VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(
        c.device, instanced_shader
                      ? AURORA_SPV_DIR "/uint8_index_instanced.vert.spv"
                      : AURORA_SPV_DIR "/core_rast.vert.spv");
    VkShaderModule fs = make_module(c.device,
                                    AURORA_SPV_DIR "/core_rast.frag.spv");
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{0, sizeof(V4PC),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(V4PC, p))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(V4PC, c))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = instanced_shader ? 1u : 2u;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = topology;
    ias.primitiveRestartEnable = primitive_restart ? VK_TRUE : VK_FALSE;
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
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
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
    ci.layout = c.layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                            nullptr, out);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    return r;
}

bool make_target(Ctx& c, VkImageLayout initial_layout,
                 VkAttachmentLoadOp load_op, Target* out) {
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
    ii.initialLayout = initial_layout;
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
    att.loadOp = load_op;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = initial_layout;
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
    out->readback = c.make_buffer(kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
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

VkClearColorValue clear_zero() {
    VkClearColorValue v{};
    return v;
}

void begin_clear_pass(Ctx& c, const Target& t) {
    VkClearValue cv{};
    cv.color = clear_zero();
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

void write_dump(const std::string& dir, const char* name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

struct ExpectedPixels {
    uint32_t red = 0;
    uint32_t green = 0;
    uint32_t zero = 0;
    uint32_t other = 0;
};

bool check_image(const std::vector<uint8_t>& px, const char* label,
                 ExpectedPixels expected, bool verify_positions) {
    ExpectedPixels got;
    bool ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = &px[(static_cast<size_t>(y) * kW + x) * 4];
            const bool is_red = p[0] == 255 && p[1] == 0 && p[2] == 0 &&
                                p[3] == 255;
            const bool is_green = p[0] == 0 && p[1] == 255 && p[2] == 0 &&
                                  p[3] == 255;
            const bool is_zero = p[0] == 0 && p[1] == 0 && p[2] == 0 &&
                                 p[3] == 0;
            if (is_red) ++got.red;
            else if (is_green) ++got.green;
            else if (is_zero) ++got.zero;
            else ++got.other;
            if (verify_positions) {
                if (std::strcmp(label, "strip") == 0 ||
                    std::strcmp(label, "fan") == 0) {
                    const bool want_red = x < kW / 2;
                    if (want_red ? !is_red : !is_green) ok = false;
                } else if (std::strcmp(label, "instanced") == 0) {
                    const bool in_rows = y >= 2 && y < 6;
                    const bool want_red =
                        in_rows && x >= 2 && x < 4;
                    const bool want_green =
                        in_rows && x >= 4 && x < kW;
                    if (want_red) {
                        if (!is_red) ok = false;
                    } else if (want_green) {
                        if (!is_green) ok = false;
                    } else if (!is_zero) {
                        ok = false;
                    }
                }
            }
        }
    }
    if (got.red != expected.red || got.green != expected.green ||
        got.zero != expected.zero || got.other != expected.other) {
        std::fprintf(stderr,
                     "pixel histogram mismatch for %s: red=%u/%u green=%u/%u "
                     "zero=%u/%u other=%u/%u\n",
                     label, got.red, expected.red, got.green, expected.green,
                     got.zero, expected.zero, got.other, expected.other);
        ok = false;
    }
    if (!ok)
        std::fprintf(stderr, "pixel position/value mismatch for %s\n", label);
    return ok;
}

V4PC vertex(float x, float y, float r, float g, float b) {
    V4PC v{};
    v.p[0] = x;
    v.p[1] = y;
    v.p[2] = 0.0f;
    v.p[3] = 1.0f;
    v.c[0] = r;
    v.c[1] = g;
    v.c[2] = b;
    v.c[3] = 1.0f;
    return v;
}

std::vector<uint8_t> draw_and_read(Ctx& c, Target& t, VkPipeline pipe,
                                   Buffer& vb, Buffer* ib,
                                   VkIndexType type, VkDeviceSize ib_offset,
                                   uint32_t index_count, uint32_t first_index,
                                   int32_t vertex_offset,
                                   uint32_t instance_count,
                                   Buffer* indirect) {
    c.begin();
    begin_clear_pass(c, t);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &voff);
    if (ib) vkCmdBindIndexBuffer(c.cb, ib->buffer, ib_offset, type);
    if (indirect) {
        vkCmdDrawIndexedIndirect(
            c.cb, indirect->buffer, 0, 1,
            static_cast<uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
    } else {
        vkCmdDrawIndexed(c.cb, index_count, instance_count, first_index,
                         vertex_offset, 0);
    }
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    c.submit();
    return finish_readback(c, t);
}

bool test_contract() {
    // Extension enumeration includes both alias names.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  exts.data()));
    bool found_ext = false, found_khr = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_index_type_uint8") == 0) {
            found_ext = true;
            EXPECT(e.specVersion == 1, "VK_EXT_index_type_uint8 spec 1");
        }
        if (std::strcmp(e.extensionName, "VK_KHR_index_type_uint8") == 0) {
            found_khr = true;
            EXPECT(e.specVersion == 1, "VK_KHR_index_type_uint8 spec 1");
        }
    }
    EXPECT(found_ext, "VK_EXT_index_type_uint8 enumerated");
    EXPECT(found_khr, "VK_KHR_index_type_uint8 alias enumerated");

    // Feature query via both alias structure names (same sType/value).
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT fq{};
    fq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &fq;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2);
    EXPECT(fq.indexTypeUint8 == VK_TRUE,
           "indexTypeUint8 feature advertised (EXT struct)");
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR fqk{};
    fqk.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2k{};
    f2k.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2k.pNext = &fqk;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2k);
    EXPECT(fqk.indexTypeUint8 == VK_TRUE,
           "indexTypeUint8 feature advertised (KHR struct)");

    // maxDrawIndexedIndexValue stays truthful for the supported UINT32 path.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_phys, &props);
    EXPECT(props.limits.maxDrawIndexedIndexValue == 0xFFFFFFFFu,
           "maxDrawIndexedIndexValue remains 0xFFFFFFFF (UINT32 supported)");

    const char* ext_only[] = {"VK_EXT_index_type_uint8"};
    const char* khr_only[] = {"VK_KHR_index_type_uint8"};
    const char* both[] = {"VK_EXT_index_type_uint8",
                          "VK_KHR_index_type_uint8"};
    VkDevice d = VK_NULL_HANDLE;
    // Feature true without the extension must fail at device creation.
    EXPECT(create_device_probe({}, FeatureMode::DirectTrue, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               d == VK_NULL_HANDLE,
           "indexTypeUint8 without extension refused");
    // Feature false without extension is accepted (feature not requested).
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe({}, FeatureMode::DirectFalse, &d) ==
               VK_SUCCESS && d != VK_NULL_HANDLE,
           "indexTypeUint8=FALSE without extension accepted");
    if (d) vkDestroyDevice(d, nullptr);
    // Either alias extension with the feature is accepted.
    for (const auto* list : {ext_only, khr_only}) {
        d = VK_NULL_HANDLE;
        const std::vector<const char*> names{list[0]};
        EXPECT(create_device_probe(names, FeatureMode::DirectTrue, &d) ==
                   VK_SUCCESS && d != VK_NULL_HANDLE,
               "indexTypeUint8 accepted with EXT or KHR alias extension");
        if (d) vkDestroyDevice(d, nullptr);
    }
    // Extension enabled with the feature struct false (or absent) is allowed.
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe({ext_only[0]}, FeatureMode::DirectFalse, &d) ==
               VK_SUCCESS && d != VK_NULL_HANDLE,
           "alias extension with indexTypeUint8=FALSE accepted");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(create_device_probe({ext_only[0]}, FeatureMode::Absent, &d) ==
               VK_SUCCESS && d != VK_NULL_HANDLE,
           "alias extension without feature struct accepted");
    if (d) vkDestroyDevice(d, nullptr);

    // Check that the feature chain form in VkDeviceCreateInfo.pNext actually
    // enables UINT8: a valid bind + out-of-range draw must reach submit-time
    // validation and fail, rather than being dropped at record time.  This
    // does not execute GPU work (the range check fails before the backend).
    {
        d = VK_NULL_HANDLE;
        EXPECT(create_device_probe({both[0], both[1]},
                                   FeatureMode::Features2True, &d) ==
                   VK_SUCCESS && d != VK_NULL_HANDLE,
               "feature struct accepted through VkPhysicalDeviceFeatures2");
        if (d) {
            Ctx probe;
            probe.attach(d);
            Target t;
            make_target(probe, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_LOAD, &t);
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(probe, t.rp,
                                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false,
                                   false, &pipe));
            V4PC quad[4] = {vertex(-1, -1, 1, 0, 0),
                            vertex(1, -1, 1, 0, 0),
                            vertex(1, 1, 1, 0, 0),
                            vertex(-1, 1, 1, 0, 0)};
            Buffer vb = probe.upload_buffer(
                sizeof quad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, quad,
                sizeof quad);
            const uint8_t indices[3] = {0, 1, 2};
            Buffer ib = probe.upload_buffer(
                sizeof indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices,
                sizeof indices);
            probe.begin();
            begin_clear_pass(probe, t);
            vkCmdBindPipeline(probe.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(probe.cb, 0, 1, &vb.buffer, &off);
            vkCmdBindIndexBuffer(probe.cb, ib.buffer, 0,
                                 VK_INDEX_TYPE_UINT8_EXT);
            // 4 indices exceeds the 3-byte index buffer, so a feature-enabled
            // device records the draw and fails submit-time range validation.
            vkCmdDrawIndexed(probe.cb, 4, 1, 0, 0, 0);
            vkCmdEndRenderPass(probe.cb);
            VK_CHECK(vkEndCommandBuffer(probe.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &probe.cb;
            VkResult sub = vkQueueSubmit(probe.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(sub != VK_SUCCESS,
                   "UINT8 bind/draw enabled through Features2 feature chain");
            probe.destroy_buffer(vb);
            probe.destroy_buffer(ib);
            vkDestroyPipeline(probe.device, pipe, nullptr);
            destroy_target(probe, t);
            probe.destroy();
        }
    }

    // Direct pNext feature chain: UINT8 bind accepted; negative vertex offset
    // fails submit-time validation (again before GPU execution).
    {
        d = VK_NULL_HANDLE;
        EXPECT(create_device_probe({ext_only[0]}, FeatureMode::DirectTrue,
                                   &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "direct feature struct accepted");
        if (d) {
            Ctx probe;
            probe.attach(d);
            Target t;
            make_target(probe, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_LOAD, &t);
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(probe, t.rp,
                                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false,
                                   false, &pipe));
            V4PC quad[4] = {vertex(-1, -1, 1, 0, 0),
                            vertex(1, -1, 1, 0, 0),
                            vertex(1, 1, 1, 0, 0),
                            vertex(-1, 1, 1, 0, 0)};
            Buffer vb = probe.upload_buffer(
                sizeof quad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, quad,
                sizeof quad);
            const uint8_t indices[3] = {0, 1, 2};
            Buffer ib = probe.upload_buffer(
                sizeof indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices,
                sizeof indices);
            probe.begin();
            begin_clear_pass(probe, t);
            vkCmdBindPipeline(probe.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(probe.cb, 0, 1, &vb.buffer, &off);
            vkCmdBindIndexBuffer(probe.cb, ib.buffer, 0,
                                 VK_INDEX_TYPE_UINT8_EXT);
            vkCmdDrawIndexed(probe.cb, 3, 1, 0, -1, 0);
            vkCmdEndRenderPass(probe.cb);
            VK_CHECK(vkEndCommandBuffer(probe.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &probe.cb;
            VkResult sub = vkQueueSubmit(probe.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(sub != VK_SUCCESS,
                   "UINT8 negative vertexOffset fails submit validation");
            probe.destroy_buffer(vb);
            probe.destroy_buffer(ib);
            vkDestroyPipeline(probe.device, pipe, nullptr);
            destroy_target(probe, t);
            probe.destroy();
        }
    }

    // Feature-false device: bind UINT8 is rejected with no state change and a
    // following indexed draw is dropped; the prefilled target stays intact.
    {
        d = VK_NULL_HANDLE;
        EXPECT(create_device_probe({ext_only[0]}, FeatureMode::DirectFalse,
                                   &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "feature-false extension device created for negative test");
        if (d) {
            Ctx neg;
            neg.attach(d);
            Target t;
            make_target(neg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_ATTACHMENT_LOAD_OP_LOAD, &t);
            // Prefill the image memory with a sentinel.
            void* imap = nullptr;
            VK_CHECK(vkMapMemory(neg.device, t.color.memory, 0, kImageBytes,
                                 0, &imap));
            std::memset(imap, 0xAB, kImageBytes);
            vkUnmapMemory(neg.device, t.color.memory);
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(neg, t.rp,
                                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false,
                                   false, &pipe));
            V4PC quad[4] = {vertex(-1, -1, 1, 0, 0),
                            vertex(1, -1, 1, 0, 0),
                            vertex(1, 1, 1, 0, 0),
                            vertex(-1, 1, 1, 0, 0)};
            Buffer vb = neg.upload_buffer(
                sizeof quad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, quad,
                sizeof quad);
            const uint8_t indices[6] = {0, 1, 2, 0, 2, 3};
            Buffer ib = neg.upload_buffer(
                sizeof indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices,
                sizeof indices);
            neg.begin();
            VkRenderPassBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            bi.renderPass = t.rp;
            bi.framebuffer = t.fb;
            bi.renderArea = {{0, 0}, {kW, kH}};
            bi.clearValueCount = 0;
            vkCmdBeginRenderPass(neg.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(neg.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(neg.cb, 0, 1, &vb.buffer, &off);
            vkCmdBindIndexBuffer(neg.cb, ib.buffer, 0,
                                 VK_INDEX_TYPE_UINT8_EXT);
            vkCmdDrawIndexed(neg.cb, 6, 1, 0, 0, 0);
            vkCmdEndRenderPass(neg.cb);
            record_readback(neg, t);
            VK_CHECK(vkEndCommandBuffer(neg.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &neg.cb;
            VkResult sub = vkQueueSubmit(neg.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(sub == VK_SUCCESS,
                   "feature-disabled UINT8 draw is dropped cleanly");
            VK_CHECK(vkQueueWaitIdle(neg.queue));
            std::vector<uint8_t> px = finish_readback(neg, t);
            bool intact = true;
            for (uint8_t b : px)
                if (b != 0xAB) intact = false;
            EXPECT(intact,
                   "feature-disabled UINT8 bind/draw leaves target untouched");
            neg.destroy_buffer(vb);
            neg.destroy_buffer(ib);
            vkDestroyPipeline(neg.device, pipe, nullptr);
            destroy_target(neg, t);
            neg.destroy();
        }
    }
    return true;
}

bool test_positive_and_negative() {
    const std::string outdir = [] {
        const char* s = std::getenv("AURORA_VK_INDEX_UINT8_OUT");
        return s ? std::string(s) : std::string();
    }();

    const char* exts[] = {"VK_EXT_index_type_uint8",
                          "VK_KHR_index_type_uint8"};
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_probe({exts[0], exts[1]}, FeatureMode::DirectTrue,
                                 &dev));
    Ctx c;
    c.attach(dev);
    Target target;
    make_target(c, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR,
                &target);

    VkPipeline pipe_list = VK_NULL_HANDLE;
    VkPipeline pipe_strip_restart = VK_NULL_HANDLE;
    VkPipeline pipe_fan_restart = VK_NULL_HANDLE;
    VkPipeline pipe_instanced = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, target.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                           false, false, &pipe_list));
    VK_CHECK(make_pipeline(c, target.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                           true, false, &pipe_strip_restart));
    VK_CHECK(make_pipeline(c, target.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                           true, false, &pipe_fan_restart));
    VK_CHECK(make_pipeline(c, target.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                           false, true, &pipe_instanced));

    bool ok = true;

    // ---- 1: UINT8_EXT triangle list with odd byte offset, firstIndex and
    // vertexOffset; exact 8x8 full-screen red coverage ---------------------
    {
        V4PC verts[5] = {vertex(0, 0, 0, 0, 0),
                         vertex(-1, -1, 1, 0, 0),
                         vertex(1, -1, 1, 0, 0),
                         vertex(1, 1, 1, 0, 0),
                         vertex(-1, 1, 1, 0, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[12] = {0xAA, 0xAA, 0xAA, 0xAA, 0xAA,
                                 0xEE, 0,    1,    2,    0,
                                 2,    3};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        std::vector<uint8_t> px =
            draw_and_read(c, target, pipe_list, vb, &ib,
                          VK_INDEX_TYPE_UINT8_EXT, 5, 6, 1, 1, 1, nullptr);
        EXPECT(check_image(px, "list", {64, 0, 0, 0}, false),
               "UINT8 list offset/firstIndex/vertexOffset exact pixels");
        write_dump(outdir, "list_offset.bin", px);
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
    }

    // ---- 2: UINT8_EXT triangle strip restart (0xFF) two half-screen
    // segments, segment-local winding; exact left-red/right-green pixels ---
    {
        V4PC verts[8] = {
            vertex(-1, -1, 1, 0, 0), vertex(0, -1, 1, 0, 0),
            vertex(-1, 1, 1, 0, 0),  vertex(0, 1, 1, 0, 0),
            vertex(0, -1, 0, 1, 0),  vertex(1, -1, 0, 1, 0),
            vertex(0, 1, 0, 1, 0),   vertex(1, 1, 0, 1, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[9] = {0, 1, 2, 3, 0xFF, 4, 5, 6, 7};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        std::vector<uint8_t> px =
            draw_and_read(c, target, pipe_strip_restart, vb, &ib,
                          VK_INDEX_TYPE_UINT8_EXT, 0, 9, 0, 0, 1, nullptr);
        EXPECT(check_image(px, "strip", {32, 32, 0, 0}, true),
               "UINT8 strip restart 0xFF exact left/right pixels");
        write_dump(outdir, "strip_restart.bin", px);
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
    }

    // ---- 3: KHR alias enum, triangle fan restart (0xFF) -------------------
    {
        V4PC verts[8] = {
            vertex(-1, -1, 1, 0, 0), vertex(0, -1, 1, 0, 0),
            vertex(0, 1, 1, 0, 0),   vertex(-1, 1, 1, 0, 0),
            vertex(0, -1, 0, 1, 0),  vertex(1, -1, 0, 1, 0),
            vertex(1, 1, 0, 1, 0),   vertex(0, 1, 0, 1, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[9] = {0, 1, 2, 3, 0xFF, 4, 5, 6, 7};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        std::vector<uint8_t> px =
            draw_and_read(c, target, pipe_fan_restart, vb, &ib,
                          VK_INDEX_TYPE_UINT8_KHR, 0, 9, 0, 0, 1, nullptr);
        EXPECT(check_image(px, "fan", {32, 32, 0, 0}, true),
               "UINT8_KHR fan restart 0xFF exact left/right pixels");
        write_dump(outdir, "fan_restart.bin", px);
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
    }

    // ---- 4: indexed instancing (2 instances, gl_InstanceIndex) ------------
    {
        V4PC verts[4] = {vertex(-1, -1, 1, 0, 0),
                         vertex(1, -1, 1, 0, 0),
                         vertex(1, 1, 1, 0, 0),
                         vertex(-1, 1, 1, 0, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[6] = {0, 1, 2, 0, 2, 3};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        std::vector<uint8_t> px =
            draw_and_read(c, target, pipe_instanced, vb, &ib,
                          VK_INDEX_TYPE_UINT8_EXT, 0, 6, 0, 0, 2, nullptr);
        EXPECT(check_image(px, "instanced", {8, 16, 40, 0}, true),
               "UINT8 indexed instancing exact per-instance pixels");
        write_dump(outdir, "instanced.bin", px);
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
    }

    // ---- 5: indirect indexed UINT8 draw -----------------------------------
    {
        V4PC verts[4] = {vertex(-1, -1, 1, 0, 0),
                         vertex(1, -1, 1, 0, 0),
                         vertex(1, 1, 1, 0, 0),
                         vertex(-1, 1, 1, 0, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[6] = {0, 1, 2, 0, 2, 3};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        VkDrawIndexedIndirectCommand cmd{};
        cmd.indexCount = 6;
        cmd.instanceCount = 1;
        cmd.firstIndex = 0;
        cmd.vertexOffset = 0;
        cmd.firstInstance = 0;
        Buffer indirect = c.upload_buffer(
            sizeof cmd,
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            &cmd, sizeof cmd);
        std::vector<uint8_t> px =
            draw_and_read(c, target, pipe_list, vb, &ib,
                          VK_INDEX_TYPE_UINT8_EXT, 0, 0, 0, 0, 1, &indirect);
        EXPECT(check_image(px, "indirect", {64, 0, 0, 0}, false),
               "UINT8 indexed indirect exact full-screen pixels");
        write_dump(outdir, "indirect.bin", px);
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
        c.destroy_buffer(indirect);
    }

    // ---- Negative record-time matrix --------------------------------------
    // Missing buffer / missing bind: draw is dropped, target stays clear.
    {
        c.begin();
        begin_clear_pass(c, target);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_list);
        vkCmdBindIndexBuffer(c.cb, VK_NULL_HANDLE, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(c.cb, 3, 1, 0, 0, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, target);
        c.submit();
        std::vector<uint8_t> px = finish_readback(c, target);
        EXPECT(check_image(px, "missing", {0, 0, 64, 0}, false),
               "missing index buffer bind/draw rejected with no pixels");
    }

    // Invalid type / misaligned / out-of-range bind preserves previous valid
    // UINT16 binding: draw must still render the full-screen red quad.
    {
        V4PC verts[4] = {vertex(-1, -1, 1, 0, 0),
                         vertex(1, -1, 1, 0, 0),
                         vertex(1, 1, 1, 0, 0),
                         vertex(-1, 1, 1, 0, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint16_t idx16[6] = {0, 1, 2, 0, 2, 3};
        Buffer ib16 = c.upload_buffer(
            sizeof idx16, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx16,
            sizeof idx16);
        const uint8_t idx8[6] = {0, 1, 2, 0, 2, 3};
        Buffer ib8 = c.upload_buffer(sizeof idx8,
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx8,
                                     sizeof idx8);
        c.begin();
        begin_clear_pass(c, target);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_list);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdBindIndexBuffer(c.cb, ib16.buffer, 0, VK_INDEX_TYPE_UINT16);
        // Every one of these binds is rejected and must leave ib16 active.
        vkCmdBindIndexBuffer(c.cb, ib8.buffer, 0,
                             static_cast<VkIndexType>(99));
        vkCmdBindIndexBuffer(c.cb, ib8.buffer, 1, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer(c.cb, ib8.buffer, 2, VK_INDEX_TYPE_UINT32);
        vkCmdBindIndexBuffer(c.cb, VK_NULL_HANDLE, 0, VK_INDEX_TYPE_UINT8_EXT);
        vkCmdBindIndexBuffer(c.cb, ib8.buffer, sizeof idx8 + 1,
                             VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(c.cb, 6, 1, 0, 0, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, target);
        c.submit();
        std::vector<uint8_t> px = finish_readback(c, target);
        EXPECT(check_image(px, "retained", {64, 0, 0, 0}, false),
               "rejected binds preserve prior UINT16 index binding");
        c.destroy_buffer(vb);
        c.destroy_buffer(ib16);
        c.destroy_buffer(ib8);
    }

    // Final failed-submit case loses the device, so it runs last: UINT8 range
    // firstIndex+count beyond the bound buffer must fail submit loudly.
    {
        V4PC verts[4] = {vertex(-1, -1, 1, 0, 0),
                         vertex(1, -1, 1, 0, 0),
                         vertex(1, 1, 1, 0, 0),
                         vertex(-1, 1, 1, 0, 0)};
        Buffer vb = c.upload_buffer(
            sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts,
            sizeof verts);
        const uint8_t idx[6] = {0, 1, 2, 0, 2, 3};
        Buffer ib = c.upload_buffer(sizeof idx,
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx,
                                    sizeof idx);
        c.begin();
        begin_clear_pass(c, target);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_list);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdBindIndexBuffer(c.cb, ib.buffer, 0, VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(c.cb, 2, 1, 0xFFFFFFFFu, 0, 0);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VkResult sub = vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sub != VK_SUCCESS,
               "UINT8 index range overflow fails submit loudly");
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
        // Resources still destroy cleanly after device-lost submit failure.
        (void)ok;
    }

    destroy_target(c, target);
    vkDestroyPipeline(c.device, pipe_list, nullptr);
    vkDestroyPipeline(c.device, pipe_strip_restart, nullptr);
    vkDestroyPipeline(c.device, pipe_fan_restart, nullptr);
    vkDestroyPipeline(c.device, pipe_instanced, nullptr);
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

    bool ok = test_contract();
    ok = test_positive_and_negative() && ok;

    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_index_type_uint8: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_index_type_uint8: PASS\n");
    return 0;
}
