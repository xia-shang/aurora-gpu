// Bounded Vulkan 1x R8_UNORM / R8G8_UNORM colour attachment tests.
//
// Exercises the format/usage feature contract, linear 2D 1x limit queries,
// explicit and render-pass clears, render-pass/dynamic-rendering draws,
// present/absent-channel write masks, MRT mixing with RGBA8, large-point
// rendering, byte-exact readback and the loud negative validation matrix.
// The RTL runner compares every dumped attachment against RefBackend and
// requires the SimBackend raster/shade/ROP path to have executed.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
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
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d\n", (int)r_,   \
                         __FILE__, __LINE__);                                \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

uint32_t kW = 8;
uint32_t kH = 8;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule make_module(VkDevice dev, const char* path) {
    auto code = read_file(path);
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

uint32_t format_bpp(VkFormat f) {
    if (f == VK_FORMAT_R8_UNORM) return 1;
    if (f == VK_FORMAT_R8G8_UNORM) return 2;
    return 4;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPipelineLayout empty_layout = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};

    void init() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, &phys));
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        std::printf("physical device: %s\n", props.deviceName);
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        VkPhysicalDeviceFeatures feat{};
        feat.largePoints = VK_TRUE;
        feat.logicOp = VK_TRUE;
        feat.independentBlend = VK_TRUE;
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
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &empty_layout));
    }
    void destroy() {
        if (device && empty_layout)
            vkDestroyPipelineLayout(device, empty_layout, nullptr);
        empty_layout = VK_NULL_HANDLE;
        if (device && pool) vkDestroyCommandPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        if (device) vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
        if (instance) vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags props) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags & props) == props)
                return i;
        std::fprintf(stderr, "no suitable memory type\n");
        std::exit(1);
    }
    Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                       VkDeviceMemory* mem_out = nullptr) {
        Buffer b;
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
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        if (mem_out) *mem_out = b.memory;
        return b;
    }
    void destroy_buffer(Buffer& b) {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }
    void destroy_image(Image& im) {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.image) vkDestroyImage(device, im.image, nullptr);
        if (im.memory) vkFreeMemory(device, im.memory, nullptr);
        im = {};
    }
    VkResult try_create_image(VkFormat fmt, VkImageUsageFlags usage,
                              uint32_t mips, uint32_t layers,
                              VkSampleCountFlagBits samples,
                              VkImageCreateFlags flags, VkImage* out) {
        *out = VK_NULL_HANDLE;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {kW, kH, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = layers;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = usage;
        ci.flags = flags;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        return vkCreateImage(device, &ci, nullptr, out);
    }
    Image make_image(VkFormat fmt,
                     VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_DST_BIT) {
        Image im;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {kW, kH, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateImage(device, &ci, nullptr, &im.image));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, im.image, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_mem(req.memoryTypeBits, 0);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &im.memory));
        VK_CHECK(vkBindImageMemory(device, im.image, im.memory, 0));
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &im.view));
        im.format = fmt;
        return im;
    }
    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }
    void submit() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }
    VkRenderPass make_rp(const std::vector<VkFormat>& formats,
                         VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
        std::vector<VkAttachmentDescription> atts;
        std::vector<VkAttachmentReference> refs;
        for (size_t i = 0; i < formats.size(); ++i) {
            VkAttachmentDescription ca{};
            ca.format = formats[i];
            ca.samples = samples;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ca.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
            atts.push_back(ca);
            refs.push_back({static_cast<uint32_t>(i),
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
        }
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = static_cast<uint32_t>(refs.size());
        sub.pColorAttachments = refs.empty() ? nullptr : refs.data();
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = static_cast<uint32_t>(atts.size());
        rpi.pAttachments = atts.data();
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &rp));
        return rp;
    }
    VkFramebuffer make_fb(VkRenderPass rp, const std::vector<Image*>& imgs) {
        std::vector<VkImageView> views;
        for (Image* im : imgs) views.push_back(im->view);
        VkFramebufferCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fi.renderPass = rp;
        fi.attachmentCount = static_cast<uint32_t>(views.size());
        fi.pAttachments = views.data();
        fi.width = kW;
        fi.height = kH;
        fi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(device, &fi, nullptr, &fb));
        return fb;
    }
    std::vector<uint8_t> read_image(Image& im) {
        const uint32_t bpp = format_bpp(im.format);
        const VkDeviceSize bytes = VkDeviceSize(kW) * kH * bpp;
        Buffer b = make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        begin();
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.image = im.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &bar);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(cb, im.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.buffer,
                               1, &r);
        VkImageMemoryBarrier back{};
        back.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        back.image = im.image;
        back.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        back.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        back.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                             0, nullptr, 1, &back);
        submit();
        std::vector<uint8_t> out(static_cast<size_t>(bytes));
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(out.data(), p, out.size());
        vkUnmapMemory(device, b.memory);
        destroy_buffer(b);
        return out;
    }
};

struct V4PC {
    float p[4];
    float c[4];
};

float ndc(uint32_t px) {
    return (static_cast<float>(px) / static_cast<float>(kW)) * 2.0f - 1.0f;
}

Buffer make_tri_buffer(Ctx& c, float r, float g, float b, float a) {
    V4PC v[3] = {{{ndc(2), ndc(2), 0.0f, 1.0f}, {r, g, b, a}},
                 {{ndc(6), ndc(2), 0.0f, 1.0f}, {r, g, b, a}},
                 {{ndc(2), ndc(6), 0.0f, 1.0f}, {r, g, b, a}}};
    Buffer vb = c.make_buffer(sizeof v, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    void* p = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &p));
    std::memcpy(p, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);
    return vb;
}

struct PipeOpts {
    VkRenderPass rp = VK_NULL_HANDLE;
    bool dynamic = false;
    std::vector<VkFormat> dyn_formats;
    uint32_t color_count = 1;
    uint32_t write_mask = 0xF;
    bool blend_enable = false;
    bool logic_op = false;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool points = false;
    const char* vs = AURORA_SPV_DIR "/core_rast.vert.spv";
    const char* fs = AURORA_SPV_DIR "/core_rast.frag.spv";
};

VkResult make_pipeline(Ctx& c, const PipeOpts& o, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(c.device, o.vs);
    VkShaderModule fs = make_module(c.device, o.fs);
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1] = st[0];
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    VkVertexInputBindingDescription bind{};
    bind.binding = 0;
    bind.stride = o.points ? 20 : sizeof(V4PC);
    bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    attrs[1] = {1, 0,
                o.points ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT,
                16};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = o.points ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                            : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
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
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = o.samples;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = o.write_mask;
    cba.blendEnable = o.blend_enable ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(o.color_count, cba);
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.logicOpEnable = o.logic_op ? VK_TRUE : VK_FALSE;
    cbs.logicOp = VK_LOGIC_OP_COPY;
    cbs.attachmentCount = static_cast<uint32_t>(cbas.size());
    cbs.pAttachments = cbas.data();
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    if (o.dynamic) {
        pri.colorAttachmentCount = static_cast<uint32_t>(o.dyn_formats.size());
        pri.pColorAttachmentFormats = o.dyn_formats.data();
    }
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = o.dynamic ? &pri : nullptr;
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cbs;
    gp.layout = c.empty_layout;
    gp.renderPass = o.dynamic ? VK_NULL_HANDLE : o.rp;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &p);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    if (r == VK_SUCCESS) {
        *out = p;
    } else {
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        EXPECT(p == VK_NULL_HANDLE, "failed pipeline creation returns null");
    }
    return r;
}

void draw_tri(Ctx& c, VkPipeline p, Buffer& vb, uint32_t count = 3) {
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, count, 1, 0, 0);
}

void begin_rp(Ctx& c, VkRenderPass rp, VkFramebuffer fb,
              const std::vector<VkClearValue>& clears) {
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = static_cast<uint32_t>(clears.size());
    bi.pClearValues = clears.data();
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
}

VkClearColorValue clear_rgb(float r, float g, float b, float a = 1.0f) {
    VkClearColorValue v{};
    v.float32[0] = r;
    v.float32[1] = g;
    v.float32[2] = b;
    v.float32[3] = a;
    return v;
}

const uint8_t* px_rgba(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
                       uint32_t bpp) {
    return &px[(static_cast<size_t>(y) * kW + x) * bpp];
}

void write_dump(const std::string& prefix, const char* name,
                const std::vector<uint8_t>& bytes) {
    if (prefix.empty()) return;
    std::ofstream f(prefix + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

bool test_contract(Ctx& c) {
    struct ExpectFmt {
        VkFormat fmt;
        VkFormatFeatureFlags want;
    };
    const ExpectFmt fmts[] = {
        {VK_FORMAT_R8_UNORM,
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT},
        {VK_FORMAT_R8G8_UNORM,
         VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_TRANSFER_DST_BIT},
    };
    for (const ExpectFmt& e : fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, e.fmt, &fp);
        EXPECT(fp.linearTilingFeatures == e.want &&
                   fp.optimalTilingFeatures == e.want &&
                   fp.bufferFeatures == 0,
               e.fmt == VK_FORMAT_R8_UNORM
                   ? "R8_UNORM features = attachment+transfer+shadow sampled"
                   : "R8G8_UNORM features = attachment+transfer only");
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        VkFormatProperties3 f3{};
        f3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        fp2.pNext = &f3;
        vkGetPhysicalDeviceFormatProperties2(c.phys, e.fmt, &fp2);
        EXPECT(fp2.formatProperties.linearTilingFeatures == e.want &&
                   f3.linearTilingFeatures == e.want &&
                   f3.optimalTilingFeatures == e.want &&
                   f3.bufferFeatures == 0,
               "FormatProperties2/3 mirrors the narrow format features");

        for (VkImageTiling tiling :
             {VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL}) {
            VkImageFormatProperties ifp{};
            VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
                c.phys, e.fmt, VK_IMAGE_TYPE_2D, tiling,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp);
            EXPECT(qr == VK_SUCCESS && ifp.maxExtent.width == 4096 &&
                       ifp.maxExtent.height == 4096 && ifp.maxMipLevels == 1 &&
                       ifp.maxArrayLayers == 1 &&
                       ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
                   "narrow colour query is 2D 1x single-mip single-layer");
        }
    }
    {
        VkImageFormatProperties ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   c.phys, VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_2D,
                   VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   0, &ifp) == VK_SUCCESS &&
                   ifp.maxMipLevels == 13 && ifp.maxArrayLayers == 64 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "R8 shadow sampled/transfer query contract preserved");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   c.phys, VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_2D,
                   VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT,
                   0, &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "R8 attachment+sampled mixed usage rejected");
        for (VkImageUsageFlags bad :
             {VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT),
              VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT),
              VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_STORAGE_BIT)}) {
            EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                       c.phys, VK_FORMAT_R8G8_UNORM, VK_IMAGE_TYPE_2D,
                       VK_IMAGE_TILING_LINEAR, bad, 0, &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "R8G8 unsupported sampled/storage usage query rejected");
        }
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   c.phys, VK_FORMAT_R8G8_UNORM, VK_IMAGE_TYPE_2D,
                   VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                   VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "R8G8 cube colour query rejected");
    }
    // Negative creation matrix.
    for (VkFormat f : {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM}) {
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        struct BadCreate {
            const char* what;
            uint32_t mips;
            uint32_t layers;
            VkSampleCountFlagBits samples;
            VkImageCreateFlags flags;
            VkImageUsageFlags usage;
        };
        const BadCreate bads[] = {
            {"narrow 4x MSAA image rejected", 1, 1, VK_SAMPLE_COUNT_4_BIT, 0,
             usage},
            {"narrow 8x MSAA image rejected", 1, 1, VK_SAMPLE_COUNT_8_BIT, 0,
             usage},
            {"narrow mipmapped image rejected", 2, 1, VK_SAMPLE_COUNT_1_BIT, 0,
             usage},
            {"narrow arrayed image rejected", 1, 2, VK_SAMPLE_COUNT_1_BIT, 0,
             usage},
            {"narrow cube image rejected", 1, 6, VK_SAMPLE_COUNT_1_BIT,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, usage},
            {"narrow attachment+sampled rejected", 1, 1,
             VK_SAMPLE_COUNT_1_BIT, 0,
             VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT)},
            {"narrow attachment+storage rejected", 1, 1,
             VK_SAMPLE_COUNT_1_BIT, 0,
             VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_STORAGE_BIT)},
        };
        for (const BadCreate& b : bads) {
            VkImage im = VK_NULL_HANDLE;
            VkResult r = c.try_create_image(
                f, b.usage, b.mips, b.layers, b.samples, b.flags, &im);
            EXPECT(r != VK_SUCCESS && im == VK_NULL_HANDLE, b.what);
            if (im) vkDestroyImage(c.device, im, nullptr);
        }
    }
    {
        VkImage im = VK_NULL_HANDLE;
        EXPECT(c.try_create_image(
                   VK_FORMAT_R8G8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, 1, 1,
                   VK_SAMPLE_COUNT_1_BIT, 0, &im) != VK_SUCCESS &&
                   im == VK_NULL_HANDLE,
               "R8G8 sampled-only image rejected");
        im = VK_NULL_HANDLE;
        EXPECT(c.try_create_image(
                   VK_FORMAT_R8G8_UNORM,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1, 1,
                   VK_SAMPLE_COUNT_1_BIT, 0, &im) == VK_SUCCESS,
               "R8G8 colour attachment image accepted");
        if (im) vkDestroyImage(c.device, im, nullptr);
        im = VK_NULL_HANDLE;
        EXPECT(c.try_create_image(
                   VK_FORMAT_R8_UNORM,
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   2, 1, VK_SAMPLE_COUNT_1_BIT, 0, &im) == VK_SUCCESS,
               "R8 shadow sampled mip image creation preserved");
        if (im) vkDestroyImage(c.device, im, nullptr);
    }
    // Render-pass/pipeline validation for the 1x replace-only contract.
    {
        VkRenderPass bad_rp = VK_NULL_HANDLE;
        VkAttachmentDescription ca{};
        ca.format = VK_FORMAT_R8_UNORM;
        ca.samples = VK_SAMPLE_COUNT_4_BIT;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ca.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &ca;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        EXPECT(vkCreateRenderPass(c.device, &rpi, nullptr, &bad_rp) !=
                       VK_SUCCESS &&
                   bad_rp == VK_NULL_HANDLE,
               "R8 4x MSAA render pass rejected");
        PipeOpts o;
        o.dynamic = true;
        o.dyn_formats = {VK_FORMAT_R8_UNORM};
        o.blend_enable = true;
        VkPipeline bad = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, o, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "R8 blendEnable pipeline rejected");
        o.blend_enable = false;
        o.logic_op = true;
        EXPECT(make_pipeline(c, o, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "R8 logicOp pipeline rejected");
        o.logic_op = false;
        o.dyn_formats = {VK_FORMAT_R8G8_UNORM};
        o.blend_enable = true;
        EXPECT(make_pipeline(c, o, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "R8G8 blendEnable pipeline rejected");
        o.blend_enable = false;
        o.samples = VK_SAMPLE_COUNT_4_BIT;
        o.dyn_formats = {VK_FORMAT_R8_UNORM};
        EXPECT(make_pipeline(c, o, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "R8 4x MSAA dynamic pipeline rejected");
        o.samples = VK_SAMPLE_COUNT_1_BIT;
        o.dyn_formats = {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM};
        o.color_count = 2;
        o.write_mask = 0xF;
        VkPipeline good = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, o, &good) == VK_SUCCESS &&
                   good != VK_NULL_HANDLE,
               "R8/R8G8 mixed dynamic-rendering pipeline accepted");
        if (good) vkDestroyPipeline(c.device, good, nullptr);
    }
    return true;
}

bool test_suite(Ctx& c, const char* outdir) {
    const std::string prefix = outdir ? std::string(outdir) : std::string();
    Image r8 = c.make_image(VK_FORMAT_R8_UNORM);
    Image r8g8 = c.make_image(VK_FORMAT_R8G8_UNORM);
    Buffer tri = make_tri_buffer(c, 0.25f, 0.75f, 1.0f, 1.0f);

    // ---- explicit vkCmdClearColorImage + readback -----------------------
    {
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkClearColorValue cv = clear_rgb(1.0f, 0.0f, 0.0f, 1.0f);
        VkClearColorValue cv88 = clear_rgb(1.0f, 1.0f, 0.0f, 1.0f);
        c.begin();
        vkCmdClearColorImage(c.cb, r8.image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1,
                             &range);
        vkCmdClearColorImage(c.cb, r8g8.image, VK_IMAGE_LAYOUT_GENERAL, &cv88,
                             1, &range);
        c.submit();
        auto b8 = c.read_image(r8);
        auto b88 = c.read_image(r8g8);
        EXPECT(b8.size() == size_t(kW) * kH &&
                   std::all_of(b8.begin(), b8.end(),
                               [](uint8_t v) { return v == 255; }),
               "R8 explicit clear writes one byte/pixel (R=255)");
        EXPECT(b88.size() == size_t(kW) * kH * 2 &&
                   std::all_of(b88.begin(), b88.end(), [](uint8_t v) {
                       return v == 255;
                   }),
               "R8G8 explicit clear writes two bytes/pixel");
        write_dump(prefix, "r8_clear.bin", b8);
        write_dump(prefix, "r8g8_clear.bin", b88);
    }

    // ---- render-pass clear + draw for R8 --------------------------------
    {
        VkRenderPass rp = c.make_rp({VK_FORMAT_R8_UNORM});
        VkFramebuffer fb = c.make_fb(rp, {&r8});
        PipeOpts o;
        o.rp = rp;
        o.write_mask = 0x1;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, o, &p));
        c.begin();
        VkClearValue cv{};
        cv.color = clear_rgb(1.0f, 0.0f, 0.0f, 1.0f);
        begin_rp(c, rp, fb, {cv});
        draw_tri(c, p, tri);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        auto b = c.read_image(r8);
        EXPECT(px_rgba(b, 0, 0, 1)[0] == 255,
               "R8 render-pass clear preserves untouched corner");
        EXPECT(px_rgba(b, 3, 3, 1)[0] == 64 &&
                   px_rgba(b, 7, 7, 1)[0] == 255,
               "R8 render-pass draw replaces covered pixels with R=64");
        write_dump(prefix, "r8_renderpass.bin", b);
        // Absent G/B/A mask bits write nothing on R8.
        o.write_mask = 0xE;
        VkPipeline pm = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, o, &pm));
        c.begin();
        begin_rp(c, rp, fb, {cv});
        draw_tri(c, pm, tri);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        b = c.read_image(r8);
        EXPECT(std::all_of(b.begin(), b.end(),
                           [](uint8_t v) { return v == 255; }),
               "R8 mask 0xE (only absent channels) writes nothing");
        write_dump(prefix, "r8_mask_absent.bin", b);
        vkDestroyPipeline(c.device, pm, nullptr);
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
    }

    // ---- render-pass clear + draw + write masks for R8G8 ----------------
    {
        VkRenderPass rp = c.make_rp({VK_FORMAT_R8G8_UNORM});
        VkFramebuffer fb = c.make_fb(rp, {&r8g8});
        VkClearValue cv{};
        cv.color = clear_rgb(1.0f, 0.0f, 0.0f, 1.0f);
        for (uint32_t mask : {0x1u, 0x2u}) {
            PipeOpts o;
            o.rp = rp;
            o.write_mask = mask;
            VkPipeline p = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, o, &p));
            c.begin();
            begin_rp(c, rp, fb, {cv});
            draw_tri(c, p, tri);
            vkCmdEndRenderPass(c.cb);
            c.submit();
            auto b = c.read_image(r8g8);
            const uint8_t* corner = px_rgba(b, 0, 0, 2);
            const uint8_t* mid = px_rgba(b, 3, 3, 2);
            EXPECT(corner[0] == 255 && corner[1] == 0,
                   "R8G8 render-pass clear corner remains [255,0]");
            const uint8_t want_r = (mask & 1u) ? 64 : 255;
            const uint8_t want_g = (mask & 2u) ? 191 : 0;
            EXPECT(mid[0] == want_r && mid[1] == want_g,
                   "R8G8 component write mask updates present bytes only");
            const char* name = mask == 0x1u ? "r8g8_mask_r.bin"
                                           : "r8g8_mask_g.bin";
            write_dump(prefix, name, b);
            vkDestroyPipeline(c.device, p, nullptr);
        }
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
    }

    // ---- dynamic rendering clear/draw/readback for R8 and R8G8 -----------
    {
        // Dynamic rendering MRT mixing R8 + R8G8.
        PipeOpts o;
        o.dynamic = true;
        o.dyn_formats = {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM};
        o.color_count = 2;
        o.write_mask = 0x3;
        o.fs = AURORA_SPV_DIR "/mrt.frag.spv";
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, o, &p));
        VkRenderingAttachmentInfo atts[2]{};
        for (int i = 0; i < 2; ++i) {
            atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            atts[i].imageView = i == 0 ? r8.view : r8g8.view;
            atts[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[i].clearValue.color =
                i == 0 ? clear_rgb(0.0f, 0.0f, 0.0f, 1.0f)
                       : clear_rgb(0.0f, 1.0f, 0.0f, 1.0f);
        }
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = atts;
        c.begin();
        vkCmdBeginRendering(c.cb, &ri);
        draw_tri(c, p, tri);
        vkCmdEndRendering(c.cb);
        c.submit();
        auto b0 = c.read_image(r8);
        auto b1 = c.read_image(r8g8);
        const uint8_t* m0 = px_rgba(b0, 3, 3, 1);
        const uint8_t* m1 = px_rgba(b1, 3, 3, 2);
        EXPECT(px_rgba(b0, 0, 0, 1)[0] == 0 && m0[0] == 64,
               "dynamic MRT R8 target 0 exact");
        EXPECT(px_rgba(b1, 0, 0, 2)[0] == 0 &&
                   px_rgba(b1, 0, 0, 2)[1] == 255 && m1[0] == 128 &&
                   m1[1] == 64,
               "dynamic MRT R8G8 target 1 exact");
        write_dump(prefix, "mrt_dynamic_r8.bin", b0);
        write_dump(prefix, "mrt_dynamic_r8g8.bin", b1);
        vkDestroyPipeline(c.device, p, nullptr);
    }

    // ---- static MRT mixing R8 + R8G8 + RGBA8 ----------------------------
    {
        Image rgba = c.make_image(VK_FORMAT_R8G8B8A8_UNORM);
        VkRenderPass rp = c.make_rp(
            {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM,
             VK_FORMAT_R8G8B8A8_UNORM});
        VkFramebuffer fb = c.make_fb(rp, {&r8, &r8g8, &rgba});
        PipeOpts o;
        o.rp = rp;
        o.color_count = 3;
        o.write_mask = 0xF;
        o.fs = AURORA_SPV_DIR "/mrt.frag.spv";
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, o, &p));
        VkClearValue clears[3]{};
        clears[0].color = clear_rgb(0.0f, 0.0f, 0.0f, 1.0f);
        clears[1].color = clear_rgb(0.0f, 1.0f, 0.0f, 1.0f);
        clears[2].color = clear_rgb(1.0f, 0.0f, 0.0f, 1.0f);
        c.begin();
        begin_rp(c, rp, fb, {clears[0], clears[1], clears[2]});
        draw_tri(c, p, tri);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        auto b0 = c.read_image(r8);
        auto b1 = c.read_image(r8g8);
        auto b2 = c.read_image(rgba);
        EXPECT(px_rgba(b0, 0, 0, 1)[0] == 0 &&
                   px_rgba(b0, 3, 3, 1)[0] == 64,
               "MRT R8 target clear/draw exact");
        EXPECT(px_rgba(b1, 0, 0, 2)[0] == 0 &&
                   px_rgba(b1, 0, 0, 2)[1] == 255 &&
                   px_rgba(b1, 3, 3, 2)[0] == 128 &&
                   px_rgba(b1, 3, 3, 2)[1] == 64,
               "MRT R8G8 target clear/draw exact");
        EXPECT(px_rgba(b2, 0, 0, 4)[0] == 255 &&
                   px_rgba(b2, 3, 3, 4)[0] == 26 &&
                   px_rgba(b2, 3, 3, 4)[1] == 51 &&
                   px_rgba(b2, 3, 3, 4)[2] == 77 &&
                   px_rgba(b2, 3, 3, 4)[3] == 102,
               "MRT RGBA8 target remains byte-exact alongside narrow targets");
        write_dump(prefix, "mrt_r8.bin", b0);
        write_dump(prefix, "mrt_r8g8.bin", b1);
        write_dump(prefix, "mrt_rgba8.bin", b2);
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(rgba);
        // r8/r8g8 now hold MRT result; clear them for later tests if needed.
    }

    // ---- large-point drawing into R8 ------------------------------------
    {
        VkRenderPass rp = c.make_rp({VK_FORMAT_R8_UNORM});
        VkFramebuffer fb = c.make_fb(rp, {&r8});
        PipeOpts o;
        o.rp = rp;
        o.points = true;
        o.vs = AURORA_SPV_DIR "/core_pointsize.vert.spv";
        o.write_mask = 0x1;
        VkPipeline p = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, o, &p));
        struct PV {
            float p[4];
            float size;
        };
        PV pt{{ndc(4) + 0.125f, ndc(4) + 0.125f, 0.0f, 1.0f}, 4.0f};
        Buffer vb = c.make_buffer(sizeof pt, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        void* mp = nullptr;
        VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof pt, 0, &mp));
        std::memcpy(mp, &pt, sizeof pt);
        vkUnmapMemory(c.device, vb.memory);
        VkClearValue cv{};
        cv.color = clear_rgb(0.0f, 0.0f, 0.0f, 1.0f);
        c.begin();
        begin_rp(c, rp, fb, {cv});
        draw_tri(c, p, vb, 1);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        auto b = c.read_image(r8);
        uint32_t drawn = 0;
        for (uint8_t v : b)
            if (v == 255) ++drawn;
        EXPECT(drawn > 4, "large point renders a multi-pixel R8 footprint");
        write_dump(prefix, "r8_points.bin", b);
        vkDestroyBuffer(c.device, vb.buffer, nullptr);
        vkFreeMemory(c.device, vb.memory, nullptr);
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
    }

    vkDestroyBuffer(c.device, tri.buffer, nullptr);
    vkFreeMemory(c.device, tri.memory, nullptr);
    c.destroy_image(r8);
    c.destroy_image(r8g8);
    return true;
}

}  // namespace

int main() {
    if (const char* s = std::getenv("AURORA_VK_NARROW_SIZE")) {
        const uint32_t v = static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
        if (v >= 8 && v <= 64) {
            kW = v;
            kH = v;
        }
    }
    Ctx c;
    c.init();
    bool ok = test_contract(c);
    ok = ok && test_suite(c, std::getenv("AURORA_VK_NARROW_OUT"));
    c.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok || g_failures) return 1;
    std::printf("test_narrow_color: PASS\n");
    return 0;
}
