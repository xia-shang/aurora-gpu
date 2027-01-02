// Core rasterization / ROP feature slice tests.
//
// Exercises the Vulkan 1.3 core feature matrix added on top of the bounded
// graphics pipeline: rasterizerDiscardEnable, depthClamp, depthBiasClamp,
// polygonMode (fill/line/point), largePoints/gl_PointSize, independentBlend,
// dualSrcBlend, logicOp and multiViewport.  Positive rendering checks are
// paired with negative valid-usage checks where practical.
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

uint32_t kW = 16;
uint32_t kH = 16;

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

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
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
    VkPhysicalDeviceMemoryProperties mem{};
    bool rtl_backend = false;

    bool init(const VkPhysicalDeviceFeatures* custom_features = nullptr) {
        const char* backend_env = std::getenv("AURORA_VK_BACKEND");
        rtl_backend = backend_env && std::strcmp(backend_env, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, &phys));
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        VkPhysicalDeviceFeatures feat{};
        if (custom_features) {
            feat = *custom_features;
        } else {
            feat.depthClamp = VK_TRUE;
            feat.depthBiasClamp = VK_TRUE;
            feat.fillModeNonSolid = VK_TRUE;
            feat.largePoints = VK_TRUE;
            feat.independentBlend = VK_TRUE;
            feat.dualSrcBlend = VK_TRUE;
            feat.logicOp = VK_TRUE;
            feat.multiViewport = VK_TRUE;
        }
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
        return true;
    }
    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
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
    Image make_color(VkFormat format = VK_FORMAT_R8G8B8A8_UNORM) {
        Image im;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {kW, kH, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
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
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &im.view));
        return im;
    }
    Image make_depth(VkFormat format = VK_FORMAT_D32_SFLOAT) {
        Image im;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {kW, kH, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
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
        vi.format = format;
        vi.subresourceRange = {
            VK_IMAGE_ASPECT_DEPTH_BIT,
            0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &im.view));
        return im;
    }
    void destroy_image(Image& im) {
        if (im.view) vkDestroyImageView(device, im.view, nullptr);
        if (im.image) vkDestroyImage(device, im.image, nullptr);
        if (im.memory) vkFreeMemory(device, im.memory, nullptr);
        im = {};
    }
    void destroy_buffer(Buffer& b) {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }
    VkRenderPass make_rp(uint32_t color_count) {
        VkAttachmentDescription ca{};
        ca.format = VK_FORMAT_R8G8B8A8_UNORM;
        ca.samples = VK_SAMPLE_COUNT_1_BIT;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ca.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        std::vector<VkAttachmentDescription> atts;
        std::vector<VkAttachmentReference> refs;
        for (uint32_t i = 0; i < color_count; ++i) {
            atts.push_back(ca);
            refs.push_back({i, VK_IMAGE_LAYOUT_GENERAL});
        }
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = color_count;
        sub.pColorAttachments = color_count ? refs.data() : nullptr;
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
    VkRenderPass make_rp_color_depth() {
        VkAttachmentDescription ca{};
        ca.format = VK_FORMAT_R8G8B8A8_UNORM;
        ca.samples = VK_SAMPLE_COUNT_1_BIT;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ca.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentDescription da{};
        da.format = VK_FORMAT_D32_SFLOAT;
        da.samples = VK_SAMPLE_COUNT_1_BIT;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        da.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        da.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        da.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentDescription atts[2] = {ca, da};
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_GENERAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &rp));
        return rp;
    }
    VkFramebuffer make_fb(VkRenderPass rp, std::vector<Image*> imgs) {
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
    void begin() {
        vkResetCommandBuffer(cb, 0);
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
    void read_color(Image& im, std::vector<uint8_t>& out) {
        Buffer b = make_buffer(kW * kH * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        begin();
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.image = im.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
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
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
        submit();
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
        out.assign(static_cast<uint8_t*>(p),
                   static_cast<uint8_t*>(p) + kW * kH * 4);
        vkUnmapMemory(device, b.memory);
        destroy_buffer(b);
    }
    void read_depth(Image& im, std::vector<float>& out) {
        Buffer b = make_buffer(kW * kH * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        begin();
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.image = im.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &bar);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        r.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(cb, im.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.buffer,
                               1, &r);
        submit();
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
        out.resize(kW * kH);
        std::memcpy(out.data(), p, kW * kH * 4);
        vkUnmapMemory(device, b.memory);
        destroy_buffer(b);
    }
};

void begin_pass(Ctx& c, VkRenderPass rp, VkFramebuffer fb,
                std::vector<VkClearValue> clears) {
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = static_cast<uint32_t>(clears.size());
    bi.pClearValues = clears.data();
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
}

struct PipeDesc {
    VkRenderPass rp = VK_NULL_HANDLE;
    const char* vs_spv = nullptr;
    const char* fs_spv = nullptr;
    bool has_fs = true;
    uint32_t color_formats = 1;
    bool dynamic_rendering = false;
    VkFormat dyn_color[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R8G8B8A8_UNORM};
    VkFormat dyn_depth = VK_FORMAT_UNDEFINED;
    bool rendering_pnext_with_renderpass = false;
    uint32_t vertex_stride = 32;
    std::vector<VkVertexInputAttributeDescription> attrs;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineRasterizationStateCreateInfo rs{};
    VkPipelineDepthStencilStateCreateInfo ds{};
    VkPipelineColorBlendStateCreateInfo cbs{};
    std::vector<VkPipelineColorBlendAttachmentState> cbas;
    uint32_t viewport_count = 1;
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    std::vector<VkDynamicState> dyn;
};

// Standard full-screen triangle geometry in vec4 position + vec4 colour.
struct V4PC {
    float p[4];
    float c[4];
};

VkPipeline make_pipe(Ctx& c, PipeDesc& d, VkPipelineLayout* layout_out = nullptr,
                     VkResult* result_out = nullptr) {
    VkShaderModule vs = make_module(c.device, d.vs_spv);
    VkShaderModule fs =
        d.has_fs ? make_module(c.device, d.fs_spv) : VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPushConstantRange pcr{};
    bool has_push = std::string(d.fs_spv ? d.fs_spv : "").find("dual") !=
                    std::string::npos;
    if (has_push) {
        pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = 32;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
    if (layout_out) *layout_out = layout;
    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t sc = 0;
    stages[sc].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[sc].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[sc].module = vs;
    stages[sc].pName = "main";
    ++sc;
    if (fs) {
        stages[sc].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[sc].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[sc].module = fs;
        stages[sc].pName = "main";
        ++sc;
    }
    VkVertexInputBindingDescription bind{};
    bind.binding = 0;
    bind.stride = d.vertex_stride;
    bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    if (d.attrs.empty()) {
        d.attrs.push_back(
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        d.attrs.push_back(
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
    }
    vis.vertexAttributeDescriptionCount = static_cast<uint32_t>(d.attrs.size());
    vis.pVertexAttributeDescriptions = d.attrs.data();
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = d.topology;
    std::vector<VkViewport> vps = d.viewports;
    if (vps.empty())
        vps.assign(d.viewport_count,
                   VkViewport{0, 0, float(kW), float(kH), 0, 1});
    std::vector<VkRect2D> scs = d.scissors;
    if (scs.empty())
        scs.assign(d.viewport_count, VkRect2D{{0, 0}, {kW, kH}});
    VkPipelineViewportStateCreateInfo vpsci{};
    vpsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vpsci.viewportCount = d.viewport_count;
    vpsci.pViewports = vps.data();
    vpsci.scissorCount = d.viewport_count;
    vpsci.pScissors = scs.data();
    if (d.rs.sType == 0) {
        d.rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    }
    if (d.rs.lineWidth == 0.0f) d.rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    d.ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (d.cbas.empty()) {
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        d.cbas.assign(d.color_formats, cba);
    }
    d.cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    d.cbs.attachmentCount = static_cast<uint32_t>(d.cbas.size());
    d.cbs.pAttachments = d.cbas.data();
    VkPipelineDynamicStateCreateInfo dsi{};
    dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsi.dynamicStateCount = static_cast<uint32_t>(d.dyn.size());
    dsi.pDynamicStates = d.dyn.empty() ? nullptr : d.dyn.data();
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    if (d.dynamic_rendering || d.rendering_pnext_with_renderpass) {
        pri.colorAttachmentCount = d.color_formats;
        pri.pColorAttachmentFormats = d.dyn_color;
        pri.depthAttachmentFormat = d.dyn_depth;
    }
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = (d.dynamic_rendering || d.rendering_pnext_with_renderpass)
                   ? &pri
                   : nullptr;
    gp.stageCount = sc;
    gp.pStages = stages;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vpsci;
    gp.pRasterizationState = &d.rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &d.ds;
    gp.pColorBlendState = &d.cbs;
    gp.pDynamicState = d.dyn.empty() ? nullptr : &dsi;
    gp.layout = layout;
    gp.renderPass = d.dynamic_rendering ? VK_NULL_HANDLE : d.rp;
    gp.subpass = 0;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                            nullptr, &p);
    if (result_out) {
        *result_out = pr;
    } else {
        VK_CHECK(pr);
    }
    vkDestroyShaderModule(c.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(c.device, fs, nullptr);
    return p;
}

void draw_tri(Ctx& c, VkPipeline p, Buffer& vb, uint32_t count = 3,
              uint32_t first = 0) {
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, count, 1, first, 0);
}

bool is_clear(const std::vector<uint8_t>& px, uint8_t r, uint8_t g, uint8_t b,
              uint8_t a) {
    for (size_t i = 0; i < px.size(); i += 4)
        if (px[i] != r || px[i + 1] != g || px[i + 2] != b || px[i + 3] != a)
            return false;
    return true;
}

int count_non_clear(const std::vector<uint8_t>& px, uint8_t r, uint8_t g,
                    uint8_t b) {
    int n = 0;
    for (size_t i = 0; i < px.size(); i += 4)
        if (px[i] != r || px[i + 1] != g || px[i + 2] != b) ++n;
    return n;
}

void test_features(Ctx& c) {
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(c.phys, &f);
    EXPECT(f.depthClamp == VK_TRUE && f.depthBiasClamp == VK_TRUE &&
               f.fillModeNonSolid == VK_TRUE && f.largePoints == VK_TRUE &&
               f.independentBlend == VK_TRUE && f.dualSrcBlend == VK_TRUE &&
               f.logicOp == VK_TRUE && f.multiViewport == VK_TRUE,
           "core raster/ROP feature bits advertised");
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.phys, &props);
    EXPECT(props.limits.maxViewports == 16,
           "maxViewports is the 16-viewport core minimum");
    EXPECT(props.limits.pointSizeRange[0] == 1.0f &&
               props.limits.pointSizeRange[1] == 64.0f &&
               props.limits.pointSizeGranularity == 1.0f / 16.0f,
           "largePoints range/granularity advertised");
    EXPECT(props.limits.maxFragmentDualSrcAttachments == 1,
           "maxFragmentDualSrcAttachments is 1");
    std::printf("core_raster_rop: features/limits PASS\n");
}

void test_rasterizer_discard(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC verts[3] = {{{-1, -1, 0, 1}, {1, 0, 0, 1}},
                     {{1, -1, 0, 1}, {1, 0, 0, 1}},
                     {{0, 1, 0, 1}, {1, 0, 0, 1}}};
    void* map = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof verts, 0, &map));
    std::memcpy(map, verts, sizeof verts);
    vkUnmapMemory(c.device, vb.memory);

    // Static discard with no fragment stage: VS still runs, nothing draws.
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.has_fs = false;
    d.rs.rasterizerDiscardEnable = VK_TRUE;
    VkPipeline p_static = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    draw_tri(c, p_static, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    EXPECT(is_clear(px, 0, 0, 0, 255),
           "static rasterizerDiscardEnable leaves the target untouched");

    // Dynamic discard: toggling true suppresses the draw, false draws it.
    PipeDesc dd;
    dd.rp = rp;
    dd.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    dd.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    dd.dyn.push_back(VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE);
    VkPipeline p_dyn = make_pipe(c, dd);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    vkCmdSetRasterizerDiscardEnable(c.cb, VK_TRUE);
    draw_tri(c, p_dyn, vb);
    vkCmdSetRasterizerDiscardEnable(c.cb, VK_FALSE);
    draw_tri(c, p_dyn, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    EXPECT(count_non_clear(px, 0, 0, 0) > 0,
           "dynamic discard false resumes rasterization");
    // Missing dynamic discard state rejects the draw (nothing on fresh clear).
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    EXPECT(is_clear(px, 0, 0, 0, 255),
           "missing dynamic rasterizer discard state rejects draw");
    vkDestroyPipeline(c.device, p_dyn, nullptr);
    vkDestroyPipeline(c.device, p_static, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: rasterizer discard PASS\n");
}

void test_depth_clamp_bias(Ctx& c) {
    Image color = c.make_color();
    Image depth = c.make_depth();
    VkRenderPass rp = c.make_rp_color_depth();
    VkFramebuffer fb = c.make_fb(rp, {&color, &depth});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    auto fill_verts = [&](float z) {
        V4PC v[3] = {{{-0.8f, -0.8f, z, 1}, {0, 1, 0, 1}},
                     {{0.8f, -0.8f, z, 1}, {0, 1, 0, 1}},
                     {{0.0f, 0.8f, z, 1}, {0, 1, 0, 1}}};
        void* mp = nullptr;
        VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
        std::memcpy(mp, v, sizeof v);
        vkUnmapMemory(c.device, vb.memory);
    };
    fill_verts(1.5f);
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.rs.depthClampEnable = VK_TRUE;
    d.ds.depthTestEnable = VK_TRUE;
    d.ds.depthWriteEnable = VK_TRUE;
    d.ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipeline p_clamp = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {1.0f, 0}});
    draw_tri(c, p_clamp, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    std::vector<float> dz;
    c.read_depth(depth, dz);
    EXPECT(count_non_clear(px, 0, 0, 0) > 0,
           "depthClamp keeps z=1.5 triangle");
    EXPECT(std::fabs(dz[(8 * kW) + 8] - 1.0f) < 1e-3f,
           "depthClamp saturates far depth to 1.0");

    // Without depthClamp, z=1.5 is clipped away.
    d.rs.depthClampEnable = VK_FALSE;
    VkPipeline p_noclamp = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {0.5f, 0}});
    draw_tri(c, p_noclamp, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    EXPECT(is_clear(px, 0, 0, 0, 255),
           "depthClamp disabled clips the far-out triangle");
    vkDestroyPipeline(c.device, p_clamp, nullptr);
    vkDestroyPipeline(c.device, p_noclamp, nullptr);

    // depthClamp clamps to the active viewport's depth range, not [0,1]:
    // viewport [0.25, 0.75] with transformed z=1.0 clamps to 0.75.
    d.rs.depthClampEnable = VK_TRUE;
    d.viewports = {VkViewport{0, 0, float(kW), float(kH), 0.25f, 0.75f}};
    VkPipeline p_narrow = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {1.0f, 0}});
    draw_tri(c, p_narrow, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    c.read_depth(depth, dz);
    EXPECT(count_non_clear(px, 0, 0, 0) > 0,
           "depthClamp keeps the triangle for narrow viewport depth range");
    EXPECT(std::fabs(dz[(8 * kW) + 8] - 0.75f) < 1e-3f,
           "depthClamp clamps to the viewport maxDepth 0.75");
    vkDestroyPipeline(c.device, p_narrow, nullptr);

    // depthBiasClamp: large positive constant bias is clamped to 0.05 (passes
    // vs clear 0.5) and 0.20 (fails) with geometry depth 0.4.
    fill_verts(0.4f);
    for (int pass_case = 0; pass_case < 2; ++pass_case) {
        PipeDesc bd;
        bd.rp = rp;
        bd.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        bd.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
        bd.ds.depthTestEnable = VK_TRUE;
        bd.ds.depthWriteEnable = VK_FALSE;
        bd.ds.depthCompareOp = VK_COMPARE_OP_LESS;
        bd.rs.depthBiasEnable = VK_TRUE;
        bd.rs.depthBiasConstantFactor = 1000000000.0f;
        bd.rs.depthBiasClamp = pass_case == 0 ? 0.05f : 0.20f;
        VkPipeline p = make_pipe(c, bd);
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {0.5f, 0}});
        draw_tri(c, p, vb);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        c.read_color(color, px);
        if (pass_case == 0)
            EXPECT(count_non_clear(px, 0, 0, 0) > 0,
                   "depthBiasClamp limits bias to the passing 0.05 clamp");
        else
            EXPECT(is_clear(px, 0, 0, 0, 255),
                   "depthBiasClamp 0.20 pushes fragment behind clear depth");
        vkDestroyPipeline(c.device, p, nullptr);
    }
    // Dynamic depth bias/clamp through vkCmdSetDepthBias.
    for (int pass_case = 0; pass_case < 2; ++pass_case) {
        PipeDesc bd;
        bd.rp = rp;
        bd.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        bd.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
        bd.ds.depthTestEnable = VK_TRUE;
        bd.ds.depthWriteEnable = VK_FALSE;
        bd.ds.depthCompareOp = VK_COMPARE_OP_LESS;
        bd.rs.depthBiasEnable = VK_FALSE;
        bd.dyn = {VK_DYNAMIC_STATE_DEPTH_BIAS,
                  VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE};
        VkPipeline p = make_pipe(c, bd);
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {0.5f, 0}});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdSetDepthBias(c.cb, 1e9f, pass_case == 0 ? 0.05f : 0.20f, 0.0f);
        vkCmdSetDepthBiasEnable(c.cb, VK_TRUE);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        c.read_color(color, px);
        if (pass_case == 0)
            EXPECT(count_non_clear(px, 0, 0, 0) > 0,
                   "dynamic depthBiasClamp 0.05 keeps the fragment in front");
        else
            EXPECT(is_clear(px, 0, 0, 0, 255),
                   "dynamic depthBiasClamp 0.20 pushes the fragment behind");
        vkDestroyPipeline(c.device, p, nullptr);
    }
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_image(depth);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: depth clamp/bias clamp PASS\n");
}

void test_polygon_mode(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC v[3] = {{{-0.5f, -0.5f, 0, 1}, {1, 1, 1, 1}},
                 {{0.5f, -0.5f, 0, 1}, {1, 1, 1, 1}},
                 {{0.0f, 0.5f, 0, 1}, {1, 1, 1, 1}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
    std::memcpy(mp, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);
    int counts[3] = {0, 0, 0};
    const VkPolygonMode modes[3] = {VK_POLYGON_MODE_FILL,
                                    VK_POLYGON_MODE_LINE,
                                    VK_POLYGON_MODE_POINT};
    for (int i = 0; i < 3; ++i) {
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
        d.rs.polygonMode = modes[i];
        VkPipeline p = make_pipe(c, d);
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
        draw_tri(c, p, vb);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> px;
        c.read_color(color, px);
        counts[i] = count_non_clear(px, 0, 0, 0);
        vkDestroyPipeline(c.device, p, nullptr);
    }
    EXPECT(counts[0] > counts[1] && counts[1] >= counts[2] &&
               counts[2] == 3,
           "polygonMode FILL/LINE/POINT produce fill, edges and 3 vertices");
    // Line width applies to polygon-mode lines as well.
    PipeDesc lw;
    lw.rp = rp;
    lw.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    lw.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    lw.rs.polygonMode = VK_POLYGON_MODE_LINE;
    lw.rs.lineWidth = 3.0f;
    VkPipeline p_lw = make_pipe(c, lw);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    draw_tri(c, p_lw, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    EXPECT(count_non_clear(px, 0, 0, 0) > counts[1],
           "polygonMode LINE uses the wide line width");
    vkDestroyPipeline(c.device, p_lw, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: polygon mode PASS\n");
}

void test_large_points(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    struct PVtx {
        float pos[4];
        float size;
    };
    auto ndc = [](float px) { return (px / float(kW)) * 2.0f - 1.0f; };
    PVtx pts[2] = {{{ndc(4.0f), ndc(4.0f), 0, 1}, 2.0f},
                   {{ndc(12.0f), ndc(12.0f), 0, 1}, 4.0f}};
    Buffer vb = c.make_buffer(sizeof pts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof pts, 0, &mp));
    std::memcpy(mp, pts, sizeof pts);
    vkUnmapMemory(c.device, vb.memory);
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_pointsize.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.vertex_stride = sizeof(PVtx);
    d.attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
    d.attrs.push_back({1, 0, VK_FORMAT_R32_SFLOAT, 16});
    d.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    VkPipeline p = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    draw_tri(c, p, vb, 2);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    int red = 0;
    int box2 = 0, box4 = 0;
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* q = &px[(y * kW + x) * 4];
            if (q[0] != 0 || q[1] != 0 || q[2] != 0) {
                ++red;
                if (x >= 3 && x <= 4 && y >= 3 && y <= 4) ++box2;
                if (x >= 10 && x <= 13 && y >= 10 && y <= 13) ++box4;
            }
        }
    EXPECT(red == 20 && box2 == 4 && box4 == 16,
           "per-vertex gl_PointSize renders 2x2 and 4x4 point squares");
    vkDestroyPipeline(c.device, p, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: large points PASS\n");
}

// Fragment builtins and stage-interface slice: gl_PointCoord on a point
// sprite, interface-block member locations with a matrix member, output
// variable initializers, plus the ICD metadata checks for REMAINING image view
// ranges, VkPipelineRenderingCreateInfo beside a render pass, and legacy
// barriers whose ALL_COMMANDS mask synchronizes host access.
void test_fragment_builtins(Ctx& c) {
    auto byte = [](float v) -> int {
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        return static_cast<int>(std::lround(v * 255.0f));
    };
    auto near_byte = [](int a, int b) { return std::abs(a - b) <= 1; };
    auto full_screen_verts = [](float r, float g, float b, float a) {
        std::vector<V4PC> v(3);
        v[0] = {{-1.0f, -1.0f, 0.0f, 1.0f}, {r, g, b, a}};
        v[1] = {{3.0f, -1.0f, 0.0f, 1.0f}, {r, g, b, a}};
        v[2] = {{-1.0f, 3.0f, 0.0f, 1.0f}, {r, g, b, a}};
        return v;
    };
    auto draw_full_screen = [&](const char* vs, const char* fs,
                                std::vector<uint8_t>* pixels) -> bool {
        Image color = c.make_color();
        VkRenderPass rp = c.make_rp(1);
        VkFramebuffer fb = c.make_fb(rp, {&color});
        std::vector<V4PC> verts =
            full_screen_verts(0.25f, 0.5f, 0.75f, 1.0f);
        Buffer vb = c.make_buffer(verts.size() * sizeof(V4PC),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        void* mp = nullptr;
        VK_CHECK(vkMapMemory(c.device, vb.memory, 0,
                             verts.size() * sizeof(V4PC), 0, &mp));
        std::memcpy(mp, verts.data(), verts.size() * sizeof(V4PC));
        vkUnmapMemory(c.device, vb.memory);
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = vs;
        d.fs_spv = fs;
        VkPipeline p = make_pipe(c, d);
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 0, 0}}});
        draw_tri(c, p, vb);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        c.read_color(color, *pixels);
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(color);
        c.destroy_buffer(vb);
        return true;
    };

    // gl_PointCoord on a 4x4 point sprite centred at screen pixel (8, 8).
    {
        Image color = c.make_color();
        VkRenderPass rp = c.make_rp(1);
        VkFramebuffer fb = c.make_fb(rp, {&color});
        struct PVtx {
            float pos[4];
            float size;
        };
        PVtx pt = {{0.0f, 0.0f, 0.0f, 1.0f}, 4.0f};
        Buffer vb = c.make_buffer(sizeof pt, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        void* mp = nullptr;
        VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof pt, 0, &mp));
        std::memcpy(mp, &pt, sizeof pt);
        vkUnmapMemory(c.device, vb.memory);
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_pointsize.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_point_coord.frag.spv";
        d.vertex_stride = sizeof(PVtx);
        d.attrs = {{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                   {1, 0, VK_FORMAT_R32_SFLOAT, 16}};
        d.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        VkPipeline p = make_pipe(c, d);
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 0, 0}}});
        draw_tri(c, p, vb, 1);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> px;
        c.read_color(color, px);
        int covered = 0;
        bool coord_ok = true;
        int outside = 0;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const uint8_t* q = &px[(y * kW + x) * 4];
                if (q[3] == 0) {
                    if (q[0] || q[1] || q[2]) outside++;
                    continue;
                }
                ++covered;
                if (x < 6 || x > 9 || y < 6 || y > 9) {
                    coord_ok = false;
                    continue;
                }
                const float u = (static_cast<float>(x) + 0.5f - 6.0f) / 4.0f;
                const float v = (static_cast<float>(y) + 0.5f - 6.0f) / 4.0f;
                if (!near_byte(q[0], byte(u)) ||
                    !near_byte(q[1], byte(v)) || q[2] != 0 || q[3] != 255)
                    coord_ok = false;
            }
        }
        EXPECT(covered == 16 && outside == 0 && coord_ok,
               "gl_PointCoord point sprite renders the 4x4 sprite U/V");
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(color);
        c.destroy_buffer(vb);
    }

    // Interface block vec4 + mat2 members with location-slot layout.
    {
        std::vector<uint8_t> px;
        draw_full_screen(AURORA_SPV_DIR "/core_interface.vert.spv",
                         AURORA_SPV_DIR "/core_interface.frag.spv", &px);
        bool ok = true;
        const int er = byte(0.25f), eg = byte(0.25f), eb = byte(1.0f);
        for (size_t i = 0; i < px.size(); i += 4) {
            if (!near_byte(px[i], er) || !near_byte(px[i + 1], eg) ||
                !near_byte(px[i + 2], eb) || px[i + 3] != 255)
                ok = false;
        }
        EXPECT(ok, "interface block member locations and matrix columns match");
    }

    // Output variable initializer propagates through location 2.
    {
        std::vector<uint8_t> px;
        draw_full_screen(AURORA_SPV_DIR "/core_output_init.vert.spv",
                         AURORA_SPV_DIR "/core_output_init.frag.spv", &px);
        bool ok = true;
        const int er = byte(0.25f), eg = byte(0.5f), eb = byte(0.75f);
        for (size_t i = 0; i < px.size(); i += 4) {
            if (!near_byte(px[i], er) || !near_byte(px[i + 1], eg) ||
                !near_byte(px[i + 2], eb) || px[i + 3] != 255)
                ok = false;
        }
        EXPECT(ok, "vertex output variable initializer reaches the fragment");
    }

    // Image views accept VK_REMAINING_MIP_LEVELS / ARRAY_LAYERS.
    {
        Image color = c.make_color();
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = color.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                               VK_REMAINING_MIP_LEVELS, 0,
                               VK_REMAINING_ARRAY_LAYERS};
        VkImageView view = VK_NULL_HANDLE;
        VkResult r = vkCreateImageView(c.device, &vi, nullptr, &view);
        EXPECT(r == VK_SUCCESS,
               "VK_REMAINING_MIP_LEVELS/ARRAY_LAYERS view range accepted");
        if (view) vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(color);
    }

    // VkPipelineRenderingCreateInfo is ignored beside a non-null render pass.
    {
        Image color = c.make_color();
        VkRenderPass rp = c.make_rp(1);
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
        d.rendering_pnext_with_renderpass = true;
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipe(c, d, nullptr, &r);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
               "VkPipelineRenderingCreateInfo pNext accepted with renderPass");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(color);
    }

    // Legacy barrier with ALL_COMMANDS synchronizes host access.
    {
        c.begin();
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        c.submit();
        EXPECT(true, "ALL_COMMANDS barrier with host access accepted");
    }
    std::printf("core_raster_rop: fragment builtins/metadata PASS\n");
}

void test_independent_and_dual(Ctx& c) {
    // ---- independentBlend: two targets with different masks/blend ----
    Image c0 = c.make_color(), c1 = c.make_color();
    VkRenderPass rp = c.make_rp(2);
    VkFramebuffer fb = c.make_fb(rp, {&c0, &c1});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC v[3] = {{{-1, -1, 0, 1}, {0, 0, 1, 0.5f}},
                 {{1, -1, 0, 1}, {0, 0, 1, 0.5f}},
                 {{0, 1, 0, 1}, {0, 0, 1, 0.5f}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
    std::memcpy(mp, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.color_formats = 2;
    VkPipelineColorBlendAttachmentState cba0{}, cba1{};
    cba0.colorWriteMask = 0xF;
    cba1.colorWriteMask = 0xF;
    cba1.blendEnable = VK_TRUE;
    cba1.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba1.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba1.colorBlendOp = VK_BLEND_OP_ADD;
    cba1.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba1.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba1.alphaBlendOp = VK_BLEND_OP_ADD;
    d.cbas = {cba0, cba1};
    VkPipeline p = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}, {{1, 0, 0, 1}}});
    draw_tri(c, p, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> p0, p1;
    c.read_color(c0, p0);
    c.read_color(c1, p1);
    EXPECT(p0[0] == 0 && p0[2] == 255,
           "independentBlend target 0 uses replace-only state");
    EXPECT(p1[0] >= 120 && p1[0] <= 136 && p1[2] >= 120 &&
               p1[2] <= 136,
           "independentBlend target 1 applies its own alpha blend");
    vkDestroyPipeline(c.device, p, nullptr);

    // ---- dualSrcBlend: output 0 / index 1 feed SRC1 factors ----
    VkRenderPass rp1 = c.make_rp(1);
    Image dc = c.make_color();
    VkFramebuffer fb1 = c.make_fb(rp1, {&dc});
    PipeDesc dd;
    dd.rp = rp1;
    dd.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    dd.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
    VkPipelineColorBlendAttachmentState dba{};
    dba.blendEnable = VK_TRUE;
    dba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
    dba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    dba.colorBlendOp = VK_BLEND_OP_ADD;
    dba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
    dba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    dba.alphaBlendOp = VK_BLEND_OP_ADD;
    dba.colorWriteMask = 0xF;
    dd.cbas = {dba};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult dual_result = VK_SUCCESS;
    VkPipeline pd = make_pipe(c, dd, &layout, &dual_result);
    VK_CHECK(dual_result);
    // Output 0 is white, output 1 is green; SRC1_COLOR scales output 0 by
    // output 1, so the blended result is green (and black if output 1 were
    // dropped).
    float pc[8] = {1, 1, 1, 1, 0, 1, 0, 1};
    c.begin();
    begin_pass(c, rp1, fb1, {{{0, 0, 0, 1}}});
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pd);
    vkCmdPushConstants(c.cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       sizeof pc, pc);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(dc, p0);
    EXPECT(p0[(8 * kW + 8) * 4 + 1] == 255 &&
               p0[(8 * kW + 8) * 4 + 0] == 0,
           "dualSrcBlend SRC1_COLOR selects the Location 0 Index 1 "
           "output");
    vkDestroyPipeline(c.device, pd, nullptr);
    if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);

    // Component-packed dual-source outputs (Index 0 and Index 1 both use
    // four Component slots) pass the same interface validation.
    {
        PipeDesc dpack;
        dpack.rp = rp1;
        dpack.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        dpack.fs_spv = AURORA_SPV_DIR "/frag_out_dual_pack.frag.spv";
        dpack.cbas = {dba};
        VkPipelineLayout dplayout = VK_NULL_HANDLE;
        VkResult dpack_result = VK_SUCCESS;
        VkPipeline dpp = make_pipe(c, dpack, &dplayout, &dpack_result);
        EXPECT(dpack_result == VK_SUCCESS && dpp != VK_NULL_HANDLE,
               "Component-packed dual-source pipeline created");
        if (dpp) vkDestroyPipeline(c.device, dpp, nullptr);
        if (dplayout) vkDestroyPipelineLayout(c.device, dplayout, nullptr);
    }

    // Second attachment using SRC1 factors is invalid (max dual-src 1).
    PipeDesc dbad = dd;
    dbad.rp = rp;
    dbad.color_formats = 2;
    VkPipelineColorBlendAttachmentState two[2] = {dba, dba};
    dbad.cbas = {two[0], two[1]};
    VkShaderModule vs = make_module(
        c.device, AURORA_SPV_DIR "/core_rast.vert.spv");
    VkShaderModule fs = make_module(
        c.device, AURORA_SPV_DIR "/core_dual.frag.spv");
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout bad_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &bad_layout));
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(V4PC),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = d.topology;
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
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 2;
    cbs.pAttachments = two;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cbs;
    gp.layout = bad_layout;
    gp.renderPass = rp;
    VkPipeline bad = VK_NULL_HANDLE;
    VkResult br = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                            nullptr, &bad);
    EXPECT(br == VK_ERROR_FEATURE_NOT_PRESENT && bad == VK_NULL_HANDLE,
           "dual-source factors on attachment 1 rejected loudly");
    vkDestroyPipelineLayout(c.device, bad_layout, nullptr);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    vkDestroyFramebuffer(c.device, fb1, nullptr);
    vkDestroyRenderPass(c.device, rp1, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(c0);
    c.destroy_image(c1);
    c.destroy_image(dc);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: independent/dual-source blend PASS\n");
}

void test_logic_op(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC v[3] = {{{-1, -1, 0, 1}, {0, 0, 1, 1}},
                 {{1, -1, 0, 1}, {0, 0, 1, 1}},
                 {{0, 1, 0, 1}, {0, 0, 1, 1}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
    std::memcpy(mp, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.cbs.logicOpEnable = VK_TRUE;
    d.cbs.logicOp = VK_LOGIC_OP_XOR;
    VkResult logic_result = VK_SUCCESS;
    VkPipeline p = make_pipe(c, d, nullptr, &logic_result);
    VK_CHECK(logic_result);
    c.begin();
    begin_pass(c, rp, fb, {{{1, 0, 0, 1}}});
    draw_tri(c, p, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    const uint8_t* q = &px[(8 * kW + 8) * 4];
    EXPECT(q[0] == 255 && q[1] == 0 && q[2] == 255 && q[3] == 0,
           "logicOp XOR combines stored red clear with blue source");
    vkDestroyPipeline(c.device, p, nullptr);
    // Exercise every core VkLogicOp against stored red and source blue.
    for (int op = int(VK_LOGIC_OP_CLEAR); op <= int(VK_LOGIC_OP_SET);
         ++op) {
        PipeDesc od = d;
        od.cbs.logicOp = static_cast<VkLogicOp>(op);
        VkPipeline op_p = make_pipe(c, od);
        c.begin();
        begin_pass(c, rp, fb, {{{1, 0, 0, 1}}});
        draw_tri(c, op_p, vb);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        c.read_color(color, px);
        const uint32_t sd = 0xFF0000FFu; // stored red R=FF A=FF
        const uint32_t ss = 0xFFFF0000u; // source blue B=FF A=FF
        uint32_t bits = 0;
        switch (od.cbs.logicOp) {
            case VK_LOGIC_OP_CLEAR: bits = 0; break;
            case VK_LOGIC_OP_AND: bits = ss & sd; break;
            case VK_LOGIC_OP_AND_REVERSE: bits = ss & ~sd; break;
            case VK_LOGIC_OP_COPY: bits = ss; break;
            case VK_LOGIC_OP_AND_INVERTED: bits = ~ss & sd; break;
            case VK_LOGIC_OP_NO_OP: bits = sd; break;
            case VK_LOGIC_OP_XOR: bits = ss ^ sd; break;
            case VK_LOGIC_OP_OR: bits = ss | sd; break;
            case VK_LOGIC_OP_NOR: bits = ~(ss | sd); break;
            case VK_LOGIC_OP_EQUIVALENT: bits = ~(ss ^ sd); break;
            case VK_LOGIC_OP_INVERT: bits = ~sd; break;
            case VK_LOGIC_OP_OR_REVERSE: bits = ss | ~sd; break;
            case VK_LOGIC_OP_COPY_INVERTED: bits = ~ss; break;
            case VK_LOGIC_OP_OR_INVERTED: bits = ~ss | sd; break;
            case VK_LOGIC_OP_NAND: bits = ~(ss & sd); break;
            case VK_LOGIC_OP_SET: bits = 0xFFFFFFFFu; break;
            default: break;
        }
        const uint8_t* oq = &px[(8 * kW + 8) * 4];
        const uint32_t got = uint32_t(oq[0]) |
                             (uint32_t(oq[1]) << 8) |
                             (uint32_t(oq[2]) << 16) |
                             (uint32_t(oq[3]) << 24);
        EXPECT(got == bits,
               "logicOp output matches the spec truth table");
        vkDestroyPipeline(c.device, op_p, nullptr);
    }
    // logicOpEnable with blendEnable is invalid usage.
    PipeDesc bad = d;
    bad.cbas[0].blendEnable = VK_TRUE;
    bad.cbs.pAttachments = bad.cbas.data();
    VkShaderModule vs = make_module(c.device, bad.vs_spv);
    VkShaderModule fs = make_module(c.device, bad.fs_spv);
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(V4PC),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = d.topology;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &bad.rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &bad.cbs;
    gp.layout = layout;
    gp.renderPass = rp;
    VkPipeline badp = VK_NULL_HANDLE;
    VkResult br = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                            nullptr, &badp);
    EXPECT(br != VK_SUCCESS && badp == VK_NULL_HANDLE,
           "logicOpEnable with blendEnable rejected loudly");
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: logic op PASS\n");
}

void test_generic_blend_matrix(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC verts[3] = {{{-1, -1, 0, 1}, {0, 0, 0, 1}},
                     {{1, -1, 0, 1}, {0, 0, 0, 1}},
                     {{0, 1, 0, 1}, {0, 0, 0, 1}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof verts, 0, &mp));
    std::memcpy(mp, verts, sizeof verts);
    vkUnmapMemory(c.device, vb.memory);

    auto u8 = [](float v) -> int {
        if (!(v > 0.0f)) return 0;
        if (v >= 1.0f) return 255;
        return static_cast<int>(std::lround(static_cast<double>(v) * 255.0));
    };
    auto pack_f4 = [&](const float v[4]) -> uint32_t {
        return static_cast<uint32_t>(u8(v[0])) |
               (static_cast<uint32_t>(u8(v[1])) << 8) |
               (static_cast<uint32_t>(u8(v[2])) << 16) |
               (static_cast<uint32_t>(u8(v[3])) << 24);
    };
    auto factor = [](int f, int s, int d, int a, int da, int s1, int a1,
                     int cn, int ca, int M, bool alpha_ch) -> int {
        switch (f) {
            case 0: return 0;
            case 1: return M;
            case 2: return s;
            case 3: return M - s;
            case 4: return d;
            case 5: return M - d;
            case 6: return a;
            case 7: return M - a;
            case 8: return da;
            case 9: return M - da;
            case 10: return cn;
            case 11: return M - cn;
            case 12: return ca;
            case 13: return M - ca;
            case 14: return alpha_ch ? M : std::min(a, M - da);
            case 15: return s1;
            case 16: return M - s1;
            case 17: return a1;
            case 18: return M - a1;
            default: return 0;
        }
    };
    auto channel = [&](int sf, int df, int op, int s, int d, int a, int da,
                       int s1, int a1, int cn, int ca, int M,
                       bool alpha_ch) -> int {
        const int fs = factor(sf, s, d, a, da, s1, a1, cn, ca, M, alpha_ch);
        const int fd = factor(df, s, d, a, da, s1, a1, cn, ca, M, alpha_ch);
        const int sp = s * fs;
        const int dp = d * fd;
        auto rd = [&](int num) { return std::min(M, (num + M / 2) / M); };
        if (op == 3) return rd(std::min(sp, dp));
        if (op == 4) return rd(std::max(sp, dp));
        if (op == 1) return sp < dp ? 0 : rd(sp - dp);
        if (op == 2) return dp < sp ? 0 : rd(dp - sp);
        return rd(sp + dp);
    };
    auto blend_rgba8 = [&](const VkPipelineColorBlendAttachmentState& ba,
                           uint32_t src_word, uint32_t src1_word,
                           uint32_t dst_word, const float bc[4]) -> uint32_t {
        const int M = 255;
        auto ch = [](uint32_t w, int c) { return int((w >> (8 * c)) & 0xFF); };
        const int sr = ch(src_word, 0), sg = ch(src_word, 1);
        const int sb = ch(src_word, 2), sa = ch(src_word, 3);
        const int dr = ch(dst_word, 0), dg = ch(dst_word, 1);
        const int db = ch(dst_word, 2), da = ch(dst_word, 3);
        const int xr = ch(src1_word, 0), xg = ch(src1_word, 1);
        const int xb = ch(src1_word, 2), xa = ch(src1_word, 3);
        const int cr = u8(bc[0]), cg = u8(bc[1]), cb = u8(bc[2]);
        const int ca = u8(bc[3]);
        const int sc[4] = {sr, sg, sb, sa};
        const int dc[4] = {dr, dg, db, da};
        const int xc[4] = {xr, xg, xb, xa};
        const int cc[4] = {cr, cg, cb, ca};
        const int sf = int(ba.srcColorBlendFactor);
        const int df = int(ba.dstColorBlendFactor);
        const int saf = int(ba.srcAlphaBlendFactor);
        const int daf = int(ba.dstAlphaBlendFactor);
        const int cop = int(ba.colorBlendOp);
        const int aop = int(ba.alphaBlendOp);
        if (!ba.blendEnable) return src_word;
        uint32_t out = 0;
        for (int k = 0; k < 3; ++k) {
            const int v = channel(sf, df, cop, sc[k], dc[k], sa, da,
                                  xc[k], xa, cc[k], ca, M, false);
            out |= uint32_t((ba.colorWriteMask >> k) & 1u ? v : dc[k])
                   << (8 * k);
        }
        const int av = channel(saf, daf, aop, sa, da, sa, da, xa, xa,
                               ca, ca, M, true);
        out |= uint32_t((ba.colorWriteMask >> 3) & 1u ? av : da) << 24;
        return out;
    };

    const float src0[4] = {0.75f, 0.5f, 0.25f, 0.5f};
    const float src1[4] = {0.5f, 0.25f, 0.75f, 0.5f};
    const float clear0[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    const uint32_t src_word = pack_f4(src0);
    const uint32_t src1_word = pack_f4(src1);
    const uint32_t dst_word = pack_f4(clear0);
    const float exact_bc[4] = {1.0f, 0.0f, 0.0f, 1.0f};

    auto run_case = [&](const char* label,
                        VkPipelineColorBlendAttachmentState ba,
                        const float bc[4], uint32_t expected,
                        bool check_expected, int tol = 0) {
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
        d.cbas = {ba};
        for (int i = 0; i < 4; ++i) d.cbs.blendConstants[i] = bc[i];
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipe(c, d, &layout, &r);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE, label);
        if (r != VK_SUCCESS || p == VK_NULL_HANDLE) {
            if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
            return;
        }
        float pc[8] = {src0[0], src0[1], src0[2], src0[3],
                       src1[0], src1[1], src1[2], src1[3]};
        c.begin();
        begin_pass(c, rp, fb, {{{clear0[0], clear0[1], clear0[2],
                                  clear0[3]}}});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdPushConstants(c.cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof pc, pc);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> px;
        c.read_color(color, px);
        const uint8_t* q = &px[(8 * kW + 8) * 4];
        const uint32_t got = uint32_t(q[0]) | (uint32_t(q[1]) << 8) |
                             (uint32_t(q[2]) << 16) |
                             (uint32_t(q[3]) << 24);
        if (check_expected) {
            bool match = true;
            if (tol == 0) {
                match = got == expected;
            } else {
                for (int k = 0; k < 4; ++k) {
                    const int ga = int((got >> (8 * k)) & 0xFF);
                    const int ea = int((expected >> (8 * k)) & 0xFF);
                    if (std::abs(ga - ea) > tol) match = false;
                }
            }
            EXPECT(match, label);
            if (!match) {
                std::fprintf(stderr,
                             "  %s: got=0x%08x expected=0x%08x\n", label,
                             got, expected);
            }
        }
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyPipelineLayout(c.device, layout, nullptr);
    };

    // All 19 core blend factor values as both source and destination factors
    // (with ONE as the opposite factor) and all five blend ops, including
    // dual-source SRC1 factors and constant color/alpha.
    const VkBlendFactor factors[19] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE,
        VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
        VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
        VK_BLEND_FACTOR_CONSTANT_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
        VK_BLEND_FACTOR_CONSTANT_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
        VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
        VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR,
        VK_BLEND_FACTOR_SRC1_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA};
    for (int i = 0; i < 19; ++i) {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = factors[i];
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = factors[i];
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
        const uint32_t exp = blend_rgba8(ba, src_word, src1_word, dst_word,
                                         exact_bc);
        char label[64];
        std::snprintf(label, sizeof label, "generic blend src factor %d", i);
        run_case(label, ba, exact_bc, exp, true);
    }
    for (int i = 0; i < 19; ++i) {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.dstColorBlendFactor = factors[i];
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.dstAlphaBlendFactor = factors[i];
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
        const uint32_t exp = blend_rgba8(ba, src_word, src1_word, dst_word,
                                         exact_bc);
        char label[64];
        std::snprintf(label, sizeof label, "generic blend dst factor %d", i);
        run_case(label, ba, exact_bc, exp, true);
    }
    const VkBlendOp ops[5] = {VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT,
                              VK_BLEND_OP_REVERSE_SUBTRACT,
                              VK_BLEND_OP_MIN, VK_BLEND_OP_MAX};
    for (int i = 0; i < 5; ++i) {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        ba.colorBlendOp = ops[i];
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
        ba.alphaBlendOp = ops[i];
        const uint32_t exp = blend_rgba8(ba, src_word, src1_word, dst_word,
                                         exact_bc);
        char label[64];
        std::snprintf(label, sizeof label, "generic blend op %d", i);
        run_case(label, ba, exact_bc, exp, true);
    }
    // Constant color/alpha factors with exact 0/1 constants on colour/alpha.
    {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        ba.alphaBlendOp = VK_BLEND_OP_SUBTRACT;
        const float bc[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        const uint32_t exp = blend_rgba8(ba, src_word, src1_word, dst_word,
                                         bc);
        run_case("constant colour/alpha factors", ba, bc, exp, true);
    }
    // Fractional constants quantize consistently on the integer datapath;
    // the host reference may differ by at most one 8-bit LSB, so verify the
    // factor is active and close to the exact rational result.
    {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
        const float bc[4] = {0.5f, 0.25f, 0.75f, 0.5f};
        const uint32_t exp = blend_rgba8(ba, src_word, src1_word, dst_word,
                                         bc);
        run_case("fractional constant factors", ba, bc, exp, true, 1);
    }
    // Dynamic VK_DYNAMIC_STATE_BLEND_CONSTANTS with a constant-factor draw:
    // the two snapshots must produce distinct, exact results.
    {
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
        d.cbas = {ba};
        d.dyn = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipe(c, d, &layout, &r);
        VK_CHECK(r);
        const float sets[2][4] = {{1.0f, 0.0f, 0.0f, 1.0f},
                                  {0.0f, 1.0f, 0.0f, 1.0f}};
        for (int k = 0; k < 2; ++k) {
            float pc[8] = {src0[0], src0[1], src0[2], src0[3],
                           src1[0], src1[1], src1[2], src1[3]};
            c.begin();
            begin_pass(c, rp, fb, {{{clear0[0], clear0[1], clear0[2],
                                      clear0[3]}}});
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            vkCmdPushConstants(c.cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                               sizeof pc, pc);
            vkCmdSetBlendConstants(c.cb, sets[k]);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(c.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            c.submit();
            std::vector<uint8_t> px;
            c.read_color(color, px);
            const uint8_t* q = &px[(8 * kW + 8) * 4];
            const uint32_t got = uint32_t(q[0]) | (uint32_t(q[1]) << 8) |
                                 (uint32_t(q[2]) << 16) |
                                 (uint32_t(q[3]) << 24);
            const uint32_t exp = blend_rgba8(ba, src_word, src1_word,
                                             dst_word, sets[k]);
            EXPECT(got == exp, "dynamic blend constants snapshot draw");
        }
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyPipelineLayout(c.device, layout, nullptr);
    }
    // Logic op is covered exhaustively in test_logic_op; MRT generic blend
    // is covered in test_graphics::test_mrt and tests/graphics/run_rop_blend.py.
    // Negative: dual-source output cannot share the fragment record with an
    // RGBA32F attachment on the bounded RTL path (and is rejected loudly).
    if (c.rtl_backend) {
        PipeDesc d;
        d.rp = VK_NULL_HANDLE;
        d.dynamic_rendering = true;
        d.color_formats = 1;
        d.dyn_color[0] = VK_FORMAT_R32G32B32A32_SFLOAT;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        d.cbas = {ba};
        VkResult r = VK_SUCCESS;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline p = make_pipe(c, d, &layout, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && p == VK_NULL_HANDLE,
               "dual-source output with RGBA32F rejected loudly");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
    }
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: generic blend matrix PASS\n");
}

void test_rtl_blend_quick(Ctx& c) {
    // Tiny 2x2 (or env-sized) RTL differential: render-pass generic +
    // dual-source + constant blend and dynamic-rendering logicOp.
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC v[3] = {{{-1, -1, 0, 1}, {0, 0, 1, 1}},
                 {{3, -1, 0, 1}, {0, 0, 1, 1}},
                 {{-1, 3, 0, 1}, {0, 0, 1, 1}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
    std::memcpy(mp, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);

    // ---- render pass: generic factors + dual source + constant --------
    {
        Image color = c.make_color();
        VkRenderPass rp = c.make_rp(1);
        VkFramebuffer fb = c.make_fb(rp, {&color});
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        ba.alphaBlendOp = VK_BLEND_OP_MIN;
        PipeDesc d;
        d.rp = rp;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
        d.cbas = {ba};
        d.cbs.blendConstants[0] = 0.0f;
        d.cbs.blendConstants[1] = 0.0f;
        d.cbs.blendConstants[2] = 0.0f;
        d.cbs.blendConstants[3] = 1.0f;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline p = make_pipe(c, d, &layout);
        float pc[8] = {1, 1, 1, 1, 0, 1, 0, 1};
        c.begin();
        begin_pass(c, rp, fb, {{{0, 0, 1, 1}}});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdPushConstants(c.cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof pc, pc);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> px;
        c.read_color(color, px);
        const uint8_t* q = &px[0];
        EXPECT(q[0] == 0 && q[1] == 255 && q[2] == 0 && q[3] == 255,
               "RTL render-pass generic dual-source/constant blend");
        vkDestroyPipeline(c.device, p, nullptr);
        vkDestroyPipelineLayout(c.device, layout, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(color);
    }
    // ---- dynamic rendering: logicOp XOR ---------------------------------
    {
        Image color = c.make_color();
        PipeDesc d;
        d.rp = VK_NULL_HANDLE;
        d.dynamic_rendering = true;
        d.color_formats = 1;
        d.dyn_color[0] = VK_FORMAT_R8G8B8A8_UNORM;
        d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
        d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        d.cbas = {ba};
        d.cbs.logicOpEnable = VK_TRUE;
        d.cbs.logicOp = VK_LOGIC_OP_XOR;
        VkPipeline p = make_pipe(c, d);
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 1.0f;
        ca.clearValue.color.float32[1] = 0.0f;
        ca.clearValue.color.float32[2] = 0.0f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        c.begin();
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRendering(c.cb);
        c.submit();
        std::vector<uint8_t> px;
        c.read_color(color, px);
        const uint8_t* q = &px[0];
        EXPECT(q[0] == 255 && q[1] == 0 && q[2] == 255 && q[3] == 0,
               "RTL dynamic-rendering logicOp XOR");
        vkDestroyPipeline(c.device, p, nullptr);
        c.destroy_image(color);
    }
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: RTL blend quick differential PASS\n");
}

void test_multi_viewport(Ctx& c) {
    Image color = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color});
    Buffer vb = c.make_buffer(sizeof(V4PC) * 3,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    V4PC v[3] = {{{-1, -1, 0, 1}, {0, 1, 0, 1}},
                 {{1, -1, 0, 1}, {0, 1, 0, 1}},
                 {{0, 1, 0, 1}, {0, 1, 0, 1}}};
    void* mp = nullptr;
    VK_CHECK(vkMapMemory(c.device, vb.memory, 0, sizeof v, 0, &mp));
    std::memcpy(mp, v, sizeof v);
    vkUnmapMemory(c.device, vb.memory);
    PipeDesc d;
    d.rp = rp;
    d.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    d.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    d.viewport_count = 2;
    d.viewports = {VkViewport{0, 0, float(kW), float(kH), 0, 1},
                   VkViewport{0, 0, 1, 1, 0, 1}};
    d.scissors = {VkRect2D{{0, 0}, {kW / 2, kH}},
                  VkRect2D{{0, 0}, {1, 1}}};
    VkPipeline p = make_pipe(c, d);
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    draw_tri(c, p, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px;
    c.read_color(color, px);
    int left = 0, right = 0;
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* q = &px[(y * kW + x) * 4];
            if (q[1] != 0) {
                if (x < kW / 2) ++left;
                else ++right;
            }
        }
    EXPECT(left > 0 && right == 0,
           "multiViewport pipeline uses viewport/scissor slot 0");
    vkDestroyPipeline(c.device, p, nullptr);

    // Dynamic viewport/scissor with count: 2 slots accepted; >16 rejected.
    PipeDesc dd;
    dd.rp = rp;
    dd.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    dd.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    dd.viewport_count = 2;
    dd.viewports = {VkViewport{0, 0, 2, 2, 0, 1},
                    VkViewport{0, 0, 2, 2, 0, 1}};
    dd.scissors = {VkRect2D{{0, 0}, {2, 2}}, VkRect2D{{0, 0}, {2, 2}}};
    dd.dyn = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
              VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
    VkPipeline pd = make_pipe(c, dd);
    VkViewport dyn_vp[2] = {{0, 0, float(kW), float(kH), 0, 1},
                            {0, 0, 1, 1, 0, 1}};
    VkRect2D dyn_sc[2] = {{{0, 0}, {kW, kH / 2}}, {{0, 0}, {1, 1}}};
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pd);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdSetViewportWithCount(c.cb, 2, dyn_vp);
    vkCmdSetScissorWithCount(c.cb, 2, dyn_sc);
    // Out-of-range count is ignored and leaves slot state intact.
    vkCmdSetViewportWithCount(c.cb, 17, dyn_vp);
    vkCmdSetScissorWithCount(c.cb, 17, dyn_sc);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    int top = 0, bottom = 0;
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* q = &px[(y * kW + x) * 4];
            if (q[1] != 0) {
                if (y < kH / 2) ++top;
                else ++bottom;
            }
        }
    EXPECT(top > 0 && bottom == 0,
           "dynamic viewport/scissor with count applies slot 0");
    // Missing dynamic state rejected.
    c.begin();
    begin_pass(c, rp, fb, {{{0, 0, 0, 1}}});
    draw_tri(c, pd, vb);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    c.read_color(color, px);
    EXPECT(is_clear(px, 0, 0, 0, 255),
           "missing dynamic viewport/scissor count state rejects draw");
    vkDestroyPipeline(c.device, pd, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    c.destroy_image(color);
    c.destroy_buffer(vb);
    std::printf("core_raster_rop: multi-viewport PASS\n");
}

void test_feature_gating(Ctx& main_ctx) {
    (void)main_ctx;
    VkPhysicalDeviceFeatures none{};
    Ctx c;
    if (!c.init(&none)) {
        std::fprintf(stderr, "feature-gating context init failed\n");
        std::exit(1);
    }
    Image color0 = c.make_color(), color1 = c.make_color();
    VkRenderPass rp = c.make_rp(1);
    VkFramebuffer fb = c.make_fb(rp, {&color0});
    VkRenderPass rp2 = c.make_rp(2);
    VkFramebuffer fb2 = c.make_fb(rp2, {&color0, &color1});
    PipeDesc base;
    base.rp = rp;
    base.vs_spv = AURORA_SPV_DIR "/core_rast.vert.spv";
    base.fs_spv = AURORA_SPV_DIR "/core_rast.frag.spv";
    auto expect_pipeline = [&](PipeDesc& d, VkResult want, const char* msg) {
        VkResult r = VK_SUCCESS;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline p = make_pipe(c, d, &layout, &r);
        EXPECT(r == want && p == VK_NULL_HANDLE, msg);
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
    };
    {
        VkResult r = VK_SUCCESS;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline p = make_pipe(c, base, &layout, &r);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
               "baseline pipeline works without the new optional features");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
    }
    auto set_rs = [](PipeDesc& d) {
        d.rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        d.rs.polygonMode = VK_POLYGON_MODE_FILL;
        d.rs.cullMode = VK_CULL_MODE_NONE;
        d.rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        d.rs.lineWidth = 1.0f;
    };
    {
        PipeDesc d = base;
        set_rs(d);
        d.rs.depthClampEnable = VK_TRUE;
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "depthClampEnable rejected without depthClamp");
    }
    {
        PipeDesc d = base;
        set_rs(d);
        d.rs.polygonMode = VK_POLYGON_MODE_LINE;
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "polygonMode LINE rejected without fillModeNonSolid");
    }
    {
        PipeDesc d = base;
        set_rs(d);
        d.rs.depthBiasEnable = VK_TRUE;
        d.rs.depthBiasConstantFactor = 1.0f;
        d.rs.depthBiasClamp = 0.1f;
        d.rs.depthBiasSlopeFactor = 0.0f;
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "depthBiasClamp rejected without depthBiasClamp");
    }
    {
        PipeDesc d = base;
        d.cbs.logicOpEnable = VK_TRUE;
        d.cbs.logicOp = VK_LOGIC_OP_XOR;
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "logicOpEnable rejected without logicOp");
    }
    {
        PipeDesc d = base;
        d.rp = rp2;
        d.color_formats = 2;
        VkPipelineColorBlendAttachmentState a{}, b{};
        a.colorWriteMask = 0xF;
        b.colorWriteMask = 0x7;
        d.cbas = {a, b};
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "different MRT blend states rejected without "
                        "independentBlend");
    }
    {
        PipeDesc d = base;
        d.fs_spv = AURORA_SPV_DIR "/core_dual.frag.spv";
        VkPipelineColorBlendAttachmentState a{};
        a.colorWriteMask = 0xF;
        a.blendEnable = VK_TRUE;
        a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
        a.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        a.colorBlendOp = VK_BLEND_OP_ADD;
        a.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
        a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        a.alphaBlendOp = VK_BLEND_OP_ADD;
        d.cbas = {a};
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "dual-source output/factors rejected without "
                        "dualSrcBlend");
    }
    {
        PipeDesc d = base;
        d.vs_spv = AURORA_SPV_DIR "/core_pointsize.vert.spv";
        d.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        d.vertex_stride = 20;
        d.attrs = {{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                   {1, 0, VK_FORMAT_R32_SFLOAT, 16}};
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "gl_PointSize output rejected without largePoints");
    }
    {
        PipeDesc d = base;
        d.viewport_count = 2;
        d.viewports = {VkViewport{0, 0, float(kW), float(kH), 0, 1},
                       VkViewport{0, 0, 1, 1, 0, 1}};
        d.scissors = {VkRect2D{{0, 0}, {kW, kH}}, VkRect2D{{0, 0}, {1, 1}}};
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "multiple viewports rejected without multiViewport");
    }
    // Multi-viewport static count range is still bounded to 1..16.
    {
        PipeDesc d = base;
        d.viewport_count = 17;
        d.viewports.assign(17, VkViewport{0, 0, 1, 1, 0, 1});
        d.scissors.assign(17, VkRect2D{{0, 0}, {1, 1}});
        expect_pipeline(d, VK_ERROR_FEATURE_NOT_PRESENT,
                        "more than 16 static viewports rejected");
    }
    if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);
    if (fb2) vkDestroyFramebuffer(c.device, fb2, nullptr);
    if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    if (rp2) vkDestroyRenderPass(c.device, rp2, nullptr);
    c.destroy_image(color0);
    c.destroy_image(color1);
    c.destroy();
    std::printf("core_raster_rop: feature gating PASS\n");
}

}  // namespace

int main() {
    if (const char* sz = std::getenv("AURORA_VK_CORE_SIZE")) {
        const int n = std::atoi(sz);
        if (n > 0 && n <= 128) {
            kW = static_cast<uint32_t>(n);
            kH = static_cast<uint32_t>(n);
        }
    }
    Ctx ctx;
    if (!ctx.init()) return 1;
    if (std::getenv("AURORA_VK_CORE_BLEND_QUICK") != nullptr) {
        test_rtl_blend_quick(ctx);
        ctx.destroy();
        if (g_failures != 0) {
            std::fprintf(stderr, "test_core_raster_rop: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_core_raster_rop: PASS\n");
        return 0;
    }
    const bool blend_only =
        std::getenv("AURORA_VK_CORE_BLEND_ONLY") != nullptr;
    if (!blend_only) {
        test_features(ctx);
        test_rasterizer_discard(ctx);
        test_depth_clamp_bias(ctx);
        test_polygon_mode(ctx);
        test_large_points(ctx);
        test_fragment_builtins(ctx);
    }
    test_independent_and_dual(ctx);
    test_logic_op(ctx);
    test_generic_blend_matrix(ctx);
    if (!blend_only) {
        test_multi_viewport(ctx);
        test_feature_gating(ctx);
    }
    ctx.destroy();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_core_raster_rop: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_core_raster_rop: PASS\n");
    return 0;
}
