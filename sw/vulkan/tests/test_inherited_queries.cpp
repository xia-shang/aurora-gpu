// Core Vulkan 1.0 inheritedQueries conformance/validation tests.
//
// Covers:
//   * VkPhysicalDeviceFeatures::inheritedQueries advertisement/query through
//     vkGetPhysicalDeviceFeatures/2 and device creation with the feature
//     enabled and disabled (including rejection of unsupported combinations);
//   * VkCommandBufferInheritanceInfo validation for occlusionQueryEnable,
//     queryFlags and pipelineStatistics against the enabled device features
//     (negative matrix for malformed flags, feature-disabled combinations and
//     pipelineStatisticsQuery/occlusionQueryPrecise gating);
//   * inherited primary occlusion and pipeline-statistics queries executed
//     through render-pass and dynamic-rendering secondary command buffers,
//     including conservative superset matching and mismatch rejection;
//   * secondary-local occlusion/pipeline-statistics/timestamp queries and
//     non-rendering secondary reset/copy ordering;
//   * feature-disabled loud rejection of inherited query execution while
//     secondary-local queries remain available;
//   * availability/reset/result ordering and reusable secondary execution.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != (want)) {                                                 \
            std::fprintf(stderr,                                            \
                         "FAIL: %s: %s -> %d (expected %d) (%s:%d)\n", msg, \
                         #expr, static_cast<int>(_r),                       \
                         static_cast<int>(want), __FILE__, __LINE__);       \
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
constexpr uint32_t kPixels = kW * kH;
constexpr uint32_t kQuadVerts = 6;
const VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;

struct FeatureSet {
    bool inherited = true;
    bool precise = true;
    bool stats = true;
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init(const FeatureSet& fs = FeatureSet{}, bool check_live = true) {
        if (check_live)
            EXPECT(aurora_icd_live_objects() == 0,
                   "ICD starts with live objects");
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

        VkPhysicalDeviceFeatures feat{};
        if (fs.precise) feat.occlusionQueryPrecise = VK_TRUE;
        if (fs.stats) feat.pipelineStatisticsQuery = VK_TRUE;
        if (fs.inherited) feat.inheritedQueries = VK_TRUE;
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
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        return true;
    }

    VkCommandBuffer alloc_secondary() {
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &ai, &sec) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return sec;
    }

    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule make_module(Ctx& ctx, const std::string& path) {
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    EXPECT(vkCreateShaderModule(ctx.device, &si, nullptr, &m) == VK_SUCCESS,
           ("vkCreateShaderModule " + path).c_str());
    return m;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

const Vertex3 kFullQuad[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.25f}, {1.0f, 0.0f, 0.0f}},
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool create_image(Ctx& ctx, Image* out, VkFormat format,
                  VkImageUsageFlags usage) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool create_buffer(Ctx& ctx, Buffer* out, VkDeviceSize size,
                   VkBufferUsageFlags usage) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &out->mapped));
    out->size = size;
    std::memset(out->mapped, 0, static_cast<size_t>(size));
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Scene {
    Image color;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipeline pipe_rp = VK_NULL_HANDLE;
    VkPipeline pipe_dyn = VK_NULL_HANDLE;
    Buffer vb;

    bool create(Ctx& ctx) {
        if (!create_image(ctx, &color, kColorFormat,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
        VkAttachmentDescription att{};
        att.format = kColorFormat;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &color.view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));

        if (!create_buffer(ctx, &vb, sizeof(kFullQuad),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
            return false;
        std::memcpy(vb.mapped, kFullQuad, sizeof(kFullQuad));

        auto make_pipeline = [&](VkRenderPass pass,
                                 bool dynamic_rendering,
                                 VkPipeline* out) -> bool {
            VkShaderModule vs = make_module(
                ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
            VkShaderModule fs = make_module(
                ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.frag.spv");
            if (!vs || !fs) return false;
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                            &layout));
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vs;
            stages[0].pName = "main";
            stages[1].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs;
            stages[1].pName = "main";
            VkVertexInputBindingDescription bind{
                0, sizeof(Vertex3), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription attrs[2]{};
            attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                        static_cast<uint32_t>(offsetof(Vertex3, pos))};
            attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                        static_cast<uint32_t>(offsetof(Vertex3, color))};
            VkPipelineVertexInputStateCreateInfo vis{};
            vis.sType =
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vis.vertexBindingDescriptionCount = 1;
            vis.pVertexBindingDescriptions = &bind;
            vis.vertexAttributeDescriptionCount = 2;
            vis.pVertexAttributeDescriptions = attrs;
            VkPipelineInputAssemblyStateCreateInfo ias{};
            ias.sType =
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, static_cast<float>(kW),
                          static_cast<float>(kH), 0, 1};
            VkRect2D sc{{0, 0}, {kW, kH}};
            VkPipelineViewportStateCreateInfo vps{};
            vps.sType =
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            vps.viewportCount = 1;
            vps.pViewports = &vp;
            vps.scissorCount = 1;
            vps.pScissors = &sc;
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
            VkPipelineDepthStencilStateCreateInfo ds{};
            ds.sType =
                VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            VkPipelineColorBlendAttachmentState cba{};
            cba.blendEnable = VK_FALSE;
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                 VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT |
                                 VK_COLOR_COMPONENT_A_BIT;
            VkPipelineColorBlendStateCreateInfo cbs{};
            cbs.sType =
                VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cbs.attachmentCount = 1;
            cbs.pAttachments = &cba;
            VkPipelineRenderingCreateInfo rci{};
            rci.sType =
                VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rci.colorAttachmentCount = 1;
            rci.pColorAttachmentFormats = &kColorFormat;
            rci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
            rci.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
            VkGraphicsPipelineCreateInfo gp{};
            gp.sType =
                VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vis;
            gp.pInputAssemblyState = &ias;
            gp.pViewportState = &vps;
            gp.pRasterizationState = &rs;
            gp.pMultisampleState = &ms;
            gp.pDepthStencilState = &ds;
            gp.pColorBlendState = &cbs;
            gp.layout = layout;
            gp.renderPass = pass;
            gp.subpass = 0;
            if (dynamic_rendering) gp.pNext = &rci;
            VkResult pr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &gp, nullptr, out);
            vkDestroyShaderModule(ctx.device, vs, nullptr);
            vkDestroyShaderModule(ctx.device, fs, nullptr);
            vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            EXPECT(pr == VK_SUCCESS, "graphics pipeline created");
            return pr == VK_SUCCESS;
        };
        if (!make_pipeline(rp, false, &pipe_rp)) return false;
        if (!make_pipeline(VK_NULL_HANDLE, true, &pipe_dyn)) return false;
        return true;
    }

    void destroy(Ctx& ctx) {
        if (pipe_rp) vkDestroyPipeline(ctx.device, pipe_rp, nullptr);
        if (pipe_dyn) vkDestroyPipeline(ctx.device, pipe_dyn, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_image(ctx, &color);
    }
};

bool begin_primary(Ctx& ctx) {
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_primary(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

void begin_rp_pass(Ctx& ctx, const Scene& sc) {
    VkClearValue clear{};
    clear.color.float32[0] = 0.25f;
    clear.color.float32[1] = 0.5f;
    clear.color.float32[2] = 0.75f;
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = sc.rp;
    rbi.framebuffer = sc.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi,
                         VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
}

void begin_rp_pass_inline(Ctx& ctx, const Scene& sc) {
    VkClearValue clear{};
    clear.color.float32[0] = 0.25f;
    clear.color.float32[1] = 0.5f;
    clear.color.float32[2] = 0.75f;
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = sc.rp;
    rbi.framebuffer = sc.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
}

void begin_dynamic_pass(Ctx& ctx, const Scene& sc,
                        VkRenderingFlags flags) {
    VkClearValue clear{};
    clear.color.float32[0] = 0.25f;
    clear.color.float32[1] = 0.5f;
    clear.color.float32[2] = 0.75f;
    clear.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo att{};
    att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    att.imageView = sc.color.view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.clearValue = clear;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.flags = flags;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;
    vkCmdBeginRendering(ctx.cb, &ri);
}

struct SecondaryBeginOptions {
    bool render_pass_continue = false;
    bool dynamic_rendering = false;
    bool occ_enable = false;
    VkQueryControlFlags query_flags = 0;
    VkQueryPipelineStatisticFlags pipeline_statistics = 0;
    VkCommandBufferUsageFlags extra_flags = 0;
    bool valid_iri = true;
};

VkResult begin_secondary(Ctx& ctx, VkCommandBuffer sec, const Scene* sc,
                         const SecondaryBeginOptions& o) {
    (void)ctx;
    VkCommandBufferInheritanceRenderingInfo iri{};
    iri.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    iri.colorAttachmentCount = 1;
    iri.pColorAttachmentFormats = &kColorFormat;
    iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    if (o.render_pass_continue && sc) {
        ih.renderPass = sc->rp;
        ih.subpass = 0;
        ih.framebuffer = sc->fb;
    } else if (o.dynamic_rendering) {
        ih.renderPass = VK_NULL_HANDLE;
        ih.subpass = 0;
        ih.framebuffer = VK_NULL_HANDLE;
        if (o.valid_iri) ih.pNext = &iri;
    }
    ih.occlusionQueryEnable = o.occ_enable ? VK_TRUE : VK_FALSE;
    ih.queryFlags = o.query_flags;
    ih.pipelineStatistics = o.pipeline_statistics;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = o.extra_flags;
    if (o.render_pass_continue || o.dynamic_rendering)
        bi.flags |= VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ih;
    return vkBeginCommandBuffer(sec, &bi);
}

void record_draw_in_secondary(VkCommandBuffer sec, const Scene& sc,
                              bool dynamic_rendering) {
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      dynamic_rendering ? sc.pipe_dyn : sc.pipe_rp);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(sec, 0, 1, &sc.vb.buffer, &off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
}

void record_secondary_draw(Ctx& ctx, VkCommandBuffer sec, const Scene& sc,
                           const SecondaryBeginOptions& o) {
    EXPECT(begin_secondary(ctx, sec, &sc, o) == VK_SUCCESS,
           "secondary begin for draw accepted");
    record_draw_in_secondary(sec, sc, o.dynamic_rendering);
    EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
           "secondary draw recording ends");
}

struct QueryRead {
    VkResult result = VK_ERROR_UNKNOWN;
    std::vector<uint64_t> values;
    uint64_t available = 0;
};

QueryRead read_query(Ctx& ctx, VkQueryPool pool, uint32_t index,
                     uint32_t words) {
    QueryRead out;
    out.values.assign(words + 1, 0);
    out.result = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, out.values.size() * sizeof(uint64_t),
        out.values.data(), out.values.size() * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    out.available = out.values[words];
    return out;
}

void expect_query_value(Ctx& ctx, VkQueryPool pool, uint32_t index,
                        uint64_t want, const char* label) {
    QueryRead r = read_query(ctx, pool, index, 1);
    const bool ok = r.available == 1 && r.values[0] == want &&
                    r.result == VK_SUCCESS;
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL: %s: q%u result=%d available=%llu value=%llu "
                     "want=%llu\n",
                     label, index, static_cast<int>(r.result),
                     static_cast<unsigned long long>(r.available),
                     static_cast<unsigned long long>(r.values[0]),
                     static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

void expect_stats_values(Ctx& ctx, VkQueryPool pool, uint32_t index,
                         const std::vector<uint64_t>& want,
                         const char* label) {
    QueryRead r = read_query(ctx, pool, index,
                             static_cast<uint32_t>(want.size()));
    bool ok = r.available == 1 && r.result == VK_SUCCESS;
    for (size_t i = 0; i < want.size() && ok; ++i)
        ok = r.values[i] == want[i];
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL: %s: q%u result=%d available=%llu got=[",
                     label, index, static_cast<int>(r.result),
                     static_cast<unsigned long long>(r.available));
        for (size_t i = 0; i < want.size(); ++i)
            std::fprintf(stderr, "%s%llu", i ? "," : "",
                         static_cast<unsigned long long>(r.values[i]));
        std::fprintf(stderr, "] want=[");
        for (size_t i = 0; i < want.size(); ++i)
            std::fprintf(stderr, "%s%llu", i ? "," : "",
                         static_cast<unsigned long long>(want[i]));
        std::fprintf(stderr, "]\n");
        ++g_failures;
    }
}

void expect_unavailable(Ctx& ctx, VkQueryPool pool, uint32_t index,
                        const char* label) {
    QueryRead r = read_query(ctx, pool, index, 1);
    if (r.available != 0 || r.values[0] != 0) {
        std::fprintf(stderr,
                     "FAIL: %s: q%u expected unavailable/zero, got "
                     "available=%llu value=%llu\n",
                     label, index,
                     static_cast<unsigned long long>(r.available),
                     static_cast<unsigned long long>(r.values[0]));
        ++g_failures;
    }
}

void expect_pixels(Ctx& ctx, const Scene& sc, bool drawn, const char* label) {
    void* mapped = nullptr;
    VkResult mr = vkMapMemory(ctx.device, sc.color.memory, 0, VK_WHOLE_SIZE,
                              0, &mapped);
    if (mr != VK_SUCCESS || !mapped) {
        ++g_failures;
        return;
    }
    const uint8_t* p = static_cast<const uint8_t*>(mapped);
    const bool is_drawn = p[0] > 200 && p[1] < 60 && p[2] < 60;
    const bool is_clear = p[0] < 110 && p[1] > 90 && p[2] > 150;
    if (drawn ? !is_drawn : !is_clear) {
        std::fprintf(stderr,
                     "FAIL: %s: pixel %u,%u,%u,%u expected %s\n", label,
                     p[0], p[1], p[2], p[3],
                     drawn ? "drawn" : "clear");
        ++g_failures;
    }
    vkUnmapMemory(ctx.device, sc.color.memory);
}

bool make_query_pool(Ctx& ctx, VkQueryType type, uint32_t count,
                     VkQueryPipelineStatisticFlags stats,
                     VkQueryPool* pool) {
    *pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = type;
    qci.queryCount = count;
    qci.pipelineStatistics = stats;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, pool));
    return true;
}

VkQueryPipelineStatisticFlags draw_stat_mask() {
    return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
           VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
           VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
}

std::vector<uint64_t> expected_draw_stats() {
    return {kQuadVerts, 2, kQuadVerts, 2, 2, kPixels};
}

struct ComputeScene {
    static constexpr uint32_t kElements = 64;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    Buffer a, b, c;

    VkPipeline create_pipeline(Ctx& ctx) {
        VkShaderModule module = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/vecadd.spv");
        if (!module) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                              &cpi, nullptr, &p);
        vkDestroyShaderModule(ctx.device, module, nullptr);
        EXPECT(r == VK_SUCCESS, "vecadd compute pipeline created");
        return r == VK_SUCCESS ? p : VK_NULL_HANDLE;
    }

    bool create(Ctx& ctx) {
        VkDescriptorSetLayoutBinding binds[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 3;
        sli.pBindings = binds;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                             &set_layout));
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 8;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 3;
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr,
                                        &desc_pool));
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = desc_pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &set_layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &set));
        const VkDeviceSize bytes = kElements * sizeof(float);
        if (!create_buffer(ctx, &a, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
            !create_buffer(ctx, &b, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
            !create_buffer(ctx, &c, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
            return false;
        float* fa = static_cast<float*>(a.mapped);
        float* fb = static_cast<float*>(b.mapped);
        float* fc = static_cast<float*>(c.mapped);
        for (uint32_t i = 0; i < kElements; ++i) {
            fa[i] = static_cast<float>(i);
            fb[i] = 1.0f;
            fc[i] = 0.0f;
        }
        VkDescriptorBufferInfo info[3] = {
            {a.buffer, 0, VK_WHOLE_SIZE},
            {b.buffer, 0, VK_WHOLE_SIZE},
            {c.buffer, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);
        pipeline = create_pipeline(ctx);
        return pipeline != VK_NULL_HANDLE;
    }

    void destroy(Ctx& ctx) {
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (desc_pool)
            vkDestroyDescriptorPool(ctx.device, desc_pool, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (set_layout)
            vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        destroy_buffer(ctx, &c);
        destroy_buffer(ctx, &b);
        destroy_buffer(ctx, &a);
        *this = ComputeScene{};
    }
};

void fill_compute_sentinel(ComputeScene& cs, uint32_t word) {
    uint32_t* out = static_cast<uint32_t*>(cs.c.mapped);
    for (uint32_t i = 0; i < ComputeScene::kElements; ++i) out[i] = word;
}

bool compute_output_matches(ComputeScene& cs, float scale) {
    const float* out = static_cast<const float*>(cs.c.mapped);
    bool ok = true;
    for (uint32_t i = 0; i < ComputeScene::kElements; ++i) {
        const float want = scale * static_cast<float>(i) + 1.0f;
        if (std::fabs(out[i] - want) > 1e-5f) {
            if (ok)
                std::fprintf(stderr,
                             "FAIL: compute output[%u] got %f want %f\n", i,
                             static_cast<double>(out[i]),
                             static_cast<double>(want));
            ok = false;
        }
    }
    return ok;
}

bool compute_sentinel_intact(ComputeScene& cs, uint32_t word) {
    const uint32_t* out = static_cast<const uint32_t*>(cs.c.mapped);
    bool ok = true;
    for (uint32_t i = 0; i < ComputeScene::kElements; ++i)
        if (out[i] != word) ok = false;
    return ok;
}

VkCommandBuffer record_compute_secondary(
    Ctx& ctx, ComputeScene& cs, float scale,
    VkQueryPipelineStatisticFlags pstats,
    VkPipeline pipeline_override = VK_NULL_HANDLE) {
    VkCommandBuffer sec = ctx.alloc_secondary();
    if (!sec) return VK_NULL_HANDLE;
    SecondaryBeginOptions o;
    o.pipeline_statistics = pstats;
    o.extra_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (begin_secondary(ctx, sec, nullptr, o) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    uint32_t pc[2] = {ComputeScene::kElements, 0};
    std::memcpy(&pc[1], &scale, sizeof scale);
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_COMPUTE,
                      pipeline_override ? pipeline_override : cs.pipeline);
    vkCmdBindDescriptorSets(sec, VK_PIPELINE_BIND_POINT_COMPUTE, cs.layout, 0,
                            1, &cs.set, 0, nullptr);
    vkCmdPushConstants(sec, cs.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, pc);
    vkCmdDispatch(sec, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
           "non-rendering compute secondary ends");
    return sec;
}

bool test_feature_and_device_gating(Ctx& ctx) {
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &f);
    EXPECT(f.inheritedQueries == VK_TRUE,
           "inheritedQueries advertised by vkGetPhysicalDeviceFeatures");
    EXPECT(f.occlusionQueryPrecise == VK_TRUE &&
               f.pipelineStatisticsQuery == VK_TRUE,
           "supporting query features advertised");

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(f2.features.inheritedQueries == VK_TRUE,
           "inheritedQueries advertised by vkGetPhysicalDeviceFeatures2");

    // Requesting inheritedQueries through a Features2 chain must succeed, and
    // an unsupported feature in the same chain must still be rejected loudly.
    {
        VkPhysicalDeviceFeatures feat{};
        feat.inheritedQueries = VK_TRUE;
        feat.occlusionQueryPrecise = VK_TRUE;
        feat.pipelineStatisticsQuery = VK_TRUE;
        VkPhysicalDeviceFeatures2 chain{};
        chain.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        chain.features = feat;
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
        dci.pNext = &chain;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev),
                      VK_SUCCESS,
                      "Features2 inheritedQueries enabled device creation");
        if (dev) vkDestroyDevice(dev, nullptr);
        chain.features.geometryShader = VK_TRUE;
        dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "Features2 inheritedQueries+unsupported rejected");
        EXPECT(dev == VK_NULL_HANDLE,
               "rejected Features2 device creation returns no device");
    }

    // ---- inheritedQueries disabled, supporting features enabled ----
    {
        Ctx dis;
        FeatureSet fs{};
        fs.inherited = false;
        if (!dis.init(fs, false)) return false;
        VkCommandBuffer sec = dis.alloc_secondary();
        EXPECT(sec != VK_NULL_HANDLE, "secondary allocated on disabled ctx");
        auto attempt = [&](bool expect_ok, bool occ, VkQueryControlFlags qf,
                           VkQueryPipelineStatisticFlags ps,
                           const char* label) {
            vkResetCommandBuffer(sec, 0);
            SecondaryBeginOptions o;
            o.occ_enable = occ;
            o.query_flags = qf;
            o.pipeline_statistics = ps;
            VkResult r = begin_secondary(dis, sec, nullptr, o);
            if (expect_ok)
                EXPECT_RESULT(r, VK_SUCCESS, label);
            else
                EXPECT_RESULT(r, VK_ERROR_FEATURE_NOT_PRESENT, label);
            if (r == VK_SUCCESS)
                EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
                       "accepted secondary begin can end");
            else
                EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
                       "rejected secondary begin leaves buffer not recording");
        };
        attempt(false, true, 0, 0,
                "disabled inheritedQueries rejects occlusionQueryEnable");
        attempt(false, false, VK_QUERY_CONTROL_PRECISE_BIT, 0,
                "disabled inheritedQueries rejects queryFlags");
        attempt(false, true, VK_QUERY_CONTROL_PRECISE_BIT, 0,
                "disabled inheritedQueries rejects both query fields");
        // pipelineStatistics is gated by pipelineStatisticsQuery, which is
        // enabled here, so the inheritance info itself is valid.
        attempt(true, false, 0,
                VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                "pipelineStatistics gated by pipelineStatisticsQuery");
        attempt(true, false, 0, 0, "plain disabled-feature secondary begin");

        // Feature-disabled primary-active query execution is rejected without
        // recording or mutating outputs.
        Scene sc;
        if (!sc.create(dis)) return false;
        VkQueryPool occ = VK_NULL_HANDLE;
        if (!make_query_pool(dis, VK_QUERY_TYPE_OCCLUSION, 4, 0, &occ))
            return false;
        VkCommandBuffer draw_sec = dis.alloc_secondary();
        SecondaryBeginOptions draw_o;
        draw_o.render_pass_continue = true;
        record_secondary_draw(dis, draw_sec, sc, draw_o);
        if (!begin_primary(dis)) return false;
        begin_rp_pass(dis, sc);
        vkCmdBeginQuery(dis.cb, occ, 0, 0);
        vkCmdExecuteCommands(dis.cb, 1, &draw_sec);
        vkCmdEndQuery(dis.cb, occ, 0);
        vkCmdEndRenderPass(dis.cb);
        if (!submit_primary(dis)) return false;
        expect_query_value(dis, occ, 0, 0, "disabled inherited primary query");
        expect_pixels(dis, sc, false,
                      "disabled inherited execute rejected without draw");

        // Secondary-local occlusion query does not require inheritedQueries.
        VkCommandBuffer local_sec = dis.alloc_secondary();
        SecondaryBeginOptions local_o;
        local_o.render_pass_continue = true;
        EXPECT(begin_secondary(dis, local_sec, &sc, local_o) == VK_SUCCESS,
               "disabled-feature local query secondary begins");
        vkCmdBeginQuery(local_sec, occ, 1, 0);
        record_draw_in_secondary(local_sec, sc, false);
        vkCmdEndQuery(local_sec, occ, 1);
        EXPECT(vkEndCommandBuffer(local_sec) == VK_SUCCESS,
               "disabled-feature local query secondary ends");
        if (!begin_primary(dis)) return false;
        begin_rp_pass(dis, sc);
        vkCmdExecuteCommands(dis.cb, 1, &local_sec);
        vkCmdEndRenderPass(dis.cb);
        if (!submit_primary(dis)) return false;
        expect_query_value(dis, occ, 1, kPixels,
                           "secondary-local occlusion without feature");
        expect_pixels(dis, sc, true,
                      "secondary-local query draw executed without feature");

        // Timestamp written by a non-rendering secondary also works without
        // inheritedQueries.
        VkQueryPool ts = VK_NULL_HANDLE;
        if (!make_query_pool(dis, VK_QUERY_TYPE_TIMESTAMP, 2, 0, &ts))
            return false;
        VkCommandBuffer ts_sec = dis.alloc_secondary();
        SecondaryBeginOptions ts_o;
        EXPECT(begin_secondary(dis, ts_sec, nullptr, ts_o) == VK_SUCCESS,
               "non-rendering timestamp secondary begins");
        vkCmdWriteTimestamp(ts_sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
        EXPECT(vkEndCommandBuffer(ts_sec) == VK_SUCCESS,
               "non-rendering timestamp secondary ends");
        if (!begin_primary(dis)) return false;
        vkCmdExecuteCommands(dis.cb, 1, &ts_sec);
        if (!submit_primary(dis)) return false;
        QueryRead tr = read_query(dis, ts, 0, 1);
        EXPECT(tr.available == 1 && tr.result == VK_SUCCESS &&
                   tr.values[0] != 0,
               "secondary timestamp written without inheritedQueries");

        vkDestroyQueryPool(dis.device, ts, nullptr);
        vkDestroyQueryPool(dis.device, occ, nullptr);
        sc.destroy(dis);
        dis.destroy();
    }

    // ---- pipelineStatisticsQuery disabled ----
    {
        Ctx no_stats;
        FeatureSet fs{};
        fs.stats = false;
        if (!no_stats.init(fs, false)) return false;
        VkCommandBuffer sec = no_stats.alloc_secondary();
        SecondaryBeginOptions o;
        o.pipeline_statistics =
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
        EXPECT_RESULT(begin_secondary(no_stats, sec, nullptr, o),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "pipelineStatistics requires pipelineStatisticsQuery");
        vkResetCommandBuffer(sec, 0);
        SecondaryBeginOptions ok;
        ok.occ_enable = true;
        EXPECT_RESULT(begin_secondary(no_stats, sec, nullptr, ok),
                      VK_SUCCESS,
                      "occlusionQueryEnable accepted when inheritedQueries "
                      "enabled");
        if (vkEndCommandBuffer(sec) != VK_SUCCESS) ++g_failures;
        no_stats.destroy();
    }

    // ---- occlusionQueryPrecise disabled ----
    {
        Ctx no_precise;
        FeatureSet fs{};
        fs.precise = false;
        if (!no_precise.init(fs, false)) return false;
        VkCommandBuffer sec = no_precise.alloc_secondary();
        SecondaryBeginOptions bad;
        bad.occ_enable = true;
        bad.query_flags = VK_QUERY_CONTROL_PRECISE_BIT;
        EXPECT_RESULT(begin_secondary(no_precise, sec, nullptr, bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "inherited queryFlags PRECISE requires "
                      "occlusionQueryPrecise");
        vkResetCommandBuffer(sec, 0);
        SecondaryBeginOptions ok;
        ok.occ_enable = true;
        EXPECT_RESULT(begin_secondary(no_precise, sec, nullptr, ok),
                      VK_SUCCESS,
                      "queryFlags=0 accepted without occlusionQueryPrecise");
        if (vkEndCommandBuffer(sec) != VK_SUCCESS) ++g_failures;
        no_precise.destroy();
    }
    return true;
}

bool test_inheritance_info_validation(Ctx& ctx, const Scene& sc) {
    VkCommandBuffer sec = ctx.alloc_secondary();
    if (!sec) return false;
    auto attempt = [&](bool expect_ok, bool render_pass, bool dynamic,
                       bool occ, VkQueryControlFlags qf,
                       VkQueryPipelineStatisticFlags ps,
                       const char* label) {
        vkResetCommandBuffer(sec, 0);
        SecondaryBeginOptions o;
        o.render_pass_continue = render_pass;
        o.dynamic_rendering = dynamic;
        o.occ_enable = occ;
        o.query_flags = qf;
        o.pipeline_statistics = ps;
        VkResult r = begin_secondary(ctx, sec, &sc, o);
        if (expect_ok)
            EXPECT_RESULT(r, VK_SUCCESS, label);
        else
            EXPECT_RESULT(r, VK_ERROR_FEATURE_NOT_PRESENT, label);
        if (r == VK_SUCCESS)
            EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
                   "accepted inheritance recording ends");
        else
            EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
                   "rejected inheritance begin leaves not recording");
    };
    for (int mode = 0; mode < 3; ++mode) {
        const bool rp = mode == 0;
        const bool dyn = mode == 1;
        attempt(false, rp, dyn, true,
                static_cast<VkQueryControlFlags>(0x2), 0,
                "unknown queryFlags bit rejected");
        attempt(false, rp, dyn, false, VK_QUERY_CONTROL_PRECISE_BIT, 0,
                "queryFlags PRECISE with occlusionQueryEnable false rejected");
        attempt(false, rp, dyn, true, 0,
                static_cast<VkQueryPipelineStatisticFlags>(1u << 12),
                "unknown pipelineStatistics bit rejected");
        attempt(true, rp, dyn, true, VK_QUERY_CONTROL_PRECISE_BIT, 0,
                "valid occlusion inheritance accepted");
        attempt(true, rp, dyn, false, 0, draw_stat_mask(),
                "valid pipelineStatistics inheritance accepted");
        attempt(true, rp, dyn, true, VK_QUERY_CONTROL_PRECISE_BIT,
                draw_stat_mask(),
                "valid combined query inheritance accepted");
    }
    return true;
}

bool test_renderpass_query_inheritance(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 12, 0, &occ))
        return false;

    // Inline primary baseline.
    VkDeviceSize off = 0;
    if (!begin_primary(ctx)) return false;
    begin_rp_pass_inline(ctx, sc);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pipe_rp);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &sc.vb.buffer, &off);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels, "inline render-pass occlusion");
    expect_pixels(ctx, sc, true, "inline render-pass draw");

    VkCommandBuffer sec = ctx.alloc_secondary();
    SecondaryBeginOptions o;
    o.render_pass_continue = true;
    o.occ_enable = true;
    o.extra_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    record_secondary_draw(ctx, sec, sc, o);

    // Primary active occlusion query inherited by a render-pass secondary.
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 1, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 1, kPixels,
                       "render-pass inherited occlusion");
    expect_pixels(ctx, sc, true, "render-pass inherited occlusion draw");

    // Two executed secondaries accumulate into one inherited query.
    VkCommandBuffer sec2 = ctx.alloc_secondary();
    record_secondary_draw(ctx, sec2, sc, o);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 2, 0);
    VkCommandBuffer two[2] = {sec, sec2};
    vkCmdExecuteCommands(ctx.cb, 2, two);
    vkCmdExecuteCommands(ctx.cb, 1, &sec2);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 2);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 2, 4ull * kPixels,
                       "two inherited secondaries accumulate");

    // Secondary queryFlags is a conservative superset mask.
    VkCommandBuffer sec_super = ctx.alloc_secondary();
    SecondaryBeginOptions o_super = o;
    o_super.query_flags = VK_QUERY_CONTROL_PRECISE_BIT;
    record_secondary_draw(ctx, sec_super, sc, o_super);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 3, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_super);
    vkCmdEndQuery(ctx.cb, occ, 3);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 3, kPixels,
                       "superset queryFlags accepted for non-precise active");

    VkCommandBuffer sec_precise = ctx.alloc_secondary();
    record_secondary_draw(ctx, sec_precise, sc, o_super);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 4, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_precise);
    vkCmdEndQuery(ctx.cb, occ, 4);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 4, kPixels,
                       "matching precise queryFlags inherited");

    // Active precise query with non-precise secondary inheritance rejected.
    VkCommandBuffer sec_noprecise = ctx.alloc_secondary();
    record_secondary_draw(ctx, sec_noprecise, sc, o);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 5, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_noprecise);
    vkCmdEndQuery(ctx.cb, occ, 5);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 5, 0,
                       "precise query rejected without highest");
    expect_pixels(ctx, sc, false,
                  "rejected queryFlags mismatch draws nothing");

    // Secondary with occlusionQueryEnable=false under active occlusion query.
    VkCommandBuffer sec_noocc = ctx.alloc_secondary();
    SecondaryBeginOptions o_noocc;
    o_noocc.render_pass_continue = true;
    record_secondary_draw(ctx, sec_noocc, sc, o_noocc);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 6, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_noocc);
    vkCmdEndQuery(ctx.cb, occ, 6);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 6, 0,
                       "occ disabled rejected under active occlusion query");
    expect_pixels(ctx, sc, false,
                  "rejected occlusionQueryEnable mismatch draws nothing");

    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

bool test_pipeline_stats_and_dynamic_inheritance(Ctx& ctx, const Scene& sc) {
    VkQueryPool stats = VK_NULL_HANDLE;
    VkQueryPool occ = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 8,
                         draw_stat_mask(), &stats) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 8, 0, &occ))
        return false;
    const std::vector<uint64_t> want = expected_draw_stats();

    // Inline primary pipeline-statistics baseline.
    VkDeviceSize off = 0;
    if (!begin_primary(ctx)) return false;
    begin_rp_pass_inline(ctx, sc);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pipe_rp);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &sc.vb.buffer, &off);
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, stats, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 0, want,
                        "inline render-pass pipeline stats");

    // Render-pass secondary with occlusionQueryEnable=false and exact
    // pipelineStatistics mask covers active primary statistics query.
    VkCommandBuffer sec_stats = ctx.alloc_secondary();
    SecondaryBeginOptions os;
    os.render_pass_continue = true;
    os.occ_enable = false;
    os.pipeline_statistics = draw_stat_mask();
    record_secondary_draw(ctx, sec_stats, sc, os);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, stats, 1, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_stats);
    vkCmdEndQuery(ctx.cb, stats, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 1, want,
                        "render-pass inherited pipeline stats");

    // Dynamic-rendering secondary occlusion inheritance.
    VkCommandBuffer dyn_occ = ctx.alloc_secondary();
    SecondaryBeginOptions od;
    od.dynamic_rendering = true;
    od.occ_enable = true;
    record_secondary_draw(ctx, dyn_occ, sc, od);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &dyn_occ);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "dynamic inherited occlusion");
    expect_pixels(ctx, sc, true, "dynamic inherited occlusion draw");

    // Dynamic-rendering secondary pipeline-statistics inheritance.
    VkCommandBuffer dyn_stats = ctx.alloc_secondary();
    SecondaryBeginOptions osd = os;
    osd.render_pass_continue = false;
    osd.dynamic_rendering = true;
    record_secondary_draw(ctx, dyn_stats, sc, osd);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, stats, 2, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &dyn_stats);
    vkCmdEndQuery(ctx.cb, stats, 2);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 2, want,
                        "dynamic inherited pipeline stats");

    // Conservative superset pipelineStatistics mask.
    VkCommandBuffer dyn_super = ctx.alloc_secondary();
    osd.pipeline_statistics =
        draw_stat_mask() |
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    record_secondary_draw(ctx, dyn_super, sc, osd);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, stats, 3, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &dyn_super);
    vkCmdEndQuery(ctx.cb, stats, 3);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 3, want,
                        "superset pipelineStatistics accepted");

    // Missing fragment statistic bit must reject execution atomically.
    VkCommandBuffer dyn_bad = ctx.alloc_secondary();
    osd.pipeline_statistics =
        draw_stat_mask() &
        ~static_cast<VkQueryPipelineStatisticFlags>(
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
    record_secondary_draw(ctx, dyn_bad, sc, osd);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, stats, 4, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &dyn_bad);
    vkCmdEndQuery(ctx.cb, stats, 4);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 4,
                        std::vector<uint64_t>(want.size(), 0),
                        "missing pipelineStatistics bit rejected");
    expect_pixels(ctx, sc, false,
                  "rejected pipelineStatistics mismatch draws nothing");

    // Dynamic secondary with occlusionQueryEnable=false under active
    // occlusion query rejected.
    VkCommandBuffer dyn_noocc = ctx.alloc_secondary();
    SecondaryBeginOptions od_noocc;
    od_noocc.dynamic_rendering = true;
    record_secondary_draw(ctx, dyn_noocc, sc, od_noocc);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, occ, 1, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &dyn_noocc);
    vkCmdEndQuery(ctx.cb, occ, 1);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 1, 0,
                       "dynamic occ disabled rejected under active query");
    expect_pixels(ctx, sc, false,
                  "dynamic rejected occlusion inheritance draws nothing");

    vkDestroyQueryPool(ctx.device, occ, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    return true;
}

bool test_secondary_local_queries(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE;
    VkQueryPool stats = VK_NULL_HANDLE;
    VkQueryPool ts = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 12, 0, &occ) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 8,
                         draw_stat_mask(), &stats) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 8, 0, &ts))
        return false;
    Buffer copy_dst;
    if (!create_buffer(ctx, &copy_dst, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return false;

    // Render-pass secondary with a local occlusion query.
    VkCommandBuffer sec_local_occ = ctx.alloc_secondary();
    SecondaryBeginOptions o_rp;
    o_rp.render_pass_continue = true;
    EXPECT(begin_secondary(ctx, sec_local_occ, &sc, o_rp) == VK_SUCCESS,
           "local occlusion secondary begin");
    vkCmdBeginQuery(sec_local_occ, occ, 0, 0);
    record_draw_in_secondary(sec_local_occ, sc, false);
    vkCmdEndQuery(sec_local_occ, occ, 0);
    EXPECT(vkEndCommandBuffer(sec_local_occ) == VK_SUCCESS,
           "local occlusion secondary end");
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_local_occ);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "render-pass secondary-local occlusion");
    expect_pixels(ctx, sc, true, "render-pass secondary-local draw");

    // Dynamic-rendering secondary with a local pipeline-statistics query.
    VkCommandBuffer sec_local_stats = ctx.alloc_secondary();
    SecondaryBeginOptions o_dyn;
    o_dyn.dynamic_rendering = true;
    EXPECT(begin_secondary(ctx, sec_local_stats, &sc, o_dyn) == VK_SUCCESS,
           "local stats dynamic secondary begin");
    vkCmdBeginQuery(sec_local_stats, stats, 0, 0);
    record_draw_in_secondary(sec_local_stats, sc, true);
    vkCmdEndQuery(sec_local_stats, stats, 0);
    EXPECT(vkEndCommandBuffer(sec_local_stats) == VK_SUCCESS,
           "local stats dynamic secondary end");
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_local_stats);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 0, expected_draw_stats(),
                        "dynamic secondary-local pipeline stats");
    expect_pixels(ctx, sc, true, "dynamic secondary-local stats draw");

    // Render-pass secondary local timestamps.
    VkCommandBuffer sec_ts_rp = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_ts_rp, &sc, o_rp) == VK_SUCCESS,
           "timestamp render-pass secondary begin");
    vkCmdWriteTimestamp(sec_ts_rp, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    record_draw_in_secondary(sec_ts_rp, sc, false);
    vkCmdWriteTimestamp(sec_ts_rp, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts,
                        1);
    EXPECT(vkEndCommandBuffer(sec_ts_rp) == VK_SUCCESS,
           "timestamp render-pass secondary end");
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_ts_rp);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    QueryRead t0 = read_query(ctx, ts, 0, 1);
    QueryRead t1 = read_query(ctx, ts, 1, 1);
    EXPECT(t0.available == 1 && t0.result == VK_SUCCESS &&
               t0.values[0] != 0,
           "render-pass secondary timestamp 0 available");
    EXPECT(t1.available == 1 && t1.result == VK_SUCCESS &&
               t1.values[0] >= t0.values[0],
           "render-pass secondary timestamp ordering");
    expect_pixels(ctx, sc, true, "timestamp secondary draw");

    // Dynamic-rendering secondary local timestamp.
    VkCommandBuffer sec_ts_dyn = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_ts_dyn, &sc, o_dyn) == VK_SUCCESS,
           "timestamp dynamic secondary begin");
    vkCmdWriteTimestamp(sec_ts_dyn, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 2);
    EXPECT(vkEndCommandBuffer(sec_ts_dyn) == VK_SUCCESS,
           "timestamp dynamic secondary end");
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_ts_dyn);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    QueryRead t2 = read_query(ctx, ts, 2, 1);
    EXPECT(t2.available == 1 && t2.result == VK_SUCCESS &&
               t2.values[0] != 0,
           "dynamic secondary timestamp available");

    // Non-rendering secondary timestamp, local empty query, reset and copy.
    VkCommandBuffer sec_nr = ctx.alloc_secondary();
    SecondaryBeginOptions o_nr;
    EXPECT(begin_secondary(ctx, sec_nr, nullptr, o_nr) == VK_SUCCESS,
           "non-rendering query secondary begin");
    vkCmdWriteTimestamp(sec_nr, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts, 3);
    vkCmdBeginQuery(sec_nr, occ, 1, 0);
    vkCmdEndQuery(sec_nr, occ, 1);
    vkCmdResetQueryPool(sec_nr, occ, 5, 1);
    EXPECT(vkEndCommandBuffer(sec_nr) == VK_SUCCESS,
           "non-rendering query secondary end");
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &sec_nr);
    if (!submit_primary(ctx)) return false;
    QueryRead t3 = read_query(ctx, ts, 3, 1);
    EXPECT(t3.available == 1 && t3.result == VK_SUCCESS &&
               t3.values[0] != 0,
           "non-rendering secondary timestamp available");
    expect_query_value(ctx, occ, 1, 0,
                       "non-rendering secondary local empty query");

    // Non-rendering secondary copy then reset ordering: the copy observes the
    // prior result, then the reset makes the query unavailable.
    VkCommandBuffer sec_copy_reset = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_copy_reset, nullptr, o_nr) == VK_SUCCESS,
           "non-rendering copy/reset secondary begin");
    vkCmdCopyQueryPoolResults(sec_copy_reset, occ, 0, 1, copy_dst.buffer, 0,
                              8, VK_QUERY_RESULT_64_BIT);
    vkCmdResetQueryPool(sec_copy_reset, occ, 0, 1);
    EXPECT(vkEndCommandBuffer(sec_copy_reset) == VK_SUCCESS,
           "non-rendering copy/reset secondary end");
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &sec_copy_reset);
    if (!submit_primary(ctx)) return false;
    uint64_t copied = 0;
    std::memcpy(&copied, copy_dst.mapped, sizeof copied);
    EXPECT(copied == kPixels,
           "non-rendering secondary copy observed pre-reset query result");
    expect_unavailable(ctx, occ, 0,
                       "non-rendering secondary reset made query unavailable");

    // Record-time negative checks inside a render-pass secondary.
    VkCommandBuffer sec_neg = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_neg, &sc, o_rp) == VK_SUCCESS,
           "negative render-pass secondary begin");
    vkCmdEndQuery(sec_neg, occ, 2);
    vkCmdBeginQuery(sec_neg, occ, 2, 0);
    vkCmdBeginQuery(sec_neg, occ, 3, 0);
    vkCmdEndQuery(sec_neg, occ, 3);
    vkCmdEndQuery(sec_neg, occ, 2);
    vkCmdResetQueryPool(sec_neg, occ, 0, 1);
    vkCmdCopyQueryPoolResults(sec_neg, occ, 0, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    EXPECT(vkEndCommandBuffer(sec_neg) == VK_SUCCESS,
           "negative render-pass secondary ends after rejected commands");
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_neg);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 2, 0,
                       "mismatched/end-without-begin left q2 valid but empty");
    expect_unavailable(ctx, occ, 3,
                       "nested secondary begin left q3 unavailable");
    expect_pixels(ctx, sc, false, "negative secondary recorded no draw");

    // Unclosed query in a secondary is rejected by vkEndCommandBuffer.
    VkCommandBuffer sec_unclosed = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_unclosed, &sc, o_rp) == VK_SUCCESS,
           "unclosed query secondary begin");
    vkCmdBeginQuery(sec_unclosed, occ, 4, 0);
    EXPECT(vkEndCommandBuffer(sec_unclosed) != VK_SUCCESS,
           "secondary with active query cannot end recording");
    vkResetCommandBuffer(sec_unclosed, 0);
    expect_unavailable(ctx, occ, 4, "unclosed secondary query not executed");

    // Secondary-local query begin while primary has an active query is
    // rejected loudly (same and different bounded query type).
    VkCommandBuffer sec_local_occ2 = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_local_occ2, &sc, o_rp) == VK_SUCCESS,
           "local query conflict secondary begin");
    vkCmdBeginQuery(sec_local_occ2, occ, 6, 0);
    record_draw_in_secondary(sec_local_occ2, sc, false);
    vkCmdEndQuery(sec_local_occ2, occ, 6);
    EXPECT(vkEndCommandBuffer(sec_local_occ2) == VK_SUCCESS,
           "local query conflict secondary end");
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 7, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_local_occ2);
    vkCmdEndQuery(ctx.cb, occ, 7);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 7, 0,
                       "same-type local query conflict rejected");
    expect_unavailable(ctx, occ, 6,
                       "same-type conflict secondary local query not run");
    expect_pixels(ctx, sc, false, "same-type conflict drew nothing");

    // Primary active pipeline-statistics query plus secondary-local occlusion
    // begin (different type).  The secondary declares a covering
    // pipelineStatistics inheritance mask so only the overlapping local query
    // begin causes rejection (outside the bounded single-active-query path).
    VkCommandBuffer sec_local_occ_stats = ctx.alloc_secondary();
    SecondaryBeginOptions o_stats_cover = o_rp;
    o_stats_cover.pipeline_statistics = draw_stat_mask();
    EXPECT(begin_secondary(ctx, sec_local_occ_stats, &sc,
                           o_stats_cover) == VK_SUCCESS,
           "local occlusion under stats inheritance secondary begin");
    vkCmdBeginQuery(sec_local_occ_stats, occ, 8, 0);
    record_draw_in_secondary(sec_local_occ_stats, sc, false);
    vkCmdEndQuery(sec_local_occ_stats, occ, 8);
    EXPECT(vkEndCommandBuffer(sec_local_occ_stats) == VK_SUCCESS,
           "local occlusion under stats inheritance secondary end");
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, stats, 5, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_local_occ_stats);
    vkCmdEndQuery(ctx.cb, stats, 5);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 5,
                        std::vector<uint64_t>(expected_draw_stats().size(), 0),
                        "different-type local overlap rejected");
    expect_unavailable(ctx, occ, 8,
                       "different-type conflict local query not run");
    expect_pixels(ctx, sc, false, "different-type conflict drew nothing");

    // Dynamic-rendering secondary rejects reset/copy (outside render pass).
    VkCommandBuffer sec_dyn_neg = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_dyn_neg, &sc, o_dyn) == VK_SUCCESS,
           "negative dynamic secondary begin");
    vkCmdResetQueryPool(sec_dyn_neg, occ, 0, 1);
    vkCmdCopyQueryPoolResults(sec_dyn_neg, occ, 0, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    EXPECT(vkEndCommandBuffer(sec_dyn_neg) == VK_SUCCESS,
           "negative dynamic secondary ends after rejected commands");
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn_neg);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 2, 0,
                       "rejected dynamic reset/copy left query untouched");
    expect_pixels(ctx, sc, false, "negative dynamic secondary no draw");

    destroy_buffer(ctx, &copy_dst);
    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

bool test_render_pass_spanning_queries(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE;
    VkQueryPool stats = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 8, 0, &occ) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 8,
                         draw_stat_mask(), &stats))
        return false;

    VkCommandBuffer sec_rp = ctx.alloc_secondary();
    SecondaryBeginOptions o_rp;
    o_rp.render_pass_continue = true;
    o_rp.occ_enable = true;
    o_rp.pipeline_statistics = draw_stat_mask();
    EXPECT(begin_secondary(ctx, sec_rp, &sc, o_rp) == VK_SUCCESS,
           "spanning render-pass secondary begin");
    record_draw_in_secondary(sec_rp, sc, false);
    EXPECT(vkEndCommandBuffer(sec_rp) == VK_SUCCESS,
           "spanning render-pass secondary end");

    VkCommandBuffer sec_dyn = ctx.alloc_secondary();
    SecondaryBeginOptions o_dyn;
    o_dyn.dynamic_rendering = true;
    o_dyn.occ_enable = true;
    o_dyn.pipeline_statistics = draw_stat_mask();
    EXPECT(begin_secondary(ctx, sec_dyn, &sc, o_dyn) == VK_SUCCESS,
           "spanning dynamic-rendering secondary begin");
    record_draw_in_secondary(sec_dyn, sc, true);
    EXPECT(vkEndCommandBuffer(sec_dyn) == VK_SUCCESS,
           "spanning dynamic-rendering secondary end");

    // Inline render-pass draw with an outside occlusion query containing the
    // entire render pass instance.
    VkDeviceSize off = 0;
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    begin_rp_pass_inline(ctx, sc);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pipe_rp);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &sc.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, occ, 0);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "occlusion query spanning inline render pass");
    expect_pixels(ctx, sc, true, "spanning render-pass inline draw");

    // Render-pass secondary draw under an outside occlusion query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 1, 0);
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_rp);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, occ, 1);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 1, kPixels,
                       "occlusion query spanning render-pass secondary");
    expect_pixels(ctx, sc, true, "spanning render-pass secondary draw");

    // Render-pass secondary draw under an outside pipeline-statistics query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_rp);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, stats, 0);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 0, expected_draw_stats(),
                        "pipeline stats spanning render-pass secondary");
    expect_pixels(ctx, sc, true, "spanning stats render-pass secondary draw");

    // Dynamic-rendering secondary draw under an outside occlusion query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 2, 0);
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn);
    vkCmdEndRendering(ctx.cb);
    vkCmdEndQuery(ctx.cb, occ, 2);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 2, kPixels,
                       "occlusion query spanning dynamic-rendering secondary");
    expect_pixels(ctx, sc, true, "spanning dynamic-rendering secondary draw");

    // Dynamic-rendering secondary draw under an outside pipeline-statistics
    // query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 1, 0);
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn);
    vkCmdEndRendering(ctx.cb);
    vkCmdEndQuery(ctx.cb, stats, 1);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 1, expected_draw_stats(),
                        "pipeline stats spanning dynamic-rendering secondary");
    expect_pixels(ctx, sc, true, "spanning stats dynamic secondary draw");

    // Inline dynamic-rendering draw under an outside occlusion query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 3, 0);
    begin_dynamic_pass(ctx, sc, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pipe_dyn);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &sc.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    vkCmdEndQuery(ctx.cb, occ, 3);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 3, kPixels,
                       "occlusion query spanning inline dynamic rendering");
    expect_pixels(ctx, sc, true, "spanning dynamic-rendering inline draw");

    // An outside-begun query must also end outside: ending it inside the
    // render pass is rejected and pairing remains intact.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 4, 0);
    begin_rp_pass_inline(ctx, sc);
    vkCmdEndQuery(ctx.cb, occ, 4);  // rejected: scope mismatch
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, occ, 4);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 4, 0,
                       "outside query rejected ending inside render pass");

    // A query begun inside dynamic rendering must end before vkCmdEndRendering.
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc, 0);
    vkCmdBeginQuery(ctx.cb, occ, 5, 0);
    vkCmdEndRendering(ctx.cb);  // rejected: inner query still active
    vkCmdEndQuery(ctx.cb, occ, 5);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 5, 0,
                       "dynamic-rendering end with active inner query rejected");

    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

bool test_non_rendering_compute_dispatch(Ctx& ctx, const Scene& sc) {
    ComputeScene cs;
    if (!cs.create(ctx)) {
        cs.destroy(ctx);
        return false;
    }
    const VkQueryPipelineStatisticFlags compute_mask =
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VkQueryPool stats = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 4,
                         compute_mask, &stats)) {
        cs.destroy(ctx);
        return false;
    }

    VkCommandBuffer sec = record_compute_secondary(ctx, cs, 2.0f, compute_mask);
    if (!sec) {
        vkDestroyQueryPool(ctx.device, stats, nullptr);
        cs.destroy(ctx);
        return false;
    }

    // Compute dispatch in a non-rendering secondary under an inherited
    // pipeline-statistics query, with descriptor-set and push-constant state
    // snapshotted in the secondary.
    fill_compute_sentinel(cs, 0xDEADBEEFU);
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, stats, 0);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 0, {ComputeScene::kElements},
                        "non-rendering secondary compute statistics");
    EXPECT(compute_output_matches(cs, 2.0f),
           "non-rendering secondary dispatch descriptors and push constants");

    // Two executions of the reusable secondary accumulate double the compute
    // shader invocations.
    fill_compute_sentinel(cs, 0xDEADBEEFU);
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 1, 0);
    VkCommandBuffer twice[2] = {sec, sec};
    vkCmdExecuteCommands(ctx.cb, 2, twice);
    vkCmdEndQuery(ctx.cb, stats, 1);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 1, {2ull * ComputeScene::kElements},
                        "two non-rendering compute secondaries accumulate");
    EXPECT(compute_output_matches(cs, 2.0f),
           "reusable non-rendering compute secondary output");

    // A second secondary snapshots a different push-constant scale.
    VkCommandBuffer sec3 =
        record_compute_secondary(ctx, cs, 3.0f, compute_mask);
    fill_compute_sentinel(cs, 0xDEADBEEFU);
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &sec3);
    if (!submit_primary(ctx)) return false;
    EXPECT(compute_output_matches(cs, 3.0f),
           "distinct non-rendering secondary push-constant snapshot");

    // Render-pass secondary dispatch is still recorded as a loud no-op.
    VkCommandBuffer sec_rp = ctx.alloc_secondary();
    SecondaryBeginOptions o_rp;
    o_rp.render_pass_continue = true;
    EXPECT(begin_secondary(ctx, sec_rp, &sc, o_rp) == VK_SUCCESS,
           "render-pass compute negative secondary begins");
    vkCmdBindPipeline(sec_rp, VK_PIPELINE_BIND_POINT_COMPUTE, cs.pipeline);
    vkCmdDispatch(sec_rp, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(sec_rp) == VK_SUCCESS,
           "render-pass compute negative secondary ends");
    fill_compute_sentinel(cs, 0x12345678u);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_rp);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    EXPECT(compute_sentinel_intact(cs, 0x12345678u),
           "compute dispatch rejected in render-pass secondary");

    // Dynamic-rendering secondary dispatch is likewise rejected.
    VkCommandBuffer sec_dyn = ctx.alloc_secondary();
    SecondaryBeginOptions o_dyn;
    o_dyn.dynamic_rendering = true;
    EXPECT(begin_secondary(ctx, sec_dyn, &sc, o_dyn) == VK_SUCCESS,
           "dynamic compute negative secondary begins");
    vkCmdBindPipeline(sec_dyn, VK_PIPELINE_BIND_POINT_COMPUTE, cs.pipeline);
    vkCmdDispatch(sec_dyn, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(sec_dyn) == VK_SUCCESS,
           "dynamic compute negative secondary ends");
    fill_compute_sentinel(cs, 0x23456789u);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    EXPECT(compute_sentinel_intact(cs, 0x23456789u),
           "compute dispatch rejected in dynamic-rendering secondary");

    // A non-rendering secondary dispatch without a bound compute pipeline is
    // rejected at record time and the empty secondary runs without effect.
    VkCommandBuffer sec_nopipe = ctx.alloc_secondary();
    SecondaryBeginOptions o_nr;
    o_nr.pipeline_statistics = compute_mask;
    EXPECT(begin_secondary(ctx, sec_nopipe, nullptr, o_nr) == VK_SUCCESS,
           "no-pipeline compute secondary begins");
    vkCmdDispatch(sec_nopipe, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(sec_nopipe) == VK_SUCCESS,
           "no-pipeline compute secondary ends");
    fill_compute_sentinel(cs, 0x3456789Au);
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 2, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_nopipe);
    vkCmdEndQuery(ctx.cb, stats, 2);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 2, {0},
                        "no-pipeline secondary dispatch not counted");
    EXPECT(compute_sentinel_intact(cs, 0x3456789Au),
           "no-pipeline secondary dispatch rejected without execution");

    // A non-rendering secondary whose dispatch pipeline was destroyed before
    // vkCmdExecuteCommands is rejected at execution-command recording time.
    VkPipeline temp_pipe = cs.create_pipeline(ctx);
    VkCommandBuffer sec_deadpipe = ctx.alloc_secondary();
    EXPECT(begin_secondary(ctx, sec_deadpipe, nullptr, o_nr) == VK_SUCCESS,
           "destroyed-pipeline compute secondary begins");
    vkCmdBindPipeline(sec_deadpipe, VK_PIPELINE_BIND_POINT_COMPUTE,
                      temp_pipe);
    vkCmdDispatch(sec_deadpipe, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(sec_deadpipe) == VK_SUCCESS,
           "destroyed-pipeline compute secondary ends");
    if (temp_pipe) vkDestroyPipeline(ctx.device, temp_pipe, nullptr);
    fill_compute_sentinel(cs, 0x456789ABu);
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 3, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_deadpipe);
    vkCmdEndQuery(ctx.cb, stats, 3);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 3, {0},
                        "destroyed-pipeline secondary not executed");
    EXPECT(compute_sentinel_intact(cs, 0x456789ABu),
           "destroyed-pipeline secondary execute rejected");

    vkDestroyQueryPool(ctx.device, stats, nullptr);
    cs.destroy(ctx);
    return true;
}

bool test_non_rendering_dispatch_prevalidation() {
    for (int scenario = 0; scenario < 3; ++scenario) {
        Ctx c;
        if (!c.init(FeatureSet{}, false)) return false;
        ComputeScene cs;
        if (!cs.create(c)) {
            cs.destroy(c);
            c.destroy();
            return false;
        }
        VkCommandBuffer good = record_compute_secondary(c, cs, 2.0f, 0);
        VkPipeline bad_pipe = VK_NULL_HANDLE;
        if (scenario == 2) bad_pipe = cs.create_pipeline(c);
        VkCommandBuffer bad = record_compute_secondary(
            c, cs, 3.0f, 0, scenario == 2 ? bad_pipe : VK_NULL_HANDLE);
        if (!good || !bad || (scenario == 2 && !bad_pipe)) {
            cs.destroy(c);
            c.destroy();
            return false;
        }
        const uint32_t sentinel = 0x5A5A5A5Au;
        fill_compute_sentinel(cs, sentinel);
        if (!begin_primary(c)) {
            cs.destroy(c);
            c.destroy();
            return false;
        }
        VkCommandBuffer list[2] = {good, bad};
        vkCmdExecuteCommands(c.cb, 2, list);
        if (vkEndCommandBuffer(c.cb) != VK_SUCCESS) {
            cs.destroy(c);
            c.destroy();
            return false;
        }
        const char* label = nullptr;
        if (scenario == 0) {
            SecondaryBeginOptions o;
            if (begin_secondary(c, bad, nullptr, o) != VK_SUCCESS) {
                cs.destroy(c);
                c.destroy();
                return false;
            }
            label = "execution-time re-recorded compute secondary rejected";
        } else if (scenario == 1) {
            vkFreeCommandBuffers(c.device, c.pool, 1, &bad);
            label = "execution-time destroyed compute secondary rejected";
        } else {
            vkDestroyPipeline(c.device, bad_pipe, nullptr);
            bad_pipe = VK_NULL_HANDLE;
            label = "execution-time destroyed dispatch pipeline rejected";
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VkResult sr = vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sr != VK_SUCCESS, label);
        EXPECT(compute_sentinel_intact(cs, sentinel),
               "execution-time prevalidation rejects list before any dispatch");
        if (bad_pipe) vkDestroyPipeline(c.device, bad_pipe, nullptr);
        cs.destroy(c);
        c.destroy();
    }
    return true;
}

bool test_availability_reset_and_ordering(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 8, 0, &occ))
        return false;

    VkCommandBuffer sec = ctx.alloc_secondary();
    SecondaryBeginOptions o;
    o.render_pass_continue = true;
    o.occ_enable = true;
    o.extra_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    record_secondary_draw(ctx, sec, sc, o);

    // Two reusable executions across submissions with command reset ordering.
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 2);
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "first reusable secondary execution");

    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 1, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 1, kPixels,
                       "second reusable secondary execution");
    expect_query_value(ctx, occ, 0, kPixels,
                       "first query retained across second execution");

    // Reset after end query executes later in the primary command order.
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 2, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 2);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdResetQueryPool(ctx.cb, occ, 2, 1);
    if (!submit_primary(ctx)) return false;
    expect_unavailable(ctx, occ, 2,
                       "post-execute primary reset made q2 unavailable");
    expect_query_value(ctx, occ, 0, kPixels,
                       "other query results unaffected by range reset");

    // Reset before execute makes q0 available again with the new result.
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 1);
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "pre-execute reset then query result");

    // Secondary-local query executed twice with a reset between executions.
    VkCommandBuffer sec_local = ctx.alloc_secondary();
    SecondaryBeginOptions ol;
    ol.render_pass_continue = true;
    ol.extra_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    EXPECT(begin_secondary(ctx, sec_local, &sc, ol) == VK_SUCCESS,
           "reusable local-query secondary begin");
    vkCmdBeginQuery(sec_local, occ, 3, 0);
    record_draw_in_secondary(sec_local, sc, false);
    vkCmdEndQuery(sec_local, occ, 3);
    EXPECT(vkEndCommandBuffer(sec_local) == VK_SUCCESS,
           "reusable local-query secondary end");
    for (int i = 0; i < 2; ++i) {
        if (!begin_primary(ctx)) return false;
        vkCmdResetQueryPool(ctx.cb, occ, 3, 1);
        begin_rp_pass(ctx, sc);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_local);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        expect_query_value(ctx, occ, 3, kPixels,
                           "reusable secondary-local query result");
    }

    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

// Compact smoke mode for the throughput-bounded -O0 RTL simulator: one
// render-pass inherited occlusion query, one dynamic-rendering inherited
// pipeline-statistics query and one secondary timestamp write exercise the
// existing RTL query hardware paths end-to-end through secondaries.
bool test_rtl_smoke(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE;
    VkQueryPool stats = VK_NULL_HANDLE;
    VkQueryPool ts = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 1, 0, &occ) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1,
                         draw_stat_mask(), &stats) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 1, 0, &ts))
        return false;

    VkCommandBuffer sec_occ = ctx.alloc_secondary();
    SecondaryBeginOptions oo;
    oo.render_pass_continue = true;
    oo.occ_enable = true;
    record_secondary_draw(ctx, sec_occ, sc, oo);
    if (!begin_primary(ctx)) return false;
    begin_rp_pass(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_occ);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "rtl smoke inherited occlusion");

    VkCommandBuffer sec_stats = ctx.alloc_secondary();
    SecondaryBeginOptions os;
    os.dynamic_rendering = true;
    os.pipeline_statistics = draw_stat_mask();
    record_secondary_draw(ctx, sec_stats, sc, os);
    if (!begin_primary(ctx)) return false;
    begin_dynamic_pass(ctx, sc,
                       VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_stats);
    vkCmdEndQuery(ctx.cb, stats, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, stats, 0, expected_draw_stats(),
                        "rtl smoke inherited pipeline stats");

    VkCommandBuffer sec_ts = ctx.alloc_secondary();
    SecondaryBeginOptions ot;
    EXPECT(begin_secondary(ctx, sec_ts, nullptr, ot) == VK_SUCCESS,
           "rtl smoke timestamp secondary begin");
    vkCmdWriteTimestamp(sec_ts, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    EXPECT(vkEndCommandBuffer(sec_ts) == VK_SUCCESS,
           "rtl smoke timestamp secondary end");
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &sec_ts);
    if (!submit_primary(ctx)) return false;
    QueryRead tr = read_query(ctx, ts, 0, 1);
    EXPECT(tr.available == 1 && tr.result == VK_SUCCESS &&
               tr.values[0] != 0,
           "rtl smoke secondary timestamp");

    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool smoke = argc > 1 && std::strcmp(argv[1], "smoke") == 0;
    Ctx ctx;
    if (!ctx.init()) return 1;
    Scene sc;
    if (!sc.create(ctx)) return 1;
    bool ok = true;
    if (smoke) {
        ok = test_rtl_smoke(ctx, sc);
    } else {
        ok = test_feature_and_device_gating(ctx) && ok;
        ok = test_inheritance_info_validation(ctx, sc) && ok;
        ok = test_renderpass_query_inheritance(ctx, sc) && ok;
        ok = test_pipeline_stats_and_dynamic_inheritance(ctx, sc) && ok;
        ok = test_secondary_local_queries(ctx, sc) && ok;
        ok = test_render_pass_spanning_queries(ctx, sc) && ok;
        ok = test_non_rendering_compute_dispatch(ctx, sc) && ok;
        ok = test_availability_reset_and_ordering(ctx, sc) && ok;
        ok = test_non_rendering_dispatch_prevalidation() && ok;
    }
    sc.destroy(ctx);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD has no live objects after inherited-query tests");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_inherited_queries: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_inherited_queries: PASS\n");
    return 0;
}
