// Bounded Vulkan concurrent query tests for the Aurora Vulkan ICD
// (RefBackend host path and the shared RTL SimBackend command semantics).
//
// Spec coverage:
//   * concurrently active occlusion + pipeline-statistics queries of distinct
//     types from distinct pools, plus independent timestamp query writes
//     (dQEP-VK.query_pool.concurrent_queries.primary_command_buffer shape);
//   * secondary-local concurrent occlusion + pipeline-statistics queries and
//     timestamps (secondary_command_buffer shape with no inherited primary
//     query);
//   * inherited primary occlusion query concurrent with a secondary-local
//     pipeline-statistics query and timestamp write, and the symmetric
//     inherited primary pipeline-statistics query concurrent with a
//     secondary-local occlusion query;
//   * primary occlusion + pipeline-statistics simultaneously inherited by a
//     secondary draw;
//   * reset/reuse of concurrently used pools, command-buffer and host reset,
//     and vkCmdCopyQueryPoolResults of the concurrent results;
//   * loud negative matrix: bounded same-type concurrent begins (same pool
//     and distinct pools) rejected, nested/mismatched/end-without-begin,
//     reset/copy of active queries, active queries at vkEndCommandBuffer,
//     render-pass scope mismatch with two active types and timestamp
//     pools rejected by begin/end.
//
// Optional AURORA_VK_CONCURRENT_OUT directory writes a deterministic binary
// result dump (positive suite only; raw timestamp values excluded) used by
// run_concurrent_queries_rtl.py for the RefBackend-vs-RTL differential.
#include <vulkan/vulkan.h>

#include <algorithm>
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

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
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
constexpr uint32_t kPixels = kW * kH;
constexpr uint32_t kQuadVerts = 6;
const VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
const VkQueryPipelineStatisticFlags kStatsMask =
    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;

std::string g_outdir;
std::vector<uint8_t> g_dump;

void dump_u32(uint32_t v) {
    uint8_t b[4];
    for (int i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
    g_dump.insert(g_dump.end(), b, b + 4);
}

void dump_u64(uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
    g_dump.insert(g_dump.end(), b, b + 8);
}

void dump_record(const char* label, const std::vector<uint64_t>& values) {
    const uint32_t len = static_cast<uint32_t>(std::strlen(label));
    dump_u32(len);
    g_dump.insert(g_dump.end(), label, label + len);
    dump_u32(static_cast<uint32_t>(values.size()));
    for (uint64_t v : values) dump_u64(v);
}

void write_dump() {
    if (g_outdir.empty()) return;
    const std::string path = g_outdir + "/concurrent_results.bin";
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(g_dump.data()),
            static_cast<std::streamsize>(g_dump.size()));
    if (!f) {
        std::fprintf(stderr, "FAIL: could not write %s\n", path.c_str());
        ++g_failures;
    }
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init(bool check_live = true) {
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
        feat.occlusionQueryPrecise = VK_TRUE;
        feat.pipelineStatisticsQuery = VK_TRUE;
        feat.inheritedQueries = VK_TRUE;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = VK_TRUE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.features = feat;
        features2.pNext = &hqr;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &features2;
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

        auto make_pipeline = [&](VkRenderPass pass, bool dynamic_rendering,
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
            rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rci.colorAttachmentCount = 1;
            rci.pColorAttachmentFormats = &kColorFormat;
            rci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
            rci.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
            VkGraphicsPipelineCreateInfo gp{};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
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
    iri.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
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

void bind_inline_draw(Ctx& ctx, const Scene& sc) {
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, sc.pipe_rp);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &sc.vb.buffer, &off);
}

// Positive suite exercised by both the host row and the RefBackend-vs-RTL
// differential (four graphics draws: primary, secondary-local, inherited
// primary occlusion + secondary-local stats, inherited primary stats +
// secondary-local occlusion).
bool test_positive_suite(Ctx& ctx, const Scene& sc) {
    // A. Primary command buffer: concurrent occlusion + pipeline statistics
    // plus independent timestamp writes (CTS primary_command_buffer shape).
    {
        VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE,
                     ts = VK_NULL_HANDLE;
        if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 4, 0, &occ) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 4,
                             kStatsMask, &stats) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 4, 0, &ts))
            return false;
        if (!begin_primary(ctx)) return false;
        vkCmdResetQueryPool(ctx.cb, occ, 0, 4);
        vkCmdResetQueryPool(ctx.cb, stats, 0, 4);
        vkCmdResetQueryPool(ctx.cb, ts, 0, 4);
        begin_rp_pass_inline(ctx, sc);
        bind_inline_draw(ctx, sc);
        vkCmdBeginQuery(ctx.cb, occ, 0, 0);
        vkCmdBeginQuery(ctx.cb, stats, 0, 0);
        vkCmdEndQuery(ctx.cb, stats, 0);
        vkCmdEndQuery(ctx.cb, occ, 0);
        vkCmdBeginQuery(ctx.cb, occ, 1, VK_QUERY_CONTROL_PRECISE_BIT);
        vkCmdBeginQuery(ctx.cb, stats, 1, 0);
        vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 1);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts,
                            2);
        vkCmdEndQuery(ctx.cb, stats, 1);
        vkCmdEndQuery(ctx.cb, occ, 1);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        expect_query_value(ctx, occ, 0, 0, "primary concurrent empty occ");
        expect_query_value(ctx, occ, 1, kPixels,
                           "primary concurrent draw occ");
        expect_stats_values(ctx, stats, 0, {0},
                            "primary concurrent empty stats");
        expect_stats_values(ctx, stats, 1, {kPixels},
                            "primary concurrent draw stats");
        QueryRead t0 = read_query(ctx, ts, 0, 1);
        QueryRead t1 = read_query(ctx, ts, 1, 1);
        QueryRead t2 = read_query(ctx, ts, 2, 1);
        EXPECT(t0.result == VK_NOT_READY && t0.available == 0 &&
                   t0.values[0] == 0,
               "unwritten timestamp slot stays unavailable/zero");
        EXPECT(t1.result == VK_SUCCESS && t1.available == 1 &&
                   t1.values[0] != 0,
               "primary concurrent timestamp 1 available/nonzero");
        EXPECT(t2.result == VK_SUCCESS && t2.available == 1 &&
                   t2.values[0] != 0,
               "primary concurrent timestamp 2 available/nonzero");
        EXPECT(t1.values[0] <= t2.values[0],
               "primary concurrent timestamp ordering");
        expect_pixels(ctx, sc, true, "primary concurrent draw pixels");
        dump_record("primary",
                    {0, kPixels, 0, kPixels, t0.available, t1.available,
                     t2.available, t1.values[0] <= t2.values[0] ? 1ull : 0ull});
        vkDestroyQueryPool(ctx.device, ts, nullptr);
        vkDestroyQueryPool(ctx.device, stats, nullptr);
        vkDestroyQueryPool(ctx.device, occ, nullptr);
    }

    // B. Secondary-local concurrent occlusion + pipeline statistics and a
    // timestamp write with no active primary query (CTS
    // secondary_command_buffer shape when inheritedQueries is not used).
    {
        VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE,
                     ts = VK_NULL_HANDLE;
        if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 2, 0, &occ) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 2,
                             kStatsMask, &stats) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2, 0, &ts))
            return false;
        VkCommandBuffer sec = ctx.alloc_secondary();
        if (!sec) return false;
        SecondaryBeginOptions o;
        o.render_pass_continue = true;
        if (begin_secondary(ctx, sec, &sc, o) != VK_SUCCESS) return false;
        vkCmdBeginQuery(sec, occ, 0, 0);
        vkCmdBeginQuery(sec, stats, 0, 0);
        vkCmdWriteTimestamp(sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
        record_draw_in_secondary(sec, sc, false);
        vkCmdEndQuery(sec, stats, 0);
        vkCmdEndQuery(sec, occ, 0);
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "secondary-local concurrent queries recording ends");
        if (!begin_primary(ctx)) return false;
        vkCmdResetQueryPool(ctx.cb, occ, 0, 2);
        vkCmdResetQueryPool(ctx.cb, stats, 0, 2);
        vkCmdResetQueryPool(ctx.cb, ts, 0, 2);
        begin_rp_pass(ctx, sc);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        expect_query_value(ctx, occ, 0, kPixels,
                           "secondary-local concurrent occ");
        expect_stats_values(ctx, stats, 0, {kPixels},
                            "secondary-local concurrent stats");
        QueryRead t0 = read_query(ctx, ts, 0, 1);
        EXPECT(t0.result == VK_SUCCESS && t0.available == 1 &&
                   t0.values[0] != 0,
               "secondary-local concurrent timestamp");
        expect_pixels(ctx, sc, true, "secondary-local concurrent pixels");
        dump_record("secondary_local", {kPixels, kPixels, t0.available});
        vkDestroyQueryPool(ctx.device, ts, nullptr);
        vkDestroyQueryPool(ctx.device, stats, nullptr);
        vkDestroyQueryPool(ctx.device, occ, nullptr);
    }

    // C. Inherited primary occlusion query concurrent with a secondary-local
    // pipeline-statistics query and timestamp write.
    {
        VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE,
                     ts = VK_NULL_HANDLE;
        if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 1, 0, &occ) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1,
                             kStatsMask, &stats) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 1, 0, &ts))
            return false;
        VkCommandBuffer sec = ctx.alloc_secondary();
        if (!sec) return false;
        SecondaryBeginOptions o;
        o.render_pass_continue = true;
        o.occ_enable = true;
        if (begin_secondary(ctx, sec, &sc, o) != VK_SUCCESS) return false;
        vkCmdBeginQuery(sec, stats, 0, 0);
        vkCmdWriteTimestamp(sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
        record_draw_in_secondary(sec, sc, false);
        vkCmdEndQuery(sec, stats, 0);
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "inherited-occ local-stats secondary ends");
        if (!begin_primary(ctx)) return false;
        vkCmdResetQueryPool(ctx.cb, occ, 0, 1);
        vkCmdResetQueryPool(ctx.cb, stats, 0, 1);
        vkCmdResetQueryPool(ctx.cb, ts, 0, 1);
        vkCmdBeginQuery(ctx.cb, occ, 0, 0);
        begin_rp_pass(ctx, sc);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRenderPass(ctx.cb);
        vkCmdEndQuery(ctx.cb, occ, 0);
        if (!submit_primary(ctx)) return false;
        expect_query_value(ctx, occ, 0, kPixels,
                           "inherited primary occ concurrent local stats");
        expect_stats_values(ctx, stats, 0, {kPixels},
                            "secondary-local stats under inherited occ");
        QueryRead t0 = read_query(ctx, ts, 0, 1);
        EXPECT(t0.result == VK_SUCCESS && t0.available == 1 &&
                   t0.values[0] != 0,
               "secondary timestamp under inherited occ");
        expect_pixels(ctx, sc, true, "inherited occ local stats pixels");
        dump_record("inherited_occ_local_stats",
                    {kPixels, kPixels, t0.available});
        vkDestroyQueryPool(ctx.device, ts, nullptr);
        vkDestroyQueryPool(ctx.device, stats, nullptr);
        vkDestroyQueryPool(ctx.device, occ, nullptr);
    }

    // D. Inherited primary pipeline-statistics query concurrent with a
    // secondary-local occlusion query.
    {
        VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE;
        if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 1, 0, &occ) ||
            !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1,
                             kStatsMask, &stats))
            return false;
        VkCommandBuffer sec = ctx.alloc_secondary();
        if (!sec) return false;
        SecondaryBeginOptions o;
        o.render_pass_continue = true;
        o.pipeline_statistics = kStatsMask;
        if (begin_secondary(ctx, sec, &sc, o) != VK_SUCCESS) return false;
        vkCmdBeginQuery(sec, occ, 0, 0);
        record_draw_in_secondary(sec, sc, false);
        vkCmdEndQuery(sec, occ, 0);
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "inherited-stats local-occ secondary ends");
        if (!begin_primary(ctx)) return false;
        vkCmdResetQueryPool(ctx.cb, occ, 0, 1);
        vkCmdResetQueryPool(ctx.cb, stats, 0, 1);
        vkCmdBeginQuery(ctx.cb, stats, 0, 0);
        begin_rp_pass(ctx, sc);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRenderPass(ctx.cb);
        vkCmdEndQuery(ctx.cb, stats, 0);
        if (!submit_primary(ctx)) return false;
        expect_stats_values(ctx, stats, 0, {kPixels},
                            "inherited primary stats");
        expect_query_value(ctx, occ, 0, kPixels,
                           "secondary-local occ under inherited stats");
        expect_pixels(ctx, sc, true, "inherited stats local occ pixels");
        dump_record("inherited_stats_local_occ", {kPixels, kPixels});
        vkDestroyQueryPool(ctx.device, stats, nullptr);
        vkDestroyQueryPool(ctx.device, occ, nullptr);
    }
    return true;
}

bool test_primary_two_types_with_secondary(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE,
                 ts = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 1, 0, &occ) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1,
                         kStatsMask, &stats) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 1, 0, &ts))
        return false;
    VkCommandBuffer sec = ctx.alloc_secondary();
    if (!sec) return false;
    SecondaryBeginOptions o;
    o.render_pass_continue = true;
    o.occ_enable = true;
    o.pipeline_statistics = kStatsMask;
    if (begin_secondary(ctx, sec, &sc, o) != VK_SUCCESS) return false;
    vkCmdWriteTimestamp(sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    record_draw_in_secondary(sec, sc, false);
    EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
           "dual-inherited secondary ends");
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 1);
    vkCmdResetQueryPool(ctx.cb, stats, 0, 1);
    vkCmdResetQueryPool(ctx.cb, ts, 0, 1);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    begin_rp_pass(ctx, sc);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, stats, 0);
    vkCmdEndQuery(ctx.cb, occ, 0);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels,
                       "dual-inherited secondary occlusion");
    expect_stats_values(ctx, stats, 0, {kPixels},
                        "dual-inherited secondary stats");
    QueryRead t0 = read_query(ctx, ts, 0, 1);
    EXPECT(t0.result == VK_SUCCESS && t0.available == 1 &&
               t0.values[0] != 0,
           "dual-inherited secondary timestamp");
    expect_pixels(ctx, sc, true, "dual-inherited secondary pixels");
    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

bool test_reset_reuse_and_copy(Ctx& ctx, const Scene& sc) {
    VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 4, 0, &occ) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 4,
                         kStatsMask, &stats))
        return false;
    Buffer copy_dst;
    if (!create_buffer(ctx, &copy_dst, 64,
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return false;

    // First concurrent use of slot 0.
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 4);
    vkCmdResetQueryPool(ctx.cb, stats, 0, 4);
    begin_rp_pass_inline(ctx, sc);
    bind_inline_draw(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, stats, 0);
    vkCmdEndQuery(ctx.cb, occ, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occ, 0, kPixels, "reuse first occ");
    expect_stats_values(ctx, stats, 0, {kPixels}, "reuse first stats");

    // Reset the ranges and reuse slot 1; reset makes slot 0 unavailable/zero.
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 4);
    vkCmdResetQueryPool(ctx.cb, stats, 0, 4);
    begin_rp_pass_inline(ctx, sc);
    bind_inline_draw(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occ, 1, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdBeginQuery(ctx.cb, stats, 1, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, stats, 1);
    vkCmdEndQuery(ctx.cb, occ, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    expect_unavailable(ctx, occ, 0, "reset occ slot 0 unavailable");
    expect_unavailable(ctx, stats, 0, "reset stats slot 0 unavailable");
    expect_query_value(ctx, occ, 1, kPixels, "reuse second occ");
    expect_stats_values(ctx, stats, 1, {kPixels}, "reuse second stats");

    // Copy both concurrent query results through the device copy command.
    std::memset(copy_dst.mapped, 0, 64);
    if (!begin_primary(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, occ, 1, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdCopyQueryPoolResults(ctx.cb, stats, 1, 1, copy_dst.buffer, 16, 8,
                              VK_QUERY_RESULT_64_BIT);
    if (!submit_primary(ctx)) return false;
    uint64_t copied_occ = 0, copied_stats = 0;
    std::memcpy(&copied_occ, copy_dst.mapped, 8);
    std::memcpy(&copied_stats,
                static_cast<uint8_t*>(copy_dst.mapped) + 16, 8);
    EXPECT(copied_occ == kPixels, "copied concurrent occlusion result");
    EXPECT(copied_stats == kPixels, "copied concurrent stats result");

    // Host reset requires the enabled hostQueryReset feature and clears both.
    vkResetQueryPool(ctx.device, occ, 1, 1);
    vkResetQueryPool(ctx.device, stats, 1, 1);
    expect_unavailable(ctx, occ, 1, "host reset concurrent occ unavailable");
    expect_unavailable(ctx, stats, 1, "host reset concurrent stats unavailable");

    destroy_buffer(ctx, &copy_dst);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    return true;
}

bool test_negative_matrix(Ctx& ctx, const Scene& sc) {
    VkQueryPool occA = VK_NULL_HANDLE, occB = VK_NULL_HANDLE;
    VkQueryPool statsA = VK_NULL_HANDLE, statsB = VK_NULL_HANDLE;
    VkQueryPool ts = VK_NULL_HANDLE;
    if (!make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 16, 0, &occA) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 4, 0, &occB) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 16,
                         kStatsMask, &statsA) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 4,
                         kStatsMask, &statsB) ||
        !make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2, 0, &ts))
        return false;
    Buffer copy_dst;
    if (!create_buffer(ctx, &copy_dst, 64,
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return false;

    // Same-type concurrent occlusion begins are rejected loudly (same pool
    // and another pool); the outer query still ends and completes.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occA, 0, 0);
    vkCmdBeginQuery(ctx.cb, occA, 1, 0);
    vkCmdBeginQuery(ctx.cb, occB, 2, 0);
    vkCmdEndQuery(ctx.cb, occA, 0);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occA, 0, 0, "outer occ query completes");
    expect_unavailable(ctx, occA, 1, "same-pool same-type begin rejected");
    expect_unavailable(ctx, occB, 2, "other-pool same-type begin rejected");

    // Same-type concurrent pipeline-statistics begins rejected likewise.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, statsA, 0, 0);
    vkCmdBeginQuery(ctx.cb, statsA, 1, 0);
    vkCmdBeginQuery(ctx.cb, statsB, 2, 0);
    vkCmdEndQuery(ctx.cb, statsA, 0);
    if (!submit_primary(ctx)) return false;
    expect_stats_values(ctx, statsA, 0, {0}, "outer stats query completes");
    expect_unavailable(ctx, statsA, 1, "same-pool stats begin rejected");
    expect_unavailable(ctx, statsB, 2, "other-pool stats begin rejected");

    // Cross-type mismatched and wrong-type ends reject without disturbing
    // the other concurrently active query.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occA, 3, 0);
    vkCmdBeginQuery(ctx.cb, statsA, 3, 0);
    vkCmdEndQuery(ctx.cb, occA, 4);   // wrong index
    vkCmdEndQuery(ctx.cb, occB, 3);   // wrong pool
    vkCmdEndQuery(ctx.cb, occA, 3);   // matches occlusion, stats still open
    vkCmdEndQuery(ctx.cb, occA, 3);   // no active occlusion now
    vkCmdEndQuery(ctx.cb, statsA, 3); // matches stats
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occA, 3, 0, "mismatched/end occ still ends");
    expect_stats_values(ctx, statsA, 3, {0}, "stats ends after occ end");
    expect_unavailable(ctx, occA, 4, "wrong-index occ end rejected");
    expect_unavailable(ctx, occB, 3, "wrong-pool occ end rejected");

    // An end of the non-active type is rejected and leaves the active query
    // open until its matching end.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occA, 4, 0);
    vkCmdEndQuery(ctx.cb, statsA, 4);
    vkCmdEndQuery(ctx.cb, occA, 4);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occA, 4, 0, "wrong-type end preserved occ");
    expect_unavailable(ctx, statsA, 4, "wrong-type end rejected");

    // Reset and copy of either active query are rejected at record time;
    // both active queries still complete normally.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occA, 5, 0);
    vkCmdBeginQuery(ctx.cb, statsA, 5, 0);
    vkCmdResetQueryPool(ctx.cb, occA, 5, 1);
    vkCmdResetQueryPool(ctx.cb, statsA, 5, 1);
    vkCmdCopyQueryPoolResults(ctx.cb, occA, 5, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdCopyQueryPoolResults(ctx.cb, statsA, 5, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdEndQuery(ctx.cb, occA, 5);
    vkCmdEndQuery(ctx.cb, statsA, 5);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occA, 5, 0,
                       "reset/copy active occ rejected, query completes");
    expect_stats_values(ctx, statsA, 5, {0},
                        "reset/copy active stats rejected, query completes");

    // Active queries of either type are rejected by vkEndCommandBuffer.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occA, 6, 0);
    vkCmdBeginQuery(ctx.cb, statsA, 6, 0);
    EXPECT(vkEndCommandBuffer(ctx.cb) != VK_SUCCESS,
           "vkEndCommandBuffer rejects concurrent active queries");
    vkResetCommandBuffer(ctx.cb, 0);

    // Render-pass scope is enforced for each active query type: the inner
    // occlusion query blocks EndRenderPass while the outer statistics query
    // may span the complete render pass.
    if (!begin_primary(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occA, 7, 1);
    vkCmdResetQueryPool(ctx.cb, statsA, 7, 1);
    vkCmdBeginQuery(ctx.cb, statsA, 7, 0);
    begin_rp_pass_inline(ctx, sc);
    bind_inline_draw(ctx, sc);
    vkCmdBeginQuery(ctx.cb, occA, 7, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb); // rejected: inner occ still active
    vkCmdEndQuery(ctx.cb, occA, 7);
    vkCmdEndRenderPass(ctx.cb); // now accepted
    vkCmdEndQuery(ctx.cb, statsA, 7);
    if (!submit_primary(ctx)) return false;
    expect_query_value(ctx, occA, 7, kPixels,
                       "inner render-pass occlusion query completes");
    expect_stats_values(ctx, statsA, 7, {kPixels},
                        "outer spanning statistics query completes");

    // Timestamp begin/end rejected; timestamp pool stays unavailable.
    if (!begin_primary(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, ts, 0, 0);
    vkCmdEndQuery(ctx.cb, ts, 0);
    if (!submit_primary(ctx)) return false;
    expect_unavailable(ctx, ts, 0, "timestamp begin/end rejected");

    destroy_buffer(ctx, &copy_dst);
    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, statsB, nullptr);
    vkDestroyQueryPool(ctx.device, statsA, nullptr);
    vkDestroyQueryPool(ctx.device, occB, nullptr);
    vkDestroyQueryPool(ctx.device, occA, nullptr);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "smoke") == 0) smoke = true;
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
            g_outdir = argv[++i];
    }
    const char* env_out = std::getenv("AURORA_VK_CONCURRENT_OUT");
    if (g_outdir.empty() && env_out) g_outdir = env_out;

    Ctx ctx;
    if (!ctx.init()) return 1;
    Scene sc;
    if (!sc.create(ctx)) return 1;
    bool ok = true;
    ok = test_positive_suite(ctx, sc) && ok;
    if (!smoke) {
        ok = test_primary_two_types_with_secondary(ctx, sc) && ok;
        ok = test_reset_reuse_and_copy(ctx, sc) && ok;
        ok = test_negative_matrix(ctx, sc) && ok;
    }
    write_dump();
    sc.destroy(ctx);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD has no live objects after concurrent query tests");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_concurrent_queries: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_concurrent_queries: PASS\n");
    return 0;
}
