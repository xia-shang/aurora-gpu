// G6.9b occlusion query tests for the Aurora Vulkan subset (RefBackend + RTL).
//
// Exercises exact fragment/sample counting per Vulkan occlusion-query
// semantics:
//   * all depth/stencil failures return 0; all passes return the exact count;
//   * partial occlusion under the RTL early-Z/Hi-Z path counts only visible
//     fragments/samples (occluded fragments never increment);
//   * 4x/8x MSAA counts passed samples (one per sample that passes depth);
//   * multiple draws between begin/end accumulate; no-depth draws count every
//     surviving fragment/sample; discarded fragments never count;
//   * multi-query pools, 64-bit results, availability/WAIT/PARTIAL bits,
//     host/command reset and loud validation for nested, mismatched,
//     end-without-begin, render-pass-boundary and secondary-command cases.
#include <vulkan/vulkan.h>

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

constexpr uint32_t kW = 16;
constexpr uint32_t kH = 16;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

struct GfxContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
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
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = VK_TRUE;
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
        dci.pNext = &hqr;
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
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    switch (samples) {
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = sample_bits(samples);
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
    vi.subresourceRange = {
        format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                       : VK_IMAGE_ASPECT_COLOR_BIT,
        0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

void destroy_image(GfxContext& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool create_depth_pass(GfxContext& ctx, uint32_t samples, Image* color,
                       Image* depth, VkRenderPass* rp, VkFramebuffer* fb) {
    const VkImageUsageFlags color_usage =
        samples == 1 ? (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                     : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!create_image(ctx, color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      color_usage) ||
        !create_image(ctx, depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = sample_bits(samples);
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att[1].format = VK_FORMAT_D32_SFLOAT;
    att[1].samples = sample_bits(samples);
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, rp));
    VkImageView views[2] = {color->view, depth->view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = *rp;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, fb));
    return true;
}

VkShaderModule make_module(GfxContext& ctx, const std::string& path) {
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &si, nullptr, &m);
    EXPECT(r == VK_SUCCESS, ("vkCreateShaderModule " + path).c_str());
    return m;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kQuadVerts = 6;
// Full-screen far (z=0.75) and near (z=0.25), then left-half near (-1..0).
const Vertex3 kFullFar[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};
const Vertex3 kFullNear[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
};
const Vertex3 kLeftNear[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
};

bool create_vertex_buffer(GfxContext& ctx, VkBuffer* vb,
                          VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof(kFullFar) * 3;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, vb));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, *vb, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, *vb, *mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, *mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    uint8_t* dst = static_cast<uint8_t*>(mapped);
    std::memcpy(dst, kFullFar, sizeof(kFullFar));
    std::memcpy(dst + sizeof(kFullFar), kFullNear, sizeof(kFullNear));
    std::memcpy(dst + 2 * sizeof(kFullFar), kLeftNear, sizeof(kLeftNear));
    vkUnmapMemory(ctx.device, *mem);
    return true;
}

bool create_pipeline(GfxContext& ctx, VkRenderPass rp, uint32_t samples,
                     const std::string& frag_path, bool depth_test,
                     bool depth_write, VkCompareOp compare,
                     VkPipeline* out, uint32_t color_attachments = 1) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/" + frag_path);
    if (!vs || !fs) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(Vertex3),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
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
    ms.rasterizationSamples = sample_bits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = compare;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = color_attachments;
    cbs.pAttachments = color_attachments ? &cba : nullptr;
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
    gp.renderPass = rp;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gp, nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    EXPECT(pr == VK_SUCCESS, ("occlusion pipeline created: " + frag_path).c_str());
    return pr == VK_SUCCESS;
}

struct QueryResult {
    uint64_t value;
    uint32_t available;
    uint32_t pad;
};

QueryResult read_query(GfxContext& ctx, VkQueryPool pool, uint32_t index) {
    QueryResult r{};
    VkResult res = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, sizeof r, &r, sizeof r,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    // With WITH_AVAILABILITY and no WAIT/PARTIAL, an unavailable query still
    // writes availability (0) and returns VK_NOT_READY per the spec.
    EXPECT(res == (r.available ? VK_SUCCESS : VK_NOT_READY),
           "vkGetQueryPoolResults availability result matches spec");
    return r;
}

void expect_query(GfxContext& ctx, VkQueryPool pool, uint32_t index,
                  uint64_t expected, const char* label) {
    QueryResult r = read_query(ctx, pool, index);
    if (r.available != 1 || r.value != expected) {
        std::fprintf(stderr, "FAIL: %s: q%u available=%u value=%llu want %llu\n",
                     label, index, r.available,
                     static_cast<unsigned long long>(r.value),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    } else {
        std::printf("occlusion: %s = %llu\n", label,
                    static_cast<unsigned long long>(r.value));
    }
}

bool begin_cb(GfxContext& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_cb(GfxContext& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

void begin_pass(GfxContext& ctx, VkRenderPass rp, VkFramebuffer fb,
                float depth_clear) {
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = depth_clear;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
}

bool make_occlusion_pool(GfxContext& ctx, uint32_t count, VkQueryPool* pool) {
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qci.queryCount = count;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, pool));
    return true;
}

bool test_validation(GfxContext& ctx) {
    VkPhysicalDeviceFeatures feat{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &feat);
    EXPECT(feat.occlusionQueryPrecise == VK_TRUE,
           "occlusionQueryPrecise advertised");
    VkQueryPoolCreateInfo bad{};
    bad.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    bad.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    bad.queryCount = 2;
    bad.pipelineStatistics =
        VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
    VkQueryPool bad_pool = VK_NULL_HANDLE;
    EXPECT(vkCreateQueryPool(ctx.device, &bad, nullptr, &bad_pool) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "pipeline-statistics pool requires enabled feature bit");

    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_occlusion_pool(ctx, 8, &pool)) return false;
    QueryResult fresh = read_query(ctx, pool, 0);
    EXPECT(fresh.available == 0 && fresh.value == 0,
           "fresh query unavailable and zero");
    uint64_t wait_val = 0;
    EXPECT(vkGetQueryPoolResults(ctx.device, pool, 0, 1, sizeof wait_val,
                                 &wait_val, sizeof wait_val,
                                 VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WAIT_BIT) ==
               VK_NOT_READY,
           "WAIT_BIT on an unwritten query returns VK_NOT_READY");

    // End without begin is rejected; query stays unavailable.
    if (!begin_cb(ctx)) return false;
    vkCmdEndQuery(ctx.cb, pool, 2);
    if (!submit_cb(ctx)) return false;
    QueryResult q2 = read_query(ctx, pool, 2);
    EXPECT(q2.available == 0, "end without begin records nothing");

    // Nested begin is rejected; outer query still completes.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdEndQuery(ctx.cb, pool, 0);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 0, 0, "nested outer query");
    EXPECT(read_query(ctx, pool, 1).available == 0,
           "nested inner begin rejected");

    // Mismatched end is rejected; correct end still completes.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 3, 0);
    vkCmdEndQuery(ctx.cb, pool, 4);
    vkCmdEndQuery(ctx.cb, pool, 3);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 3, 0, "matching end after mismatched end");
    EXPECT(read_query(ctx, pool, 4).available == 0,
           "mismatched end rejected");

    // Host reset and command-buffer reset semantics.
    vkResetQueryPool(ctx.device, pool, 0, 1);
    QueryResult reset0 = read_query(ctx, pool, 0);
    EXPECT(reset0.available == 0 && reset0.value == 0,
           "vkResetQueryPool makes query unavailable/zero");
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 3, 1);
    if (!submit_cb(ctx)) return false;
    QueryResult reset3 = read_query(ctx, pool, 3);
    EXPECT(reset3.available == 0 && reset3.value == 0,
           "vkCmdResetQueryPool makes query unavailable/zero");

    // Availability / WAIT / PARTIAL combinations on a mixed range.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 5, 0);
    vkCmdEndQuery(ctx.cb, pool, 5);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 5, 0, "availability range seed");
    QueryResult pair[2]{};
    EXPECT(vkGetQueryPoolResults(ctx.device, pool, 5, 2, sizeof pair, pair,
                                 sizeof pair[0],
                                 VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                     VK_QUERY_RESULT_PARTIAL_BIT) == VK_SUCCESS,
           "PARTIAL availability mixed range succeeds");
    EXPECT(pair[0].available == 1 && pair[0].value == 0 &&
               pair[1].available == 0,
           "mixed range reports availability per query");
    EXPECT(vkGetQueryPoolResults(ctx.device, pool, 5, 2, sizeof pair, pair,
                                 sizeof pair[0],
                                 VK_QUERY_RESULT_64_BIT) == VK_NOT_READY,
           "non-partial mixed availability range returns VK_NOT_READY");

    // Unsupported begin flags and inactive end record nothing.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 6,
                    static_cast<VkQueryControlFlags>(0x2));
    vkCmdEndQuery(ctx.cb, pool, 6);
    if (!submit_cb(ctx)) return false;
    EXPECT(read_query(ctx, pool, 6).available == 0,
           "unsupported query control flags rejected");

    // G6.9g: secondary command buffers allocate for the bounded render-pass
    // draw-only subset; occlusion queries inside secondary buffers remain
    // rejected (covered by test_secondary_commands).
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo sai{};
    sai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    sai.commandPool = ctx.pool;
    sai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    sai.commandBufferCount = 1;
    EXPECT(vkAllocateCommandBuffers(ctx.device, &sai, &sec) == VK_SUCCESS,
           "secondary command buffer allocation supported for render passes");
    if (sec != VK_NULL_HANDLE)
        vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &sec);

    // A query begun outside may contain the entire render pass. An EndQuery
    // inside the pass is rejected because a query must begin and end in the
    // same scope (both outside or both inside one subpass).
    Image color, depth;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_pass(ctx, 1, &color, &depth, &rp, &fb)) return false;
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 6, 0);
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdEndQuery(ctx.cb, pool, 6);  // rejected: outside query ended inside
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, pool, 6);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 6, 0,
                 "outside query spans render pass and ends outside");

    // End inside pass without ending the query before vkCmdEndRenderPass:
    // the query begun inside the pass must end before the boundary.
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBeginQuery(ctx.cb, pool, 7, 0);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndQuery(ctx.cb, pool, 7);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 7, 0, "render-pass end with active query rejected");

    // Reset inside render pass is rejected and leaves previous result intact.
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdResetQueryPool(ctx.cb, pool, 7, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 7, 0, "reset inside render pass rejected");

    // vkEndCommandBuffer rejects an unclosed query.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    EXPECT(vkEndCommandBuffer(ctx.cb) != VK_SUCCESS,
           "vkEndCommandBuffer rejects an active query");
    vkResetCommandBuffer(ctx.cb, 0);

    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    return true;
}

bool test_occlusion_1x(GfxContext& ctx) {
    Image color, depth;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_pass(ctx, 1, &color, &depth, &rp, &fb)) return false;
    VkPipeline pipe_depth = VK_NULL_HANDLE;
    VkPipeline pipe_nodepth = VK_NULL_HANDLE;
    VkPipeline pipe_discard = VK_NULL_HANDLE;
    bool ok = create_pipeline(ctx, rp, 1, "depth_tri.frag.spv", true, true,
                              VK_COMPARE_OP_LESS, &pipe_depth) &&
              create_pipeline(ctx, rp, 1, "depth_tri.frag.spv", false, false,
                              VK_COMPARE_OP_ALWAYS, &pipe_nodepth) &&
              create_pipeline(ctx, rp, 1, "occ_discard.frag.spv", false, false,
                              VK_COMPARE_OP_ALWAYS, &pipe_discard);
    VkQueryPool pool = VK_NULL_HANDLE;
    ok = ok && make_occlusion_pool(ctx, 8, &pool);
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    ok = ok && create_vertex_buffer(ctx, &vb, &vb_mem);
    if (!ok) return false;
    const uint32_t pixels = kW * kH;
    const uint32_t half = (kW / 2) * kH;

    // A: no depth test, single draw = 256; two draws between begin/end = 512.
    vkResetQueryPool(ctx.device, pool, 0, 8);
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_nodepth);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);   // fullNear
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);   // fullNear again
    vkCmdEndQuery(ctx.cb, pool, 0);
    vkCmdBeginQuery(ctx.cb, pool, 1, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);
    vkCmdEndQuery(ctx.cb, pool, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 0, 2ull * pixels, "multi-draw no-depth accumulation");
    expect_query(ctx, pool, 1, pixels, "single no-depth draw");

    // B: all pass then all fail with depth LESS.
    vkResetQueryPool(ctx.device, pool, 2, 2);
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_depth);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 2, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);  // fullNear: all pass, writes z=.25
    vkCmdEndQuery(ctx.cb, pool, 2);
    vkCmdBeginQuery(ctx.cb, pool, 3, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);  // fullFar: all fail LESS
    vkCmdEndQuery(ctx.cb, pool, 3);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 2, pixels, "all depth tests pass");
    expect_query(ctx, pool, 3, 0, "all depth tests fail");

    // C: partial occlusion with early-Z/Hi-Z; far full-screen after near left.
    vkResetQueryPool(ctx.device, pool, 4, 2);
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_depth);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 4, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 12, 0);  // leftNear: all pass
    vkCmdEndQuery(ctx.cb, pool, 4);
    vkCmdBeginQuery(ctx.cb, pool, 5, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);   // far full: right half passes
    vkCmdEndQuery(ctx.cb, pool, 5);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 4, half, "partial near-left pass count");
    expect_query(ctx, pool, 5, half, "partial far occlusion count (early-Z/Hi-Z)");

    // D: discard interaction; occ_discard keeps x >= 8.
    vkResetQueryPool(ctx.device, pool, 6, 1);
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_discard);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 6, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);
    vkCmdEndQuery(ctx.cb, pool, 6);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 6, (kW > 8 ? kW - 8 : 0) * kH,
                 "discarded fragments are not counted");

    // E: empty query range outside a render pass; resetting q0 (which holds
    // 512 from scenario A) before a new begin/end pair zeroes the prior
    // result.
    vkResetQueryPool(ctx.device, pool, 7, 1);
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, pool, 7, 0);
    vkCmdEndQuery(ctx.cb, pool, 7);
    vkCmdResetQueryPool(ctx.cb, pool, 0, 1);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdEndQuery(ctx.cb, pool, 0);
    if (!submit_cb(ctx)) return false;
    expect_query(ctx, pool, 7, 0, "empty query outside render pass");
    expect_query(ctx, pool, 0, 0,
                 "reset before re-begin zeroes previous query result");

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    vkDestroyPipeline(ctx.device, pipe_depth, nullptr);
    vkDestroyPipeline(ctx.device, pipe_nodepth, nullptr);
    vkDestroyPipeline(ctx.device, pipe_discard, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool test_occlusion_msaa(GfxContext& ctx, uint32_t samples) {
    Image color, depth;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_pass(ctx, samples, &color, &depth, &rp, &fb))
        return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_pipeline(ctx, rp, samples, "depth_tri.frag.spv", true, true,
                         VK_COMPARE_OP_LESS, &pipe))
        return false;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_occlusion_pool(ctx, 4, &pool)) return false;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    if (!create_vertex_buffer(ctx, &vb, &vb_mem)) return false;
    const uint64_t half_samples =
        static_cast<uint64_t>(kW / 2) * kH * samples;

    vkResetQueryPool(ctx.device, pool, 0, 2);
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb, 1.0f);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 12, 0);  // leftNear: all samples pass
    vkCmdEndQuery(ctx.cb, pool, 0);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);   // far: right half samples pass
    vkCmdEndQuery(ctx.cb, pool, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    char label[64];
    std::snprintf(label, sizeof label, "%ux MSAA near-left sample count",
                  samples);
    expect_query(ctx, pool, 0, half_samples, label);
    std::snprintf(label, sizeof label, "%ux MSAA partial sample count",
                  samples);
    expect_query(ctx, pool, 1, half_samples, label);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    return true;
}

bool create_no_attachment_pass(GfxContext& ctx, VkRenderPass* rp,
                               VkFramebuffer* fb) {
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 0;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, rp));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = *rp;
    fbi.attachmentCount = 0;
    fbi.pAttachments = nullptr;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, fb));
    return true;
}

// Vulkan CTS no_attachments_multisample semantics: a render pass with zero
// attachments still rasterizes at the bound pipeline's rasterizationSamples,
// so an occlusion query counts per-sample coverage (not one fragment pixel).
bool test_occlusion_no_attachments_msaa(GfxContext& ctx, uint32_t samples) {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_no_attachment_pass(ctx, &rp, &fb)) return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_pipeline(ctx, rp, samples, "depth_tri.frag.spv", false, false,
                         VK_COMPARE_OP_ALWAYS, &pipe, 0))
        return false;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_occlusion_pool(ctx, 2, &pool)) return false;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    if (!create_vertex_buffer(ctx, &vb, &vb_mem)) return false;

    vkResetQueryPool(ctx.device, pool, 0, 2);
    if (!begin_cb(ctx)) return false;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    // A 4x4 render area exercises coverage/sample counting without making
    // the RTL differential draw a full 16x16 no-attachment framebuffer.
    constexpr uint32_t kArea = 4;
    rbi.renderArea = {{0, 0}, {kArea, kArea}};
    rbi.clearValueCount = 0;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 12, 0);  // leftNear covers x = 0..8
    vkCmdEndQuery(ctx.cb, pool, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 6, 0);   // fullNear covers the area
    vkCmdEndQuery(ctx.cb, pool, 1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    char label[80];
    std::snprintf(label, sizeof label,
                  "%ux MSAA no-attachment clip sample count", samples);
    expect_query(ctx, pool, 0,
                 static_cast<uint64_t>(kArea) * kArea * samples, label);
    std::snprintf(label, sizeof label,
                  "%ux MSAA no-attachment full sample count", samples);
    expect_query(ctx, pool, 1,
                 static_cast<uint64_t>(kArea) * kArea * samples, label);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_occlusion: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("occlusion device: %s\n", props.deviceName);
    const bool only_no_attachments =
        argc > 1 && std::strcmp(argv[1], "--no-attachments") == 0;
    bool ok = true;
    if (only_no_attachments) {
        ok = ok && test_occlusion_no_attachments_msaa(ctx, 4);
        ok = ok && test_occlusion_no_attachments_msaa(ctx, 8);
    } else {
        ok = ok && test_validation(ctx);
        ok = ok && test_occlusion_1x(ctx);
        ok = ok && test_occlusion_msaa(ctx, 4);
        ok = ok && test_occlusion_msaa(ctx, 8);
        ok = ok && test_occlusion_no_attachments_msaa(ctx, 4);
        ok = ok && test_occlusion_no_attachments_msaa(ctx, 8);
    }

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_occlusion: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_occlusion: PASS\n");
    return 0;
}
