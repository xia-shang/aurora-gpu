// G6.9g bounded render-pass secondary command buffers (RefBackend + RTL).
//
// Implements the bounded increment for the existing single-subpass render-pass
// path:
//   * secondary command buffers allocate, begin with VkCommandBufferInheritance
//     Info (renderPass, subpass 0, optional matching framebuffer or null) and
//     record graphics-state binds plus draw commands for that render pass;
//   * a primary command buffer records vkCmdBeginRenderPass with
//     VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS and executes one or more
//     compatible secondaries with vkCmdExecuteCommands, including null
//     inherited framebuffers resolved to the active framebuffer at execution;
//   * inline and secondary draws produce byte-identical colour/depth output on
//     the same backend, including 4x MSAA resolve attachments, and the
//     RefBackend/RTL dumps are differential-checked by run_secondary_rtl.py;
//   * VK_EXT_conditional_rendering inheritance pNext (and duplicate rejection)
//     is validated for render-pass secondaries; active primary conditional
//     regions require conditionalRenderingEnable=VK_TRUE, and local secondary
//     conditional begin/end commands execute through the shared backend path;
//   * unsupported combinations (nested execution, direct queue submission,
//     mismatched render pass/framebuffer/subpass, inline draw under secondary
//     contents, execute under inline contents/outside a render pass/dynamic
//     rendering, active query context, bad conditional commands directly in a
//     secondary, copies/dispatches/barriers/timestamps/clears in render-pass
//     secondary buffers, multi-subpass and input attachments) fail loudly
//     without recording or mutating state.
#include <vulkan/vulkan.h>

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
constexpr size_t kColorBytes1x = static_cast<size_t>(kW) * kH * 4;
constexpr float kClearR = 0.125f;
constexpr float kClearG = 0.25f;
constexpr float kClearB = 0.375f;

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
        feat.inheritedQueries = VK_TRUE;
        VkPhysicalDeviceConditionalRenderingFeaturesEXT cond{};
        cond.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        cond.conditionalRendering = VK_TRUE;
        cond.inheritedConditionalRendering = VK_TRUE;
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        m7.maintenance7 = VK_TRUE;
        cond.pNext = &m7;
        const char* exts[] = {VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
                              VK_KHR_MAINTENANCE_7_EXTENSION_NAME};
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
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &cond;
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

    VkCommandBuffer allocate_secondary() {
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
};

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    return samples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
};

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
    if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
            VK_SUCCESS ||
        vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
            VK_SUCCESS)
        return false;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {
        format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                       : VK_IMAGE_ASPECT_COLOR_BIT,
        0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->samples = samples;
    return true;
}

bool read_image(GfxContext& ctx, const Image& img, std::vector<uint8_t>* out) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    const size_t bytes =
        static_cast<size_t>(kW) * kH * 4ull * img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

void seed_image(GfxContext& ctx, Image& img, uint8_t value) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    std::memset(mapped, value,
                static_cast<size_t>(kW) * kH * 4ull * img.samples);
    vkUnmapMemory(ctx.device, img.memory);
}

std::string g_outdir;

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kQuadVerts = 6;
const Vertex3 kFullFar[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};
const Vertex3 kLeftNear[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
    {{-1.0f, 1.0f, 0.25f}, {0.0f, 0.0f, 1.0f}},
};

struct VertexBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

bool create_vertex_buffer(GfxContext& ctx, VertexBuffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof(kFullFar) * 2;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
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
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    uint8_t* dst = static_cast<uint8_t*>(mapped);
    std::memcpy(dst, kFullFar, sizeof(kFullFar));
    std::memcpy(dst + sizeof(kFullFar), kLeftNear, sizeof(kLeftNear));
    vkUnmapMemory(ctx.device, out->memory);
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

bool create_framebuffer(GfxContext& ctx, VkRenderPass rp, Image& color,
                        Image& depth, Image* resolve, VkFramebuffer* fb);

bool create_render_pass(GfxContext& ctx, uint32_t samples,
                        bool with_resolve, Image* color, Image* depth,
                        Image* resolve, VkRenderPass* rp,
                        VkFramebuffer* fb) {
    if (!create_image(ctx, color, VK_FORMAT_R8G8B8A8_UNORM, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx, depth, VK_FORMAT_D32_SFLOAT, samples,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    if (with_resolve &&
        !create_image(ctx, resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    std::vector<VkAttachmentDescription> atts;
    VkAttachmentDescription ca{};
    ca.format = VK_FORMAT_R8G8B8A8_UNORM;
    ca.samples = sample_bits(samples);
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ca.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    atts.push_back(ca);
    VkAttachmentDescription da{};
    da.format = VK_FORMAT_D32_SFLOAT;
    da.samples = sample_bits(samples);
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    da.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    da.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    da.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atts.push_back(da);
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{
        2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    if (with_resolve) {
        VkAttachmentDescription ra{};
        ra.format = VK_FORMAT_R8G8B8A8_UNORM;
        ra.samples = VK_SAMPLE_COUNT_1_BIT;
        ra.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ra.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ra.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ra.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ra.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ra.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        atts.push_back(ra);
    }
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pResolveAttachments = with_resolve ? &rref : nullptr;
    sub.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = static_cast<uint32_t>(atts.size());
    rpi.pAttachments = atts.data();
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, rp));
    return create_framebuffer(ctx, *rp, *color, *depth,
                              with_resolve ? resolve : nullptr, fb);
}

bool create_framebuffer(GfxContext& ctx, VkRenderPass rp, Image& color,
                        Image& depth, Image* resolve, VkFramebuffer* fb) {
    std::vector<VkImageView> views{color.view, depth.view};
    if (resolve) views.push_back(resolve->view);
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = static_cast<uint32_t>(views.size());
    fbi.pAttachments = views.data();
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, fb));
    return true;
}

bool create_pipeline(GfxContext& ctx, VkRenderPass rp, uint32_t samples,
                     VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.frag.spv");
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
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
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
    gp.subpass = 0;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gp, nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    EXPECT(pr == VK_SUCCESS, "secondary pipeline created");
    return pr == VK_SUCCESS;
}

void begin_pass(GfxContext& ctx, VkRenderPass rp, VkFramebuffer fb,
                VkSubpassContents contents) {
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = kClearR;
    clears[0].color.float32[1] = kClearG;
    clears[0].color.float32[2] = kClearB;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, contents);
}

bool begin_primary(GfxContext& ctx) {
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_primary(GfxContext& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

void begin_secondary_valid(GfxContext& ctx, VkCommandBuffer sec,
                           VkRenderPass rp, VkFramebuffer fb) {
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih.renderPass = rp;
    ih.subpass = 0;
    ih.framebuffer = fb;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ih;
    vkBeginCommandBuffer(sec, &bi);
}

void record_sample_secondary(GfxContext& ctx, VkCommandBuffer sec,
                             VkRenderPass rp, VkFramebuffer fb,
                             VkPipeline pipe, VkBuffer vb, VkDeviceSize off) {
    begin_secondary_valid(ctx, sec, rp, fb);
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb, &off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
    vkEndCommandBuffer(sec);
}

bool render_inline(GfxContext& ctx, VkRenderPass rp, VkFramebuffer fb,
                   VkPipeline pipe, VkBuffer vb, bool include_left = true) {
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    if (include_left) {
        off = sizeof(kFullFar);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    }
    vkCmdEndRenderPass(ctx.cb);
    return submit_primary(ctx);
}

bool render_secondary_pair(GfxContext& ctx, VkRenderPass rp, VkFramebuffer fb,
                           VkPipeline pipe, VkBuffer vb, VkCommandBuffer sec1,
                           VkCommandBuffer sec2) {
    (void)pipe;
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    if (sec2) {
        VkCommandBuffer execs[2] = {sec1, sec2};
        vkCmdExecuteCommands(ctx.cb, 2, execs);
    } else {
        vkCmdExecuteCommands(ctx.cb, 1, &sec1);
    }
    vkCmdEndRenderPass(ctx.cb);
    return submit_primary(ctx);
}

bool check_scene_pixels(const std::vector<uint8_t>& color,
                        const std::vector<uint8_t>& resolve,
                        const std::vector<uint8_t>& depth,
                        uint32_t samples, const char* label,
                        bool far_only = false) {
    const std::vector<uint8_t>& out = samples >= 4 ? resolve : color;
    if (out.size() < kColorBytes1x) return false;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = out.data() + (y * kW + x) * 4;
            const bool left = !far_only && x < kW / 2;
            const uint8_t want_r = left ? 0 : 255;
            const uint8_t want_g = 0;
            const uint8_t want_b = left ? 255 : 0;
            if (p[0] != want_r || p[1] != want_g || p[2] != want_b ||
                p[3] != 255) {
                std::fprintf(stderr,
                             "FAIL: %s pixel (%u,%u) got %u,%u,%u,%u\n",
                             label, x, y, p[0], p[1], p[2], p[3]);
                ++g_failures;
                return false;
            }
        }
    }
    if (depth.empty()) return true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const bool left = !far_only && x < kW / 2;
            const float want = left ? 0.25f : 0.75f;
            for (uint32_t s = 0; s < samples; ++s) {
                const size_t off =
                    ((static_cast<size_t>(y) * kW + x) * samples + s) * 4;
                if (off + 4 > depth.size()) continue;
                float got = 0.0f;
                std::memcpy(&got, depth.data() + off, 4);
                if (std::fabs(got - want) > 1.0f / 16777215.0f) {
                    std::fprintf(stderr,
                                 "FAIL: %s depth (%u,%u) sample %u got %f "
                                 "want %f\n",
                                 label, x, y, s, got, want);
                    ++g_failures;
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_positive_and_dumps(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx, &vb)) return false;

    // ---- 1x colour + depth: inline baseline vs two secondaries ----
    Image color, depth;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 1, false, &color, &depth, nullptr, &rp, &fb))
        return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_pipeline(ctx, rp, 1, &pipe)) return false;
    if (!render_inline(ctx, rp, fb, pipe, vb.buffer)) return false;
    std::vector<uint8_t> color_inline, depth_inline;
    if (!read_image(ctx, color, &color_inline) ||
        !read_image(ctx, depth, &depth_inline))
        return false;
    write_dump("sec_1x_color_inline.bin", color_inline);
    write_dump("sec_1x_depth_inline.bin", depth_inline);

    VkCommandBuffer sec_far = ctx.allocate_secondary();
    VkCommandBuffer sec_near_null_fb = ctx.allocate_secondary();
    if (!sec_far || !sec_near_null_fb) return false;
    record_sample_secondary(ctx, sec_far, rp, fb, pipe, vb.buffer, 0);
    record_sample_secondary(ctx, sec_near_null_fb, rp, VK_NULL_HANDLE, pipe,
                            vb.buffer, sizeof(kFullFar));
    if (!render_secondary_pair(ctx, rp, fb, pipe, vb.buffer, sec_far,
                               sec_near_null_fb))
        return false;
    std::vector<uint8_t> color_sec, depth_sec;
    if (!read_image(ctx, color, &color_sec) ||
        !read_image(ctx, depth, &depth_sec))
        return false;
    write_dump("sec_1x_color_secondary.bin", color_sec);
    write_dump("sec_1x_depth_secondary.bin", depth_sec);
    EXPECT(color_inline == color_sec,
           "1x secondary colour matches inline render pass byte-for-byte");
    EXPECT(depth_inline == depth_sec,
           "1x secondary depth matches inline render pass byte-for-byte");
    if (!check_scene_pixels(color_sec, {}, depth_sec, 1,
                            "1x secondary scene"))
        return false;
    std::printf("secondary: 1x colour (%zu B) and depth (%zu B) inline == "
                "secondary\n",
                color_sec.size(), depth_sec.size());

    // ---- 4x MSAA + 1x resolve: inline baseline vs one null-fb secondary ----
    Image ms_color, ms_depth, ms_resolve;
    VkRenderPass ms_rp = VK_NULL_HANDLE;
    VkFramebuffer ms_fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 4, true, &ms_color, &ms_depth, &ms_resolve,
                            &ms_rp, &ms_fb))
        return false;
    VkPipeline ms_pipe = VK_NULL_HANDLE;
    if (!create_pipeline(ctx, ms_rp, 4, &ms_pipe)) return false;
    if (!render_inline(ctx, ms_rp, ms_fb, ms_pipe, vb.buffer, false))
        return false;
    std::vector<uint8_t> ms_color_inline, ms_depth_inline, ms_resolve_inline;
    if (!read_image(ctx, ms_color, &ms_color_inline) ||
        !read_image(ctx, ms_depth, &ms_depth_inline) ||
        !read_image(ctx, ms_resolve, &ms_resolve_inline))
        return false;
    write_dump("sec_msaa_color_inline.bin", ms_color_inline);
    write_dump("sec_msaa_depth_inline.bin", ms_depth_inline);
    write_dump("sec_msaa_resolve_inline.bin", ms_resolve_inline);

    VkCommandBuffer ms_far = ctx.allocate_secondary();
    if (!ms_far) return false;
    record_sample_secondary(ctx, ms_far, ms_rp, VK_NULL_HANDLE, ms_pipe,
                            vb.buffer, 0);
    if (!render_secondary_pair(ctx, ms_rp, ms_fb, ms_pipe, vb.buffer, ms_far,
                               VK_NULL_HANDLE))
        return false;
    std::vector<uint8_t> ms_color_sec, ms_depth_sec, ms_resolve_sec;
    if (!read_image(ctx, ms_color, &ms_color_sec) ||
        !read_image(ctx, ms_depth, &ms_depth_sec) ||
        !read_image(ctx, ms_resolve, &ms_resolve_sec))
        return false;
    write_dump("sec_msaa_color_secondary.bin", ms_color_sec);
    write_dump("sec_msaa_depth_secondary.bin", ms_depth_sec);
    write_dump("sec_msaa_resolve_secondary.bin", ms_resolve_sec);
    EXPECT(ms_color_inline == ms_color_sec,
           "4x MSAA secondary colour matches inline byte-for-byte");
    EXPECT(ms_depth_inline == ms_depth_sec,
           "4x MSAA secondary depth matches inline byte-for-byte");
    EXPECT(ms_resolve_inline == ms_resolve_sec,
           "4x MSAA secondary resolve matches inline byte-for-byte");
    if (!check_scene_pixels(ms_color_sec, ms_resolve_sec, ms_depth_sec, 4,
                            "4x secondary scene", true))
        return false;
    std::printf("secondary: 4x colour (%zu B), depth (%zu B), resolve (%zu B) "
                "inline == secondary\n",
                ms_color_sec.size(), ms_depth_sec.size(),
                ms_resolve_sec.size());

    // ---- VK_KHR_maintenance7 mixed inline and secondary records ----
    // Both ordering combinations must produce byte-identical output to the
    // fully-inline baseline without adding any dump files.
    {
        VkCommandBuffer mixed_near_fb = ctx.allocate_secondary();
        VkCommandBuffer mixed_far_null_fb = ctx.allocate_secondary();
        if (!mixed_near_fb || !mixed_far_null_fb) return false;
        record_sample_secondary(ctx, mixed_near_fb, rp, fb, pipe, vb.buffer,
                                sizeof(kFullFar));
        record_sample_secondary(ctx, mixed_far_null_fb, rp, VK_NULL_HANDLE,
                                pipe, vb.buffer, 0);

        // Inline far pass followed by an executed near secondary.
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, rp, fb,
                   VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdExecuteCommands(ctx.cb, 1, &mixed_near_fb);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> mixed_color_inline_first, mixed_depth_inline_first;
        if (!read_image(ctx, color, &mixed_color_inline_first) ||
            !read_image(ctx, depth, &mixed_depth_inline_first))
            return false;
        EXPECT(mixed_color_inline_first == color_inline &&
                   mixed_depth_inline_first == depth_inline,
               "maintenance7 legacy mixed inline-then-secondary matches inline "
               "baseline byte-for-byte");

        // Executed far secondary followed by an inline near draw.
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, rp, fb,
                   VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
        vkCmdExecuteCommands(ctx.cb, 1, &mixed_far_null_fb);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        off = sizeof(kFullFar);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> mixed_color_sec_first, mixed_depth_sec_first;
        if (!read_image(ctx, color, &mixed_color_sec_first) ||
            !read_image(ctx, depth, &mixed_depth_sec_first))
            return false;
        EXPECT(mixed_color_sec_first == color_inline &&
                   mixed_depth_sec_first == depth_inline,
               "maintenance7 legacy mixed secondary-then-inline matches inline "
               "baseline byte-for-byte");
    }

    // ---- validation matrix ----
    VkCommandBuffer sec = ctx.allocate_secondary();
    if (!sec) return false;
    Image color2, depth2;
    VkRenderPass rp2 = VK_NULL_HANDLE;
    VkFramebuffer fb2 = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, 4, false, &color2, &depth2, nullptr, &rp2,
                            &fb2))
        return false;
    VkPipeline pipe2 = VK_NULL_HANDLE;
    if (!create_pipeline(ctx, rp2, 4, &pipe2)) return false;
    VkFramebuffer fb_alt = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, color, depth, nullptr, &fb_alt))
        return false;

    auto inheritance_begin = [&](VkRenderPass irp, VkFramebuffer ifb,
                                 uint32_t subpass, VkBool32 occ_enable,
                                 VkQueryControlFlags qflags,
                                 VkQueryPipelineStatisticFlags pstats,
                                 const void* pnext) -> VkResult {
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = pnext;
        ih.renderPass = irp;
        ih.subpass = subpass;
        ih.framebuffer = ifb;
        ih.occlusionQueryEnable = occ_enable;
        ih.queryFlags = qflags;
        ih.pipelineStatistics = pstats;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(sec, &bi);
    };

    // Missing/inheritance validation failures leave the secondary not recording.
    {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        EXPECT(vkBeginCommandBuffer(sec, &bi) != VK_SUCCESS,
               "secondary begin without inheritance info rejected");
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "rejected secondary begin leaves buffer not recording");
        EXPECT(inheritance_begin(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, VK_FALSE, 0,
                                 0, nullptr) != VK_SUCCESS,
               "secondary inheritance with null render pass rejected");
        EXPECT(inheritance_begin(rp, fb, 1, VK_FALSE, 0, 0, nullptr) !=
                   VK_SUCCESS,
               "secondary inheritance subpass 1 rejected");
        EXPECT(inheritance_begin(rp, fb2, 0, VK_FALSE, 0, 0, nullptr) !=
                   VK_SUCCESS,
               "secondary inherited framebuffer mismatch rejected");
        EXPECT(inheritance_begin(rp, fb, 0, VK_TRUE, 0, 0, nullptr) ==
                   VK_SUCCESS,
               "secondary inheritance occlusion query enable accepted");
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "accepted secondary inheritance recording closes");
        EXPECT(inheritance_begin(rp, fb, 0, VK_FALSE, 1, 0, nullptr) !=
                   VK_SUCCESS,
               "secondary inheritance query flags rejected");
        EXPECT(inheritance_begin(rp, fb, 0, VK_FALSE, 0,
                                 VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                                 nullptr) != VK_SUCCESS,
               "secondary inheritance pipeline statistics rejected");
        VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_inh{};
        cond_inh.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
        cond_inh.conditionalRenderingEnable = VK_TRUE;
        EXPECT(inheritance_begin(rp, fb, 0, VK_FALSE, 0, 0, &cond_inh) ==
                   VK_SUCCESS,
               "conditional rendering inheritance pNext accepted");
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "accepted conditional inheritance recording closes");
        VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_dup{};
        cond_dup.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
        cond_dup.conditionalRenderingEnable = VK_FALSE;
        cond_inh.pNext = &cond_dup;
        EXPECT(inheritance_begin(rp, fb, 0, VK_FALSE, 0, 0, &cond_inh) !=
                   VK_SUCCESS,
               "duplicate conditional inheritance pNext rejected");
        cond_inh.pNext = nullptr;
        VkBaseInStructure bad_next{};
        bad_next.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        EXPECT(inheritance_begin(rp, fb, 0, VK_FALSE, 0, 0, &bad_next) !=
                   VK_SUCCESS,
               "secondary inheritance pNext chain rejected");
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "all rejected secondary begins leave buffer not recording");
    }

    // Inline draw under secondary contents is rejected and records nothing.
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off0 = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> unchanged;
    if (!read_image(ctx, color, &unchanged)) return false;
    // The render pass cleared to the clear colour; no inline draw was recorded.
    EXPECT(unchanged[0] == 32 || unchanged[0] == 31 || unchanged[0] == 33,
           "inline draw under secondary contents recorded no draw");
    if (!check_scene_pixels(color_inline, {}, depth_inline, 1,
                            "baseline recheck before validation"))
        return false;

    // Execute with INLINE contents rejected (no draws, output stays cleared).
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_far);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> cleared;
    if (!read_image(ctx, color, &cleared)) return false;
    EXPECT(cleared[0] <= 33 && cleared[2] >= 94,
           "execute under INLINE contents recorded no draw");

    // Execute outside a render pass rejected and seeds are untouched.
    seed_image(ctx, color, 0xAA);
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &sec_far);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> seeded;
    if (!read_image(ctx, color, &seeded)) return false;
    bool all_aa = true;
    for (uint8_t b : seeded)
        if (b != 0xAA) all_aa = false;
    EXPECT(all_aa, "execute outside render pass rejected without mutation");

    // Direct queue submission of a secondary is rejected.
    {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &sec_far;
        EXPECT(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS,
               "direct queue submission of secondary rejected");
    }

    // Nested execute, unsupported record commands and a pipeline created for
    // a different render pass are rejected in one secondary; its valid far
    // draw still executes and produces only the far red result.
    {
        VkCommandBuffer s = ctx.allocate_secondary();
        if (!s) return false;
        VkQueryPoolCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = 1;
        VkQueryPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &pool));
        VkRenderPassBeginInfo dummy_rbi{};
        dummy_rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        begin_secondary_valid(ctx, s, rp, fb);
        vkCmdExecuteCommands(s, 1, &sec_near_null_fb);
        vkCmdBeginRenderPass(s, &dummy_rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(s);
        vkCmdDispatch(s, 1, 1, 1);
        vkCmdPipelineBarrier(s, stage, stage, 0, 0, nullptr, 0, nullptr, 0,
                             nullptr);
        vkCmdClearColorImage(s, color.image, VK_IMAGE_LAYOUT_GENERAL,
                             nullptr, 0, nullptr);
        vkCmdWriteTimestamp(s, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
        vkCmdBeginQuery(s, pool, 0, 0);
        vkCmdEndQuery(s, pool, 0);
        vkCmdResetQueryPool(s, pool, 0, 1);
        vkCmdBeginConditionalRenderingEXT(s, nullptr);
        vkCmdEndConditionalRenderingEXT(s);
        vkCmdCopyBuffer(s, VK_NULL_HANDLE, VK_NULL_HANDLE, 0, nullptr);
        vkCmdFillBuffer(s, VK_NULL_HANDLE, 0, 0, 0);
        vkCmdUpdateBuffer(s, VK_NULL_HANDLE, 0, 0, nullptr);
        vkCmdResolveImage(s, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
                          VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, 0,
                          nullptr);
        vkCmdCopyImage(s, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
                       VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, 0, nullptr);
        vkCmdBlitImage(s, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
                       VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, 0, nullptr,
                       VK_FILTER_NEAREST);
        vkCmdBeginRendering(s, nullptr);
        vkCmdEndRendering(s);
        // Mismatched pipeline for the near-blue draw must be rejected; the
        // matching far-red draw then executes.
        vkCmdBindPipeline(s, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe2);
        VkDeviceSize off = sizeof(kFullFar);
        vkCmdBindVertexBuffers(s, 0, 1, &vb.buffer, &off);
        vkCmdDraw(s, kQuadVerts, 1, 0, 0);
        vkCmdBindPipeline(s, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        off = 0;
        vkCmdBindVertexBuffers(s, 0, 1, &vb.buffer, &off);
        vkCmdDraw(s, kQuadVerts, 1, 0, 0);
        vkEndCommandBuffer(s);
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        vkCmdExecuteCommands(ctx.cb, 1, &s);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> out;
        if (!read_image(ctx, color, &out)) return false;
        EXPECT(out[0] == 255 && out[1] == 0 && out[2] == 0,
               "nested/unsupported/mismatched-pipeline secondaries rejected, "
               "valid draw preserved");
    }

    // ExecuteCommands validation: mismatched render pass, mismatched
    // framebuffer, unended secondary, all-or-nothing list validation, null
    // pointer, active occlusion query context.
    {
        VkCommandBuffer bad_rp = ctx.allocate_secondary();
        VkCommandBuffer bad_fb = ctx.allocate_secondary();
        VkCommandBuffer unended = ctx.allocate_secondary();
        if (!bad_rp || !bad_fb || !unended) return false;
        record_sample_secondary(ctx, bad_rp, rp2, fb2, pipe2, vb.buffer,
                                sizeof(kFullFar));
        record_sample_secondary(ctx, bad_fb, rp, fb_alt, pipe, vb.buffer,
                                sizeof(kFullFar));
        begin_secondary_valid(ctx, unended, rp, fb);
        vkCmdBindPipeline(unended, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = sizeof(kFullFar);
        vkCmdBindVertexBuffers(unended, 0, 1, &vb.buffer, &off);
        vkCmdDraw(unended, kQuadVerts, 1, 0, 0);
        // Deliberately still recording.

        VkQueryPoolCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = 1;
        VkQueryPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &pool));
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        // An active occlusion query rejects ExecuteCommands without recording.
        vkCmdBeginQuery(ctx.cb, pool, 0, 0);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_near_null_fb);
        vkCmdEndQuery(ctx.cb, pool, 0);
        vkCmdExecuteCommands(ctx.cb, 1, &bad_rp);
        vkCmdExecuteCommands(ctx.cb, 1, &bad_fb);
        vkCmdExecuteCommands(ctx.cb, 1, &unended);
        vkCmdExecuteCommands(ctx.cb, 1, nullptr);
        // All-or-none list validation: first is valid, second invalid (primary).
        VkCommandBuffer mixed[2] = {sec_far, ctx.cb};
        vkCmdExecuteCommands(ctx.cb, 2, mixed);
        // Only the valid far secondary is accepted after the rejected calls.
        VkCommandBuffer good[1] = {sec_far};
        vkCmdExecuteCommands(ctx.cb, 1, good);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> out;
        if (!read_image(ctx, color, &out)) return false;
        // Only far red (not bad secondaries' near blue) is present.
        EXPECT(out[0] == 255 && out[1] == 0 && out[2] == 0,
               "invalid/query-active ExecuteCommands rejected without partial "
               "execution");
        vkEndCommandBuffer(unended);
    }

    // Execute under dynamic rendering is rejected.
    {
        if (!begin_primary(ctx)) return false;
        VkClearValue clear{};
        clear.color.float32[0] = kClearR;
        clear.color.float32[1] = kClearG;
        clear.color.float32[2] = kClearB;
        clear.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = color.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue = clear;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_far);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> out;
        if (!read_image(ctx, color, &out)) return false;
        EXPECT(out[0] <= 33 && out[2] >= 94,
               "execute under dynamic rendering rejected");
    }

    // More than sixty-four subpasses and invalid input-attachment layouts stay
    // loudly rejected (Vulkan allows one attachment index to be both an input
    // and colour attachment in the same subpass, but not an invalid input
    // layout).
    {
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts[1].format = VK_FORMAT_D32_SFLOAT;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{
            1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subs[9]{};
        for (auto& s : subs) {
            s.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            s.colorAttachmentCount = 1;
            s.pColorAttachments = &cref;
            s.pDepthStencilAttachment = &dref;
        }
        VkSubpassDescription subs65[65]{};
        for (auto& s : subs65) s = subs[0];
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 65;
        rpi.pSubpasses = subs65;
        VkRenderPass bad_rp_handle = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &bad_rp_handle) !=
                   VK_SUCCESS,
               "sixty-five-subpass render pass rejected");
        EXPECT(bad_rp_handle == VK_NULL_HANDLE,
               "rejected multi-subpass render pass returns no handle");
        VkAttachmentReference inref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription input_sub = subs[0];
        input_sub.inputAttachmentCount = 1;
        input_sub.pInputAttachments = &inref;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &input_sub;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &bad_rp_handle) !=
                   VK_SUCCESS,
               "render pass with invalid input-attachment layout rejected");
        EXPECT(bad_rp_handle == VK_NULL_HANDLE,
               "rejected input-attachment render pass returns no handle");
    }

    return true;
}

}  // namespace

int main() {
    const char* out = std::getenv("AURORA_VK_SECONDARY_OUT");
    if (out && out[0]) g_outdir = out;
    GfxContext ctx;
    if (!ctx.init()) return 1;
    if (!test_positive_and_dumps(ctx)) return 1;
    if (g_failures != 0) {
        std::fprintf(stderr, "test_secondary_commands: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_secondary_commands: PASS\n");
    return 0;
}
