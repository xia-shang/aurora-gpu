// G6.9c conditional rendering tests for the Aurora Vulkan subset.
//
// VK_EXT_conditional_rendering (32-bit predicate in a device buffer, nonzero
// runs / zero skips, optional inverted bit) on RefBackend and RTL SimBackend:
//   * predicate 0 skips a draw (image stays cleared, submission fence and
//     command-buffer completion still advance) and an occlusion query around
//     the skipped draw stays 0;
//   * predicate nonzero executes the draw and the occlusion query counts it;
//   * VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT flips both decisions;
//   * an occlusion-query result copied into the predicate buffer gates a later
//     draw end-to-end (nonzero query result runs, zero result skips);
//   * conditional dispatch on the compute path is supported (skipped output is
//     unchanged, enabled output matches the vecadd result);
//   * nested begin, end-without-begin, open condition at vkEndCommandBuffer,
//     render-pass/dynamic-rendering boundary crossing, bad offsets/ranges,
//     flags/sType/pNext and missing predicate-buffer usage are rejected
//     loudly;
//   * inheritedConditionalRendering is advertised and feature-without-
//     extension device creation is refused;
//   * render-pass, dynamic-rendering and non-rendering secondary command
//     buffers record local conditional regions and inherit an active primary
//     conditional predicate (run/skip/invert), execute in recorded order
//     through the same RefBackend/RTL CP path, and reject mismatched/nested/
//     boundary-crossing/destroyed/re-recorded cases loudly.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,         \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,          \
                         static_cast<int>(_r), __FILE__, __LINE__);          \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;
constexpr uint32_t kComputeElements = 64;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

// The RTL differential runner uses a bounded positive-only scenario subset of
// the same test binary (the host CTest row exercises the full negative matrix
// and prevalidation scenarios). Both RefBackend and SimBackend runs use the
// same mode so the differential dump sets remain identical.
bool conditional_light_mode() {
    const char* e = std::getenv("AURORA_VK_CONDITIONAL_LIGHT");
    return e && e[0] && e[0] != '0';
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "exactly one physical device");

        uint32_t ext_count = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr,
                                                      &ext_count, nullptr));
        std::vector<VkExtensionProperties> exts(ext_count);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(
            phys, nullptr, &ext_count, exts.data()));
        bool have_cond_ext = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME) == 0)
                have_cond_ext = true;
        EXPECT(have_cond_ext, "VK_EXT_conditional_rendering enumerated");

        VkPhysicalDeviceConditionalRenderingFeaturesEXT cond_query{};
        cond_query.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &cond_query;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(cond_query.conditionalRendering == VK_TRUE,
               "conditionalRendering feature advertised");
        EXPECT(cond_query.inheritedConditionalRendering == VK_TRUE,
               "inheritedConditionalRendering is advertised (Batch 14 P1)");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceConditionalRenderingFeaturesEXT cond_features{};
        cond_features.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        cond_features.conditionalRendering = VK_TRUE;
        cond_features.inheritedConditionalRendering = VK_TRUE;
        VkPhysicalDeviceFeatures core{};
        core.occlusionQueryPrecise = VK_TRUE;
        core.inheritedQueries = VK_TRUE;
        const char* exts_enabled[] = {
            VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &core;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts_enabled;
        dci.pNext = &cond_features;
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
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));
        return true;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &out->mapped));
    out->size = size;
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer& b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.memory);
    if (b.buffer) vkDestroyBuffer(ctx.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(ctx.device, b.memory, nullptr);
    b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool create_image(Ctx& ctx, Image* out) {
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
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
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

bool create_render_pass(Ctx& ctx, VkRenderPass* out) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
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
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool create_framebuffer(Ctx& ctx, VkRenderPass rp, const Image& img,
                        VkFramebuffer* out) {
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &img.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, out));
    return true;
}

struct Vertex {
    float pos[2];
    float color[3];
};

// Triangle covering a large portion of the 8x8 target.
const Vertex kVertices[3] = {
    {{-1.0f, -1.0f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}},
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
    VkResult r = vkCreateShaderModule(ctx.device, &si, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

bool create_graphics_pipeline(Ctx& ctx, VkRenderPass rp, VkPipeline* out,
                              bool dynamic_rendering = false) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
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
    VkVertexInputBindingDescription binding{
        0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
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
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    VkFormat dyn_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    pri.pColorAttachmentFormats = &dyn_fmt;
    pri.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    pri.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.pNext = dynamic_rendering ? &pri : nullptr;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = dynamic_rendering ? VK_NULL_HANDLE : rp;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                            nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateGraphicsPipelines -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

bool begin_cb(Ctx& ctx) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_cb(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VK_CHECK(vkResetFences(ctx.device, 1, &ctx.fence));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, ctx.fence));
    VK_CHECK(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE,
                             UINT64_MAX));
    EXPECT(vkGetFenceStatus(ctx.device, ctx.fence) == VK_SUCCESS,
           "submission fence signaled");
    return true;
}

void begin_pass(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                VkSubpassContents contents = VK_SUBPASS_CONTENTS_INLINE) {
    VkClearValue clear{};
    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.0f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 0.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, contents);
}

VkCommandBuffer alloc_secondary(Ctx& ctx) {
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx.device, &ai, &sec) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: allocate secondary command buffer\n");
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return sec;
}

bool make_occlusion_pool(Ctx& ctx, uint32_t count, VkQueryPool* pool) {
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qci.queryCount = count;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, pool));
    return true;
}

struct QueryResult {
    uint64_t value = 0;
    uint32_t available = 0;
    uint32_t pad = 0;
};

QueryResult read_query(Ctx& ctx, VkQueryPool pool, uint32_t index) {
    QueryResult r{};
    VkResult res = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, sizeof r, &r, sizeof r,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(res == (r.available ? VK_SUCCESS : VK_NOT_READY),
           "vkGetQueryPoolResults availability result matches spec");
    return r;
}

bool all_zero(const std::vector<uint8_t>& px) {
    for (uint8_t b : px)
        if (b != 0) return false;
    return true;
}

bool write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    const char* dir = std::getenv("AURORA_VK_CONDITIONAL_OUT");
    if (!dir || !dir[0]) return true;
    (void)mkdir(dir, 0775);
    const std::string path = std::string(dir) + "/" + name;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return false;
    }
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

bool render_scene(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                  VkPipeline pipeline, VkBuffer vb, Buffer& predicate,
                  VkDeviceSize pred_offset, bool inverted, VkQueryPool qpool,
                  uint32_t qindex, bool use_query, int pre_copy_query,
                  Image& img, Buffer& readback,
                  std::vector<uint8_t>* pixels, uint64_t* query_value) {
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &zero);
    if (pre_copy_query >= 0) {
        // Copy a previous occlusion-query result into the predicate buffer at
        // execution time (64-bit result, low dword is the passed count).
        vkCmdCopyQueryPoolResults(ctx.cb, qpool,
                                  static_cast<uint32_t>(pre_copy_query), 1,
                                  predicate.buffer, 0, 8,
                                  VK_QUERY_RESULT_64_BIT);
    }
    if (use_query)
        vkCmdBeginQuery(ctx.cb, qpool, qindex, 0);
    VkConditionalRenderingBeginInfoEXT bi{};
    bi.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
    bi.buffer = predicate.buffer;
    bi.offset = pred_offset;
    bi.flags = inverted ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bi);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    if (use_query) vkCmdEndQuery(ctx.cb, qpool, qindex);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &region);
    if (!submit_cb(ctx)) return false;
    pixels->assign(static_cast<const uint8_t*>(readback.mapped),
                   static_cast<const uint8_t*>(readback.mapped) +
                       kImageBytes);
    if (query_value) {
        QueryResult r = read_query(ctx, qpool, qindex);
        if (r.available != 1) {
            std::fprintf(stderr, "FAIL: query %u not available\n", qindex);
            ++g_failures;
        }
        *query_value = r.value;
    }
    return true;
}

bool test_secondary_graphics(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                             VkPipeline pipeline, VkBuffer vb, Buffer& pred,
                             Buffer& readback, VkQueryPool qpool, Image& img,
                             const std::vector<uint8_t>& exec_px,
                             const std::vector<uint8_t>& zero_px) {
    const bool light = conditional_light_mode();
    auto set_pred = [&](uint32_t word, VkDeviceSize off = 0) {
        std::memcpy(static_cast<uint8_t*>(pred.mapped) + off, &word, 4);
    };
    VkPipeline dyn_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, VK_NULL_HANDLE, &dyn_pipe, true))
        return false;

    auto record_rp = [&](VkCommandBuffer sec, bool inherit_cond,
                         bool include_cond, bool local_cond, VkDeviceSize off,
                         bool inverted) -> bool {
        VkCommandBufferInheritanceConditionalRenderingInfoEXT ci{};
        ci.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
        ci.conditionalRenderingEnable =
            inherit_cond ? VK_TRUE : VK_FALSE;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = include_cond ? &ci : nullptr;
        ih.renderPass = rp;
        ih.subpass = 0;
        ih.framebuffer = fb;
        ih.occlusionQueryEnable = VK_TRUE;
        ih.queryFlags = 0;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        VkResult br = vkBeginCommandBuffer(sec, &bi);
        EXPECT(br == VK_SUCCESS, "secondary render-pass conditional begin");
        if (br != VK_SUCCESS) return false;
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(sec, 0, 1, &vb, &zero);
        if (local_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = off;
            cbi.flags = inverted
                            ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                            : 0;
            vkCmdBeginConditionalRenderingEXT(sec, &cbi);
            vkCmdDraw(sec, 3, 1, 0, 0);
            vkCmdEndConditionalRenderingEXT(sec);
        } else {
            vkCmdDraw(sec, 3, 1, 0, 0);
        }
        VkResult er = vkEndCommandBuffer(sec);
        EXPECT(er == VK_SUCCESS,
               "secondary render-pass conditional recording ends");
        return er == VK_SUCCESS;
    };

    auto readback_pixels = [&](std::vector<uint8_t>* px) {
        px->assign(static_cast<const uint8_t*>(readback.mapped),
                   static_cast<const uint8_t*>(readback.mapped) +
                       kImageBytes);
    };

    auto run_rp = [&](VkCommandBuffer sec, bool primary_cond,
                      VkDeviceSize off, bool inv, bool use_query,
                      uint32_t qi, std::vector<uint8_t>* px,
                      uint64_t* qv) -> bool {
        if (!begin_cb(ctx)) return false;
        begin_pass(ctx, rp, fb,
                   VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        if (use_query) vkCmdBeginQuery(ctx.cb, qpool, qi, 0);
        if (primary_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = off;
            cbi.flags = inv ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        }
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        if (use_query) vkCmdEndQuery(ctx.cb, qpool, qi);
        vkCmdEndRenderPass(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &region);
        if (!submit_cb(ctx)) return false;
        if (px) readback_pixels(px);
        if (qv && use_query) {
            QueryResult r = read_query(ctx, qpool, qi);
            if (r.available != 1) {
                std::fprintf(stderr, "FAIL: secondary query %u unavailable\n",
                             qi);
                ++g_failures;
            }
            *qv = r.value;
        }
        return true;
    };

    VkCommandBuffer sec_local = alloc_secondary(ctx);
    VkCommandBuffer sec_local_inv = alloc_secondary(ctx);
    VkCommandBuffer sec_inherit = alloc_secondary(ctx);
    VkCommandBuffer sec_noinherit = alloc_secondary(ctx);
    VkCommandBuffer sec_nested = alloc_secondary(ctx);
    if (!sec_local || !sec_local_inv || !sec_inherit || !sec_noinherit ||
        !sec_nested)
        return false;
    if (!record_rp(sec_local, true, true, true, 0, false) ||
        (!light && !record_rp(sec_local_inv, true, true, true, 0, true)) ||
        !record_rp(sec_inherit, true, true, false, 0, false) ||
        !record_rp(sec_noinherit, false, true, false, 0, false) ||
        !record_rp(sec_nested, true, true, true, 0, false))
        return false;

    std::vector<uint8_t> local_skip_px, local_run_px, inv_skip_px,
        inherit_skip_px, inherit_run_px, inherit_inv_px, inherit_idle_px;
    uint64_t q0 = 123, q1 = 0, q2 = 0, q3 = 123;

    // A secondary-local conditional region executes with its own predicate
    // and still inherits an active primary occlusion query.
    set_pred(0, 0);
    if (!run_rp(sec_local, false, 0, false, !light, 4, &local_skip_px, &q0))
        return false;
    EXPECT(all_zero(local_skip_px),
           "secondary local predicate 0 skips the draw");
    if (!light)
        EXPECT(q0 == 0,
               "skipped secondary draw contributes nothing to inherited query");
    set_pred(1, 0);
    if (!run_rp(sec_local, false, 0, false, true, 5, &local_run_px, &q1))
        return false;
    EXPECT(local_run_px == exec_px,
           "secondary local predicate 1 matches the inline executed image");
    EXPECT(q1 > 0, "inherited query counts the executed secondary draw");
    if (!light) {
        set_pred(1, 0);
        if (!run_rp(sec_local_inv, false, 0, false, false, 0, &inv_skip_px,
                    nullptr))
            return false;
        EXPECT(all_zero(inv_skip_px),
               "secondary local inverted predicate 1 skips the draw");
    }

    // Inherited primary conditional predicate gates secondary draws when
    // conditionalRenderingEnable=VK_TRUE; run/skip/invert and the query
    // count follow the active primary region.
    set_pred(1, 0);
    if (!run_rp(sec_inherit, true, 0, false, !light, 6, &inherit_run_px, &q2))
        return false;
    EXPECT(inherit_run_px == exec_px,
           "inherited primary predicate 1 runs the secondary draw");
    if (!light)
        EXPECT(q2 > 0, "inherited query counts the executed inherited draw");
    set_pred(0, 0);
    if (!run_rp(sec_inherit, true, 0, false, true, 7, &inherit_skip_px, &q3))
        return false;
    EXPECT(all_zero(inherit_skip_px),
           "inherited primary predicate 0 skips the secondary draw");
    EXPECT(q3 == 0,
           "skipped inherited secondary draw contributes nothing to query");
    set_pred(0, 0);
    if (!run_rp(sec_inherit, true, 0, true, false, 0, &inherit_inv_px,
                nullptr))
        return false;
    EXPECT(inherit_inv_px == exec_px,
           "inherited primary inverted predicate 0 runs the secondary draw");
    // conditionalRenderingEnable=VK_TRUE permits execution outside an active
    // primary conditional region too.
    if (!light) {
        set_pred(0, 0);
        if (!run_rp(sec_inherit, false, 0, false, false, 0, &inherit_idle_px,
                    nullptr))
            return false;
        EXPECT(inherit_idle_px == exec_px,
               "conditional-enabled secondary executes outside active primary "
               "conditional rendering");
    }

    // Negative: primary active conditional rejects a secondary with
    // conditionalRenderingEnable=VK_FALSE and rejects a nested local
    // conditional region with no draw recorded or image mutation.
    auto rejected_execute = [&](VkCommandBuffer sec, VkDeviceSize off,
                                bool primary_cond) -> bool {
        set_pred(1, 0);
        if (!begin_cb(ctx)) return false;
        begin_pass(ctx, rp, fb,
                   VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        if (primary_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = off;
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        }
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRenderPass(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &region);
        if (!submit_cb(ctx)) return false;
        std::vector<uint8_t> px;
        readback_pixels(&px);
        return all_zero(px);
    };
    if (!light) {
        EXPECT(rejected_execute(sec_noinherit, 0, true),
               "conditional-disabled secondary rejected under active primary");
        EXPECT(rejected_execute(sec_nested, 0, true),
               "nested secondary-local conditional rejected under active "
               "primary");
    }

    // Secondary-local boundary/recording negatives leave the buffer not
    // recording and do not corrupt later valid recordings.
    {
        VkCommandBuffer bad = alloc_secondary(ctx);
        if (!bad) return false;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = rp;
        ih.subpass = 0;
        ih.framebuffer = fb;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        VK_CHECK(vkBeginCommandBuffer(bad, &bi));
        VkConditionalRenderingBeginInfoEXT cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        cbi.buffer = pred.buffer;
        vkCmdBeginConditionalRenderingEXT(bad, &cbi);
        EXPECT(vkEndCommandBuffer(bad) != VK_SUCCESS,
               "secondary cannot end with open conditional region");
        vkResetCommandBuffer(bad, 0);
        VK_CHECK(vkBeginCommandBuffer(bad, &bi));
        vkCmdEndConditionalRenderingEXT(bad);
        EXPECT(vkEndCommandBuffer(bad) == VK_SUCCESS,
               "secondary end-without-begin rejected without corrupting "
               "recording");
        vkResetCommandBuffer(bad, 0);
        VK_CHECK(vkBeginCommandBuffer(bad, &bi));
        vkCmdBeginConditionalRenderingEXT(bad, &cbi);
        vkCmdBeginConditionalRenderingEXT(bad, &cbi);
        vkCmdEndConditionalRenderingEXT(bad);
        EXPECT(vkEndCommandBuffer(bad) == VK_SUCCESS,
               "secondary nested begin rejected; outer pairing preserved");
        vkResetCommandBuffer(bad, 0);
    }

    // ---- dynamic-rendering secondary conditional ----
    auto record_dyn = [&](VkCommandBuffer sec, bool inherit_cond,
                          bool include_cond, bool local_cond,
                          VkDeviceSize off, bool inverted) -> bool {
        VkCommandBufferInheritanceConditionalRenderingInfoEXT ci{};
        ci.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
        ci.conditionalRenderingEnable =
            inherit_cond ? VK_TRUE : VK_FALSE;
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkCommandBufferInheritanceRenderingInfo iri{};
        iri.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        iri.pNext = include_cond ? &ci : nullptr;
        iri.colorAttachmentCount = 1;
        iri.pColorAttachmentFormats = &fmt;
        iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = &iri;
        ih.renderPass = VK_NULL_HANDLE;
        ih.subpass = 0;
        ih.framebuffer = VK_NULL_HANDLE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        VkResult br = vkBeginCommandBuffer(sec, &bi);
        EXPECT(br == VK_SUCCESS,
               "dynamic secondary conditional inheritance begin accepted");
        if (br != VK_SUCCESS) return false;
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(sec, 0, 1, &vb, &zero);
        if (local_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = off;
            cbi.flags = inverted
                            ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                            : 0;
            vkCmdBeginConditionalRenderingEXT(sec, &cbi);
            vkCmdDraw(sec, 3, 1, 0, 0);
            vkCmdEndConditionalRenderingEXT(sec);
        } else {
            vkCmdDraw(sec, 3, 1, 0, 0);
        }
        VkResult er = vkEndCommandBuffer(sec);
        EXPECT(er == VK_SUCCESS,
               "dynamic secondary conditional recording ends");
        return er == VK_SUCCESS;
    };

    auto run_dyn = [&](VkCommandBuffer sec, bool primary_cond,
                       VkDeviceSize off, bool inv,
                       std::vector<uint8_t>* px) -> bool {
        if (!begin_cb(ctx)) return false;
        VkClearValue clear{};
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = img.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue = clear;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        if (primary_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = off;
            cbi.flags = inv ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        }
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &region);
        if (!submit_cb(ctx)) return false;
        if (px) readback_pixels(px);
        return true;
    };

    VkCommandBuffer dyn_local = alloc_secondary(ctx);
    VkCommandBuffer dyn_inherit = alloc_secondary(ctx);
    VkCommandBuffer dyn_noinherit = alloc_secondary(ctx);
    VkCommandBuffer dyn_nested = alloc_secondary(ctx);
    if (!dyn_local || !dyn_inherit || !dyn_noinherit || !dyn_nested)
        return false;
    if (!record_dyn(dyn_local, true, true, true, 0, false) ||
        !record_dyn(dyn_inherit, true, true, false, 0, false) ||
        !record_dyn(dyn_noinherit, false, true, false, 0, false) ||
        !record_dyn(dyn_nested, true, true, true, 0, false))
        return false;
    std::vector<uint8_t> dyn_local_skip_px, dyn_local_run_px,
        dyn_inherit_skip_px, dyn_inherit_run_px;
    set_pred(0, 0);
    if (!run_dyn(dyn_local, false, 0, false, &dyn_local_skip_px))
        return false;
    EXPECT(all_zero(dyn_local_skip_px),
           "dynamic secondary local predicate 0 skips the draw");
    set_pred(1, 0);
    if (!run_dyn(dyn_local, false, 0, false, &dyn_local_run_px))
        return false;
    EXPECT(dyn_local_run_px == exec_px,
           "dynamic secondary local predicate 1 matches the inline image");
    set_pred(0, 0);
    if (!run_dyn(dyn_inherit, true, 0, false, &dyn_inherit_skip_px))
        return false;
    EXPECT(all_zero(dyn_inherit_skip_px),
           "dynamic inherited primary predicate 0 skips the draw");
    set_pred(1, 0);
    if (!run_dyn(dyn_inherit, true, 0, false, &dyn_inherit_run_px))
        return false;
    EXPECT(dyn_inherit_run_px == exec_px,
           "dynamic inherited primary predicate 1 runs the draw");

    // Dynamic negative: mismatched conditionalRenderingEnable and nested
    // secondary-local conditional are rejected under active primary region.
    auto dyn_rejected = [&](VkCommandBuffer sec) -> bool {
        set_pred(1, 0);
        if (!begin_cb(ctx)) return false;
        VkClearValue clear{};
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = img.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue = clear;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        VkConditionalRenderingBeginInfoEXT cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        cbi.buffer = pred.buffer;
        vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &region);
        if (!submit_cb(ctx)) return false;
        std::vector<uint8_t> px;
        readback_pixels(&px);
        return all_zero(px);
    };
    if (!light) {
        EXPECT(dyn_rejected(dyn_noinherit),
               "dynamic conditional-disabled secondary rejected under active "
               "primary");
        EXPECT(dyn_rejected(dyn_nested),
               "dynamic nested secondary conditional rejected under active "
               "primary");
    }

    bool ok = true;
    ok = ok && write_dump("sec_rp_local_run.bin", local_run_px);
    ok = ok && write_dump("sec_rp_local_skip.bin", local_skip_px);
    ok = ok && write_dump("sec_rp_inherit_run.bin", inherit_run_px);
    ok = ok && write_dump("sec_rp_inherit_skip.bin", inherit_skip_px);
    ok = ok && write_dump("sec_dyn_local_run.bin", dyn_local_run_px);
    ok = ok && write_dump("sec_dyn_local_skip.bin", dyn_local_skip_px);
    ok = ok && write_dump("sec_dyn_inherit_run.bin", dyn_inherit_run_px);
    ok = ok && write_dump("sec_dyn_inherit_skip.bin", dyn_inherit_skip_px);
    (void)zero_px;
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    return ok;
}

bool test_device_rejections(Ctx& ctx) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceConditionalRenderingFeaturesEXT cond{};
    cond.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
    cond.conditionalRendering = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pNext = &cond;
    VkDevice dev = VK_NULL_HANDLE;
    EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "conditionalRendering without the extension is refused");
    const char* exts[] = {VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME};
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    cond.conditionalRendering = VK_FALSE;
    cond.inheritedConditionalRendering = VK_TRUE;
    EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev) ==
               VK_SUCCESS,
           "inheritedConditionalRendering accepted with the extension");
    if (dev) {
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
    }
    const char* no_exts[] = {nullptr};
    dci.enabledExtensionCount = 0;
    dci.ppEnabledExtensionNames = no_exts;
    EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "inheritedConditionalRendering without the extension is refused");
    cond.inheritedConditionalRendering = VK_FALSE;
    return true;
}

bool test_validation(Ctx& ctx) {
    if (!test_device_rejections(ctx)) return false;
    Buffer pred{};
    if (!make_buffer(ctx, 16,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                     &pred))
        return false;
    std::memset(pred.mapped, 0, 16);
    VkRenderPass rp = VK_NULL_HANDLE;
    Image img{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp) || !create_image(ctx, &img) ||
        !create_framebuffer(ctx, rp, img, &fb))
        return false;

    VkConditionalRenderingBeginInfoEXT good{};
    good.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
    good.buffer = pred.buffer;
    good.offset = 0;
    good.flags = 0;

    // End without begin is rejected and leaves recording healthy.
    if (!begin_cb(ctx)) return false;
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "end-without-begin rejected without corrupting the recording");
    vkResetCommandBuffer(ctx.cb, 0);

    // Nested begin is rejected; the outer begin still needs one end and an
    // extra end is rejected.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    VkConditionalRenderingBeginInfoEXT second = good;
    second.flags = VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &second);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "nested begin rejected; outer pairing preserved");
    vkResetCommandBuffer(ctx.cb, 0);

    // Active conditional at vkEndCommandBuffer is rejected.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    EXPECT(vkEndCommandBuffer(ctx.cb) != VK_SUCCESS,
           "vkEndCommandBuffer rejects an active conditional rendering");
    vkResetCommandBuffer(ctx.cb, 0);

    // Bad begin parameters are rejected recording-time no-ops.
    if (!begin_cb(ctx)) return false;
    VkConditionalRenderingBeginInfoEXT bad = good;
    bad.offset = 2;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    bad = good;
    bad.offset = 14;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    bad = good;
    bad.offset = 16;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    bad = good;
    bad.flags = static_cast<VkConditionalRenderingFlagsEXT>(0x2);
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    bad = good;
    bad.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    bad = good;
    bad.buffer = VK_NULL_HANDLE;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    vkCmdBeginConditionalRenderingEXT(ctx.cb, nullptr);
    bad = good;
    VkBaseInStructure bad_pnext{};
    bad_pnext.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bad.pNext = &bad_pnext;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    Buffer no_usage{};
    if (!make_buffer(ctx, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &no_usage))
        return false;
    bad = good;
    bad.buffer = no_usage.buffer;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &bad);
    destroy_buffer(ctx, no_usage);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "invalid begin parameters/pNext/buffer usage are all rejected");
    vkResetCommandBuffer(ctx.cb, 0);

    // Begin outside a render pass -> begin render pass rejected; ending the
    // condition lets the pass begin normally.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    begin_pass(ctx, rp, fb);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    begin_pass(ctx, rp, fb);
    vkCmdEndRenderPass(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "conditional rendering cannot span render-pass begin");
    vkResetCommandBuffer(ctx.cb, 0);

    // Begin inside a render pass -> vkCmdEndRenderPass rejected until the
    // condition ends.
    if (!begin_cb(ctx)) return false;
    begin_pass(ctx, rp, fb);
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    vkCmdEndRenderPass(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "conditional rendering cannot span render-pass end");
    vkResetCommandBuffer(ctx.cb, 0);

    // Dynamic-rendering boundaries enforce the same rule.
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = img.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    if (!begin_cb(ctx)) return false;
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdEndRendering(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "conditional rendering cannot span dynamic-rendering begin");
    vkResetCommandBuffer(ctx.cb, 0);
    if (!begin_cb(ctx)) return false;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBeginConditionalRenderingEXT(ctx.cb, &good);
    vkCmdEndRendering(ctx.cb);
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    vkCmdEndRendering(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "conditional rendering cannot span dynamic-rendering end");
    vkResetCommandBuffer(ctx.cb, 0);

    // vkCmdCopyQueryPoolResults record validation.
    VkQueryPool qp = VK_NULL_HANDLE;
    if (!make_occlusion_pool(ctx, 2, &qp)) return false;
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, qp, 0, 1, pred.buffer, 2, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdCopyQueryPoolResults(ctx.cb, qp, 0, 3, pred.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdCopyQueryPoolResults(ctx.cb, qp, 0, 1, pred.buffer, 12, 8,
                              VK_QUERY_RESULT_64_BIT);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "bad vkCmdCopyQueryPoolResults ranges/alignments rejected");
    vkResetCommandBuffer(ctx.cb, 0);

    vkDestroyQueryPool(ctx.device, qp, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &img);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_buffer(ctx, pred);
    return true;
}

bool test_graphics(Ctx& ctx) {
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipeline)) return false;
    Image img{};
    if (!create_image(ctx, &img)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;
    Buffer vb{}, pred{}, readback{};
    if (!make_buffer(ctx, sizeof kVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     &vb) ||
        !make_buffer(ctx, 16,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                     &pred) ||
        !make_buffer(ctx, kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &readback))
        return false;
    std::memcpy(vb.mapped, kVertices, sizeof kVertices);
    VkQueryPool qpool = VK_NULL_HANDLE;
    if (!make_occlusion_pool(ctx, 8, &qpool)) return false;

    auto set_pred = [&](uint32_t word, VkDeviceSize off = 0) {
        std::memcpy(static_cast<uint8_t*>(pred.mapped) + off, &word, 4);
    };
    auto cond_draw = [&](VkDeviceSize off, bool inverted, VkQueryPool qp,
                         uint32_t qi, bool use_query, int pre_copy,
                         std::vector<uint8_t>* px, uint64_t* qv) {
        return render_scene(ctx, rp, fb, pipeline, vb.buffer, pred, off,
                            inverted, qp, qi, use_query, pre_copy, img,
                            readback, px, qv);
    };

    std::vector<uint8_t> zero_px, exec_px, inv_exec_px, inv_skip_px,
        query_exec_px, query_skip_px;
    uint64_t q0 = 123, q1 = 0;

    // A: predicate 0 skips the draw and keeps the occlusion query at 0.
    set_pred(0, 0);
    if (!cond_draw(0, false, qpool, 0, true, -1, &zero_px, &q0))
        return false;
    EXPECT(all_zero(zero_px), "predicate 0 leaves the image cleared");
    EXPECT(q0 == 0, "skipped draw contributes nothing to the occlusion query");
    std::printf("conditional: predicate0 skip query=%llu\n",
                static_cast<unsigned long long>(q0));

    // B: predicate nonzero executes the draw; the query counts it.
    set_pred(1, 0);
    if (!cond_draw(0, false, qpool, 1, true, -1, &exec_px, &q1))
        return false;
    EXPECT(!all_zero(exec_px), "predicate nonzero renders pixels");
    EXPECT(q1 > 0, "executed draw increments the occlusion query");
    std::printf("conditional: predicate1 run query=%llu\n",
                static_cast<unsigned long long>(q1));

    // C: inverted predicate 0 executes; image equals the direct execution.
    set_pred(0, 0);
    if (!cond_draw(0, true, qpool, 2, false, -1, &inv_exec_px, nullptr))
        return false;
    EXPECT(inv_exec_px == exec_px,
           "inverted predicate 0 matches the executed image");

    // D: inverted predicate 1 skips.
    set_pred(1, 0);
    if (!cond_draw(0, true, qpool, 2, false, -1, &inv_skip_px, nullptr))
        return false;
    EXPECT(all_zero(inv_skip_px), "inverted predicate 1 leaves image clear");

    // E: copy a nonzero occlusion-query result into the predicate buffer in
    // the same command buffer; the conditional draw must run.
    std::memset(pred.mapped, 0, 16);
    if (!cond_draw(0, false, qpool, 1, false, 1, &query_exec_px, nullptr))
        return false;
    EXPECT(query_exec_px == exec_px,
           "occlusion-query nonzero result gates the draw on");
    std::printf("conditional: query-result nonzero gate image matches\n");

    // F: overwrite the predicate word (which was 1) with the zero query result
    // via vkCmdCopyQueryPoolResults; the draw must now be skipped.
    set_pred(1, 0);
    if (!cond_draw(0, false, qpool, 0, false, 0, &query_skip_px, nullptr))
        return false;
    EXPECT(all_zero(query_skip_px),
           "occlusion-query zero result gates the draw off");
    std::printf("conditional: query-result zero gate image cleared\n");

    bool ok = true;
    ok = ok && write_dump("executed.bin", exec_px);
    ok = ok && write_dump("skipped.bin", zero_px);
    ok = ok && write_dump("inverted_skip.bin", inv_skip_px);
    ok = ok && write_dump("query_exec.bin", query_exec_px);
    ok = ok && write_dump("query_skip.bin", query_skip_px);
    ok = ok && test_secondary_graphics(ctx, rp, fb, pipeline, vb.buffer, pred,
                                       readback, qpool, img, exec_px, zero_px);

    vkDestroyQueryPool(ctx.device, qpool, nullptr);
    destroy_buffer(ctx, readback);
    destroy_buffer(ctx, pred);
    destroy_buffer(ctx, vb);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &img);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

struct Compute {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

bool create_compute(Ctx& ctx, Compute* c) {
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
                                         &c->set_layout));
    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c->set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pc;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &c->layout));
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 3;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &c->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = c->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &c->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &c->set));
    std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/vecadd.spv");
    if (spv.empty()) return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = c->layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &c->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

void destroy_compute(Ctx& ctx, Compute* c) {
    if (c->pipeline) vkDestroyPipeline(ctx.device, c->pipeline, nullptr);
    if (c->pool) vkDestroyDescriptorPool(ctx.device, c->pool, nullptr);
    if (c->layout) vkDestroyPipelineLayout(ctx.device, c->layout, nullptr);
    if (c->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, c->set_layout, nullptr);
    *c = Compute{};
}

bool test_secondary_compute_conditional(Ctx& ctx) {
    Compute c{};
    if (!create_compute(ctx, &c)) {
        destroy_compute(ctx, &c);
        return false;
    }
    Buffer a{}, b{}, out{}, pred{};
    const size_t bytes = kComputeElements * sizeof(float);
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &a) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) ||
        !make_buffer(ctx, bytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     &out) ||
        !make_buffer(ctx, 16,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                     &pred)) {
        destroy_compute(ctx, &c);
        return false;
    }
    auto* fa = static_cast<float*>(a.mapped);
    auto* fb = static_cast<float*>(b.mapped);
    for (uint32_t i = 0; i < kComputeElements; ++i) {
        fa[i] = static_cast<float>(i);
        fb[i] = 1.0f;
    }
    std::memset(out.mapped, 0, bytes);
    VkDescriptorBufferInfo info[3] = {
        {a.buffer, 0, VK_WHOLE_SIZE},
        {b.buffer, 0, VK_WHOLE_SIZE},
        {out.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = c.set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
    const uint32_t pc[2] = {kComputeElements, 0x40000000u};
    const VkDeviceSize kPredOffset = 4;
    VkEvent event = VK_NULL_HANDLE;
    VkEventCreateInfo eci{};
    eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    VK_CHECK(vkCreateEvent(ctx.device, &eci, nullptr, &event));

    auto record_nonrender = [&](VkCommandBuffer sec, bool inherit_cond,
                                bool include_cond, bool local_cond,
                                bool inverted) -> bool {
        VkCommandBufferInheritanceConditionalRenderingInfoEXT ci{};
        ci.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
        ci.conditionalRenderingEnable =
            inherit_cond ? VK_TRUE : VK_FALSE;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = include_cond ? &ci : nullptr;
        ih.renderPass = VK_NULL_HANDLE;
        ih.subpass = 0;
        ih.framebuffer = VK_NULL_HANDLE;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.pInheritanceInfo = &ih;
        VkResult br = vkBeginCommandBuffer(sec, &bi);
        EXPECT(br == VK_SUCCESS,
               "non-rendering secondary conditional inheritance begin");
        if (br != VK_SUCCESS) return false;
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline);
        vkCmdBindDescriptorSets(sec, VK_PIPELINE_BIND_POINT_COMPUTE,
                                c.layout, 0, 1, &c.set, 0, nullptr);
        vkCmdPushConstants(sec, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8,
                           pc);
        vkCmdPipelineBarrier(sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0, nullptr,
                             0, nullptr, 0, nullptr);
        if (local_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = kPredOffset;
            cbi.flags = inverted
                            ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                            : 0;
            vkCmdBeginConditionalRenderingEXT(sec, &cbi);
            vkCmdSetEvent(sec, event,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            vkCmdDispatch(sec, 1, 1, 1);
            vkCmdEndConditionalRenderingEXT(sec);
        } else {
            vkCmdSetEvent(sec, event,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            vkCmdDispatch(sec, 1, 1, 1);
        }
        VkResult er = vkEndCommandBuffer(sec);
        EXPECT(er == VK_SUCCESS,
               "non-rendering secondary conditional recording ends");
        return er == VK_SUCCESS;
    };

    auto run_nonrender = [&](VkCommandBuffer sec, bool primary_cond,
                             uint32_t pred_word,
                             std::vector<uint8_t>* out_bytes,
                             bool* event_set) -> bool {
        std::memset(out.mapped, 0xA5, bytes);
        std::memcpy(static_cast<uint8_t*>(pred.mapped) +
                        static_cast<size_t>(kPredOffset),
                    &pred_word, 4);
        (void)vkResetEvent(ctx.device, event);
        if (!begin_cb(ctx)) return false;
        if (primary_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred.buffer;
            cbi.offset = kPredOffset;
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        }
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        if (!submit_cb(ctx)) return false;
        out_bytes->assign(static_cast<const uint8_t*>(out.mapped),
                          static_cast<const uint8_t*>(out.mapped) + bytes);
        if (event_set)
            *event_set = vkGetEventStatus(ctx.device, event) == VK_EVENT_SET;
        return true;
    };

    VkCommandBuffer sec_local = alloc_secondary(ctx);
    VkCommandBuffer sec_inherit = alloc_secondary(ctx);
    VkCommandBuffer sec_noinherit = alloc_secondary(ctx);
    VkCommandBuffer sec_nested = alloc_secondary(ctx);
    if (!sec_local || !sec_inherit || !sec_noinherit || !sec_nested) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }
    if (!record_nonrender(sec_local, true, true, true, false) ||
        !record_nonrender(sec_inherit, true, true, false, false) ||
        !record_nonrender(sec_noinherit, false, true, false, false) ||
        !record_nonrender(sec_nested, true, true, true, false)) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }

    auto all_a5 = [&](const std::vector<uint8_t>& ob) {
        for (uint8_t v : ob)
            if (v != 0xA5) return false;
        return true;
    };
    auto check_result = [&](const std::vector<uint8_t>& ob) {
        const float* result = reinterpret_cast<const float*>(ob.data());
        for (uint32_t i = 0; i < kComputeElements; ++i) {
            const float want = 2.0f * static_cast<float>(i) + 1.0f;
            if (result[i] != want) return false;
        }
        return true;
    };

    std::vector<uint8_t> local_skip, local_run, inherit_skip, inherit_run,
        bad_out;
    bool ev = false;
    if (!run_nonrender(sec_local, false, 0, &local_skip, &ev)) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }
    EXPECT(all_a5(local_skip),
           "non-rendering local predicate 0 skips the dispatch");
    EXPECT(ev, "barrier/event execute while dispatch is conditionally "
               "skipped");
    if (!run_nonrender(sec_local, false, 1, &local_run, &ev)) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }
    EXPECT(check_result(local_run),
           "non-rendering local predicate 1 runs C=2*A+B");
    EXPECT(ev, "event executes in enabled non-rendering secondary");
    if (!run_nonrender(sec_inherit, true, 0, &inherit_skip, &ev)) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }
    EXPECT(all_a5(inherit_skip),
           "non-rendering inherited predicate 0 skips the dispatch");
    EXPECT(ev, "barrier/event execute under inherited conditional skip");
    if (!run_nonrender(sec_inherit, true, 1, &inherit_run, &ev)) {
        vkDestroyEvent(ctx.device, event, nullptr);
        return false;
    }
    EXPECT(check_result(inherit_run),
           "non-rendering inherited predicate 1 runs C=2*A+B");

    // Negative: conditionalRenderingEnable=VK_FALSE and nested local region
    // under an active primary conditional region are rejected at execute
    // recording time with no dispatch/output mutation.
    const uint32_t pf_one = 1;
    auto rejected_nonrender = [&](VkCommandBuffer sec) -> bool {
        std::memset(out.mapped, 0xA5, bytes);
        std::memcpy(static_cast<uint8_t*>(pred.mapped) +
                        static_cast<size_t>(kPredOffset),
                    &pf_one, 4);
        if (!begin_cb(ctx)) return false;
        VkConditionalRenderingBeginInfoEXT cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        cbi.buffer = pred.buffer;
        cbi.offset = kPredOffset;
        vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndConditionalRenderingEXT(ctx.cb);
        if (!submit_cb(ctx)) return false;
        std::vector<uint8_t> ob(static_cast<const uint8_t*>(out.mapped),
                                static_cast<const uint8_t*>(out.mapped) +
                                    bytes);
        return all_a5(ob);
    };
    if (!conditional_light_mode()) {
        EXPECT(rejected_nonrender(sec_noinherit),
               "non-rendering conditional-disabled secondary rejected under "
               "active primary");
        EXPECT(rejected_nonrender(sec_nested),
               "non-rendering nested secondary conditional rejected under "
               "active primary");
    }
    (void)bad_out;

    bool ok = true;
    ok = ok && write_dump("sec_compute_local_skip.bin", local_skip);
    ok = ok && write_dump("sec_compute_local_run.bin", local_run);
    ok = ok && write_dump("sec_compute_inherit_skip.bin", inherit_skip);
    ok = ok && write_dump("sec_compute_inherit_run.bin", inherit_run);
    vkDestroyEvent(ctx.device, event, nullptr);
    destroy_buffer(ctx, pred);
    destroy_buffer(ctx, out);
    destroy_buffer(ctx, b);
    destroy_buffer(ctx, a);
    destroy_compute(ctx, &c);
    return ok;
}

bool test_compute_conditional(Ctx& ctx) {
    Compute c{};
    if (!create_compute(ctx, &c)) {
        destroy_compute(ctx, &c);
        return false;
    }
    Buffer a{}, b{}, out{}, pred{};
    const size_t bytes = kComputeElements * sizeof(float);
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &a) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) ||
        !make_buffer(ctx, bytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     &out) ||
        !make_buffer(ctx, 16,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                     &pred)) {
        destroy_compute(ctx, &c);
        return false;
    }
    auto* fa = static_cast<float*>(a.mapped);
    auto* fb = static_cast<float*>(b.mapped);
    for (uint32_t i = 0; i < kComputeElements; ++i) {
        fa[i] = static_cast<float>(i);
        fb[i] = 1.0f;
    }
    std::memset(out.mapped, 0, bytes);
    VkDescriptorBufferInfo info[3] = {
        {a.buffer, 0, VK_WHOLE_SIZE},
        {b.buffer, 0, VK_WHOLE_SIZE},
        {out.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = c.set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
    const uint32_t pc[2] = {kComputeElements, 0x40000000u};  // scale 2.0f
    const uint32_t kPredOffset = 4;

    auto run_dispatch = [&](uint32_t pred_word,
                            std::vector<uint8_t>* out_bytes) -> bool {
        std::memset(out.mapped, 0xA5, bytes);
        std::memcpy(static_cast<uint8_t*>(pred.mapped) + kPredOffset,
                    &pred_word, 4);
        if (!begin_cb(ctx)) return false;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                c.layout, 0, 1, &c.set, 0, nullptr);
        vkCmdPushConstants(ctx.cb, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           8, pc);
        VkConditionalRenderingBeginInfoEXT bi{};
        bi.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        bi.buffer = pred.buffer;
        bi.offset = kPredOffset;
        vkCmdBeginConditionalRenderingEXT(ctx.cb, &bi);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        vkCmdEndConditionalRenderingEXT(ctx.cb);
        if (!submit_cb(ctx)) return false;
        out_bytes->assign(static_cast<const uint8_t*>(out.mapped),
                          static_cast<const uint8_t*>(out.mapped) + bytes);
        return true;
    };

    std::vector<uint8_t> skip_bytes, run_bytes;
    if (!run_dispatch(0, &skip_bytes)) return false;
    bool skip_zero = true;
    for (uint8_t v : skip_bytes)
        if (v != 0xA5) skip_zero = false;
    EXPECT(skip_zero, "predicate 0 leaves the compute output unchanged");
    if (!run_dispatch(1, &run_bytes)) return false;
    const float* result = reinterpret_cast<const float*>(run_bytes.data());
    size_t wrong = 0;
    for (uint32_t i = 0; i < kComputeElements; ++i) {
        const float want = 2.0f * static_cast<float>(i) + 1.0f;
        if (result[i] != want) ++wrong;
    }
    EXPECT(wrong == 0, "conditional dispatch matches C=2*A+B");
    std::printf("conditional: compute skip_unchanged=%d run_wrong=%zu\n",
                skip_zero ? 1 : 0, wrong);

    bool ok = true;
    ok = ok && write_dump("compute_skip.bin", skip_bytes);
    ok = ok && write_dump("compute_run.bin", run_bytes);
    destroy_buffer(ctx, pred);
    destroy_buffer(ctx, out);
    destroy_buffer(ctx, b);
    destroy_buffer(ctx, a);
    destroy_compute(ctx, &c);
    return ok;
}

bool test_secondary_prevalidation() {
    for (int scenario = 0; scenario < 3; ++scenario) {
        Ctx c;
        if (!c.init()) return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        Image img{};
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        Buffer vb{}, pred{}, readback{};
        bool ok = create_render_pass(c, &rp) && create_image(c, &img) &&
                  create_framebuffer(c, rp, img, &fb) &&
                  create_graphics_pipeline(c, rp, &pipe) &&
                  make_buffer(c, sizeof kVertices,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb) &&
                  make_buffer(c, 16,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                  VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                              &pred) &&
                  make_buffer(c, kImageBytes,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback);
        if (ok) std::memcpy(vb.mapped, kVertices, sizeof kVertices);
        VkCommandBuffer sec_good = ok ? alloc_secondary(c) : VK_NULL_HANDLE;
        VkCommandBuffer sec_bad = ok ? alloc_secondary(c) : VK_NULL_HANDLE;
        ok = ok && sec_good && sec_bad;
        auto rec = [&](VkCommandBuffer sec, bool local_cond) -> bool {
            VkCommandBufferInheritanceConditionalRenderingInfoEXT ci{};
            ci.sType =
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
            ci.conditionalRenderingEnable = VK_TRUE;
            VkCommandBufferInheritanceInfo ih{};
            ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            ih.pNext = &ci;
            ih.renderPass = rp;
            ih.subpass = 0;
            ih.framebuffer = fb;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &ih;
            if (vkBeginCommandBuffer(sec, &bi) != VK_SUCCESS) return false;
            vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize zero = 0;
            vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &zero);
            if (local_cond) {
                VkConditionalRenderingBeginInfoEXT cbi{};
                cbi.sType =
                    VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
                cbi.buffer = pred.buffer;
                vkCmdBeginConditionalRenderingEXT(sec, &cbi);
                vkCmdDraw(sec, 3, 1, 0, 0);
                vkCmdEndConditionalRenderingEXT(sec);
            } else {
                vkCmdDraw(sec, 3, 1, 0, 0);
            }
            return vkEndCommandBuffer(sec) == VK_SUCCESS;
        };
        if (ok) {
            uint32_t one = 1;
            std::memcpy(pred.mapped, &one, 4);
            ok = rec(sec_good, false) && rec(sec_bad, true);
        }
        if (ok) {
            ok = begin_cb(c);
        }
        if (ok) {
            begin_pass(c, rp, fb,
                       VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            VkCommandBuffer list[2] = {sec_good, sec_bad};
            vkCmdExecuteCommands(c.cb, 2, list);
            vkCmdEndRenderPass(c.cb);
            ok = vkEndCommandBuffer(c.cb) == VK_SUCCESS;
        }
        bool pred_destroyed = false;
        if (ok && scenario == 0) {
            VkCommandBufferInheritanceConditionalRenderingInfoEXT ci{};
            ci.sType =
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
            ci.conditionalRenderingEnable = VK_TRUE;
            VkCommandBufferInheritanceInfo ih{};
            ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            ih.pNext = &ci;
            ih.renderPass = rp;
            ih.subpass = 0;
            ih.framebuffer = fb;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &ih;
            ok = vkBeginCommandBuffer(sec_bad, &bi) == VK_SUCCESS;
        } else if (ok && scenario == 1) {
            vkFreeCommandBuffers(c.device, c.pool, 1, &sec_bad);
            sec_bad = VK_NULL_HANDLE;
        } else if (ok && scenario == 2) {
            destroy_buffer(c, pred);
            pred_destroyed = true;
        }
        if (ok) {
            ok = vkResetFences(c.device, 1, &c.fence) == VK_SUCCESS;
        }
        if (ok) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &c.cb;
            VkResult sr = vkQueueSubmit(c.queue, 1, &si, c.fence);
            EXPECT(sr != VK_SUCCESS,
                   scenario == 0
                       ? "execution-time re-recorded conditional secondary "
                         "rejected"
                       : scenario == 1
                             ? "execution-time destroyed conditional "
                               "secondary rejected"
                             : "execution-time destroyed conditional "
                               "predicate buffer rejected");
            vkQueueWaitIdle(c.queue);
            if (scenario == 0) vkResetCommandBuffer(sec_bad, 0);
        }
        if (ok) {
            void* mapped = nullptr;
            if (vkMapMemory(c.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::vector<uint8_t> px(
                    static_cast<const uint8_t*>(mapped),
                    static_cast<const uint8_t*>(mapped) + kImageBytes);
                vkUnmapMemory(c.device, img.memory);
                EXPECT(all_zero(px),
                       "prevalidation rejects list before any secondary draw");
            } else {
                ok = false;
            }
        }
        if (sec_bad && scenario != 1)
            vkFreeCommandBuffers(c.device, c.pool, 1, &sec_bad);
        if (sec_good) vkFreeCommandBuffers(c.device, c.pool, 1, &sec_good);
        if (!pred_destroyed) destroy_buffer(c, pred);
        destroy_buffer(c, readback);
        destroy_buffer(c, vb);
        if (pipe) vkDestroyPipeline(c.device, pipe, nullptr);
        if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);
        destroy_image(c, &img);
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        if (c.fence) vkDestroyFence(c.device, c.fence, nullptr);
        vkDestroyCommandPool(c.device, c.pool, nullptr);
        vkDestroyDevice(c.device, nullptr);
        vkDestroyInstance(c.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "prevalidation scenario releases all objects");
        if (!ok) return false;
    }
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_conditional: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("conditional device: %s\n", props.deviceName);
    bool ok = true;
    ok = ok && test_validation(ctx);
    ok = ok && test_graphics(ctx);
    ok = ok && test_compute_conditional(ctx);
    ok = ok && test_secondary_compute_conditional(ctx);

    if (ctx.fence) vkDestroyFence(ctx.device, ctx.fence, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!conditional_light_mode())
        ok = ok && test_secondary_prevalidation();
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_conditional: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_conditional: PASS\n");
    return 0;
}
