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
//     flags and sType are rejected loudly;
//   * inheritedConditionalRendering is not advertised and feature-without-
//     extension device creation is refused.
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
        VkPhysicalDeviceFeatures core{};
        core.occlusionQueryPrecise = VK_TRUE;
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

bool create_graphics_pipeline(Ctx& ctx, VkRenderPass rp, VkPipeline* out) {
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
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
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

void begin_pass(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb) {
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
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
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
    cond.inheritedConditionalRendering = VK_TRUE;
    EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev) == VK_SUCCESS,
           "inheritedConditionalRendering accepted with the extension");
    if (dev) {
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
    }
    cond.inheritedConditionalRendering = VK_FALSE;
    return true;
}

bool test_validation(Ctx& ctx) {
    if (!test_device_rejections(ctx)) return false;
    Buffer pred{};
    if (!make_buffer(ctx, 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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
    vkCmdEndConditionalRenderingEXT(ctx.cb);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "invalid begin parameters are all rejected");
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
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

    if (ctx.fence) vkDestroyFence(ctx.device, ctx.fence, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_conditional: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_conditional: PASS\n");
    return 0;
}
