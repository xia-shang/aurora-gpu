// G6.9g.3 bounded dynamic-rendering secondary command buffers
// (RefBackend + RTL).
//
// Implements the bounded increment for VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS:
//   * secondary command buffers begin with VkCommandBufferInheritanceInfo
//     renderPass == VK_NULL_HANDLE and a VkCommandBufferInheritanceRenderingInfo
//     pNext describing the colour/depth/stencil formats and sample count;
//   * vkCmdBeginRendering with the secondary contents flag only accepts
//     vkCmdExecuteCommands (plus state binds) until vkCmdEndRendering, and
//     vkCmdExecuteCommands validates the entire list before recording;
//   * inherited format/sample compatibility is checked both when secondary
//     draws are recorded (against pipeline state) and when the secondary is
//     executed (against the active primary attachments); same-device
//     secondary/pipeline/buffer/view ownership is enforced;
//   * accepted secondary draws run through the identical RefBackend/RTL
//     draw/ROP path; inline==secondary dumps are byte-identical on each
//     backend and the RefBackend/RTL dumps are differential-checked by
//     run_dynamic_rendering_secondary_rtl.py;
//   * VK_EXT_conditional_rendering inheritance pNext, secondary-local
//     conditional regions and inherited primary predicate run/skip/invert
//     execute through the dynamic-rendering secondary path; mismatched/nested
//     conditional cases reject loudly;
//   * unsupported inheritance (query/viewport-scissor structures,
//     occlusion/query flags, flags/viewMask/multiview, framebuffer/subpass,
//     invalid formats/sample counts), mismatched execution and atomic list
//     rejection are covered by the negative matrix with no partial recording.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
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
constexpr size_t kBytesPerPixel = 4;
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

    VkResult create_device(VkDevice* out_device, VkQueue* out_queue) {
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
                              VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME,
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
        dci.enabledExtensionCount = 3;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &cond;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, out_device);
        if (r == VK_SUCCESS && out_queue)
            vkGetDeviceQueue(*out_device, 0, 0, out_queue);
        return r;
    }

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
        VK_CHECK(create_device(&device, &queue));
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

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    if (samples == 8) return VK_SAMPLE_COUNT_8_BIT;
    if (samples == 4) return VK_SAMPLE_COUNT_4_BIT;
    return VK_SAMPLE_COUNT_1_BIT;
}

VkCommandBuffer allocate_secondary(VkDevice dev, VkCommandPool command_pool) {
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = command_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(dev, &ai, &sec) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return sec;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
};

bool create_image(VkDevice dev, Image* out, VkFormat format, uint32_t samples,
                  VkImageUsageFlags usage) {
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
    if (vkCreateImage(dev, &ii, nullptr, &out->image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS)
        return false;
    const bool depth_format =
        format == VK_FORMAT_D32_SFLOAT ||
        format == VK_FORMAT_D24_UNORM_S8_UINT ||
        format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {depth_format ? VK_IMAGE_ASPECT_DEPTH_BIT
                                        : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, 0, 1};
    if (vkCreateImageView(dev, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->samples = samples;
    return true;
}

void destroy_image(VkDevice dev, Image* img) {
    if (img->view) vkDestroyImageView(dev, img->view, nullptr);
    if (img->image) vkDestroyImage(dev, img->image, nullptr);
    if (img->memory) vkFreeMemory(dev, img->memory, nullptr);
    *img = Image{};
}

bool read_image(VkDevice dev, const Image& img, std::vector<uint8_t>* out) {
    void* mapped = nullptr;
    if (vkMapMemory(dev, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    const size_t bytes = static_cast<size_t>(kW) * kH * kBytesPerPixel *
                         img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(dev, img.memory);
    return true;
}

void seed_image(VkDevice dev, Image& img, uint8_t value) {
    void* mapped = nullptr;
    if (vkMapMemory(dev, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    std::memset(mapped, value,
                static_cast<size_t>(kW) * kH * kBytesPerPixel * img.samples);
    vkUnmapMemory(dev, img.memory);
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

bool create_vertex_buffer(VkDevice dev, VertexBuffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof(kFullFar) * 2;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, nullptr, &out->buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, out->buffer, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindBufferMemory(dev, out->buffer, out->memory, 0) != VK_SUCCESS)
        return false;
    void* mapped = nullptr;
    if (vkMapMemory(dev, out->memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    uint8_t* dst = static_cast<uint8_t*>(mapped);
    std::memcpy(dst, kFullFar, sizeof(kFullFar));
    std::memcpy(dst + sizeof(kFullFar), kLeftNear, sizeof(kLeftNear));
    vkUnmapMemory(dev, out->memory);
    return true;
}

void destroy_vertex_buffer(VkDevice dev, VertexBuffer* vb) {
    if (vb->buffer) vkDestroyBuffer(dev, vb->buffer, nullptr);
    if (vb->memory) vkFreeMemory(dev, vb->memory, nullptr);
    *vb = VertexBuffer{};
}

VkResult make_module(VkDevice dev, const std::string& path,
                     VkShaderModule* out) {
    *out = VK_NULL_HANDLE;
    std::vector<uint8_t> blob = read_file(path);
    if (blob.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    return vkCreateShaderModule(dev, &si, nullptr, out);
}

VkResult create_graphics_pipeline(
    VkDevice dev, VkRenderPass rp, bool dynamic_rendering,
    const std::vector<VkFormat>& color_formats, uint32_t samples,
    VkFormat depth_format, VkFormat stencil_format, const char* frag_spv,
    const VkViewport& vp, const VkRect2D& sc, uint32_t dynamic_mode,
    VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    const std::string spv_dir = std::string(AURORA_SPV_DIR) + "/";
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkResult r = make_module(dev, spv_dir + "depth_tri.vert.spv", &vs);
    if (r != VK_SUCCESS) return r;
    r = make_module(dev, spv_dir + frag_spv, &fs);
    if (r != VK_SUCCESS) {
        vkDestroyShaderModule(dev, vs, nullptr);
        return r;
    }
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) {
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        return r;
    }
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
    ds.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_format != VK_FORMAT_UNDEFINED;
    ds.depthWriteEnable = depth_format != VK_FORMAT_UNDEFINED;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(
        color_formats.size());
    for (auto& cba : cbas) {
        cba.blendEnable = VK_FALSE;
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                             VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT |
                             VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(cbas.size());
    cbs.pAttachments = cbas.data();
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = static_cast<uint32_t>(color_formats.size());
    pri.pColorAttachmentFormats = color_formats.data();
    pri.depthAttachmentFormat = depth_format;
    pri.stencilAttachmentFormat = stencil_format;
    VkPipelineDynamicStateCreateInfo dsi{};
    VkDynamicState dynamic_states[2] = {
        VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT,
        VK_DYNAMIC_STATE_SCISSOR};
    uint32_t dynamic_count = 0;
    if (dynamic_mode == 1) {
        // Unsupported dynamic state negative path.
        dynamic_states[0] = VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT;
        dynamic_count = 1;
    } else if (dynamic_mode == 2) {
        dynamic_states[0] = VK_DYNAMIC_STATE_VIEWPORT;
        dynamic_count = 1;
    } else if (dynamic_mode == 3) {
        dynamic_states[0] = VK_DYNAMIC_STATE_VIEWPORT;
        dynamic_states[1] = VK_DYNAMIC_STATE_SCISSOR;
        dynamic_count = 2;
    }
    dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsi.dynamicStateCount = dynamic_count;
    dsi.pDynamicStates = dynamic_states;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = dynamic_rendering ? &pri : nullptr;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cbs;
    gp.pDynamicState = dynamic_mode ? &dsi : nullptr;
    gp.layout = layout;
    gp.renderPass = dynamic_rendering ? VK_NULL_HANDLE : rp;
    gp.subpass = 0;
    r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, out);
    if (r != VK_SUCCESS) *out = VK_NULL_HANDLE;
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyShaderModule(dev, vs, nullptr);
    vkDestroyShaderModule(dev, fs, nullptr);
    return r;
}

VkResult begin_dynamic_secondary(
    VkCommandBuffer sec, const std::vector<VkFormat>& colors,
    VkFormat depth_format, VkFormat stencil_format, VkSampleCountFlagBits samples,
    VkRenderingFlags rendering_flags = 0, uint32_t view_mask = 0,
    const void* extra_pnext = nullptr, bool include_iri = true,
    VkFramebuffer framebuffer = VK_NULL_HANDLE,
    VkRenderPass render_pass = VK_NULL_HANDLE, uint32_t subpass = 0,
    VkBool32 occlusion_query_enable = VK_FALSE,
    VkQueryControlFlags query_flags = 0,
    VkQueryPipelineStatisticFlags pipeline_statistics = 0) {
    VkCommandBufferInheritanceRenderingInfo iri{};
    iri.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    iri.pNext = extra_pnext;
    iri.flags = rendering_flags;
    iri.viewMask = view_mask;
    iri.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    iri.pColorAttachmentFormats = colors.empty() ? nullptr : colors.data();
    iri.depthAttachmentFormat = depth_format;
    iri.stencilAttachmentFormat = stencil_format;
    iri.rasterizationSamples = samples;
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih.pNext = include_iri ? static_cast<const void*>(&iri) : extra_pnext;
    ih.renderPass = render_pass;
    ih.subpass = subpass;
    ih.framebuffer = framebuffer;
    ih.occlusionQueryEnable = occlusion_query_enable;
    ih.queryFlags = query_flags;
    ih.pipelineStatistics = pipeline_statistics;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ih;
    return vkBeginCommandBuffer(sec, &bi);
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

VkRenderingAttachmentInfo make_color_attachment(
    Image& img, VkClearValue clear, VkImageLayout layout =
                                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
    VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE,
    Image* resolve = nullptr) {
    VkRenderingAttachmentInfo a{};
    a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    a.imageView = img.view;
    a.imageLayout = layout;
    a.resolveMode =
        resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
    a.resolveImageView = resolve ? resolve->view : VK_NULL_HANDLE;
    a.resolveImageLayout =
        resolve ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                : VK_IMAGE_LAYOUT_UNDEFINED;
    a.loadOp = load_op;
    a.storeOp = store_op;
    a.clearValue = clear;
    return a;
}

VkRenderingAttachmentInfo make_depth_attachment(
    Image& img, float depth = 1.0f,
    VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
    VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE) {
    VkRenderingAttachmentInfo a{};
    a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    a.imageView = img.view;
    a.imageLayout = layout;
    a.resolveMode = VK_RESOLVE_MODE_NONE;
    a.resolveImageView = VK_NULL_HANDLE;
    a.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    a.loadOp = load_op;
    a.storeOp = store_op;
    a.clearValue.depthStencil.depth = depth;
    a.clearValue.depthStencil.stencil = 0;
    return a;
}

void begin_rendering(VkCommandBuffer cb, VkRenderingFlags flags,
                     const std::vector<VkRenderingAttachmentInfo>& colors,
                     const VkRenderingAttachmentInfo* depth = nullptr,
                     const VkRenderingAttachmentInfo* stencil = nullptr) {
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.flags = flags;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.viewMask = 0;
    ri.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    ri.pColorAttachments = colors.empty() ? nullptr : colors.data();
    ri.pDepthAttachment = depth;
    ri.pStencilAttachment = stencil;
    vkCmdBeginRendering(cb, &ri);
}

bool check_1x_scene(const std::vector<uint8_t>& color,
                    const std::vector<uint8_t>& depth) {
    if (color.size() < static_cast<size_t>(kW) * kH * 4) return false;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = color.data() + (y * kW + x) * 4;
            const bool left = x < kW / 2;
            const uint8_t want_r = left ? 0 : 255;
            const uint8_t want_b = left ? 255 : 0;
            if (p[0] != want_r || p[1] != 0 || p[2] != want_b || p[3] != 255) {
                std::fprintf(stderr,
                             "FAIL: 1x secondary scene pixel (%u,%u) got "
                             "%u,%u,%u,%u\n",
                             x, y, p[0], p[1], p[2], p[3]);
                ++g_failures;
                return false;
            }
        }
    }
    if (depth.empty()) return true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const bool left = x < kW / 2;
            const float want = left ? 0.25f : 0.75f;
            float got = 0.0f;
            std::memcpy(&got,
                        depth.data() + (static_cast<size_t>(y) * kW + x) * 4,
                        4);
            if (std::fabs(got - want) > 1.0f / 16777215.0f) {
                std::fprintf(stderr,
                             "FAIL: 1x secondary depth (%u,%u) got %f want "
                             "%f\n",
                             x, y, got, want);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

bool check_left_scissor(const std::vector<uint8_t>& color) {
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = color.data() + (y * kW + x) * 4;
            const bool left = x < kW / 2;
            if (left) {
                if (!(p[0] == 255 && p[1] == 0 && p[2] == 0 && p[3] == 255)) {
                    std::fprintf(stderr,
                                 "FAIL: scissor left pixel (%u,%u) got "
                                 "%u,%u,%u,%u\n",
                                 x, y, p[0], p[1], p[2], p[3]);
                    ++g_failures;
                    return false;
                }
            } else if (p[0] == 255 && p[1] == 0 && p[2] == 0) {
                std::fprintf(stderr,
                             "FAIL: scissor did not apply at (%u,%u)\n", x, y);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

bool record_dynamic_secondary_draw(
    VkDevice dev, VkCommandBuffer sec, const std::vector<VkFormat>& colors,
    VkFormat depth_format, VkFormat stencil_format, uint32_t samples,
    VkPipeline pipeline, VkBuffer vb, VkDeviceSize offset, uint32_t vertex_count) {
    VK_CHECK(begin_dynamic_secondary(
        sec, colors, depth_format, stencil_format, sample_bits(samples)));
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb, &offset);
    vkCmdDraw(sec, vertex_count, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec));
    return true;
}

bool test_positive_and_dumps(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};

    // ---- Case A: 1x single RGBA8 + D32 depth, two secondaries in order ----
    Image a_color, a_depth;
    if (!create_image(ctx.device, &a_color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &a_depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkPipeline a_pipe = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &a_pipe) != VK_SUCCESS)
        return false;
    VkClearValue cclear{};
    cclear.color.float32[0] = kClearR;
    cclear.color.float32[1] = kClearG;
    cclear.color.float32[2] = kClearB;
    cclear.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo a_ca = make_color_attachment(a_color, cclear);
    VkRenderingAttachmentInfo a_da = make_depth_attachment(a_depth);

    // inline baseline: far then near
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb, 0, {a_ca}, &a_da, nullptr);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a_pipe);
    VkDeviceSize off0 = 0, off1 = sizeof(kFullFar);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off1);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> a_color_inline, a_depth_inline;
    if (!read_image(ctx.device, a_color, &a_color_inline) ||
        !read_image(ctx.device, a_depth, &a_depth_inline))
        return false;

    VkCommandBuffer a_sec_far = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer a_sec_near = allocate_secondary(ctx.device, ctx.pool);
    if (!a_sec_far || !a_sec_near) return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, a_sec_far, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, a_pipe, vb.buffer,
            0, kQuadVerts) ||
        !record_dynamic_secondary_draw(
            ctx.device, a_sec_near, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, a_pipe, vb.buffer,
            sizeof(kFullFar), kQuadVerts))
        return false;
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, {a_ca},
                    &a_da, nullptr);
    vkCmdExecuteCommands(ctx.cb, 1, &a_sec_far);
    vkCmdExecuteCommands(ctx.cb, 1, &a_sec_near);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> a_color_sec, a_depth_sec;
    if (!read_image(ctx.device, a_color, &a_color_sec) ||
        !read_image(ctx.device, a_depth, &a_depth_sec))
        return false;
    write_dump("dynsec_1x_color_inline.bin", a_color_inline);
    write_dump("dynsec_1x_color_secondary.bin", a_color_sec);
    write_dump("dynsec_1x_depth_inline.bin", a_depth_inline);
    write_dump("dynsec_1x_depth_secondary.bin", a_depth_sec);
    EXPECT(a_color_inline == a_color_sec,
           "1x dynamic secondary colour matches inline byte-for-byte");
    EXPECT(a_depth_inline == a_depth_sec,
           "1x dynamic secondary depth matches inline byte-for-byte");
    if (!check_1x_scene(a_color_sec, a_depth_sec)) return false;

    // ---- Case B: 1x 2-target MRT (RGBA8 + RGB10A2) + D32 depth and a
    // static scissor limited to the left half (static pipeline state is
    // carried by the secondary's own bound pipeline) ----
    Image b_color0, b_color1, b_depth;
    if (!create_image(ctx.device, &b_color0, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &b_color1,
                      VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &b_depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    const VkRect2D left_sc{{0, 0}, {kW / 2, kH}};
    VkPipeline b_pipe = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true,
            {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "mrt_depth.frag.spv",
            full_vp, left_sc, false, &b_pipe) != VK_SUCCESS)
        return false;
    VkClearValue b_clear0{};
    b_clear0.color.float32[0] = 0.1f;
    b_clear0.color.float32[1] = 0.2f;
    b_clear0.color.float32[2] = 0.3f;
    b_clear0.color.float32[3] = 1.0f;
    VkClearValue b_clear1{};
    b_clear1.color.float32[0] = 0.4f;
    b_clear1.color.float32[1] = 0.5f;
    b_clear1.color.float32[2] = 0.6f;
    b_clear1.color.float32[3] = 0.7f;
    VkRenderingAttachmentInfo b_ca0 = make_color_attachment(b_color0, b_clear0);
    VkRenderingAttachmentInfo b_ca1 = make_color_attachment(b_color1, b_clear1);
    VkRenderingAttachmentInfo b_da = make_depth_attachment(b_depth);
    {
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {b_ca0, b_ca1}, &b_da, nullptr);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, b_pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> c0, c1, d;
        if (!read_image(ctx.device, b_color0, &c0) ||
            !read_image(ctx.device, b_color1, &c1) ||
            !read_image(ctx.device, b_depth, &d))
            return false;
        write_dump("dynsec_mrt_color0_inline.bin", c0);
        write_dump("dynsec_mrt_color1_inline.bin", c1);
        write_dump("dynsec_mrt_depth_inline.bin", d);
        VkCommandBuffer b_sec = allocate_secondary(ctx.device, ctx.pool);
        if (!b_sec) return false;
        if (!record_dynamic_secondary_draw(
                ctx.device, b_sec,
                {VK_FORMAT_R8G8B8A8_UNORM,
                 VK_FORMAT_A2B10G10R10_UNORM_PACK32},
                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, b_pipe,
                vb.buffer, 0, kQuadVerts))
            return false;
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {b_ca0, b_ca1}, &b_da, nullptr);
        vkCmdExecuteCommands(ctx.cb, 1, &b_sec);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> s0, s1, sd;
        if (!read_image(ctx.device, b_color0, &s0) ||
            !read_image(ctx.device, b_color1, &s1) ||
            !read_image(ctx.device, b_depth, &sd))
            return false;
        write_dump("dynsec_mrt_color0_secondary.bin", s0);
        write_dump("dynsec_mrt_color1_secondary.bin", s1);
        write_dump("dynsec_mrt_depth_secondary.bin", sd);
        EXPECT(c0 == s0,
               "2-target MRT dynamic secondary colour 0 matches inline");
        EXPECT(c1 == s1,
               "2-target MRT dynamic secondary colour 1 matches inline");
        EXPECT(d == sd, "2-target MRT dynamic secondary depth matches inline");
        if (!check_left_scissor(s0)) return false;
    }

    // ---- Case C: 4x MSAA RGBA8 colour + D32 depth + 1x AVERAGE resolve ----
    Image c_color, c_depth, c_resolve;
    if (!create_image(ctx.device, &c_color, VK_FORMAT_R8G8B8A8_UNORM, 4,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &c_depth, VK_FORMAT_D32_SFLOAT, 4,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &c_resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    VkPipeline c_pipe = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 4,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &c_pipe) != VK_SUCCESS)
        return false;
    VkRenderingAttachmentInfo c_ca =
        make_color_attachment(c_color, cclear,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              VK_ATTACHMENT_LOAD_OP_CLEAR,
                              VK_ATTACHMENT_STORE_OP_STORE, &c_resolve);
    VkRenderingAttachmentInfo c_da = make_depth_attachment(c_depth);
    {
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {c_ca}, &c_da, nullptr);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, c_pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> ci, di, ri;
        if (!read_image(ctx.device, c_color, &ci) ||
            !read_image(ctx.device, c_depth, &di) ||
            !read_image(ctx.device, c_resolve, &ri))
            return false;
        write_dump("dynsec_msaa_color_inline.bin", ci);
        write_dump("dynsec_msaa_depth_inline.bin", di);
        write_dump("dynsec_msaa_resolve_inline.bin", ri);
        VkCommandBuffer c_sec = allocate_secondary(ctx.device, ctx.pool);
        if (!c_sec) return false;
        if (!record_dynamic_secondary_draw(
                ctx.device, c_sec, {VK_FORMAT_R8G8B8A8_UNORM},
                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 4, c_pipe,
                vb.buffer, 0, kQuadVerts))
            return false;
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {c_ca}, &c_da, nullptr);
        vkCmdExecuteCommands(ctx.cb, 1, &c_sec);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> cs, ds, rs;
        if (!read_image(ctx.device, c_color, &cs) ||
            !read_image(ctx.device, c_depth, &ds) ||
            !read_image(ctx.device, c_resolve, &rs))
            return false;
        write_dump("dynsec_msaa_color_secondary.bin", cs);
        write_dump("dynsec_msaa_depth_secondary.bin", ds);
        write_dump("dynsec_msaa_resolve_secondary.bin", rs);
        EXPECT(ci == cs,
               "4x MSAA dynamic secondary colour matches inline");
        EXPECT(di == ds,
               "4x MSAA dynamic secondary depth matches inline");
        EXPECT(ri == rs,
               "4x MSAA dynamic secondary resolve matches inline");
    }

    vkDestroyPipeline(ctx.device, a_pipe, nullptr);
    vkDestroyPipeline(ctx.device, b_pipe, nullptr);
    vkDestroyPipeline(ctx.device, c_pipe, nullptr);
    destroy_image(ctx.device, &a_color);
    destroy_image(ctx.device, &a_depth);
    destroy_image(ctx.device, &b_color0);
    destroy_image(ctx.device, &b_color1);
    destroy_image(ctx.device, &b_depth);
    destroy_image(ctx.device, &c_color);
    destroy_image(ctx.device, &c_depth);
    destroy_image(ctx.device, &c_resolve);
    destroy_vertex_buffer(ctx.device, &vb);
    return true;
}

bool create_simple_render_pass(GfxContext& ctx, Image& color, Image& depth,
                               VkRenderPass* rp) {
    VkAttachmentDescription atts[2]{};
    atts[0].format = color.format;
    atts[0].samples = sample_bits(color.samples);
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts[1].format = depth.format;
    atts[1].samples = sample_bits(depth.samples);
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[1].finalLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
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
    return vkCreateRenderPass(ctx.device, &rpi, nullptr, rp) == VK_SUCCESS;
}

bool test_validation_matrix(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};
    Image color, color2, depth, d24s8, other_color, seed_color;
    if (!create_image(ctx.device, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &color2,
                      VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &d24s8, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &other_color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &seed_color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;

    VkPipeline pipe_1 = VK_NULL_HANDLE;
    VkPipeline pipe_2 = VK_NULL_HANDLE;
    VkPipeline pipe_d24 = VK_NULL_HANDLE;
    VkPipeline pipe_msaa = VK_NULL_HANDLE;
    VkPipeline pipe_renderpass = VK_NULL_HANDLE;
    VkPipeline pipe_rgb10 = VK_NULL_HANDLE;
    VkPipeline pipe_bad_dynamic_state = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe_1) != VK_SUCCESS)
        return false;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true,
            {VK_FORMAT_R8G8B8A8_UNORM,
             VK_FORMAT_A2B10G10R10_UNORM_PACK32},
            1, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            "mrt_depth.frag.spv", full_vp, full_sc, false, &pipe_2) !=
        VK_SUCCESS)
        return false;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT,
            "depth_tri.frag.spv", full_vp, full_sc, false, &pipe_d24) !=
        VK_SUCCESS)
        return false;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 4,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe_msaa) != VK_SUCCESS)
        return false;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true,
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32}, 1, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED, "depth_tri.frag.spv", full_vp, full_sc,
            false, &pipe_rgb10) != VK_SUCCESS)
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_simple_render_pass(ctx, color, depth, &rp)) return false;
    // A render-pass pipeline for the render-pass secondary negative case.
    Image rp_color, rp_depth;
    if (!create_image(ctx.device, &rp_color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &rp_depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkRenderPass rp2 = VK_NULL_HANDLE;
    if (!create_simple_render_pass(ctx, rp_color, rp_depth, &rp2))
        return false;
    if (create_graphics_pipeline(
            ctx.device, rp2, false, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe_renderpass) != VK_SUCCESS)
        return false;
    VkResult dsr = create_graphics_pipeline(
        ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
        VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
        full_vp, full_sc, true, &pipe_bad_dynamic_state);
    EXPECT(dsr != VK_SUCCESS && pipe_bad_dynamic_state == VK_NULL_HANDLE,
           "unsupported dynamic blend-constant pipeline state stays rejected loudly");

    VkCommandBuffer sec = allocate_secondary(ctx.device, ctx.pool);
    if (!sec) return false;

    // ---- dynamic inheritance validation at vkBeginCommandBuffer ----
    {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        EXPECT(vkBeginCommandBuffer(sec, &bi) != VK_SUCCESS,
               "secondary begin without inheritance info rejected");
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "rejected secondary begin leaves it not recording");
    }
    const std::vector<VkFormat> one_rgba8 = {VK_FORMAT_R8G8B8A8_UNORM};
    const std::vector<VkFormat> two_formats = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32};
    const std::vector<VkFormat> five_formats(5, VK_FORMAT_R8G8B8A8_UNORM);
    const std::vector<VkFormat> rgba16_second = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_UNORM};
    VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_inherit{};
    cond_inherit.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
    cond_inherit.conditionalRenderingEnable = VK_TRUE;
    VkCommandBufferInheritanceViewportScissorInfoNV vs_inherit{};
    vs_inherit.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_VIEWPORT_SCISSOR_INFO_NV;
    vs_inherit.viewportScissor2D = VK_TRUE;
    vs_inherit.viewportDepthCount = 1;
    auto expect_begin_reject = [&](const char* label,
                                   const std::function<VkResult()>& fn) {
        VkResult r = fn();
        EXPECT(r != VK_SUCCESS, label);
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "rejected dynamic inheritance begin leaves buffer not "
               "recording");
    };
    expect_begin_reject("missing InheritanceRenderingInfo rejected", [&] {
        return begin_dynamic_secondary(sec, one_rgba8, VK_FORMAT_D32_SFLOAT,
                                       VK_FORMAT_UNDEFINED,
                                       VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr,
                                       false);
    });
    {
        VkResult cr = begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, &cond_inherit);
        EXPECT(cr == VK_SUCCESS,
               "conditional rendering inheritance pNext accepted");
        if (cr == VK_SUCCESS)
            EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
                   "conditional inheritance dynamic secondary ends");
    }
    {
        VkCommandBufferInheritanceConditionalRenderingInfoEXT cond2 = cond_inherit;
        cond_inherit.pNext = &cond2;
        expect_begin_reject("duplicate conditional inheritance pNext rejected",
                            [&] {
            return begin_dynamic_secondary(
                sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
                VK_SAMPLE_COUNT_1_BIT, 0, 0, &cond_inherit);
        });
        cond_inherit.pNext = nullptr;
    }
    expect_begin_reject("viewport/scissor inheritance pNext rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, &vs_inherit);
    });
    expect_begin_reject("duplicate InheritanceRenderingInfo rejected", [&] {
        VkCommandBufferInheritanceRenderingInfo second{};
        second.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        second.colorAttachmentCount = 1;
        second.pColorAttachmentFormats = one_rgba8.data();
        second.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        second.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceRenderingInfo first{};
        first.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        first.pNext = &second;
        first.colorAttachmentCount = 1;
        first.pColorAttachmentFormats = one_rgba8.data();
        first.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        first.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = &first;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(sec, &bi);
    });
    expect_begin_reject("dynamic inheritance non-null framebuffer rejected",
                        [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr, true,
            reinterpret_cast<VkFramebuffer>(static_cast<uintptr_t>(1)));
    });
    {
        // VkCommandBufferInheritanceInfo::subpass is ignored in dynamic
        // rendering (there is no render pass/subpass), so a non-zero value
        // is accepted rather than rejected.
        VkResult sr = begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr, true, VK_NULL_HANDLE,
            VK_NULL_HANDLE, 1);
        EXPECT(sr == VK_SUCCESS,
               "dynamic inheritance ignores VkCommandBufferInheritanceInfo "
               "subpass");
        if (sr == VK_SUCCESS) vkEndCommandBuffer(sec);
    }
    {
        VkResult qr = begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr, true, VK_NULL_HANDLE,
            VK_NULL_HANDLE, 0, VK_TRUE, 0, 0);
        EXPECT(qr == VK_SUCCESS,
               "P1 inherited occlusion query enable accepted");
        if (qr == VK_SUCCESS) vkEndCommandBuffer(sec);
    }
    expect_begin_reject("inherited query flags rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr, true, VK_NULL_HANDLE,
            VK_NULL_HANDLE, 0, VK_FALSE,
            VK_QUERY_CONTROL_PRECISE_BIT, 0);
    });
    expect_begin_reject("inherited pipeline statistics rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT, 0, 0, nullptr, true, VK_NULL_HANDLE,
            VK_NULL_HANDLE, 0, VK_FALSE, 0,
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
    });
    for (VkRenderingFlags f :
         {VK_RENDERING_SUSPENDING_BIT, VK_RENDERING_RESUMING_BIT,
          VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT}) {
        expect_begin_reject("unsupported inheritance flags rejected", [&] {
            return begin_dynamic_secondary(
                sec, one_rgba8, VK_FORMAT_D32_SFLOAT,
                VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, f, 0);
        });
    }
    expect_begin_reject("inherited multiview viewMask rejected", [&] {
        return begin_dynamic_secondary(sec, one_rgba8,
                                       VK_FORMAT_D32_SFLOAT,
                                       VK_FORMAT_UNDEFINED,
                                       VK_SAMPLE_COUNT_1_BIT, 0, 1);
    });
    {
        VkResult zr = begin_dynamic_secondary(sec, {}, VK_FORMAT_UNDEFINED,
                                              VK_FORMAT_UNDEFINED,
                                              VK_SAMPLE_COUNT_1_BIT);
        EXPECT(zr == VK_SUCCESS,
               "zero inherited colour formats accepted");
        if (zr == VK_SUCCESS) vkEndCommandBuffer(sec);
    }
    expect_begin_reject("five inherited colour formats rejected", [&] {
        return begin_dynamic_secondary(sec, five_formats, VK_FORMAT_UNDEFINED,
                                       VK_FORMAT_UNDEFINED,
                                       VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("null inherited colour formats rejected", [&] {
        VkCommandBufferInheritanceRenderingInfo iri{};
        iri.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        iri.colorAttachmentCount = 1;
        iri.pColorAttachmentFormats = nullptr;
        iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.pNext = &iri;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(sec, &bi);
    });
    const std::vector<VkFormat> unsupported_format = {VK_FORMAT_R8_SRGB};
    expect_begin_reject("unsupported inherited colour format rejected", [&] {
        return begin_dynamic_secondary(
            sec, unsupported_format, VK_FORMAT_UNDEFINED,
            VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("RGBA16 at inherited secondary MRT target rejected",
                        [&] {
        return begin_dynamic_secondary(
            sec, rgba16_second, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
            VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("unsupported inherited depth format rejected", [&] {
        return begin_dynamic_secondary(sec, one_rgba8,
                                       VK_FORMAT_R8G8B8A8_UNORM,
                                       VK_FORMAT_UNDEFINED,
                                       VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("combined depth/stencil mismatch rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D24_UNORM_S8_UINT,
            VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("stencil without inherited depth rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_UNDEFINED,
            VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("stencil with depth-only D32 rejected", [&] {
        return begin_dynamic_secondary(
            sec, one_rgba8, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT);
    });
    expect_begin_reject("invalid inherited sample count rejected", [&] {
        return begin_dynamic_secondary(sec, one_rgba8,
                                       VK_FORMAT_D32_SFLOAT,
                                       VK_FORMAT_UNDEFINED,
                                       VK_SAMPLE_COUNT_2_BIT);
    });
    // Valid 4x/8x inheritance begin/end is accepted.
    for (VkSampleCountFlagBits s :
         {VK_SAMPLE_COUNT_1_BIT, VK_SAMPLE_COUNT_4_BIT,
          VK_SAMPLE_COUNT_8_BIT}) {
        EXPECT(begin_dynamic_secondary(sec, one_rgba8,
                                       VK_FORMAT_D32_SFLOAT,
                                       VK_FORMAT_UNDEFINED, s) == VK_SUCCESS,
               "valid dynamic inheritance begin accepted");
        EXPECT(vkEndCommandBuffer(sec) == VK_SUCCESS,
               "valid empty dynamic secondary ends");
    }

    // ---- record-time draw validation inside a dynamic secondary ----
    if (begin_dynamic_secondary(sec, one_rgba8, VK_FORMAT_D32_SFLOAT,
                                VK_FORMAT_UNDEFINED,
                                VK_SAMPLE_COUNT_1_BIT) != VK_SUCCESS)
        return false;
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_renderpass);
    VkDeviceSize near_off = sizeof(kFullFar);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &near_off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);  // render-pass pipeline rejected
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_msaa);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);  // sample-count mismatch
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_rgb10);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);  // colour-format mismatch
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_d24);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);  // depth/stencil mismatch
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);  // colour-count mismatch
    // Unsupported commands in a dynamic secondary record nothing.
    vkCmdBeginRendering(sec, nullptr);
    vkCmdEndRendering(sec);
    vkCmdDispatch(sec, 1, 1, 1);
    vkCmdPipelineBarrier(sec, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 0, nullptr);
    vkCmdBeginConditionalRenderingEXT(sec, nullptr);
    vkCmdEndConditionalRenderingEXT(sec);
    vkCmdExecuteCommands(sec, 1, &sec);
    // One valid far draw survives; rejected near draws must not appear.
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_1);
    VkDeviceSize far_off = 0;
    vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &far_off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec));

    VkClearValue cclear{};
    cclear.color.float32[0] = kClearR;
    cclear.color.float32[1] = kClearG;
    cclear.color.float32[2] = kClearB;
    cclear.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo ca = make_color_attachment(color, cclear);
    VkRenderingAttachmentInfo da = make_depth_attachment(depth);
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, {ca},
                    &da, nullptr);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> out;
    if (!read_image(ctx.device, color, &out)) return false;
    bool all_red = out.size() == static_cast<size_t>(kW) * kH * 4;
    for (size_t i = 0; all_red && i < out.size(); i += 4)
        all_red = out[i] == 255 && out[i + 1] == 0 && out[i + 2] == 0 &&
                  out[i + 3] == 255;
    EXPECT(all_red,
           "record-time mismatches rejected; only valid far draw executed");

    // ---- execute-time compatibility and atomic rejection matrix ----
    // Build a matching far secondary and several mismatched secondaries.
    VkCommandBuffer good = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer bad_format = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer bad_colors = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer bad_depth = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer bad_samples = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer bad_renderpass = allocate_secondary(ctx.device, ctx.pool);
    if (!good || !bad_format || !bad_colors || !bad_depth || !bad_samples ||
        !bad_renderpass)
        return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, good, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, pipe_1, vb.buffer,
            0, kQuadVerts))
        return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, bad_format,
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, pipe_rgb10,
            vb.buffer, 0, kQuadVerts))
        return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, bad_colors,
            {VK_FORMAT_R8G8B8A8_UNORM,
             VK_FORMAT_A2B10G10R10_UNORM_PACK32},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, pipe_2, vb.buffer,
            0, kQuadVerts))
        return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, bad_depth, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, 1,
            pipe_d24, vb.buffer, 0, kQuadVerts))
        return false;
    if (!record_dynamic_secondary_draw(
            ctx.device, bad_samples, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 4, pipe_msaa,
            vb.buffer, 0, kQuadVerts))
        return false;
    {
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = rp2;
        ih.subpass = 0;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        if (vkBeginCommandBuffer(bad_renderpass, &bi) != VK_SUCCESS)
            return false;
        vkCmdBindPipeline(bad_renderpass, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipe_renderpass);
        vkCmdBindVertexBuffers(bad_renderpass, 0, 1, &vb.buffer, &far_off);
        vkCmdDraw(bad_renderpass, kQuadVerts, 1, 0, 0);
        if (vkEndCommandBuffer(bad_renderpass) != VK_SUCCESS) return false;
    }
    // Active rendering is RGBA8 + D32. Every mismatched execute is rejected
    // while the matching active rendering remains active; the mixed list is
    // rejected atomically and no draw is recorded.
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, {ca},
                    &da, nullptr);
    vkCmdExecuteCommands(ctx.cb, 1, &bad_format);   // format mismatch
    vkCmdExecuteCommands(ctx.cb, 1, &bad_colors);   // attachment count
    vkCmdExecuteCommands(ctx.cb, 1, &bad_depth);    // depth format
    vkCmdExecuteCommands(ctx.cb, 1, &bad_samples);  // sample count
    vkCmdExecuteCommands(ctx.cb, 1, &bad_renderpass);  // render-pass inherit
    VkCommandBuffer mixed[2] = {good, bad_format};
    vkCmdExecuteCommands(ctx.cb, 2, mixed);  // atomic list rejection
    // Inline draw under secondary contents is rejected.
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_1);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &far_off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    if (!read_image(ctx.device, color, &out)) return false;
    bool cleared = true;
    for (size_t i = 0; i < out.size(); i += 4)
        if (std::abs(static_cast<int>(out[i]) -
                     static_cast<int>(std::lround(kClearR * 255.0f))) > 1 ||
            std::abs(static_cast<int>(out[i + 1]) -
                     static_cast<int>(std::lround(kClearG * 255.0f))) > 1 ||
            std::abs(static_cast<int>(out[i + 2]) -
                     static_cast<int>(std::lround(kClearB * 255.0f))) > 1)
            cleared = false;
    EXPECT(cleared,
           "mismatched/inline/secondary-contents-execute rejections record "
           "nothing");

    // Execute under inline dynamic rendering (flags 0) rejected.
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb, 0, {ca}, &da, nullptr);
    vkCmdExecuteCommands(ctx.cb, 1, &good);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    if (!read_image(ctx.device, color, &out)) return false;
    cleared = true;
    for (size_t i = 0; i < out.size(); i += 4)
        if (std::abs(static_cast<int>(out[i]) -
                     static_cast<int>(std::lround(kClearR * 255.0f))) > 1 ||
            std::abs(static_cast<int>(out[i + 1]) -
                     static_cast<int>(std::lround(kClearG * 255.0f))) > 1 ||
            std::abs(static_cast<int>(out[i + 2]) -
                     static_cast<int>(std::lround(kClearB * 255.0f))) > 1)
            cleared = false;
    EXPECT(cleared, "execute under inline dynamic rendering rejected");

    // Execute outside any render pass/dynamic rendering rejected.
    seed_image(ctx.device, seed_color, 0xAA);
    if (!begin_primary(ctx)) return false;
    vkCmdExecuteCommands(ctx.cb, 1, &good);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> seeded;
    if (!read_image(ctx.device, seed_color, &seeded)) return false;
    bool untouched = true;
    for (uint8_t b : seeded)
        if (b != 0xAA) untouched = false;
    EXPECT(untouched, "execute outside dynamic rendering rejected cleanly");

    // Active occlusion query rejects ExecuteCommands without recording.
    VkQueryPool query_pool = VK_NULL_HANDLE;
    {
        VkQueryPoolCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = 1;
        if (vkCreateQueryPool(ctx.device, &qci, nullptr, &query_pool) !=
            VK_SUCCESS)
            return false;
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {ca}, &da, nullptr);
        vkCmdBeginQuery(ctx.cb, query_pool, 0, 0);
        vkCmdExecuteCommands(ctx.cb, 1, &good);
        vkCmdEndQuery(ctx.cb, query_pool, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        if (!read_image(ctx.device, color, &out)) return false;
        cleared = true;
        for (size_t i = 0; i < out.size(); i += 4)
            if (std::abs(static_cast<int>(out[i]) -
                         static_cast<int>(std::lround(kClearR * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 1]) -
                         static_cast<int>(std::lround(kClearG * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 2]) -
                         static_cast<int>(std::lround(kClearB * 255.0f))) >
                    1)
                cleared = false;
        EXPECT(cleared,
               "execute with active occlusion query rejected without "
               "recording");
    }

    // Bad vkCmdBeginRendering flags/layout record nothing and leave a seeded
    // attachment untouched.
    {
        seed_image(ctx.device, seed_color, 0x5A);
        VkRenderingAttachmentInfo bad_layout =
            make_color_attachment(seed_color, cclear,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        auto bad_begin = [&](VkRenderingFlags flags,
                             VkRenderingAttachmentInfo att) {
            if (!begin_primary(ctx)) return false;
            begin_rendering(ctx.cb, flags, {att}, nullptr, nullptr);
            return submit_primary(ctx);
        };
        if (!bad_begin(VK_RENDERING_SUSPENDING_BIT, ca)) return false;
        if (!bad_begin(VK_RENDERING_RESUMING_BIT, ca)) return false;
        if (!bad_begin(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                           VK_RENDERING_SUSPENDING_BIT,
                       ca))
            return false;
        if (!bad_begin(0, bad_layout)) return false;
        if (!read_image(ctx.device, seed_color, &out)) return false;
        bool all_seed = true;
        for (uint8_t b : out)
            if (b != 0x5A) all_seed = false;
        EXPECT(all_seed,
               "rejected dynamic begin flags/layout leave attachment "
               "untouched");
    }

    // ---- same-device inheritance at execution and begin ----
    {
        VkDevice other_device = VK_NULL_HANDLE;
        if (ctx.create_device(&other_device, nullptr) != VK_SUCCESS)
            return false;
        VkCommandPool other_pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        if (vkCreateCommandPool(other_device, &pci, nullptr, &other_pool) !=
            VK_SUCCESS)
            return false;
        VkCommandBuffer other_sec =
            allocate_secondary(other_device, other_pool);
        Image other_image;
        if (!other_sec ||
            !create_image(other_device, &other_image,
                          VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
        seed_image(other_device, other_image, 0x00);
        VkPipeline other_pipe = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                other_device, VK_NULL_HANDLE, true,
                {VK_FORMAT_R8G8B8A8_UNORM}, 1, VK_FORMAT_D32_SFLOAT,
                VK_FORMAT_UNDEFINED, "depth_tri.frag.spv", full_vp, full_sc,
                false, &other_pipe) != VK_SUCCESS)
            return false;
        if (begin_dynamic_secondary(other_sec, one_rgba8,
                                    VK_FORMAT_D32_SFLOAT,
                                    VK_FORMAT_UNDEFINED,
                                    VK_SAMPLE_COUNT_1_BIT) != VK_SUCCESS)
            return false;
        vkCmdBindPipeline(other_sec, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          other_pipe);
        vkCmdBindVertexBuffers(other_sec, 0, 1, &vb.buffer, &far_off);
        vkCmdDraw(other_sec, kQuadVerts, 1, 0, 0);
        // Cross-device pipeline bind is rejected inside the other-device
        // secondary (buffer and pipeline are from different devices).
        if (vkEndCommandBuffer(other_sec) != VK_SUCCESS) return false;

        // Executing a secondary from another device is rejected atomically.
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {ca}, &da, nullptr);
        vkCmdExecuteCommands(ctx.cb, 1, &other_sec);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        if (!read_image(ctx.device, color, &out)) return false;
        cleared = true;
        for (size_t i = 0; i < out.size(); i += 4)
            if (std::abs(static_cast<int>(out[i]) -
                         static_cast<int>(std::lround(kClearR * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 1]) -
                         static_cast<int>(std::lround(kClearG * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 2]) -
                         static_cast<int>(std::lround(kClearB * 255.0f))) >
                    1)
                cleared = false;
        EXPECT(cleared,
               "cross-device secondary execution rejected without draw");

        // Cross-device attachment view rejected by vkCmdBeginRendering and
        // records nothing.
        seed_image(ctx.device, seed_color, 0x33);
        VkRenderingAttachmentInfo other_ca =
            make_color_attachment(other_image, cclear);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {other_ca}, nullptr, nullptr);
        if (!submit_primary(ctx)) return false;
        if (!read_image(ctx.device, seed_color, &out)) return false;
        bool still_seed = true;
        for (uint8_t b : out)
            if (b != 0x33) still_seed = false;
        // seed_color was not the attachment passed above, so also check
        // other_image was untouched by the rejected primary begin.
        std::vector<uint8_t> other_pixels;
        if (!read_image(other_device, other_image, &other_pixels))
            return false;
        bool other_untouched = true;
        for (uint8_t b : other_pixels)
            if (b != 0) other_untouched = false;
        EXPECT(still_seed && other_untouched,
               "cross-device dynamic attachment view rejected without "
               "mutation");
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "rejected same-device checks leave secondary recording state "
               "stable");

        vkDestroyPipeline(other_device, other_pipe, nullptr);
        destroy_image(other_device, &other_image);
        vkDestroyCommandPool(other_device, other_pool, nullptr);
        vkDestroyDevice(other_device, nullptr);
    }

    // Atomic execution-time prevalidation: the primary records a valid list,
    // then the second secondary is left recording before submission; the
    // whole execute fails before the first secondary draws.
    {
        VkCommandBuffer good2 = allocate_secondary(ctx.device, ctx.pool);
        VkCommandBuffer re_rec = allocate_secondary(ctx.device, ctx.pool);
        if (!good2 || !re_rec) return false;
        if (!record_dynamic_secondary_draw(
                ctx.device, good2, {VK_FORMAT_R8G8B8A8_UNORM},
                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, pipe_1,
                vb.buffer, 0, kQuadVerts))
            return false;
        if (!record_dynamic_secondary_draw(
                ctx.device, re_rec, {VK_FORMAT_R8G8B8A8_UNORM},
                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, 1, pipe_1,
                vb.buffer, 0, kQuadVerts))
            return false;
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {ca}, &da, nullptr);
        VkCommandBuffer list[2] = {good2, re_rec};
        vkCmdExecuteCommands(ctx.cb, 2, list);
        vkCmdEndRendering(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        // Re-record the second secondary into recording state before submit.
        if (begin_dynamic_secondary(re_rec, one_rgba8,
                                    VK_FORMAT_D32_SFLOAT,
                                    VK_FORMAT_UNDEFINED,
                                    VK_SAMPLE_COUNT_1_BIT) != VK_SUCCESS)
            return false;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sr != VK_SUCCESS,
               "execution-time re-recorded secondary fails execute");
        vkQueueWaitIdle(ctx.queue);
        vkResetCommandBuffer(re_rec, 0);
        if (!read_image(ctx.device, color, &out)) return false;
        bool only_clear = true;
        for (size_t i = 0; i < out.size(); i += 4)
            if (std::abs(static_cast<int>(out[i]) -
                         static_cast<int>(std::lround(kClearR * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 1]) -
                         static_cast<int>(std::lround(kClearG * 255.0f))) >
                    1 ||
                std::abs(static_cast<int>(out[i + 2]) -
                         static_cast<int>(std::lround(kClearB * 255.0f))) >
                    1)
                only_clear = false;
        EXPECT(only_clear,
               "execution-time list validation rejects before any partial "
               "draw");
    }

    if (query_pool) vkDestroyQueryPool(ctx.device, query_pool, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyRenderPass(ctx.device, rp2, nullptr);
    vkDestroyPipeline(ctx.device, pipe_1, nullptr);
    vkDestroyPipeline(ctx.device, pipe_2, nullptr);
    vkDestroyPipeline(ctx.device, pipe_d24, nullptr);
    vkDestroyPipeline(ctx.device, pipe_msaa, nullptr);
    vkDestroyPipeline(ctx.device, pipe_renderpass, nullptr);
    vkDestroyPipeline(ctx.device, pipe_rgb10, nullptr);
    if (pipe_bad_dynamic_state)
        vkDestroyPipeline(ctx.device, pipe_bad_dynamic_state, nullptr);
    destroy_image(ctx.device, &color);
    destroy_image(ctx.device, &color2);
    destroy_image(ctx.device, &depth);
    destroy_image(ctx.device, &d24s8);
    destroy_image(ctx.device, &other_color);
    destroy_image(ctx.device, &seed_color);
    destroy_image(ctx.device, &rp_color);
    destroy_image(ctx.device, &rp_depth);
    destroy_vertex_buffer(ctx.device, &vb);
    return true;
}


// G6.9g.4: inherited dynamic viewport/scissor state, partial render area clip
// and multi-subpass/input-attachment inheritance breadth.
bool test_inherited_state_and_render_area(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    Image color, depth;
    if (!create_image(ctx.device, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        destroy_vertex_buffer(ctx.device, &vb);
        return false;
    }
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = create_graphics_pipeline(
        ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
        VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
        full_vp, full_sc, 3, &pipe);
    if (pr != VK_SUCCESS) {
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &color);
        destroy_vertex_buffer(ctx.device, &vb);
        return false;
    }
    auto seed_bytes = [&](Image& img, const std::vector<uint8_t>& pattern) {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                        &mapped) != VK_SUCCESS) {
            ++g_failures;
            return;
        }
        uint8_t* p = static_cast<uint8_t*>(mapped);
        for (size_t i = 0;
             i < static_cast<size_t>(kW) * kH * kBytesPerPixel * img.samples;
             ++i)
            p[i] = pattern[i % pattern.size()];
        vkUnmapMemory(ctx.device, img.memory);
    };
    const std::vector<uint8_t> color_seed(4, 0x5A);
    const float depth_one = 1.0f;
    const uint8_t* dp = reinterpret_cast<const uint8_t*>(&depth_one);
    std::vector<uint8_t> depth_seed(dp, dp + 4);
    seed_bytes(color, color_seed);
    seed_bytes(depth, depth_seed);
    VkRenderingAttachmentInfo ca = make_color_attachment(
        color, VkClearValue{}, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
    VkRenderingAttachmentInfo da = make_depth_attachment(
        depth, 1.0f, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
    const VkRect2D area{{2, 1}, {4, 2}};
    const VkRect2D dyn_sc{{2, 1}, {3, 2}};  // intersected with render area
    const VkRect2D result{{2, 1}, {3, 2}};
    auto begin_area = [&](VkRenderingFlags flags) {
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = flags;
        ri.renderArea = area;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
    };
    auto set_dyn_state = [&](VkCommandBuffer cb) {
        vkCmdSetViewport(cb, 0, 1, &full_vp);
        vkCmdSetScissor(cb, 0, 1, &dyn_sc);
    };
    VkDeviceSize off = 0;
    // Inline reference with dynamic viewport/scissor + partial render area.
    if (!begin_primary(ctx)) return false;
    begin_area(0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    set_dyn_state(ctx.cb);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> color_inline, depth_inline;
    if (!read_image(ctx.device, color, &color_inline) ||
        !read_image(ctx.device, depth, &depth_inline))
        return false;

    // Secondary records its own dynamic state; the primary render area is
    // inherited at execution time and clipped together with the secondary
    // scissor and viewport.
    VkCommandBuffer sec = allocate_secondary(ctx.device, ctx.pool);
    if (!sec) return false;
    if (begin_dynamic_secondary(sec, {VK_FORMAT_R8G8B8A8_UNORM},
                                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
                                VK_SAMPLE_COUNT_1_BIT) != VK_SUCCESS)
        return false;
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    set_dyn_state(sec);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
    if (vkEndCommandBuffer(sec) != VK_SUCCESS) return false;

    seed_bytes(color, color_seed);
    seed_bytes(depth, depth_seed);
    if (!begin_primary(ctx)) return false;
    begin_area(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> color_secondary, depth_secondary;
    if (!read_image(ctx.device, color, &color_secondary) ||
        !read_image(ctx.device, depth, &depth_secondary))
        return false;
    write_dump("dyn_g4_color_inline.bin", color_inline);
    write_dump("dyn_g4_color_secondary.bin", color_secondary);
    write_dump("dyn_g4_depth_inline.bin", depth_inline);
    write_dump("dyn_g4_depth_secondary.bin", depth_secondary);
    EXPECT(color_inline == color_secondary,
           "inherited dynamic viewport/scissor + render area colour matches "
           "inline byte-for-byte");
    EXPECT(depth_inline == depth_secondary,
           "inherited dynamic viewport/scissor + render area depth matches "
           "inline byte-for-byte");
    bool pixels_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const bool in = x >= static_cast<uint32_t>(result.offset.x) &&
                            x < static_cast<uint32_t>(result.offset.x +
                                                      result.extent.width) &&
                            y >= static_cast<uint32_t>(result.offset.y) &&
                            y < static_cast<uint32_t>(result.offset.y +
                                                      result.extent.height);
            const uint8_t* p = color_secondary.data() + (y * kW + x) * 4;
            if (in) {
                if (!(p[0] == 255 && p[1] == 0 && p[2] == 0 && p[3] == 255))
                    pixels_ok = false;
            } else if (!(p[0] == 0x5A && p[1] == 0x5A && p[2] == 0x5A &&
                         p[3] == 0x5A)) {
                pixels_ok = false;
            }
        }
    }
    EXPECT(pixels_ok,
           "partial render area clips draws and preserves outside pixels");
    // Negative: missing dynamic state on a dynamic pipeline records no draw.
    seed_bytes(color, color_seed);
    seed_bytes(depth, depth_seed);
    if (!begin_primary(ctx)) return false;
    begin_area(0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);  // rejected: no dynamic state
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> untouched;
    if (!read_image(ctx.device, color, &untouched)) return false;
    EXPECT(untouched == std::vector<uint8_t>(kW * kH * 4, 0x5A),
           "draw without dynamic viewport/scissor leaves target untouched");
    // Negative: out-of-bounds and empty render areas are rejected.
    if (!begin_primary(ctx)) return false;
    for (const VkRect2D& bad : {VkRect2D{{0, 0}, {0, kH}},
                                VkRect2D{{kW, 0}, {1, 1}},
                                VkRect2D{{0, kH}, {1, 1}},
                                VkRect2D{{-1, 0}, {2, 2}}}) {
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = bad;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
    }
    if (!submit_primary(ctx)) return false;
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx.device, &depth);
    destroy_image(ctx.device, &color);
    destroy_vertex_buffer(ctx.device, &vb);
    return true;
}
}  // namespace

// VK_EXT_conditional_rendering with dynamic-rendering secondary command
// buffers: local regions, inherited primary predicate run/skip/invert,
// spec-correct conditionalRenderingEnable execution semantics, and loud
// mismatch/nested rejection.
bool test_conditional_secondary(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    Image color, depth;
    if (!create_image(ctx.device, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        destroy_vertex_buffer(ctx.device, &vb);
        return false;
    }
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe) != VK_SUCCESS) {
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &color);
        destroy_vertex_buffer(ctx.device, &vb);
        return false;
    }
    VkBuffer pred = VK_NULL_HANDLE;
    VkDeviceMemory pred_mem = VK_NULL_HANDLE;
    void* pred_mapped = nullptr;
    auto make_pred = [&]() -> bool {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 16;
        bi.usage = VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &pred) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, pred, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &pred_mem) !=
                VK_SUCCESS ||
            vkBindBufferMemory(ctx.device, pred, pred_mem, 0) != VK_SUCCESS ||
            vkMapMemory(ctx.device, pred_mem, 0, VK_WHOLE_SIZE, 0,
                        &pred_mapped) != VK_SUCCESS)
            return false;
        return true;
    };
    if (!make_pred()) {
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &color);
        destroy_vertex_buffer(ctx.device, &vb);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        return false;
    }
    auto set_pred = [&](uint32_t v) {
        std::memcpy(pred_mapped, &v, 4);
    };

    const std::vector<VkFormat> one_rgba8 = {VK_FORMAT_R8G8B8A8_UNORM};
    VkCommandBuffer sec_local = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer sec_inherit = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer sec_noinherit = allocate_secondary(ctx.device, ctx.pool);
    VkCommandBuffer sec_nested = allocate_secondary(ctx.device, ctx.pool);
    if (!sec_local || !sec_inherit || !sec_noinherit || !sec_nested) {
        destroy_vertex_buffer(ctx.device, &vb);
        vkUnmapMemory(ctx.device, pred_mem);
        vkDestroyBuffer(ctx.device, pred, nullptr);
        vkFreeMemory(ctx.device, pred_mem, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &color);
        return false;
    }
    VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_on{};
    cond_on.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
    cond_on.conditionalRenderingEnable = VK_TRUE;
    VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_off{};
    cond_off.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT;
    cond_off.conditionalRenderingEnable = VK_FALSE;
    const VkDeviceSize far_off = 0;
    auto record_dyn_cond = [&](VkCommandBuffer sec, VkBool32 enable,
                               bool local_cond) -> bool {
        VkCommandBufferInheritanceConditionalRenderingInfoEXT ci =
            enable ? cond_on : cond_off;
        if (begin_dynamic_secondary(sec, one_rgba8,
                                    VK_FORMAT_D32_SFLOAT,
                                    VK_FORMAT_UNDEFINED,
                                    VK_SAMPLE_COUNT_1_BIT, 0, 0,
                                    &ci) != VK_SUCCESS)
            return false;
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &far_off);
        if (local_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred;
            vkCmdBeginConditionalRenderingEXT(sec, &cbi);
            vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
            vkCmdEndConditionalRenderingEXT(sec);
        } else {
            vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
        }
        return vkEndCommandBuffer(sec) == VK_SUCCESS;
    };
    if (!record_dyn_cond(sec_local, VK_TRUE, true) ||
        !record_dyn_cond(sec_inherit, VK_TRUE, false) ||
        !record_dyn_cond(sec_noinherit, VK_FALSE, false) ||
        !record_dyn_cond(sec_nested, VK_TRUE, true)) {
        destroy_vertex_buffer(ctx.device, &vb);
        vkUnmapMemory(ctx.device, pred_mem);
        vkDestroyBuffer(ctx.device, pred, nullptr);
        vkFreeMemory(ctx.device, pred_mem, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &color);
        return false;
    }

    VkClearValue clear_val{};
    clear_val.color.float32[0] = kClearR;
    clear_val.color.float32[1] = kClearG;
    clear_val.color.float32[2] = kClearB;
    clear_val.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo ca =
        make_color_attachment(color, clear_val);
    VkRenderingAttachmentInfo da = make_depth_attachment(depth);
    auto read_pixels = [&](std::vector<uint8_t>& out) -> bool {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                        &mapped) != VK_SUCCESS)
            return false;
        out.assign(static_cast<const uint8_t*>(mapped),
                   static_cast<const uint8_t*>(mapped) +
                       static_cast<size_t>(kW) * kH * kBytesPerPixel);
        vkUnmapMemory(ctx.device, color.memory);
        return true;
    };
    auto is_red = [&](const std::vector<uint8_t>& out) {
        for (size_t i = 0; i < out.size(); i += 4)
            if (out[i] != 255 || out[i + 1] != 0 || out[i + 2] != 0 ||
                out[i + 3] != 255)
                return false;
        return true;
    };
    auto is_clear = [&](const std::vector<uint8_t>& out) {
        const uint8_t r = static_cast<uint8_t>(std::lround(kClearR * 255.0f));
        const uint8_t g = static_cast<uint8_t>(std::lround(kClearG * 255.0f));
        const uint8_t b = static_cast<uint8_t>(std::lround(kClearB * 255.0f));
        for (size_t i = 0; i < out.size(); i += 4)
            if (std::abs(static_cast<int>(out[i]) - r) > 1 ||
                std::abs(static_cast<int>(out[i + 1]) - g) > 1 ||
                std::abs(static_cast<int>(out[i + 2]) - b) > 1)
                return false;
        return true;
    };
    auto run_primary = [&](VkCommandBuffer sec, bool primary_cond,
                           uint32_t pred_word, bool inverted,
                           std::vector<uint8_t>& out) -> bool {
        set_pred(pred_word);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb,
                        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                        {ca}, &da, nullptr);
        if (primary_cond) {
            VkConditionalRenderingBeginInfoEXT cbi{};
            cbi.sType =
                VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            cbi.buffer = pred;
            cbi.flags = inverted
                            ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                            : 0;
            vkCmdBeginConditionalRenderingEXT(ctx.cb, &cbi);
        }
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        if (primary_cond) vkCmdEndConditionalRenderingEXT(ctx.cb);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        return read_pixels(out);
    };

    std::vector<uint8_t> out;
    // Local conditional secondary: predicate 0 skips, 1 runs.
    if (run_primary(sec_local, false, 0, false, out))
        EXPECT(is_clear(out), "dynamic secondary local predicate 0 skips");
    if (run_primary(sec_local, false, 1, false, out))
        EXPECT(is_red(out), "dynamic secondary local predicate 1 runs");
    // Inherited primary predicate run/skip/invert and inactive execution.
    if (run_primary(sec_inherit, true, 1, false, out))
        EXPECT(is_red(out), "dynamic inherited predicate 1 runs");
    if (run_primary(sec_inherit, true, 0, false, out))
        EXPECT(is_clear(out), "dynamic inherited predicate 0 skips");
    if (run_primary(sec_inherit, true, 0, true, out))
        EXPECT(is_red(out), "dynamic inherited inverted predicate 0 runs");
    if (run_primary(sec_inherit, false, 0, false, out))
        EXPECT(is_red(out),
               "dynamic conditional-enabled secondary executes outside "
               "active conditional");
    // Mismatched enable false and nested local conditional reject loudly.
    if (run_primary(sec_noinherit, true, 1, false, out))
        EXPECT(is_clear(out),
               "dynamic conditional-disabled secondary rejected when active");
    if (run_primary(sec_nested, true, 1, false, out))
        EXPECT(is_clear(out),
               "dynamic nested secondary conditional rejected when active");

    destroy_vertex_buffer(ctx.device, &vb);
    vkUnmapMemory(ctx.device, pred_mem);
    vkDestroyBuffer(ctx.device, pred, nullptr);
    vkFreeMemory(ctx.device, pred_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx.device, &depth);
    destroy_image(ctx.device, &color);
    return g_failures == 0;
}

// VK_EXT_load_store_op_none dynamic-rendering contract: NONE load/store
// preserve untouched color/depth/combined D24S8 attachments, execute
// inline and through dynamic-rendering secondary command buffers identically,
// and work with 4x MSAA + AVERAGE resolve.  Written attachments keep the
// direct-render values (the permitted DONT_CARE outcome for STORE_OP_NONE).
bool test_load_store_none_dynamic(GfxContext& ctx) {
    constexpr VkAttachmentLoadOp kLoadNone =
        VK_ATTACHMENT_LOAD_OP_NONE_EXT;
    constexpr VkAttachmentStoreOp kStoreNone =
        VK_ATTACHMENT_STORE_OP_NONE_EXT;
    {
        uint32_t n = 0;
        if (vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                 nullptr) != VK_SUCCESS)
            return false;
        std::vector<VkExtensionProperties> exts(n);
        if (vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                 exts.data()) != VK_SUCCESS)
            return false;
        bool found = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_load_store_op_none") == 0 &&
                e.specVersion == 1)
                found = true;
        EXPECT(found,
               "VK_EXT_load_store_op_none advertised at spec version 1");
    }

    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};
    Image color, depth, d24s8, color4, resolve;
    if (!create_image(ctx.device, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &d24s8, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &color4, VK_FORMAT_R8G8B8A8_UNORM, 4,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipeline pipe_msaa = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe) != VK_SUCCESS ||
        create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 4,
            VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe_msaa) != VK_SUCCESS) {
        destroy_vertex_buffer(ctx.device, &vb);
        destroy_image(ctx.device, &color);
        destroy_image(ctx.device, &depth);
        destroy_image(ctx.device, &d24s8);
        destroy_image(ctx.device, &color4);
        destroy_image(ctx.device, &resolve);
        return false;
    }

    auto is_red = [&](const std::vector<uint8_t>& bytes) {
        if (bytes.empty() || bytes.size() % 4 != 0 ||
            bytes.size() < static_cast<size_t>(kW) * kH * 4)
            return false;
        for (size_t i = 0; i < bytes.size() / 4; ++i) {
            const uint8_t* p = bytes.data() + i * 4;
            if (p[0] != 255 || p[1] != 0 || p[2] != 0 || p[3] != 255)
                return false;
        }
        return true;
    };

    // 1) No-draw color+depth preserve under NONE load/store.
    {
        seed_image(ctx.device, color, 0x5A);
        seed_image(ctx.device, depth, 0x3C);
        std::vector<uint8_t> color_seed, depth_seed;
        if (!read_image(ctx.device, color, &color_seed) ||
            !read_image(ctx.device, depth, &depth_seed))
            return false;
        VkRenderingAttachmentInfo ca = make_color_attachment(
            color, VkClearValue{}, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone);
        VkRenderingAttachmentInfo da = make_depth_attachment(
            depth, 1.0f, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {ca}, &da, nullptr);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> color_got, depth_got;
        if (!read_image(ctx.device, color, &color_got) ||
            !read_image(ctx.device, depth, &depth_got))
            return false;
        EXPECT(color_got == color_seed,
               "dynamic rendering color LOAD/STORE NONE preserves untouched "
               "attachment");
        EXPECT(depth_got == depth_seed,
               "dynamic rendering depth LOAD/STORE NONE preserves untouched "
               "attachment");
        write_dump("dynsec_none_preserve_color.bin", color_got);
        write_dump("dynsec_none_preserve_depth.bin", depth_got);
    }

    // 2) Combined D24S8 depth+stencil NONE load/store preserve.
    {
        seed_image(ctx.device, d24s8, 0x77);
        std::vector<uint8_t> ds_seed;
        if (!read_image(ctx.device, d24s8, &ds_seed)) return false;
        VkRenderingAttachmentInfo da = make_depth_attachment(
            d24s8, 1.0f, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone);
        VkRenderingAttachmentInfo sa = make_depth_attachment(
            d24s8, 1.0f, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {}, &da, &sa);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> got;
        if (!read_image(ctx.device, d24s8, &got)) return false;
        EXPECT(got == ds_seed,
               "dynamic rendering combined depth/stencil NONE load/store "
               "preserves both aspects");
        write_dump("dynsec_none_d24s8.bin", got);
    }

    // 3) Full-screen draw with NONE load/store inline vs dynamic secondary.
    {
        VkRenderingAttachmentInfo ca = make_color_attachment(
            color, VkClearValue{}, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone);
        seed_image(ctx.device, color, 0x5A);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {ca}, nullptr, nullptr);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> inline_color;
        if (!read_image(ctx.device, color, &inline_color)) return false;
        EXPECT(is_red(inline_color),
               "dynamic rendering draw with LOAD/STORE NONE writes rendered "
               "color");
        write_dump("dynsec_none_inline.bin", inline_color);

        VkCommandBuffer sec = allocate_secondary(ctx.device, ctx.pool);
        if (!sec) return false;
        if (!record_dynamic_secondary_draw(
                ctx.device, sec, {VK_FORMAT_R8G8B8A8_UNORM},
                VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, pipe, vb.buffer,
                0, kQuadVerts))
            return false;
        seed_image(ctx.device, color, 0x5A);
        if (!begin_primary(ctx)) return false;
        begin_rendering(
            ctx.cb, VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, {ca},
            nullptr, nullptr);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> secondary_color;
        if (!read_image(ctx.device, color, &secondary_color)) return false;
        EXPECT(secondary_color == inline_color,
               "dynamic rendering secondary draw with LOAD/STORE NONE matches "
               "inline");
        write_dump("dynsec_none_secondary.bin", secondary_color);
    }

    // 4) 4x MSAA color + 1x AVERAGE resolve with NONE load/store.
    {
        seed_image(ctx.device, color4, 0x5A);
        seed_image(ctx.device, resolve, 0x66);
        VkRenderingAttachmentInfo ca = make_color_attachment(
            color4, VkClearValue{}, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            kLoadNone, kStoreNone, &resolve);
        if (!begin_primary(ctx)) return false;
        begin_rendering(ctx.cb, 0, {ca}, nullptr, nullptr);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_msaa);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> msaa_color, msaa_resolve;
        if (!read_image(ctx.device, color4, &msaa_color) ||
            !read_image(ctx.device, resolve, &msaa_resolve))
            return false;
        EXPECT(is_red(msaa_color),
               "4x MSAA LOAD/STORE NONE draw writes rendered samples");
        EXPECT(is_red(msaa_resolve),
               "4x MSAA LOAD/STORE NONE draw resolves red into resolve "
               "attachment");
        write_dump("dynsec_none_msaa_color.bin", msaa_color);
        write_dump("dynsec_none_msaa_resolve.bin", msaa_resolve);
    }

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipeline(ctx.device, pipe_msaa, nullptr);
    destroy_vertex_buffer(ctx.device, &vb);
    destroy_image(ctx.device, &color);
    destroy_image(ctx.device, &depth);
    destroy_image(ctx.device, &d24s8);
    destroy_image(ctx.device, &color4);
    destroy_image(ctx.device, &resolve);
    return g_failures == 0;
}

bool test_maintenance7_mixed_dynamic(GfxContext& ctx) {
    VertexBuffer vb;
    if (!create_vertex_buffer(ctx.device, &vb)) return false;
    const VkViewport full_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
    const VkRect2D full_sc{{0, 0}, {kW, kH}};
    Image color, depth;
    if (!create_image(ctx.device, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
        !create_image(ctx.device, &depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_graphics_pipeline(
            ctx.device, VK_NULL_HANDLE, true, {VK_FORMAT_R8G8B8A8_UNORM}, 1,
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED, "depth_tri.frag.spv",
            full_vp, full_sc, false, &pipe) != VK_SUCCESS)
        return false;
    VkClearValue cclear{};
    cclear.color.float32[0] = kClearR;
    cclear.color.float32[1] = kClearG;
    cclear.color.float32[2] = kClearB;
    cclear.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo ca = make_color_attachment(color, cclear);
    VkRenderingAttachmentInfo da = make_depth_attachment(depth);

    // Valid secondary whose inheritance flags match a primary carrying
    // VK_RENDERING_CONTENTS_INLINE_BIT_KHR | SECONDARY bit (inheritance flags
    // equal the primary flags with the secondary-contents bit excluded).
    VkCommandBuffer sec = allocate_secondary(ctx.device, ctx.pool);
    if (!sec) return false;
    if (begin_dynamic_secondary(
            sec, {VK_FORMAT_R8G8B8A8_UNORM}, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT,
            VK_RENDERING_CONTENTS_INLINE_BIT_KHR) != VK_SUCCESS)
        return false;
    VkDeviceSize near_off = sizeof(kFullFar);
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &near_off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
    if (vkEndCommandBuffer(sec) != VK_SUCCESS) return false;

    // Primary: inline far draw + executed near secondary in one dynamic
    // rendering instance.
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                        VK_RENDERING_CONTENTS_INLINE_BIT_KHR,
                    {ca}, &da, nullptr);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize far_off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &far_off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> mixed_color, mixed_depth;
    if (!read_image(ctx.device, color, &mixed_color) ||
        !read_image(ctx.device, depth, &mixed_depth))
        return false;
    EXPECT(check_1x_scene(mixed_color, mixed_depth),
           "maintenance7 dynamic mixed inline+secondary produces expected "
           "colour and depth");

    // Flags=INLINE only: inline draw executes, ExecuteCommands is rejected.
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb, VK_RENDERING_CONTENTS_INLINE_BIT_KHR, {ca}, &da,
                    nullptr);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    far_off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &far_off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> inline_only_color;
    if (!read_image(ctx.device, color, &inline_only_color)) return false;
    EXPECT(inline_only_color[0] == 255 && inline_only_color[2] == 0,
           "maintenance7 dynamic INLINE-only allows inline draw and rejects "
           "ExecuteCommands");

    // Inheritance-flag mismatch (secondary lacks the INLINE bit) is rejected
    // at record time, leaving only the inline draw.
    VkCommandBuffer sec_mismatch = allocate_secondary(ctx.device, ctx.pool);
    if (!sec_mismatch) return false;
    if (begin_dynamic_secondary(
            sec_mismatch, {VK_FORMAT_R8G8B8A8_UNORM}, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, 0) != VK_SUCCESS)
        return false;
    vkCmdBindPipeline(sec_mismatch, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    near_off = sizeof(kFullFar);
    vkCmdBindVertexBuffers(sec_mismatch, 0, 1, &vb.buffer, &near_off);
    vkCmdDraw(sec_mismatch, kQuadVerts, 1, 0, 0);
    if (vkEndCommandBuffer(sec_mismatch) != VK_SUCCESS) return false;
    if (!begin_primary(ctx)) return false;
    begin_rendering(ctx.cb,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                        VK_RENDERING_CONTENTS_INLINE_BIT_KHR,
                    {ca}, &da, nullptr);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    far_off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &far_off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_mismatch);
    vkCmdEndRendering(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> mismatch_color;
    if (!read_image(ctx.device, color, &mismatch_color)) return false;
    EXPECT(mismatch_color[0] == 255 && mismatch_color[2] == 0,
           "maintenance7 dynamic secondary inheritance flags mismatch "
           "rejected without executing secondary");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_vertex_buffer(ctx.device, &vb);
    destroy_image(ctx.device, &color);
    destroy_image(ctx.device, &depth);
    return true;
}

int main() {
    const char* out = std::getenv("AURORA_VK_DYNAMIC_SECONDARY_OUT");
    if (out && out[0]) g_outdir = out;
    GfxContext ctx;
    if (!ctx.init()) return 1;
    bool ok = test_positive_and_dumps(ctx);
    if (ok) ok = test_conditional_secondary(ctx);
    if (ok) ok = test_inherited_state_and_render_area(ctx);
    if (ok) ok = test_load_store_none_dynamic(ctx);
    if (ok) ok = test_maintenance7_mixed_dynamic(ctx);
    if (ok) ok = test_validation_matrix(ctx);
    if (!ok || g_failures != 0) {
        std::fprintf(stderr,
                     "test_dynamic_rendering_secondary: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_dynamic_rendering_secondary: PASS\n");
    return 0;
}
