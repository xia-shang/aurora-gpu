// Core Vulkan 1.1 multiview tests for the Aurora ICD (RefBackend and RTL).
//
// Covers render-pass/legacy/RP2 viewMask, dynamic-rendering viewMask,
// broadcast to 2D-array colour/depth attachments, gl_ViewIndex in vertex and
// fragment stages, the fragment gl_Layer input, per-view load/CLEAR,
// multi-subpass view masks, multi-view input attachments, 4x RGBA32F
// multiview MSAA with render-pass and explicit array resolves, feature/property
// reporting, view offsets/correlation masks, maxMultiviewInstanceIndex, and
// loud rejection of unsupported geometry/tessellation multiview, multiview
// Layer outputs, invalid masks, too-small array views and 8x RGBA32F MSAA,
// plus vertex-stage BuiltIn Layer output routing into base-layer-offset views.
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

#define CHECK_BOOL(expr)                                                    \
    do {                                                                    \
        if (!(expr)) {                                                      \
            std::fprintf(stderr, "FAIL: %s returned false (%s:%d)\n",       \
                         #expr, __FILE__, __LINE__);                        \
            ++g_failures;                                                   \
            return false;                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 4;
constexpr uint32_t kLayers = 4;
constexpr size_t kLayerBytes = static_cast<size_t>(kW) * kH * 4;

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool multiview = true;

    bool init(bool enable_multiview) {
        multiview = enable_multiview;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceMultiviewFeatures mv{};
        mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
        mv.multiview = enable_multiview ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.shaderOutputViewportIndex = VK_TRUE;
        v12.shaderOutputLayer = VK_TRUE;
        VkPhysicalDeviceDynamicRenderingFeatures dr{};
        dr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        dr.dynamicRendering = VK_TRUE;
        v12.pNext = &dr;
        mv.pNext = &v12;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &mv;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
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
        if (device) {
            vkDeviceWaitIdle(device);
            if (cb) {
                VkCommandBuffer c = cb;
                vkFreeCommandBuffers(device, pool, 1, &c);
            }
            if (pool) vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t layers = 1;
    uint32_t samples = 1;
    uint32_t bpp = 4;
    size_t layer_bytes = 0;
};

uint32_t sample_count_bits(VkSampleCountFlagBits s) {
    switch (s) {
        case VK_SAMPLE_COUNT_4_BIT: return 4;
        case VK_SAMPLE_COUNT_8_BIT: return 8;
        default: return 1;
    }
}

uint32_t format_bpp(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM: return 1;
        case VK_FORMAT_R8G8_UNORM: return 2;
        case VK_FORMAT_R16G16B16A16_UNORM: return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
        default: return 4;
    }
}


bool make_array_image(Ctx& ctx, Image* out, VkFormat format,
                      uint32_t layers, VkImageUsageFlags usage,
                      VkImageAspectFlags aspect, uint32_t view_layers = 0,
                      VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = layers;
    ii.samples = samples;
    ii.tiling = (samples != VK_SAMPLE_COUNT_1_BIT &&
                 format == VK_FORMAT_R32G32B32A32_SFLOAT)
                    ? VK_IMAGE_TILING_OPTIMAL
                    : VK_IMAGE_TILING_LINEAR;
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
    vi.viewType =
        layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0,
                           view_layers ? view_layers : layers};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->layers = layers;
    out->samples = sample_count_bits(samples);
    out->bpp = format_bpp(format);
    out->layer_bytes =
        static_cast<size_t>(kW) * kH * out->bpp * out->samples;
    return true;
}

bool make_color_image(Ctx& ctx, Image* out, uint32_t layers = kLayers) {
    return make_array_image(
        ctx, out, VK_FORMAT_R8G8B8A8_UNORM, layers,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
}

bool make_depth_image(Ctx& ctx, Image* out, uint32_t layers = kLayers) {
    return make_array_image(
        ctx, out, VK_FORMAT_D32_SFLOAT, layers,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool read_layers(Ctx& ctx, const Image& img, std::vector<uint8_t>* out) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p));
    const size_t bytes = img.layer_bytes * img.layers;
    out->assign(static_cast<const uint8_t*>(p),
                static_cast<const uint8_t*>(p) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

bool fill_image(Ctx& ctx, const Image& img, uint8_t byte) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memset(p, byte, img.layer_bytes * img.layers);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

bool dump_file(const char* env, const char* name,
               const std::vector<uint8_t>& data) {
    const char* dir = std::getenv(env);
    if (!dir || !dir[0]) return true;
    const std::string path = std::string(dir) + "/" + name;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
    return f.good();
}

VkShaderModule load_module(Ctx& ctx, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "missing shader %s\n", path.c_str());
        return VK_NULL_HANDLE;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = bytes.size();
    si.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

struct PipelineBundle {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE;
    VkShaderModule fs = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    std::vector<VkPipeline> pipelines;
};

void destroy_pipeline_bundle(Ctx& ctx, PipelineBundle* b) {
    for (VkPipeline p : b->pipelines)
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    if (b->rp) vkDestroyRenderPass(ctx.device, b->rp, nullptr);
    if (b->fs) vkDestroyShaderModule(ctx.device, b->fs, nullptr);
    if (b->vs) vkDestroyShaderModule(ctx.device, b->vs, nullptr);
    if (b->layout) vkDestroyPipelineLayout(ctx.device, b->layout, nullptr);
    *b = PipelineBundle{};
}

bool make_layout(Ctx& ctx, VkPipelineLayout* out) {
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    return vkCreatePipelineLayout(ctx.device, &pli, nullptr, out) ==
           VK_SUCCESS;
}

bool make_pipeline(Ctx& ctx, VkPipelineLayout layout, VkShaderModule vs,
                   VkShaderModule fs, VkRenderPass rp, uint32_t subpass,
                   uint32_t view_mask, VkPipeline* out,
                   VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                   VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM,
                   bool depth_test = true) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH),
                  0.0f, 1.0f};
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
    ms.rasterizationSamples = samples;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineRenderingCreateInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ri.viewMask = view_mask;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &color_format;
    ri.depthAttachmentFormat =
        depth_test ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = rp == VK_NULL_HANDLE ? &ri : nullptr;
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
    gp.subpass = subpass;
    VkResult r =
        vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp, nullptr,
                                  out);
    if (r != VK_SUCCESS) *out = VK_NULL_HANDLE;
    return r == VK_SUCCESS;
}

bool create_renderpass(Ctx& ctx, const std::vector<uint32_t>& view_masks,
                       bool rp2, bool depth, bool clear_only,
                       const uint32_t* correlated, uint32_t correlated_count,
                       int32_t view_offset, VkRenderPass* out) {
    VkAttachmentDescription atts[2]{};
    uint32_t att_count = 0;
    atts[att_count].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[att_count].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[att_count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[att_count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[att_count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[att_count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[att_count].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts[att_count].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ++att_count;
    if (depth) {
        atts[att_count].format = VK_FORMAT_D32_SFLOAT;
        atts[att_count].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[att_count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[att_count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[att_count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[att_count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[att_count].initialLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        atts[att_count].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ++att_count;
    }
    (void)clear_only;
    std::vector<VkSubpassDescription> subs(view_masks.size());
    std::vector<VkSubpassDescription2> subs2(view_masks.size());
    VkAttachmentReference cref{
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference2 cref2{
        VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 0,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT};
    VkAttachmentReference2 dref2{
        VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr, 1,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT};
    for (size_t s = 0; s < view_masks.size(); ++s) {
        subs[s] = {};
        subs[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[s].colorAttachmentCount = 1;
        subs[s].pColorAttachments = &cref;
        subs[s].pDepthStencilAttachment = depth ? &dref : nullptr;
        subs2[s] = {};
        subs2[s].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        subs2[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs2[s].viewMask = view_masks[s];
        subs2[s].colorAttachmentCount = 1;
        subs2[s].pColorAttachments = &cref2;
        subs2[s].pDepthStencilAttachment = depth ? &dref2 : nullptr;
    }
    if (rp2) {
        std::vector<VkSubpassDependency2> deps;
        if (view_masks.size() > 1 && view_masks.front() != 0) {
            for (size_t s = 0; s < view_masks.size(); ++s) {
                VkSubpassDependency2 d{};
                d.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
                d.srcSubpass = static_cast<uint32_t>(s);
                d.dstSubpass =
                    static_cast<uint32_t>((s + 1 == view_masks.size())
                                              ? s
                                              : s + 1);
                d.srcStageMask =
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                d.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                d.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                d.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
                d.dependencyFlags =
                    VK_DEPENDENCY_VIEW_LOCAL_BIT |
                    (s + 1 == view_masks.size() ? VK_DEPENDENCY_BY_REGION_BIT
                                                : 0);
                d.viewOffset = view_offset;
                deps.push_back(d);
            }
        }
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = att_count;
        rpi.pAttachments = nullptr;  // populated below for RP2
        VkAttachmentDescription2 atts2[2]{};
        for (uint32_t i = 0; i < att_count; ++i) {
            atts2[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            atts2[i].format = atts[i].format;
            atts2[i].samples = atts[i].samples;
            atts2[i].loadOp = atts[i].loadOp;
            atts2[i].storeOp = atts[i].storeOp;
            atts2[i].stencilLoadOp = atts[i].stencilLoadOp;
            atts2[i].stencilStoreOp = atts[i].stencilStoreOp;
            atts2[i].initialLayout = atts[i].initialLayout;
            atts2[i].finalLayout = atts[i].finalLayout;
        }
        rpi.pAttachments = atts2;
        rpi.subpassCount = static_cast<uint32_t>(subs2.size());
        rpi.pSubpasses = subs2.data();
        rpi.dependencyCount = static_cast<uint32_t>(deps.size());
        rpi.pDependencies = deps.empty() ? nullptr : deps.data();
        rpi.correlatedViewMaskCount = correlated_count;
        rpi.pCorrelatedViewMasks = correlated;
        return vkCreateRenderPass2(ctx.device, &rpi, nullptr, out) ==
               VK_SUCCESS;
    }
    std::vector<VkSubpassDependency> deps;
    if (view_masks.size() > 1 && view_masks.front() != 0) {
        for (size_t s = 0; s < view_masks.size(); ++s) {
            VkSubpassDependency d{};
            d.srcSubpass = static_cast<uint32_t>(s);
            d.dstSubpass =
                static_cast<uint32_t>((s + 1 == view_masks.size()) ? s
                                                                   : s + 1);
            d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            d.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            d.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            d.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
            d.dependencyFlags =
                VK_DEPENDENCY_VIEW_LOCAL_BIT |
                (s + 1 == view_masks.size() ? VK_DEPENDENCY_BY_REGION_BIT
                                            : 0);
            deps.push_back(d);
        }
    }
    VkRenderPassMultiviewCreateInfo mv{};
    mv.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO;
    mv.subpassCount = static_cast<uint32_t>(view_masks.size());
    mv.pViewMasks = view_masks.data();
    mv.dependencyCount = static_cast<uint32_t>(deps.size());
    if (!deps.empty()) {
        std::vector<int32_t> offsets(deps.size(), view_offset);
        mv.pViewOffsets = offsets.data();
        // pViewOffsets must remain alive during the call below.
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.pNext = &mv;
        rpi.attachmentCount = att_count;
        rpi.pAttachments = atts;
        rpi.subpassCount = static_cast<uint32_t>(subs.size());
        rpi.pSubpasses = subs.data();
        rpi.dependencyCount = static_cast<uint32_t>(deps.size());
        rpi.pDependencies = deps.data();
        return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) ==
               VK_SUCCESS;
    }
    mv.correlationMaskCount = correlated_count;
    mv.pCorrelationMasks = correlated;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pNext = &mv;
    rpi.attachmentCount = att_count;
    rpi.pAttachments = atts;
    rpi.subpassCount = static_cast<uint32_t>(subs.size());
    rpi.pSubpasses = subs.data();
    return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

bool submit(Ctx& ctx) {
    VkCommandBuffer cb = ctx.cb;
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

bool begin_cb(Ctx& ctx) {
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool expected_pixel(uint32_t view, uint8_t* rgba) {
    rgba[0] = static_cast<uint8_t>(std::lround(view * 0.25 * 255.0));
    rgba[1] = 128;
    rgba[2] = static_cast<uint8_t>(std::lround(view * 0.25 * 255.0));
    rgba[3] = 255;
    return true;
}

bool check_layers(const std::vector<uint8_t>& data,
                  const std::vector<uint32_t>& view_masks,
                  uint8_t untouched = 0) {
    // For each layer, determine whether any subpass mask contains it; if not
    // expect the seeded value, otherwise expect the per-view colour.
    uint32_t union_mask = 0;
    for (uint32_t m : view_masks) union_mask |= m;
    for (uint32_t l = 0; l < kLayers; ++l) {
        uint8_t want[4]{};
        if ((union_mask & (1u << l)) != 0)
            expected_pixel(l, want);
        else
            want[0] = want[1] = want[2] = want[3] = untouched;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const uint8_t* p = data.data() + l * kLayerBytes +
                                   (y * kW + x) * 4;
                if (std::abs(int(p[0]) - int(want[0])) > 1 ||
                    std::abs(int(p[1]) - int(want[1])) > 1 ||
                    std::abs(int(p[2]) - int(want[2])) > 1 ||
                    std::abs(int(p[3]) - int(want[3])) > 1) {
                    std::fprintf(stderr,
                                 "FAIL: layer %u pixel (%u,%u) = %u,%u,%u,%u "
                                 "expected %u,%u,%u,%u\n",
                                 l, x, y, p[0], p[1], p[2], p[3], want[0],
                                 want[1], want[2], want[3]);
                    ++g_failures;
                    return false;
                }
            }
        }
    }
    return true;
}

bool run_renderpass_case(Ctx& ctx, const Image& color, const Image& depth,
                         VkShaderModule vs, VkShaderModule fs,
                         const std::vector<uint32_t>& masks, bool rp2,
                         const char* dump_name) {
    PipelineBundle b;
    CHECK_BOOL(make_layout(ctx, &b.layout));
    VkRenderPass rp = VK_NULL_HANDLE;
    EXPECT(create_renderpass(ctx, masks, rp2, true, false, nullptr, 0, 0,
                             &rp),
           "multiview render pass created");
    if (!rp) return false;
    b.rp = rp;
    for (uint32_t s = 0; s < masks.size(); ++s) {
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(ctx, b.layout, vs, fs, rp, s, 0, &p),
               "render-pass subpass pipeline created");
        b.pipelines.push_back(p);
    }
    VkImageView views[2] = {color.view, depth.view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) == VK_SUCCESS,
           "multiview framebuffer created");
    CHECK_BOOL(fill_image(ctx, color, 0x55));
    CHECK_BOOL(begin_cb(ctx));
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    for (uint32_t s = 0; s < masks.size(); ++s) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          b.pipelines[s]);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        if (s + 1 < masks.size())
            vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
    }
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_pipeline_bundle(ctx, &b);
    std::vector<uint8_t> data;
    if (!read_layers(ctx, color, &data)) return false;
    if (!check_layers(data, masks, 0x55)) return false;
    return dump_file("AURORA_VK_MULTIVIEW_OUT", dump_name, data);
}

bool run_dynamic_case(Ctx& ctx, const Image& color, const Image& depth,
                      VkShaderModule vs, VkShaderModule fs,
                      uint32_t mask = 0xA) {
    PipelineBundle b;
    CHECK_BOOL(make_layout(ctx, &b.layout));
    EXPECT(make_pipeline(ctx, b.layout, vs, fs, VK_NULL_HANDLE, 0, mask,
                         &b.pipelines.emplace_back()),
           "dynamic multiview pipeline created");
    CHECK_BOOL(fill_image(ctx, color, 0x55));
    CHECK_BOOL(begin_cb(ctx));
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[3] = 1.0f;
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    // The spec ignores layerCount when viewMask is non-zero; CTS passes the
    // array size here, so accept and ignore it (write one layer per view).
    ri.layerCount = kLayers;
    ri.viewMask = mask;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      b.pipelines[0]);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    destroy_pipeline_bundle(ctx, &b);
    std::vector<uint8_t> data;
    if (!read_layers(ctx, color, &data)) return false;
    // Per the Vulkan multiview broadcast rule, clear/draw operations touch
    // only views whose bit is set in viewMask; layers 0 and 2 keep the seed.
    const uint32_t union_mask = mask;
    for (uint32_t l = 0; l < kLayers; ++l) {
        uint8_t want[4];
        if (union_mask & (1u << l)) {
            expected_pixel(l, want);
        } else {
            want[0] = want[1] = want[2] = want[3] = 0x55;
        }
        const uint8_t* p = data.data() + l * kLayerBytes;
        if (std::abs(int(p[0]) - int(want[0])) > 1 ||
            std::abs(int(p[1]) - int(want[1])) > 1 ||
            std::abs(int(p[2]) - int(want[2])) > 1 ||
            std::abs(int(p[3]) - int(want[3])) > 1) {
            std::fprintf(stderr,
                         "FAIL: dynamic layer %u px = %u,%u,%u,%u expected "
                         "%u,%u,%u,%u\n",
                         l, p[0], p[1], p[2], p[3], want[0], want[1], want[2],
                         want[3]);
            ++g_failures;
            return false;
        }
    }
    return dump_file("AURORA_VK_MULTIVIEW_OUT", "dynamic.bin", data);
}

bool run_clear_case(Ctx& ctx, const Image& color, uint32_t mask = 0xF) {
    PipelineBundle b;
    CHECK_BOOL(make_layout(ctx, &b.layout));
    VkRenderPass rp = VK_NULL_HANDLE;
    EXPECT(create_renderpass(ctx, {mask}, false, false, true, nullptr, 0, 0,
                             &rp),
           "multiview clear render pass created");
    if (!rp) return false;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &color.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) == VK_SUCCESS,
           "multiview clear framebuffer created");
    CHECK_BOOL(fill_image(ctx, color, 0x55));
    CHECK_BOOL(begin_cb(ctx));
    VkClearValue cv{};
    cv.color.float32[1] = 1.0f;
    cv.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &cv;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_pipeline_bundle(ctx, &b);
    std::vector<uint8_t> data;
    if (!read_layers(ctx, color, &data)) return false;
    for (size_t i = 0; i < data.size(); i += 4) {
        const uint32_t layer =
            static_cast<uint32_t>(i / kLayerBytes);
        const bool cleared = (mask & (1u << layer)) != 0;
        const uint8_t want[4] = {
            static_cast<uint8_t>(cleared ? 0 : 0x55),
            static_cast<uint8_t>(cleared ? 255 : 0x55),
            static_cast<uint8_t>(cleared ? 0 : 0x55),
            static_cast<uint8_t>(cleared ? 255 : 0x55)};
        if (data[i] != want[0] || data[i + 1] != want[1] ||
            data[i + 2] != want[2] || data[i + 3] != want[3]) {
            std::fprintf(stderr,
                         "FAIL: multiview clear layer %u byte %zu = "
                         "%u,%u,%u,%u expected %u,%u,%u,%u\n",
                         layer, i, data[i], data[i + 1], data[i + 2],
                         data[i + 3], want[0], want[1], want[2], want[3]);
            ++g_failures;
            return false;
        }
    }
    return dump_file("AURORA_VK_MULTIVIEW_OUT", "clear.bin", data);
}

bool create_msaa_multiview_renderpass(Ctx& ctx, VkFormat color_format,
                                      VkFormat depth_format, uint32_t view_mask,
                                      bool with_resolve, VkRenderPass* out) {
    VkAttachmentDescription2 att[3]{};
    att[0].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    att[0].format = color_format;
    att[0].samples = VK_SAMPLE_COUNT_4_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att[1].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    att[1].format = depth_format;
    att[1].samples = VK_SAMPLE_COUNT_4_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t count = 2;
    if (with_resolve) {
        att[2].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        att[2].format = color_format;
        att[2].samples = VK_SAMPLE_COUNT_1_BIT;
        att[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[2].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        count = 3;
    }
    VkAttachmentReference2 cref{};
    cref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    cref.attachment = 0;
    cref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    cref.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkAttachmentReference2 dref{};
    dref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    dref.attachment = 1;
    dref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    dref.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    VkAttachmentReference2 rref{};
    rref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    rref.attachment = 2;
    rref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    rref.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkSubpassDescription2 sub{};
    sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.viewMask = view_mask;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    if (with_resolve) sub.pResolveAttachments = &rref;
    VkRenderPassCreateInfo2 rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
    rpi.attachmentCount = count;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    return vkCreateRenderPass2(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

bool create_input_renderpass(Ctx& ctx, VkFormat color_format,
                             VkFormat input_format, uint32_t view_mask,
                             VkAttachmentLoadOp input_load,
                             VkImageLayout input_ref_layout,
                             VkSampleCountFlagBits input_samples,
                             VkRenderPass* out) {
    VkAttachmentDescription att[2]{};
    att[0].format = color_format;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att[1].format = input_format;
    att[1].samples = input_samples;
    att[1].loadOp = input_load;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    att[1].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference cref{0,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference iref{1, input_ref_layout};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.inputAttachmentCount = 1;
    sub.pInputAttachments = &iref;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    VkRenderPassMultiviewCreateInfo mv{};
    mv.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO;
    mv.subpassCount = 1;
    mv.pViewMasks = &view_mask;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pNext = &mv;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

bool create_dependency_renderpass(Ctx& ctx, bool rp2, uint32_t view_mask,
                                  VkDependencyFlags flags, int32_t view_offset,
                                  bool self_dep, bool external_dep,
                                  VkRenderPass* out) {
    const uint32_t subpass_count = (self_dep || external_dep) ? 1u : 2u;
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const int32_t src_sub =
        external_dep ? VK_SUBPASS_EXTERNAL : 0;
    const int32_t dst_sub = (self_dep || external_dep) ? 0 : 1;
    if (rp2) {
        VkAttachmentDescription2 att2{};
        att2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        att2.format = att.format;
        att2.samples = att.samples;
        att2.loadOp = att.loadOp;
        att2.storeOp = att.storeOp;
        att2.stencilLoadOp = att.stencilLoadOp;
        att2.stencilStoreOp = att.stencilStoreOp;
        att2.initialLayout = att.initialLayout;
        att2.finalLayout = att.finalLayout;
        VkAttachmentReference2 cref2{};
        cref2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        cref2.attachment = 0;
        cref2.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        cref2.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkSubpassDescription2 subs[2]{};
        for (uint32_t i = 0; i < subpass_count; ++i) {
            subs[i].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            subs[i].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subs[i].viewMask = view_mask;
            subs[i].colorAttachmentCount = 1;
            subs[i].pColorAttachments = &cref2;
        }
        VkSubpassDependency2 dep{};
        dep.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
        dep.srcSubpass = static_cast<uint32_t>(src_sub);
        dep.dstSubpass = static_cast<uint32_t>(dst_sub);
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        dep.dependencyFlags = flags;
        dep.viewOffset = view_offset;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att2;
        rpi.subpassCount = subpass_count;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        return vkCreateRenderPass2(ctx.device, &rpi, nullptr, out) ==
               VK_SUCCESS;
    }
    VkSubpassDescription subs[2]{};
    for (uint32_t i = 0; i < subpass_count; ++i) {
        subs[i].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[i].colorAttachmentCount = 1;
        subs[i].pColorAttachments = &cref;
    }
    uint32_t masks[2] = {view_mask, view_mask};
    VkSubpassDependency dep{};
    dep.srcSubpass = static_cast<uint32_t>(src_sub);
    dep.dstSubpass = static_cast<uint32_t>(dst_sub);
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    dep.dependencyFlags = flags;
    VkRenderPassMultiviewCreateInfo mv{};
    mv.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO;
    mv.subpassCount = subpass_count;
    mv.pViewMasks = masks;
    mv.dependencyCount = 1;
    mv.pViewOffsets = &view_offset;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pNext = &mv;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = subpass_count;
    rpi.pSubpasses = subs;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
}

bool check_rgba32f_layers(Ctx& ctx, const Image& img, const char* dump_name,
                          uint32_t view_mask) {
    std::vector<uint8_t> data;
    if (!read_layers(ctx, img, &data)) return false;
    for (uint32_t l = 0; l < img.layers; ++l) {
        if ((view_mask & (1u << l)) == 0) continue;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const float expected[4] = {
                    l * 0.25f, 0.5f, l * 0.25f, 1.0f};
                const size_t off =
                    l * img.layer_bytes + (y * kW + x) * 16;
                for (int c = 0; c < 4; ++c) {
                    float v = 0.0f;
                    std::memcpy(&v, data.data() + off + 4 * c, 4);
                    if (std::fabs(v - expected[c]) > 1e-5f) {
                        std::fprintf(stderr,
                                     "FAIL: RGBA32F resolve layer %u pixel "
                                     "(%u,%u) ch %d = %.9g expected %.9g\n",
                                     l, x, y, c, v, expected[c]);
                        ++g_failures;
                        return false;
                    }
                }
            }
        }
    }
    return dump_file("AURORA_VK_MULTIVIEW_OUT", dump_name, data);
}

bool run_msaa_multiview_case(Ctx& ctx, VkShaderModule msaa_vs,
                             VkShaderModule msaa_fs, bool quick) {
    const uint32_t view_mask = quick ? 0x3u : 0xFu;
    Image msaa{}, resolved{}, depth{};
    if (!make_array_image(ctx, &msaa, VK_FORMAT_R32G32B32A32_SFLOAT,
                          kLayers,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0,
                          VK_SAMPLE_COUNT_4_BIT) ||
        !make_array_image(ctx, &resolved, VK_FORMAT_R32G32B32A32_SFLOAT,
                          kLayers,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT) ||
        !make_array_image(ctx, &depth, VK_FORMAT_D32_SFLOAT, kLayers,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                          VK_SAMPLE_COUNT_4_BIT)) {
        std::fprintf(stderr, "FAIL: RGBA32F multiview MSAA image creation\n");
        destroy_image(ctx, &msaa);
        destroy_image(ctx, &resolved);
        destroy_image(ctx, &depth);
        return false;
    }
    bool ok = true;
    PipelineBundle b;
    VkRenderPass rp = VK_NULL_HANDLE;
    CHECK_BOOL(fill_image(ctx, resolved, 0x5A));
    if (!make_layout(ctx, &b.layout) ||
        !create_msaa_multiview_renderpass(
            ctx, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_D32_SFLOAT,
            view_mask, true, &rp)) {
        std::fprintf(stderr, "FAIL: RGBA32F MSAA render pass creation\n");
        ok = false;
    }
    b.rp = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (ok) {
        if (!make_pipeline(ctx, b.layout, msaa_vs, msaa_fs, rp, 0, 0,
                           &pipe, VK_SAMPLE_COUNT_4_BIT,
                           VK_FORMAT_R32G32B32A32_SFLOAT)) {
            std::fprintf(stderr, "FAIL: RGBA32F MSAA pipeline creation\n");
            ok = false;
        } else {
            b.pipelines.push_back(pipe);
        }
    }
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (ok) {
        VkImageView views[3] = {msaa.view, depth.view, resolved.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 3;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
            VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: RGBA32F MSAA framebuffer creation\n");
            ok = false;
        }
    }
    if (ok) {
        if (!begin_cb(ctx)) ok = false;
        if (ok) {
            VkClearValue clears[3]{};
            clears[0].color.float32[0] = 9.0f;
            clears[0].color.float32[1] = 9.0f;
            clears[0].color.float32[2] = 9.0f;
            clears[0].color.float32[3] = 9.0f;
            clears[1].depthStencil.depth = 1.0f;
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {kW, kH}};
            rbi.clearValueCount = 3;
            rbi.pClearValues = clears;
            vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdDraw(ctx.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cb);
            ok = submit(ctx);
        }
        if (ok) {
            EXPECT(check_rgba32f_layers(
                       ctx, resolved, "msaa_renderpass_resolve.bin",
                       view_mask),
                   "multiview 4x RGBA32F render-pass resolve layers");
        }
        // Explicit array resolve through the new per-layer resolve path.
        if (ok) {
            if (!begin_cb(ctx)) ok = false;
            if (ok) {
                VkImageResolve region{};
                const uint32_t resolve_layers = quick ? 2u : kLayers;
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                                         resolve_layers};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                                         resolve_layers};
                region.extent = {kW, kH, 1};
                vkCmdResolveImage(
                    ctx.cb, msaa.image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resolved.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                ok = submit(ctx);
            }
            if (ok) {
                EXPECT(check_rgba32f_layers(
                           ctx, resolved, "msaa_explicit_resolve.bin",
                           view_mask),
                       "multiview 4x RGBA32F explicit array resolve layers");
            }
        }
    }
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_pipeline_bundle(ctx, &b);
    destroy_image(ctx, &msaa);
    destroy_image(ctx, &resolved);
    destroy_image(ctx, &depth);
    return ok;
}

bool fill_input_pattern(Ctx& ctx, Image& img) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p));
    uint8_t* bytes = static_cast<uint8_t*>(p);
    for (uint32_t l = 0; l < img.layers; ++l) {
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                uint8_t* dst = bytes + l * img.layer_bytes +
                               (y * kW + x) * 4;
                dst[0] = static_cast<uint8_t>((l * 41 + x * 7 + y * 3 + 11) &
                                              0xFF);
                dst[1] = static_cast<uint8_t>(128);
                dst[2] = static_cast<uint8_t>((60 + l * 40 + x * 2) & 0xFF);
                dst[3] = 255;
            }
        }
    }
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

bool run_input_attachment_case(Ctx& ctx, VkShaderModule vs,
                               VkShaderModule input_fs, bool quick) {
    const uint32_t view_mask = quick ? 0x3u : 0xFu;
    Image color{}, input{};
    if (!make_color_image(ctx, &color) || !make_color_image(ctx, &input) ||
        !fill_image(ctx, color, 0x5A) || !fill_input_pattern(ctx, input)) {
        std::fprintf(stderr, "FAIL: multiview input attachment image setup\n");
        destroy_image(ctx, &color);
        destroy_image(ctx, &input);
        return false;
    }
    bool ok = true;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_input_renderpass(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_R8G8B8A8_UNORM, view_mask,
                                 VK_ATTACHMENT_LOAD_OP_LOAD,
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 VK_SAMPLE_COUNT_1_BIT, &rp)) {
        std::fprintf(stderr, "FAIL: multiview input attachment render pass\n");
        ok = false;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = 1;
        dli.pBindings = &binding;
        if (vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl) !=
            VK_SUCCESS) {
            ok = false;
        }
        if (ok) {
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &dsl;
            if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout) !=
                VK_SUCCESS)
                ok = false;
        }
        if (ok) {
            VkDescriptorPoolSize ps{};
            ps.type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            ps.descriptorCount = 1;
            VkDescriptorPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets = 1;
            pci.poolSizeCount = 1;
            pci.pPoolSizes = &ps;
            if (vkCreateDescriptorPool(ctx.device, &pci, nullptr, &pool) !=
                VK_SUCCESS)
                ok = false;
        }
        if (ok) {
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &dsl;
            if (vkAllocateDescriptorSets(ctx.device, &ai, &set) !=
                VK_SUCCESS)
                ok = false;
        }
        if (ok) {
            VkDescriptorImageInfo di{};
            di.imageView = input.view;
            di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            w.pImageInfo = &di;
            vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        }
        if (ok &&
            !make_pipeline(ctx, layout, vs, input_fs, rp, 0, 0, &pipe,
                           VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                           false)) {
            std::fprintf(stderr,
                         "FAIL: multiview input attachment pipeline\n");
            ok = false;
        }
        if (ok) {
            VkImageView views[2] = {color.view, input.view};
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 2;
            fbi.pAttachments = views;
            fbi.width = kW;
            fbi.height = kH;
            fbi.layers = 1;
            if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
                VK_SUCCESS)
                ok = false;
        }
    }
    if (ok) {
        if (!begin_cb(ctx)) ok = false;
        if (ok) {
            VkClearValue clears[2]{};
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {kW, kH}};
            rbi.clearValueCount = 2;
            rbi.pClearValues = clears;
            vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindDescriptorSets(ctx.cb,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                    0, 1, &set, 0, nullptr);
            vkCmdDraw(ctx.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cb);
            ok = submit(ctx);
        }
        if (ok) {
            std::vector<uint8_t> out;
            if (!read_layers(ctx, color, &out)) ok = false;
            uint8_t input_bytes[4 * kLayers * kW * kH]{};
            // Compute the expected input pattern directly.
            for (uint32_t l = 0; l < kLayers; ++l) {
                for (uint32_t y = 0; y < kH; ++y) {
                    for (uint32_t x = 0; x < kW; ++x) {
                        uint8_t* d = input_bytes +
                                     (l * kW * kH + y * kW + x) * 4;
                        d[0] = static_cast<uint8_t>(
                            (l * 41 + x * 7 + y * 3 + 11) & 0xFF);
                        d[1] = 128;
                        d[2] = static_cast<uint8_t>(
                            (60 + l * 40 + x * 2) & 0xFF);
                        d[3] = 255;
                    }
                }
            }
            if (ok) {
                for (uint32_t l = 0; l < kLayers && ok; ++l) {
                    if ((view_mask & (1u << l)) == 0) continue;
                    const uint8_t expected_g = static_cast<uint8_t>(
                        std::lround(l * 0.25 * 255.0));
                    for (uint32_t y = 0; y < kH && ok; ++y) {
                        for (uint32_t x = 0; x < kW && ok; ++x) {
                            const uint8_t* src = input_bytes +
                                                 (l * kW * kH + y * kW + x) * 4;
                            const uint8_t* p = out.data() +
                                               l * color.layer_bytes +
                                               (y * kW + x) * 4;
                            if (std::abs(int(p[0]) - int(src[0])) > 1 ||
                                std::abs(int(p[1]) - int(expected_g)) > 1 ||
                                std::abs(int(p[2]) - int(src[2])) > 1 ||
                                p[3] != 255) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: multiview input attachment "
                                    "layer %u pixel (%u,%u) = "
                                    "%u,%u,%u,%u expected "
                                    "%u,%u,%u,255\n",
                                    l, x, y, p[0], p[1], p[2], p[3],
                                    src[0], expected_g, src[2]);
                                ++g_failures;
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (ok)
                EXPECT(dump_file("AURORA_VK_MULTIVIEW_OUT",
                                 "input_attachment.bin", out),
                       "dump multiview input attachment output");
        }
    }
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &color);
    destroy_image(ctx, &input);
    return ok;
}

bool make_base_layer_view(Ctx& ctx, const Image& img, uint32_t base_layer,
                          uint32_t layer_count, VkImageView* out) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = img.format;
    vi.subresourceRange = {img.format == VK_FORMAT_D32_SFLOAT
                               ? VK_IMAGE_ASPECT_DEPTH_BIT
                               : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, base_layer, layer_count};
    if (vkCreateImageView(ctx.device, &vi, nullptr, out) != VK_SUCCESS)
        return false;
    return true;
}

bool check_layered_color(const std::vector<uint8_t>& data,
                         uint32_t base_layer, bool clear_other_layers,
                         uint8_t seed_byte) {
    const uint8_t clear_px[4] = {64, 128, 191, 255};
    const uint8_t draw_px[4] = {0, 128, 0, 255};
    for (uint32_t l = 0; l < kLayers; ++l) {
        const uint8_t* want = nullptr;
        uint8_t seed_px[4] = {seed_byte, seed_byte, seed_byte, seed_byte};
        if (l < base_layer || l >= base_layer + 3)
            want = seed_px;
        else if (l == base_layer)
            want = draw_px;
        else
            want = clear_other_layers ? clear_px : seed_px;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            const uint8_t* p = data.data() + l * kLayerBytes + i * 4;
            if (std::abs(int(p[0]) - int(want[0])) > 1 ||
                std::abs(int(p[1]) - int(want[1])) > 1 ||
                std::abs(int(p[2]) - int(want[2])) > 1 ||
                std::abs(int(p[3]) - int(want[3])) > 1) {
                std::fprintf(stderr,
                             "FAIL: layered color layer %u px %u = "
                             "%u,%u,%u,%u expected %u,%u,%u,%u\n",
                             l, i, p[0], p[1], p[2], p[3], want[0], want[1],
                             want[2], want[3]);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

bool run_layered_non_multiview_cases(Ctx& ctx, VkShaderModule vs,
                                     VkShaderModule fs) {
    Image color{}, depth{};
    if (!make_color_image(ctx, &color) || !make_depth_image(ctx, &depth))
        return false;
    const uint32_t base_layer = 1;
    const uint32_t layer_count = 3;
    VkImageView color_base = VK_NULL_HANDLE, depth_base = VK_NULL_HANDLE;
    if (!make_base_layer_view(ctx, color, base_layer, layer_count,
                              &color_base) ||
        !make_base_layer_view(ctx, depth, base_layer, layer_count,
                              &depth_base)) {
        if (color_base) vkDestroyImageView(ctx.device, color_base, nullptr);
        if (depth_base) vkDestroyImageView(ctx.device, depth_base, nullptr);
        destroy_image(ctx, &color);
        destroy_image(ctx, &depth);
        return false;
    }

    PipelineBundle b;
    CHECK_BOOL(make_layout(ctx, &b.layout));
    CHECK_BOOL(make_pipeline(ctx, b.layout, vs, fs, VK_NULL_HANDLE, 0, 0,
                             &b.pipelines.emplace_back(), VK_SAMPLE_COUNT_1_BIT,
                             VK_FORMAT_R8G8B8A8_UNORM, true));

    auto dynamic_run = [&](VkAttachmentLoadOp color_load, uint8_t seed,
                           const char* dump_name,
                           std::vector<uint8_t>* out_data) -> bool {
        CHECK_BOOL(fill_image(ctx, color, seed));
        CHECK_BOOL(fill_image(ctx, depth, 0xE7));
        CHECK_BOOL(begin_cb(ctx));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color_base;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = color_load;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.5f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth_base;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = layer_count;
        ri.viewMask = 0;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          b.pipelines[0]);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> data;
        if (!read_layers(ctx, color, &data)) return false;
        if (!check_layered_color(
                data, base_layer,
                color_load == VK_ATTACHMENT_LOAD_OP_CLEAR, seed))
            return false;
        if (out_data) *out_data = data;
        return dump_file("AURORA_VK_MULTIVIEW_OUT", dump_name, data);
    };
    std::vector<uint8_t> layered_inline_clear;
    if (!dynamic_run(VK_ATTACHMENT_LOAD_OP_CLEAR, 0xEE,
                     "layered_dynamic_clear.bin", &layered_inline_clear) ||
        !dynamic_run(VK_ATTACHMENT_LOAD_OP_LOAD, 0x77,
                     "layered_dynamic_load.bin", nullptr))
        return false;

    // Layered non-multiview dynamic rendering with
    // VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT: the secondary
    // records a layered ClearAttachments and a default layer-0 draw, and the
    // primary layerCount governs execution.  Output must match inline exactly.
    {
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = ctx.pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cbai.commandBufferCount = 1;
        CHECK_BOOL(vkAllocateCommandBuffers(ctx.device, &cbai, &sec) ==
                   VK_SUCCESS);
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkCommandBufferInheritanceRenderingInfo iri{};
        iri.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        iri.colorAttachmentCount = 1;
        iri.pColorAttachmentFormats = &fmt;
        iri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = VK_NULL_HANDLE;
        ih.framebuffer = VK_NULL_HANDLE;
        ih.pNext = &iri;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        CHECK_BOOL(vkBeginCommandBuffer(sec, &sbi) == VK_SUCCESS);
        VkClearAttachment catt{};
        catt.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        catt.colorAttachment = 0;
        catt.clearValue.color.float32[0] = 0.25f;
        catt.clearValue.color.float32[1] = 0.5f;
        catt.clearValue.color.float32[2] = 0.75f;
        catt.clearValue.color.float32[3] = 1.0f;
        VkClearRect crect{};
        crect.rect = {{0, 0}, {kW, kH}};
        crect.baseArrayLayer = 0;
        crect.layerCount = layer_count;
        vkCmdClearAttachments(sec, 1, &catt, 1, &crect);
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          b.pipelines[0]);
        vkCmdDraw(sec, 3, 1, 0, 0);
        CHECK_BOOL(vkEndCommandBuffer(sec) == VK_SUCCESS);
        CHECK_BOOL(fill_image(ctx, color, 0xEE));
        CHECK_BOOL(fill_image(ctx, depth, 0xE7));
        CHECK_BOOL(begin_cb(ctx));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color_base;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.5f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth_base;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = layer_count;
        ri.viewMask = 0;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdExecuteCommands(ctx.cb, 1, &sec);
        vkCmdEndRendering(ctx.cb);
        CHECK_BOOL(submit(ctx));
        std::vector<uint8_t> data;
        CHECK_BOOL(read_layers(ctx, color, &data));
        CHECK_BOOL(check_layered_color(data, base_layer, true, 0xEE));
        EXPECT(data == layered_inline_clear,
               "layered dynamic secondary clear/draw matches inline "
               "byte-for-byte");
        CHECK_BOOL(dump_file("AURORA_VK_MULTIVIEW_OUT",
                             "layered_dynamic_secondary.bin", data));
    }

    // Render-pass layered non-multiview clear + default layer-0 draw.
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        if (!create_renderpass(ctx, {0}, false, true, false, nullptr, 0, 0,
                               &rp))
            return false;
        VkImageView views[2] = {color_base, depth_base};
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 2;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = layer_count;
        const VkResult fbr = vkCreateFramebuffer(ctx.device, &fbi, nullptr,
                                                 &fb);
        EXPECT(fbr == VK_SUCCESS,
               "layered framebuffer layers=3 created");
        // layers > 256 rejected loudly.
        VkFramebuffer too_many = VK_NULL_HANDLE;
        VkFramebufferCreateInfo bad_fbi = fbi;
        bad_fbi.layers = 257;
        EXPECT(vkCreateFramebuffer(ctx.device, &bad_fbi, nullptr, &too_many) !=
                   VK_SUCCESS,
               "framebuffer layers=257 rejected");
        if (too_many) vkDestroyFramebuffer(ctx.device, too_many, nullptr);
        if (fb) {
            PipelineBundle rb;
            CHECK_BOOL(make_layout(ctx, &rb.layout));
            CHECK_BOOL(make_pipeline(
                ctx, rb.layout, vs, fs, rp, 0, 0,
                &rb.pipelines.emplace_back(), VK_SAMPLE_COUNT_1_BIT,
                VK_FORMAT_R8G8B8A8_UNORM, true));
            CHECK_BOOL(fill_image(ctx, color, 0xEE));
            CHECK_BOOL(fill_image(ctx, depth, 0xE7));
            CHECK_BOOL(begin_cb(ctx));
            VkClearValue cvs[2]{};
            cvs[0].color.float32[0] = 0.25f;
            cvs[0].color.float32[1] = 0.5f;
            cvs[0].color.float32[2] = 0.75f;
            cvs[0].color.float32[3] = 1.0f;
            cvs[1].depthStencil.depth = 1.0f;
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {kW, kH}};
            rbi.clearValueCount = 2;
            rbi.pClearValues = cvs;
            vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              rb.pipelines[0]);
            vkCmdDraw(ctx.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cb);
            if (!submit(ctx)) return false;
            std::vector<uint8_t> data;
            if (!read_layers(ctx, color, &data)) return false;
            if (!check_layered_color(data, base_layer, true, 0xEE))
                return false;
            if (!dump_file("AURORA_VK_MULTIVIEW_OUT",
                           "layered_renderpass.bin", data))
                return false;
            const std::vector<uint8_t> renderpass_inline = data;

            // Layered render-pass secondary command buffers: an inherited
            // framebuffer secondary and a null-framebuffer secondary that
            // records a layered ClearAttachments both execute identically to
            // inline.
            {
                VkCommandBuffer sec_fb = VK_NULL_HANDLE;
                VkCommandBuffer sec_null = VK_NULL_HANDLE;
                VkCommandBufferAllocateInfo cbai{};
                cbai.sType =
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                cbai.commandPool = ctx.pool;
                cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
                cbai.commandBufferCount = 1;
                CHECK_BOOL(vkAllocateCommandBuffers(ctx.device, &cbai,
                                                    &sec_fb) == VK_SUCCESS);
                CHECK_BOOL(vkAllocateCommandBuffers(ctx.device, &cbai,
                                                    &sec_null) ==
                           VK_SUCCESS);
                auto begin_rp_sec = [&](VkCommandBuffer s,
                                        VkFramebuffer ifb) {
                    VkCommandBufferInheritanceInfo ih{};
                    ih.sType =
                        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
                    ih.renderPass = rp;
                    ih.subpass = 0;
                    ih.framebuffer = ifb;
                    VkCommandBufferBeginInfo sbi{};
                    sbi.sType =
                        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    sbi.flags =
                        VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
                    sbi.pInheritanceInfo = &ih;
                    return vkBeginCommandBuffer(s, &sbi) == VK_SUCCESS;
                };
                CHECK_BOOL(begin_rp_sec(sec_fb, fb));
                vkCmdBindPipeline(sec_fb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  rb.pipelines[0]);
                vkCmdDraw(sec_fb, 3, 1, 0, 0);
                CHECK_BOOL(vkEndCommandBuffer(sec_fb) == VK_SUCCESS);
                CHECK_BOOL(begin_rp_sec(sec_null, VK_NULL_HANDLE));
                VkClearAttachment catt{};
                catt.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                catt.colorAttachment = 0;
                catt.clearValue.color.float32[0] = 0.25f;
                catt.clearValue.color.float32[1] = 0.5f;
                catt.clearValue.color.float32[2] = 0.75f;
                catt.clearValue.color.float32[3] = 1.0f;
                VkClearRect crect{};
                crect.rect = {{0, 0}, {kW, kH}};
                crect.baseArrayLayer = 0;
                crect.layerCount = layer_count;
                vkCmdClearAttachments(sec_null, 1, &catt, 1, &crect);
                vkCmdBindPipeline(sec_null, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  rb.pipelines[0]);
                vkCmdDraw(sec_null, 3, 1, 0, 0);
                CHECK_BOOL(vkEndCommandBuffer(sec_null) == VK_SUCCESS);
                CHECK_BOOL(fill_image(ctx, color, 0xEE));
                CHECK_BOOL(fill_image(ctx, depth, 0xE7));
                CHECK_BOOL(begin_cb(ctx));
                vkCmdBeginRenderPass(
                    ctx.cb, &rbi,
                    VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
                VkCommandBuffer secs[2] = {sec_null, sec_fb};
                vkCmdExecuteCommands(ctx.cb, 2, secs);
                vkCmdEndRenderPass(ctx.cb);
                CHECK_BOOL(submit(ctx));
                std::vector<uint8_t> sdata;
                CHECK_BOOL(read_layers(ctx, color, &sdata));
                CHECK_BOOL(check_layered_color(sdata, base_layer, true,
                                               0xEE));
                EXPECT(sdata == renderpass_inline,
                       "layered render-pass secondary clear/draw matches "
                       "inline byte-for-byte");
                CHECK_BOOL(dump_file("AURORA_VK_MULTIVIEW_OUT",
                                     "layered_renderpass_secondary.bin",
                                     sdata));
            }

            // Mismatched inherited framebuffer layer count is rejected loudly
            // at vkCmdExecuteCommands and records no draw.
            {
                VkFramebuffer fb_alt = VK_NULL_HANDLE;
                VkFramebufferCreateInfo alt_fbi = fbi;
                alt_fbi.layers = layer_count - 1;
                CHECK_BOOL(vkCreateFramebuffer(ctx.device, &alt_fbi, nullptr,
                                               &fb_alt) == VK_SUCCESS);
                VkCommandBuffer sec_mismatch = VK_NULL_HANDLE;
                VkCommandBufferAllocateInfo cbai{};
                cbai.sType =
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                cbai.commandPool = ctx.pool;
                cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
                cbai.commandBufferCount = 1;
                CHECK_BOOL(vkAllocateCommandBuffers(ctx.device, &cbai,
                                                    &sec_mismatch) ==
                           VK_SUCCESS);
                VkCommandBufferInheritanceInfo ih{};
                ih.sType =
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
                ih.renderPass = rp;
                ih.subpass = 0;
                ih.framebuffer = fb_alt;
                VkCommandBufferBeginInfo sbi{};
                sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                sbi.flags =
                    VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
                sbi.pInheritanceInfo = &ih;
                CHECK_BOOL(vkBeginCommandBuffer(sec_mismatch, &sbi) ==
                           VK_SUCCESS);
                vkCmdBindPipeline(sec_mismatch,
                                  VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  rb.pipelines[0]);
                vkCmdDraw(sec_mismatch, 3, 1, 0, 0);
                CHECK_BOOL(vkEndCommandBuffer(sec_mismatch) == VK_SUCCESS);
                CHECK_BOOL(fill_image(ctx, color, 0xEE));
                CHECK_BOOL(fill_image(ctx, depth, 0xE7));
                CHECK_BOOL(begin_cb(ctx));
                vkCmdBeginRenderPass(
                    ctx.cb, &rbi,
                    VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
                vkCmdExecuteCommands(ctx.cb, 1, &sec_mismatch);
                vkCmdEndRenderPass(ctx.cb);
                CHECK_BOOL(submit(ctx));
                std::vector<uint8_t> mdata;
                CHECK_BOOL(read_layers(ctx, color, &mdata));
                // Only the render-pass CLEAR colour remains in every relative
                // layer; the mismatched secondary draw was not recorded.
                const uint8_t clear_px[4] = {64, 128, 191, 255};
                for (uint32_t l = base_layer;
                     l < base_layer + layer_count; ++l) {
                    for (uint32_t i = 0; i < kW * kH; ++i) {
                        const uint8_t* q =
                            mdata.data() + l * kLayerBytes + i * 4;
                        if (std::abs(int(q[0]) - int(clear_px[0])) > 1 ||
                            std::abs(int(q[1]) - int(clear_px[1])) > 1 ||
                            std::abs(int(q[2]) - int(clear_px[2])) > 1 ||
                            std::abs(int(q[3]) - int(clear_px[3])) > 1) {
                            ++g_failures;
                            std::fprintf(
                                stderr,
                                "FAIL: mismatched inherited framebuffer "
                                "layers drew into layer %u\n",
                                l);
                            return false;
                        }
                    }
                }
                vkDestroyFramebuffer(ctx.device, fb_alt, nullptr);
            }
            destroy_pipeline_bundle(ctx, &rb);
        }
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    }

    // Layered dynamic rendering negative: too few view layers and zero
    // layerCount are rejected without touching seeded memory.
    {
        CHECK_BOOL(fill_image(ctx, color, 0x5A));
        CHECK_BOOL(begin_cb(ctx));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color_base;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        for (uint32_t bad_layers :
             {0u, layer_count + 1, 257u}) {
            ri.layerCount = bad_layers;
            vkCmdBeginRendering(ctx.cb, &ri);
            vkCmdEndRendering(ctx.cb);
        }
        // Invalid layered dynamic rendering with the secondary contents bit
        // is rejected at vkCmdBeginRendering as well.
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        for (uint32_t bad_layers :
             {0u, layer_count + 1, 257u}) {
            ri.layerCount = bad_layers;
            vkCmdBeginRendering(ctx.cb, &ri);
            vkCmdEndRendering(ctx.cb);
        }
        // Multiview dynamic rendering with secondary contents remains a loud
        // begin-time rejection in the bounded subset.
        ri.viewMask = 0x3;
        ri.layerCount = 1;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
        ri.viewMask = 0;
        ri.flags = 0;
        if (!submit(ctx)) return false;
        std::vector<uint8_t> data;
        if (!read_layers(ctx, color, &data)) return false;
        for (uint8_t b : data)
            if (b != 0x5A) {
                ++g_failures;
                std::fprintf(stderr,
                             "FAIL: rejected layered rendering modified image\n");
                return false;
            }
    }

    destroy_pipeline_bundle(ctx, &b);
    if (color_base) vkDestroyImageView(ctx.device, color_base, nullptr);
    if (depth_base) vkDestroyImageView(ctx.device, depth_base, nullptr);
    destroy_image(ctx, &color);
    destroy_image(ctx, &depth);
    return true;
}

bool check_shader_layer_pixels(const std::vector<uint8_t>& data,
                               const char* label) {
    for (uint32_t img_layer = 0; img_layer < 5; ++img_layer) {
        uint8_t want[4];
        if (img_layer == 0) {
            want[0] = want[1] = want[2] = want[3] = 0xEE;
        } else {
            const uint32_t rel = img_layer - 1;
            want[0] = static_cast<uint8_t>(std::lround(rel * 0.25 * 255.0));
            want[1] = 128;
            want[2] =
                static_cast<uint8_t>(std::lround(rel / 8.0 * 255.0));
            want[3] = 255;
        }
        for (uint32_t i = 0; i < kW * kH; ++i) {
            const uint8_t* p = data.data() + img_layer * kLayerBytes + i * 4;
            if (std::abs(int(p[0]) - int(want[0])) > 1 ||
                std::abs(int(p[1]) - int(want[1])) > 1 ||
                std::abs(int(p[2]) - int(want[2])) > 1 ||
                std::abs(int(p[3]) - int(want[3])) > 1) {
                std::fprintf(stderr,
                             "FAIL: shader %s layer %u px %u = "
                             "%u,%u,%u,%u expected %u,%u,%u,%u\n",
                             label, img_layer, i, p[0], p[1], p[2], p[3],
                             want[0], want[1], want[2], want[3]);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

// Vertex-stage BuiltIn Layer output routes fragments to the selected relative
// framebuffer layer through a baseArrayLayer-offset 2D_ARRAY view, discards
// out-of-range layer values, and supplies the selected layer to the fragment
// gl_Layer input.
bool run_shader_layer_cases(Ctx& ctx) {
    Image color{};
    if (!make_array_image(
            ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 5,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    VkImageView base_view = VK_NULL_HANDLE;
    if (!make_base_layer_view(ctx, color, 1, 4, &base_view)) {
        destroy_image(ctx, &color);
        return false;
    }
    VkShaderModule vs = load_module(
        ctx, std::string(AURORA_SPV_DIR) + "/layer_indexed.vert.spv");
    VkShaderModule fs = load_module(
        ctx, std::string(AURORA_SPV_DIR) + "/layer_read.frag.spv");
    if (!vs || !fs) {
        if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
        vkDestroyImageView(ctx.device, base_view, nullptr);
        destroy_image(ctx, &color);
        return false;
    }
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipeline pipe_rp = VK_NULL_HANDLE;
    VkPipeline pipe_dyn = VK_NULL_HANDLE;
    bool ok = make_layout(ctx, &layout);
    if (ok)
        ok = create_renderpass(ctx, {0}, false, false, false, nullptr, 0, 0,
                               &rp);
    if (ok) {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &base_view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 4;
        ok = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) == VK_SUCCESS;
    }
    if (ok)
        ok = make_pipeline(ctx, layout, vs, fs, rp, 0, 0, &pipe_rp,
                           VK_SAMPLE_COUNT_1_BIT,
                           VK_FORMAT_R8G8B8A8_UNORM, false);
    if (ok)
        ok = make_pipeline(ctx, layout, vs, fs, VK_NULL_HANDLE, 0, 0,
                           &pipe_dyn, VK_SAMPLE_COUNT_1_BIT,
                           VK_FORMAT_R8G8B8A8_UNORM, false);
    if (!ok) {
        if (pipe_dyn) vkDestroyPipeline(ctx.device, pipe_dyn, nullptr);
        if (pipe_rp) vkDestroyPipeline(ctx.device, pipe_rp, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
        vkDestroyImageView(ctx.device, base_view, nullptr);
        destroy_image(ctx, &color);
        return false;
    }

    // Render-pass case (loadOp CLEAR on every relative framebuffer layer).
    ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkClearValue cv{};
        cv.color.float32[0] = 0.25f;
        cv.color.float32[1] = 0.5f;
        cv.color.float32[2] = 0.75f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &cv;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_rp);
        vkCmdDraw(ctx.cb, 36, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        ok = submit(ctx);
    }
    std::vector<uint8_t> data;
    if (ok) ok = read_layers(ctx, color, &data);
    if (ok) ok = check_shader_layer_pixels(data, "renderpass");
    if (ok)
        ok = dump_file("AURORA_VK_MULTIVIEW_OUT", "layer_renderpass.bin",
                       data);
    const std::vector<uint8_t> renderpass_inline_data = data;

    // Dynamic-rendering case with layerCount=4 on the same base-layer view.
    if (ok) ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = base_view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.5f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 4;
        ri.viewMask = 0;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_dyn);
        vkCmdDraw(ctx.cb, 36, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        ok = submit(ctx);
    }
    data.clear();
    if (ok) ok = read_layers(ctx, color, &data);
    if (ok) ok = check_shader_layer_pixels(data, "dynamic");
    if (ok)
        ok = dump_file("AURORA_VK_MULTIVIEW_OUT", "layer_dynamic.bin", data);
    const std::vector<uint8_t> dynamic_inline_data = data;

    // Shader Layer output through layered dynamic and render-pass secondary
    // command buffers: vertex Layer routing, out-of-range discard, fragment
    // gl_Layer input and base-layer attachment offsets must match inline
    // byte-for-byte.  VkCommandBufferInheritanceRenderingInfo has no
    // layerCount field, so the primary render pass instance's layerCount
    // governs the same secondary at execution.
    VkFramebuffer fb_layers2 = VK_NULL_HANDLE;
    VkCommandBuffer sec_dyn = VK_NULL_HANDLE;
    VkCommandBuffer sec_rp_fb = VK_NULL_HANDLE;
    VkCommandBuffer sec_rp_null = VK_NULL_HANDLE;
    VkCommandBuffer sec_rp_mismatch = VK_NULL_HANDLE;
    VkCommandBuffer sec_bad = VK_NULL_HANDLE;
    if (ok) {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &base_view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 2;
        ok = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb_layers2) ==
             VK_SUCCESS;
    }
    auto alloc_sec = [&](VkCommandBuffer* out) -> bool {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(ctx.device, &ai, out) == VK_SUCCESS;
    };
    if (ok)
        ok = alloc_sec(&sec_dyn) && alloc_sec(&sec_rp_fb) &&
             alloc_sec(&sec_rp_null) && alloc_sec(&sec_rp_mismatch) &&
             alloc_sec(&sec_bad);
    auto begin_dyn_sec = [&](VkCommandBuffer s,
                             uint32_t view_mask) -> VkResult {
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkCommandBufferInheritanceRenderingInfo iri{};
        iri.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        iri.viewMask = view_mask;
        iri.colorAttachmentCount = 1;
        iri.pColorAttachmentFormats = &fmt;
        iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = VK_NULL_HANDLE;
        ih.framebuffer = VK_NULL_HANDLE;
        ih.pNext = &iri;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(s, &sbi);
    };
    auto begin_rp_sec = [&](VkCommandBuffer s, VkFramebuffer ifb) -> bool {
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = rp;
        ih.subpass = 0;
        ih.framebuffer = ifb;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(s, &sbi) == VK_SUCCESS;
    };
    if (ok) ok = begin_dyn_sec(sec_dyn, 0) == VK_SUCCESS;
    if (ok) {
        vkCmdBindPipeline(sec_dyn, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_dyn);
        vkCmdDraw(sec_dyn, 36, 1, 0, 0);
        ok = vkEndCommandBuffer(sec_dyn) == VK_SUCCESS;
    }
    if (ok) ok = begin_rp_sec(sec_rp_fb, fb);
    if (ok) {
        vkCmdBindPipeline(sec_rp_fb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipe_rp);
        vkCmdDraw(sec_rp_fb, 36, 1, 0, 0);
        ok = vkEndCommandBuffer(sec_rp_fb) == VK_SUCCESS;
    }
    if (ok) ok = begin_rp_sec(sec_rp_null, VK_NULL_HANDLE);
    if (ok) {
        VkClearAttachment catt{};
        catt.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        catt.colorAttachment = 0;
        catt.clearValue.color.float32[0] = 0.25f;
        catt.clearValue.color.float32[1] = 0.5f;
        catt.clearValue.color.float32[2] = 0.75f;
        catt.clearValue.color.float32[3] = 1.0f;
        VkClearRect crect{};
        crect.rect = {{0, 0}, {kW, kH}};
        crect.baseArrayLayer = 0;
        crect.layerCount = 4;
        vkCmdClearAttachments(sec_rp_null, 1, &catt, 1, &crect);
        vkCmdBindPipeline(sec_rp_null, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipe_rp);
        vkCmdDraw(sec_rp_null, 36, 1, 0, 0);
        ok = vkEndCommandBuffer(sec_rp_null) == VK_SUCCESS;
    }
    if (ok) ok = begin_rp_sec(sec_rp_mismatch, fb_layers2);
    if (ok) {
        vkCmdBindPipeline(sec_rp_mismatch, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipe_rp);
        vkCmdDraw(sec_rp_mismatch, 36, 1, 0, 0);
        ok = vkEndCommandBuffer(sec_rp_mismatch) == VK_SUCCESS;
    }
    // Dynamic secondary inheritance viewMask remains loudly rejected.
    if (ok) {
        EXPECT(begin_dyn_sec(sec_bad, 1) != VK_SUCCESS,
               "layered dynamic secondary with inherited multiview viewMask "
               "rejected");
    }

    // Dynamic-rendering secondary with the primary layerCount=4.
    if (ok) ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = base_view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.5f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 4;
        ri.viewMask = 0;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn);
        vkCmdEndRendering(ctx.cb);
        ok = submit(ctx);
    }
    if (ok) {
        data.clear();
        ok = read_layers(ctx, color, &data);
    }
    if (ok) ok = check_shader_layer_pixels(data, "dynamic_secondary");
    if (ok) {
        EXPECT(data == dynamic_inline_data,
               "shader Layer dynamic secondary matches inline byte-for-byte");
        ok = dump_file("AURORA_VK_MULTIVIEW_OUT",
                       "layer_dynamic_secondary.bin", data);
    }

    // The same secondary under layerCount=2: rel layers 0/1 draw, rel layers
    // 2/3 and the out-of-range primitives are discarded, outside-view layer 0
    // keeps its seed.
    if (ok) ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = base_view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.25f;
        ca.clearValue.color.float32[1] = 0.5f;
        ca.clearValue.color.float32[2] = 0.75f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 2;
        ri.viewMask = 0;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_dyn);
        vkCmdEndRendering(ctx.cb);
        ok = submit(ctx);
    }
    if (ok) {
        data.clear();
        ok = read_layers(ctx, color, &data);
    }
    if (ok) {
        bool pixels_ok = true;
        for (uint32_t img_layer = 0; img_layer < 5 && pixels_ok;
             ++img_layer) {
            uint8_t want[4];
            if (img_layer == 0) {
                want[0] = want[1] = want[2] = want[3] = 0xEE;
            } else if (img_layer == 1) {
                want[0] = 0;
                want[1] = 128;
                want[2] = 0;
                want[3] = 255;
            } else if (img_layer == 2) {
                want[0] = 64;
                want[1] = 128;
                want[2] = 32;
                want[3] = 255;
            } else {
                // Layers outside the primary layerCount=2 are neither cleared
                // nor drawn; the out-of-range primitives are discarded.
                want[0] = want[1] = want[2] = want[3] = 0xEE;
            }
            for (uint32_t i = 0; i < kW * kH && pixels_ok; ++i) {
                const uint8_t* q =
                    data.data() + img_layer * kLayerBytes + i * 4;
                if (std::abs(int(q[0]) - int(want[0])) > 1 ||
                    std::abs(int(q[1]) - int(want[1])) > 1 ||
                    std::abs(int(q[2]) - int(want[2])) > 1 ||
                    std::abs(int(q[3]) - int(want[3])) > 1) {
                    ++g_failures;
                    std::fprintf(
                        stderr,
                        "FAIL: shader Layer dynamic secondary layerCount=2 "
                        "layer %u px %u = %u,%u,%u,%u expected "
                        "%u,%u,%u,%u\n",
                        img_layer, i, q[0], q[1], q[2], q[3], want[0],
                        want[1], want[2], want[3]);
                    pixels_ok = false;
                }
            }
        }
        ok = pixels_ok;
        if (ok)
            ok = dump_file("AURORA_VK_MULTIVIEW_OUT",
                           "layer_dynamic_secondary_2.bin", data);
    }

    // Render-pass secondary: inherited-framebuffer draw and null-framebuffer
    // layered ClearAttachments + draw.
    if (ok) ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkClearValue cv{};
        cv.color.float32[0] = 0.25f;
        cv.color.float32[1] = 0.5f;
        cv.color.float32[2] = 0.75f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &cv;
        vkCmdBeginRenderPass(ctx.cb, &rbi,
                            VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        VkCommandBuffer secs[2] = {sec_rp_null, sec_rp_fb};
        vkCmdExecuteCommands(ctx.cb, 2, secs);
        vkCmdEndRenderPass(ctx.cb);
        ok = submit(ctx);
    }
    if (ok) {
        data.clear();
        ok = read_layers(ctx, color, &data);
    }
    if (ok) ok = check_shader_layer_pixels(data, "renderpass_secondary");
    if (ok) {
        EXPECT(data == renderpass_inline_data,
               "shader Layer render-pass secondary matches inline "
               "byte-for-byte");
        ok = dump_file("AURORA_VK_MULTIVIEW_OUT",
                       "layer_renderpass_secondary.bin", data);
    }

    // Mismatched inherited framebuffer layer count (2 vs active 4) rejects
    // the secondary draw loudly and leaves only the render-pass clear.
    if (ok) ok = fill_image(ctx, color, 0xEE);
    if (ok) ok = begin_cb(ctx);
    if (ok) {
        VkClearValue cv{};
        cv.color.float32[0] = 0.25f;
        cv.color.float32[1] = 0.5f;
        cv.color.float32[2] = 0.75f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &cv;
        vkCmdBeginRenderPass(ctx.cb, &rbi,
                            VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        vkCmdExecuteCommands(ctx.cb, 1, &sec_rp_mismatch);
        vkCmdEndRenderPass(ctx.cb);
        ok = submit(ctx);
    }
    if (ok) {
        data.clear();
        ok = read_layers(ctx, color, &data);
    }
    if (ok) {
        bool untouched = true;
        for (uint32_t img_layer = 1; img_layer < 5 && untouched;
             ++img_layer) {
            for (uint32_t i = 0; i < kW * kH && untouched; ++i) {
                const uint8_t* q =
                    data.data() + img_layer * kLayerBytes + i * 4;
                if (std::abs(int(q[0]) - 64) > 1 ||
                    std::abs(int(q[1]) - 128) > 1 ||
                    std::abs(int(q[2]) - 191) > 1 ||
                    std::abs(int(q[3]) - 255) > 1)
                    untouched = false;
            }
        }
        EXPECT(untouched,
               "mismatched inherited framebuffer layers record no draw");
    }

    if (fb_layers2) vkDestroyFramebuffer(ctx.device, fb_layers2, nullptr);
    if (pipe_dyn) vkDestroyPipeline(ctx.device, pipe_dyn, nullptr);
    if (pipe_rp) vkDestroyPipeline(ctx.device, pipe_rp, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyImageView(ctx.device, base_view, nullptr);
    destroy_image(ctx, &color);
    return ok;
}

bool test_features(Ctx& ctx) {
    VkPhysicalDeviceMultiviewFeatures mv{};
    mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    mv.pNext = &v11;
    VkPhysicalDeviceMultiviewProperties props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES;
    VkPhysicalDeviceVulkan11Properties v11p{};
    v11p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    props.pNext = &v11p;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &mv;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(mv.multiview == VK_TRUE, "multiview feature advertised");
    EXPECT(mv.multiviewGeometryShader == VK_FALSE &&
               mv.multiviewTessellationShader == VK_FALSE,
           "multiview geometry/tessellation features not advertised");
    EXPECT(v11.multiview == VK_TRUE,
           "Vulkan 1.1 promoted multiview feature matches standalone");
    EXPECT(props.maxMultiviewViewCount >= 6 &&
               props.maxMultiviewViewCount == 8,
           "maxMultiviewViewCount reports the bounded 8-view limit");
    EXPECT(props.maxMultiviewInstanceIndex >= 2u * 1024u * 1024u * 64u - 1u,
           "maxMultiviewInstanceIndex meets the Vulkan 1.1 minimum");
    EXPECT(v11p.maxMultiviewViewCount == props.maxMultiviewViewCount &&
               v11p.maxMultiviewInstanceIndex ==
                   props.maxMultiviewInstanceIndex,
           "Vulkan 1.1 properties mirror standalone multiview properties");
    return true;
}

bool test_negative(Ctx& ctx, Ctx& no_mv, const Image& color,
                   const Image& depth, const Image& nomv_color,
                   VkShaderModule vs, VkShaderModule fs,
                   VkShaderModule nvs, VkShaderModule nfs) {
    // Feature bits for geometry/tessellation multiview remain loud failures.
    {
        VkPhysicalDeviceMultiviewFeatures mvg{};
        mvg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
        mvg.multiview = VK_TRUE;
        mvg.multiviewGeometryShader = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &mvg;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) != VK_SUCCESS &&
                   d == VK_NULL_HANDLE,
               "multiviewGeometryShader request rejected");
        mvg.multiviewGeometryShader = VK_FALSE;
        mvg.multiviewTessellationShader = VK_TRUE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) != VK_SUCCESS &&
                   d == VK_NULL_HANDLE,
               "multiviewTessellationShader request rejected");
    }
    // Invalid masks, mixed zero/non-zero subpass masks, view offsets.
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(!create_renderpass(ctx, {0x100}, false, false, false, nullptr,
                                  0, 0, &rp),
               "viewMask beyond maxMultiviewViewCount rejected");
        EXPECT(!create_renderpass(ctx, {0x1, 0x0}, false, false, false,
                                  nullptr, 0, 0, &rp),
               "mixed zero/non-zero subpass view masks rejected");
        EXPECT(create_dependency_renderpass(
                   ctx, false, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 1, false,
                   false, &rp),
               "valid non-zero legacy viewOffset on internal dependency");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        rp = VK_NULL_HANDLE;
        EXPECT(create_dependency_renderpass(
                   ctx, true, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 1, false,
                   false, &rp),
               "valid non-zero render-pass2 viewOffset on internal dependency");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        rp = VK_NULL_HANDLE;
        EXPECT(!create_dependency_renderpass(ctx, false, 0x3, 0, 1, false,
                                             false, &rp),
               "legacy viewOffset without VIEW_LOCAL rejected");
        EXPECT(!create_dependency_renderpass(ctx, true, 0x3, 0, 1, false,
                                             false, &rp),
               "render-pass2 viewOffset without VIEW_LOCAL rejected");
        EXPECT(!create_dependency_renderpass(
                   ctx, false, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 1, true,
                   false, &rp),
               "legacy non-zero viewOffset on self-dependency rejected");
        EXPECT(!create_dependency_renderpass(
                   ctx, true, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 1, true,
                   false, &rp),
               "render-pass2 non-zero viewOffset on self-dependency rejected");
        EXPECT(!create_dependency_renderpass(
                   ctx, false, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 0, false,
                   true, &rp),
               "legacy VIEW_LOCAL external dependency rejected");
        EXPECT(!create_dependency_renderpass(
                   ctx, true, 0x3, VK_DEPENDENCY_VIEW_LOCAL_BIT, 0, false,
                   true, &rp),
               "render-pass2 VIEW_LOCAL external dependency rejected");
        const uint32_t corr = 0x3;
        EXPECT(create_renderpass(ctx, {0x3, 0x3}, true, false, false, &corr,
                                 1, 0, &rp),
               "valid correlated view mask accepted (RP2)");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        rp = VK_NULL_HANDLE;
        EXPECT(create_renderpass(ctx, {0x3}, false, false, false, &corr, 1,
                                 0, &rp),
               "valid correlated view mask accepted (legacy)");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        rp = VK_NULL_HANDLE;
        const uint32_t corr_disjoint[2] = {0x1, 0x4};
        EXPECT(create_renderpass(ctx, {0x7}, true, false, false,
                                 corr_disjoint, 2, 0, &rp),
               "disjoint correlated view masks accepted (RP2)");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        rp = VK_NULL_HANDLE;
        const uint32_t corr_overlap[2] = {0x3, 0x2};
        EXPECT(!create_renderpass(ctx, {0x7}, true, false, false,
                                  corr_overlap, 2, 0, &rp),
               "overlapping correlated view masks rejected (RP2)");
        EXPECT(!create_renderpass(ctx, {0x7}, false, false, false,
                                  corr_overlap, 2, 0, &rp),
               "overlapping correlated view masks rejected (legacy)");
        const uint32_t corr_bad[1] = {0x100};
        EXPECT(!create_renderpass(ctx, {0x3}, true, false, false, corr_bad, 1,
                                  0, &rp),
               "correlated view mask beyond max rejected (RP2)");
        EXPECT(!create_renderpass(ctx, {0x3}, false, false, false, corr_bad,
                                  1, 0, &rp),
               "correlated view mask beyond max rejected (legacy)");
        EXPECT(!create_renderpass(no_mv, {0x1}, false, false, false, nullptr,
                                  0, 0, &rp),
               "multiview render pass rejected without feature");
    }
    // Framebuffer view layer count must exceed the highest view mask bit.
    {
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(create_renderpass(ctx, {0xF}, false, false, false, nullptr, 0,
                                 0, &rp),
               "4-view render pass created");
        Image small_color{};
        EXPECT(make_array_image(ctx, &small_color, VK_FORMAT_R8G8B8A8_UNORM,
                                3,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT),
               "3-layer image created");
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &small_color.view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
                       VK_SUCCESS &&
                   fb == VK_NULL_HANDLE,
               "framebuffer view with too few layers rejected");
        fbi.pAttachments = &color.view;
        fbi.layers = 2;
        EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
                       VK_SUCCESS &&
                   fb == VK_NULL_HANDLE,
               "multiview framebuffer layers != 1 rejected");
        destroy_image(ctx, &small_color);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    // 4x and 8x RGBA32F MSAA array images are supported.
    {
        Image msaa{};
        EXPECT(make_array_image(ctx, &msaa, VK_FORMAT_R32G32B32A32_SFLOAT, 4,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                VK_SAMPLE_COUNT_8_BIT),
               "8x RGBA32F multisampled array image accepted");
        destroy_image(ctx, &msaa);
        EXPECT(make_array_image(ctx, &msaa, VK_FORMAT_R32G32B32A32_SFLOAT, 4,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                VK_SAMPLE_COUNT_4_BIT),
               "4x RGBA32F multisampled array image accepted");
        destroy_image(ctx, &msaa);
    }
    // Explicit array resolve layer-count/mismatch/overlap validation.
    {
        Image msaa_arr{}, resolve_arr{};
        EXPECT(make_array_image(ctx, &msaa_arr, VK_FORMAT_R8G8B8A8_UNORM,
                                kLayers,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                VK_SAMPLE_COUNT_4_BIT),
               "array resolve source image created");
        EXPECT(make_array_image(ctx, &resolve_arr, VK_FORMAT_R8G8B8A8_UNORM,
                                kLayers,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT),
               "array resolve destination image created");
        CHECK_BOOL(fill_image(ctx, msaa_arr, 0xAA));
        CHECK_BOOL(fill_image(ctx, resolve_arr, 0x55));
        CHECK_BOOL(begin_cb(ctx));
        VkImageResolve bad{};
        bad.extent = {kW, kH, 1};
        bad.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers + 1};
        bad.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers + 1};
        vkCmdResolveImage(ctx.cb, msaa_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          resolve_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bad);
        bad.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
        bad.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        vkCmdResolveImage(ctx.cb, msaa_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          resolve_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bad);
        VkImageResolve overlap[2]{};
        for (auto& r : overlap) {
            r.extent = {kW, kH, 1};
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        }
        vkCmdResolveImage(ctx.cb, msaa_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          resolve_arr.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, overlap);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> resolved_bytes;
        if (!read_layers(ctx, resolve_arr, &resolved_bytes)) return false;
        bool untouched = true;
        for (uint8_t b : resolved_bytes)
            if (b != 0x55) untouched = false;
        EXPECT(untouched,
               "invalid array resolve calls leave the destination untouched");
        destroy_image(ctx, &msaa_arr);
        destroy_image(ctx, &resolve_arr);
    }
    // Input-only attachments: spec load/layout/format and framebuffer layers.
    {
        VkRenderPass irp = VK_NULL_HANDLE;
        EXPECT(!create_input_renderpass(
                   ctx, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_R8G8B8A8_UNORM, 0xF,
                   VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_GENERAL,
                   VK_SAMPLE_COUNT_1_BIT, &irp),
               "input-only attachment loadOp CLEAR rejected");
        EXPECT(!create_input_renderpass(
                   ctx, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_R8G8B8A8_UNORM, 0xF,
                   VK_ATTACHMENT_LOAD_OP_LOAD,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_SAMPLE_COUNT_1_BIT, &irp),
               "input attachment COLOR_ATTACHMENT layout rejected");
        {
            const bool non_rgba_ok = create_input_renderpass(
                ctx, VK_FORMAT_R8G8B8A8_UNORM,
                VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0xF,
                VK_ATTACHMENT_LOAD_OP_LOAD, VK_IMAGE_LAYOUT_GENERAL,
                VK_SAMPLE_COUNT_1_BIT, &irp);
            EXPECT(non_rgba_ok,
                   "input-only non-RGBA8 attachment accepted at render pass "
                   "creation");
            if (irp) {
                vkDestroyRenderPass(ctx.device, irp, nullptr);
                irp = VK_NULL_HANDLE;
            }
        }
        EXPECT(create_input_renderpass(
                   ctx, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_R8G8B8A8_UNORM, 0xF,
                   VK_ATTACHMENT_LOAD_OP_LOAD, VK_IMAGE_LAYOUT_GENERAL,
                   VK_SAMPLE_COUNT_1_BIT, &irp),
               "multiview input-only render pass created");
        Image input_small{};
        EXPECT(make_array_image(ctx, &input_small,
                                VK_FORMAT_R8G8B8A8_UNORM, 3,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT),
               "3-layer input attachment image created");
        VkImageView views[2] = {color.view, input_small.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = irp;
        fbi.attachmentCount = 2;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
                       VK_SUCCESS &&
                   fb == VK_NULL_HANDLE,
               "multiview framebuffer input view with too few layers rejected");
        destroy_image(ctx, &input_small);
        if (irp) vkDestroyRenderPass(ctx.device, irp, nullptr);
    }
    // Dynamic rendering and dynamic pipeline viewMask fail without the
    // feature and reject invalid masks.
    {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        CHECK_BOOL(make_layout(ctx, &layout));
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(!make_pipeline(no_mv, layout, nvs, nfs, VK_NULL_HANDLE, 0,
                              0x1, &p),
               "dynamic multiview pipeline rejected without feature");
        EXPECT(!make_pipeline(no_mv, layout, nvs, nfs, VK_NULL_HANDLE, 0,
                              0x0, &p),
               "gl_ViewIndex shader rejected when multiview feature disabled");
        EXPECT(!make_pipeline(ctx, layout, vs, fs, VK_NULL_HANDLE, 0, 0x100,
                              &p),
               "dynamic pipeline viewMask beyond max rejected");
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        // No-feature beginRendering with viewMask rejected: image untouched.
        CHECK_BOOL(fill_image(no_mv, nomv_color, 0x66));
        CHECK_BOOL(begin_cb(no_mv));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = nomv_color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.viewMask = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(no_mv.cb, &ri);
        VK_CHECK(vkEndCommandBuffer(no_mv.cb));
        VkCommandBuffer c = no_mv.cb;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        VK_CHECK(vkQueueSubmit(no_mv.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(no_mv.queue));
        std::vector<uint8_t> data;
        if (!read_layers(no_mv, nomv_color, &data)) return false;
        bool untouched = true;
        for (uint8_t b : data)
            if (b != 0x66) untouched = false;
        EXPECT(untouched,
               "beginRendering viewMask without feature leaves target intact");
    }
    // Pipeline viewMask must match the active dynamic rendering viewMask.
    {
        PipelineBundle b;
        CHECK_BOOL(make_layout(ctx, &b.layout));
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(ctx, b.layout, vs, fs, VK_NULL_HANDLE, 0, 0x1,
                             &p),
               "dynamic viewMask 1 pipeline created");
        b.pipelines.push_back(p);
        CHECK_BOOL(fill_image(ctx, color, 0x77));
        CHECK_BOOL(begin_cb(ctx));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.viewMask = 0x3;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);  // rejected: viewMask mismatch
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        destroy_pipeline_bundle(ctx, &b);
        b.vs = VK_NULL_HANDLE;
        b.fs = VK_NULL_HANDLE;
        std::vector<uint8_t> data;
        if (!read_layers(ctx, color, &data)) return false;
        bool untouched = true;
        for (uint8_t byte : data)
            if (byte != 0x77) untouched = false;
        EXPECT(untouched,
               "draw with mismatched dynamic pipeline viewMask is rejected");
    }
    // maxMultiviewInstanceIndex is enforced when recording multiview draws.
    {
        PipelineBundle b;
        CHECK_BOOL(make_layout(ctx, &b.layout));
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(ctx, b.layout, vs, fs, VK_NULL_HANDLE, 0, 0x3,
                             &p, VK_SAMPLE_COUNT_1_BIT,
                             VK_FORMAT_R8G8B8A8_UNORM, false),
               "dynamic viewMask 3 pipeline for instance limit created");
        b.pipelines.push_back(p);
        CHECK_BOOL(fill_image(ctx, color, 0x77));
        CHECK_BOOL(begin_cb(ctx));
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.viewMask = 0x3;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        // 0x08000000 is maxMultiviewInstanceIndex (0x07ffffff) + 1.
        vkCmdDraw(ctx.cb, 3, 1, 0, 0x08000000u);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        destroy_pipeline_bundle(ctx, &b);
        std::vector<uint8_t> data;
        if (!read_layers(ctx, color, &data)) return false;
        bool untouched = true;
        for (uint8_t byte : data)
            if (byte != 0x77) untouched = false;
        EXPECT(untouched,
               "multiview draw beyond maxMultiviewInstanceIndex rejected");
    }
    // Pre-rasterization Layer output requires shaderOutputLayer.
    {
        VkShaderModule layer_vs = load_module(
            ctx, std::string(AURORA_SPV_DIR) + "/multiview_layer.vert.spv");
        EXPECT(layer_vs != VK_NULL_HANDLE, "layer output shader loaded");
        PipelineBundle b;
        CHECK_BOOL(make_layout(ctx, &b.layout));
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(create_renderpass(ctx, {0x3}, false, true, false, nullptr, 0,
                                 0, &rp),
               "2-view render pass for Layer test created");
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(!make_pipeline(ctx, b.layout, layer_vs, fs, rp, 0, 0, &p),
               "vertex Layer output rejected with multiview or missing feature");
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        if (layer_vs) vkDestroyShaderModule(ctx.device, layer_vs, nullptr);
        vkDestroyPipelineLayout(ctx.device, b.layout, nullptr);
    }
    (void)depth;
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    Ctx ctx;
    if (!ctx.init(true)) return 1;
    EXPECT(test_features(ctx), "features/properties");

    Image color{}, depth{};
    if (!make_color_image(ctx, &color) || !make_depth_image(ctx, &depth)) {
        std::fprintf(stderr, "FAIL: multiview image creation\n");
        return 1;
    }
    VkShaderModule vs =
        load_module(ctx, std::string(AURORA_SPV_DIR) + "/multiview.vert.spv");
    VkShaderModule fs =
        load_module(ctx, std::string(AURORA_SPV_DIR) + "/multiview.frag.spv");
    VkShaderModule input_fs = load_module(
        ctx, std::string(AURORA_SPV_DIR) + "/multiview_input.frag.spv");
    VkShaderModule msaa_vs = load_module(
        ctx, std::string(AURORA_SPV_DIR) + "/multiview_msaa.vert.spv");
    VkShaderModule msaa_fs = load_module(
        ctx, std::string(AURORA_SPV_DIR) + "/multiview_msaa.frag.spv");
    if (!vs || !fs || !input_fs || !msaa_vs || !msaa_fs) {
        std::fprintf(stderr, "FAIL: multiview shader load\n");
        return 1;
    }
    // The RTL differential driver opts into a smaller representative subset
    // (one 2-subpass render pass, one dynamic-rendering view and a two-layer
    // broadcast clear) because each RTL job writes the full simulator image;
    // the host test always runs the complete matrix below.
    const bool quick = std::getenv("AURORA_VK_MULTIVIEW_QUICK") != nullptr;
    if (quick) {
        EXPECT(run_renderpass_case(ctx, color, depth, vs, fs, {0x1, 0x2},
                                  false, "renderpass2_subpasses.bin"),
               "quick legacy render-pass 2-subpass view masks 0x1/0x2");
        EXPECT(run_dynamic_case(ctx, color, depth, vs, fs, 0x2),
               "quick dynamic rendering viewMask 0x2");
        EXPECT(run_clear_case(ctx, color, 0x3),
               "quick multiview loadOp CLEAR viewMask 0x3");
    } else {
        EXPECT(run_renderpass_case(ctx, color, depth, vs, fs, {0xA}, false,
                                  "renderpass.bin"),
               "legacy render-pass 1-subpass viewMask 0xA");
        EXPECT(run_renderpass_case(ctx, color, depth, vs, fs, {0x5, 0xA},
                                  false, "renderpass2_subpasses.bin"),
               "legacy render-pass 2-subpass view masks 0x5/0xA");
        EXPECT(run_renderpass_case(ctx, color, depth, vs, fs, {0xA}, true,
                                  "renderpass2.bin"),
               "renderPass2 viewMask 0xA");
        EXPECT(run_renderpass_case(ctx, color, depth, vs, fs, {0x5, 0xA}, true,
                                  "renderpass2_multi.bin"),
               "renderPass2 2-subpass view masks 0x5/0xA");
        EXPECT(run_dynamic_case(ctx, color, depth, vs, fs),
               "dynamic rendering viewMask 0xA");
        EXPECT(run_clear_case(ctx, color),
               "multiview render-pass loadOp CLEAR broadcasts all layers");
    }
    EXPECT(run_msaa_multiview_case(ctx, msaa_vs, msaa_fs, quick),
           "multiview 4x RGBA32F MSAA render-pass and explicit array resolve");
    EXPECT(run_input_attachment_case(ctx, vs, input_fs, quick),
           "multiview input attachments read per-view array layers");
    EXPECT(run_layered_non_multiview_cases(ctx, vs, fs),
           "layered non-multiview render-pass/dynamic draw/clear and negatives");
    EXPECT(run_shader_layer_cases(ctx),
           "shader Layer output render-pass/dynamic routing and discards");

    Ctx no_mv;
    if (!no_mv.init(false)) return 1;
    // The no-feature context uses its own device images.
    Image ncolor{}, ndepth{};
    if (!make_color_image(no_mv, &ncolor) ||
        !make_depth_image(no_mv, &ndepth)) {
        std::fprintf(stderr, "FAIL: no-feature image creation\n");
        return 1;
    }
    VkShaderModule nvs = load_module(
        no_mv, std::string(AURORA_SPV_DIR) + "/multiview.vert.spv");
    VkShaderModule nfs = load_module(
        no_mv, std::string(AURORA_SPV_DIR) + "/multiview.frag.spv");
    EXPECT(test_negative(ctx, no_mv, color, depth, ncolor, vs, fs, nvs, nfs),
           "multiview negative validation matrix");
    destroy_image(no_mv, &ncolor);
    destroy_image(no_mv, &ndepth);
    if (nvs) vkDestroyShaderModule(no_mv.device, nvs, nullptr);
    if (nfs) vkDestroyShaderModule(no_mv.device, nfs, nullptr);
    no_mv.destroy();

    destroy_image(ctx, &color);
    destroy_image(ctx, &depth);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (input_fs) vkDestroyShaderModule(ctx.device, input_fs, nullptr);
    if (msaa_vs) vkDestroyShaderModule(ctx.device, msaa_vs, nullptr);
    if (msaa_fs) vkDestroyShaderModule(ctx.device, msaa_fs, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD releases all objects");
    if (g_failures) {
        std::fprintf(stderr, "test_multiview: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_multiview: PASS\n");
    return 0;
}
