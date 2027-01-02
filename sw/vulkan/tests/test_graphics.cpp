// Graphics-subset tests for the Aurora ICD.
//
// Links directly against libvulkan_aurora.so (not the loader) so object
// accounting and the ICD's own entry points can be checked.  Covers:
//   * linear RGBA8 image creation, memory binding and image views;
//   * render pass + framebuffer creation and clearing;
//   * a full graphics pipeline (vertex + fragment SPIR-V -> AISA), the
//     software rasterizer, vkCmdDraw and image -> buffer readback;
//   * loud failures for graphics features outside the subset;
//   * all objects released at teardown.
#include <vulkan/vulkan.h>

#include <cmath>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <thread>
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

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

// Default 64x64 target.  AURORA_VK_GRAPHICS_SIZE selects a smaller square
// target for the early-Z test: the full-GPU RTL model runs at a few hundred
// cycles/s, so the directed near/far pair uses 32x32 instead of paying for a
// 64x64 raster + FS + early-Z + ROP sequence.  Other modes keep 64x64.
uint32_t kW = 64;
uint32_t kH = 64;

// Signed 128-bit helper for the wide-line rectangle coverage CPU model.
__extension__ typedef __int128 wide_i128;

int64_t wide_q16(double value) {
    if (!std::isfinite(value)) return 0;
    return static_cast<int64_t>(std::floor(value * 65536.0 + 0.5));
}

struct Vertex {
    float pos[2];
    float color[3];
};

// Writes a width*height RGBA8 triangle (per-vertex colours) into `pixels`.
// Vertex positions are NDC (-0.8,-0.8) / (0.8,-0.8) / (0.0,0.8) with colours
// red / green / blue.
constexpr uint32_t kVertexCount = 3;

const Vertex kVertices[kVertexCount] = {
    {{-0.8f, -0.8f}, {1.0f, 0.0f, 0.0f}},
    {{0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.8f}, {0.0f, 0.0f, 1.0f}},
};

bool image_pixel_nonblack(const std::vector<uint8_t>& px, uint32_t x,
                          uint32_t y) {
    const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
    return px[i] || px[i + 1] || px[i + 2];
}

struct GfxContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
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

        VkQueueFamilyProperties qf{};
        uint32_t qn = 1;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, &qf);
        EXPECT((qf.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0,
               "queue family advertises graphics");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = VK_TRUE;
        VkPhysicalDeviceMultiDrawFeaturesEXT mdf{};
        mdf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT;
        mdf.multiDraw = VK_TRUE;
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT vdf{};
        vdf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
        vdf.vertexAttributeInstanceRateDivisor = VK_TRUE;
        vdf.vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
        VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
        dcc.depthClipControl = VK_TRUE;
        VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
        dce.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        dce.depthClipEnable = VK_TRUE;
        VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
        dbc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        dbc.depthBiasControl = VK_TRUE;
        dbc.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        dbc.floatRepresentation = VK_TRUE;
        dbc.depthBiasExact = VK_TRUE;
        VkPhysicalDeviceLineRasterizationFeaturesKHR line_feat{};
        line_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        line_feat.rectangularLines = VK_TRUE;
        mdf.pNext = &vdf;
        vdf.pNext = &dcc;
        dcc.pNext = &dce;
        dce.pNext = &dbc;
        dbc.pNext = &line_feat;
        hqr.pNext = &mdf;
        VkPhysicalDeviceFeatures feat{};
        feat.depthClamp = VK_TRUE;
        feat.depthBiasClamp = VK_TRUE;
        feat.fillModeNonSolid = VK_TRUE;
        feat.largePoints = VK_TRUE;
        feat.independentBlend = VK_TRUE;
        feat.dualSrcBlend = VK_TRUE;
        feat.logicOp = VK_TRUE;
        feat.multiViewport = VK_TRUE;
        feat.occlusionQueryPrecise = VK_TRUE;
        feat.multiDrawIndirect = VK_TRUE;
        feat.drawIndirectFirstInstance = VK_TRUE;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.features = feat;
        features2.pNext = &hqr;
        const char* gfx_exts[] = {"VK_EXT_multi_draw",
                                  "VK_EXT_vertex_attribute_divisor",
                                  "VK_EXT_depth_clip_control",
                                  "VK_EXT_depth_clip_enable",
                                  "VK_EXT_depth_bias_control",
                                  "VK_KHR_line_rasterization",
                                  "VK_EXT_depth_range_unrestricted"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 7;
        dci.ppEnabledExtensionNames = gfx_exts;
        dci.pNext = &features2;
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

uint32_t test_format_bpp(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 16u;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 8u;
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
            return 2u;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
            return 1u;
        default:
            return 4u;
    }
}

bool create_image_format(GfxContext& ctx, Image* out, uint32_t w, uint32_t h,
                         VkFormat format, VkImageUsageFlags usage,
                         VkImageAspectFlags aspect,
                         VkSampleCountFlagBits samples =
                             VK_SAMPLE_COUNT_1_BIT) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = samples;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));

    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, ii.format, &fp);
    const VkFormatFeatureFlags wanted =
        aspect == VK_IMAGE_ASPECT_DEPTH_BIT
            ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
            : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    EXPECT((fp.linearTilingFeatures & wanted) != 0,
           "format properties advertise the linear attachment feature");
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
               usage, 0, &ifp) == VK_SUCCESS,
           "vkGetPhysicalDeviceImageFormatProperties accepts the combination");
    EXPECT((ifp.sampleCounts & samples) != 0,
           "image format properties report the requested sample count");
    if (samples == VK_SAMPLE_COUNT_1_BIT &&
        usage == VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT &&
        format != VK_FORMAT_D16_UNORM)
        EXPECT((ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0,
               "depth attachment format properties report 4x support");
    if (format == VK_FORMAT_D16_UNORM &&
        usage == VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
        EXPECT(ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "D16 depth attachment properties report 1x only");

    const uint64_t sample_count =
        samples == VK_SAMPLE_COUNT_8_BIT ? 8u
        : samples == VK_SAMPLE_COUNT_4_BIT ? 4u : 1u;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    EXPECT(req.size == static_cast<VkDeviceSize>(w) * h *
                            test_format_bpp(format) * sample_count,
           "linear image memory requirements are tightly packed");
    EXPECT(req.alignment >= 16 &&
               (req.alignment & (req.alignment - 1)) == 0 &&
               req.memoryTypeBits == 1,
           "image memory requirements alignment/type");
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));

    VkSubresourceLayout layout{};
    VkImageSubresource sub{};
    sub.aspectMask = aspect;
    vkGetImageSubresourceLayout(ctx.device, out->image, &sub, &layout);
    EXPECT(layout.rowPitch == w * test_format_bpp(format) * sample_count,
           "linear row pitch is width*bpp*samples");

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ii.format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

bool create_image(GfxContext& ctx, Image* out, uint32_t w, uint32_t h) {
    return create_image_format(ctx, out, w, h, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT);
}

bool create_depth_image(GfxContext& ctx, Image* out, uint32_t w, uint32_t h) {
    return create_image_format(ctx, out, w, h, VK_FORMAT_D32_SFLOAT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT);
}

bool create_render_pass(GfxContext& ctx, VkRenderPass* out) {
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
    dep.srcAccessMask = 0;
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

bool create_framebuffer(GfxContext& ctx, VkRenderPass rp, const Image& img,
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

bool create_depth_framebuffer(GfxContext& ctx, VkRenderPass rp,
                              const Image& color, const Image& depth,
                              VkFramebuffer* out) {
    VkImageView views[2] = {color.view, depth.view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, out));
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
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

bool create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                              VkPipeline* out,
                              VkPrimitiveTopology topology =
                                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                              bool primitive_restart = false,
                              bool expect_reject = false,
                              bool dynamic_rendering = false,
                              VkFormat dynamic_color_format =
                                  VK_FORMAT_R8G8B8A8_UNORM,
                              VkFormat dynamic_depth_format =
                                  VK_FORMAT_UNDEFINED,
                              VkCullModeFlags cull_mode = VK_CULL_MODE_NONE,
                              VkSampleCountFlagBits samples =
                                  VK_SAMPLE_COUNT_1_BIT,
                              float line_width = 1.0f,
                              bool blend_enable = false,
                              const void* raster_pnext = nullptr) {
    *out = VK_NULL_HANDLE;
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

    VkVertexInputBindingDescription binding{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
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
    ias.topology = topology;
    ias.primitiveRestartEnable =
        primitive_restart ? VK_TRUE : VK_FALSE;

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
    rs.cullMode = cull_mode;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = line_width;
    rs.pNext = raster_pnext;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = blend_enable ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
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
    VkPipelineRenderingCreateInfo rendering{};
    if (dynamic_rendering) {
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &dynamic_color_format;
        rendering.depthAttachmentFormat = dynamic_depth_format;
        ci.pNext = &rendering;
        ci.renderPass = VK_NULL_HANDLE;
    } else {
        ci.renderPass = rp;
    }
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateGraphicsPipelines -> %d\n",
                     static_cast<int>(r));
        if (!expect_reject) ++g_failures;
        return false;
    }
    return true;
}

bool create_depth_render_pass(GfxContext& ctx, VkRenderPass* out) {
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att[1].format = VK_FORMAT_D32_SFLOAT;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    sub.pDepthStencilAttachment = &depth_ref;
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
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool create_depth_pipeline(GfxContext& ctx, VkRenderPass rp,
                           VkPipeline* out, bool depth_test, bool depth_write,
                           VkCompareOp compare, bool stencil_test = false,
                           bool depth_bounds = false,
                           VkRect2D scissor = {{0, 0}, {kW, kH}},
                           float bounds_min = 0.0f, float bounds_max = 1.0f,
                           bool depth_clamp = false, bool bias_enable = false,
                           float bias_constant = 0.0f,
                           const VkStencilOpState* stencil_state = nullptr,
                           VkSampleCountFlagBits samples =
                               VK_SAMPLE_COUNT_1_BIT,
                           const void* viewport_pnext = nullptr,
                           bool dynamic_rendering = false,
                           VkFormat dynamic_color_format =
                               VK_FORMAT_R8G8B8A8_UNORM,
                           VkFormat dynamic_depth_format =
                               VK_FORMAT_UNDEFINED,
                           VkResult* create_result = nullptr,
                           const void* raster_pnext = nullptr,
                           const std::vector<VkDynamicState>* dyn_states =
                               nullptr,
                           const VkViewport* override_vp = nullptr) {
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

    VkVertexInputBindingDescription binding{0, 3 * sizeof(float) * 2,
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3 * sizeof(float)};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport vp =
        override_vp ? *override_vp
                    : VkViewport{0.0f, 0.0f, static_cast<float>(kW),
                                 static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc = scissor;
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    vps.pNext = viewport_pnext;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    rs.depthClampEnable = depth_clamp ? VK_TRUE : VK_FALSE;
    rs.depthBiasEnable = bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = bias_constant;
    rs.depthBiasSlopeFactor = 0.0f;
    rs.pNext = raster_pnext;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = compare;
    ds.depthBoundsTestEnable = depth_bounds ? VK_TRUE : VK_FALSE;
    ds.minDepthBounds = bounds_min;
    ds.maxDepthBounds = bounds_max;
    ds.stencilTestEnable = stencil_test ? VK_TRUE : VK_FALSE;
    if (stencil_test) {
        if (stencil_state) {
            ds.front = *stencil_state;
            ds.back = *stencil_state;
        } else {
            ds.front.compareOp = VK_COMPARE_OP_ALWAYS;
            ds.front.compareMask = 0xFF;
            ds.front.writeMask = 0xFF;
            ds.back = ds.front;
        }
    }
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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkPipelineDynamicStateCreateInfo dyn_ci{};
    if (dyn_states && !dyn_states->empty()) {
        dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn_ci.dynamicStateCount =
            static_cast<uint32_t>(dyn_states->size());
        dyn_ci.pDynamicStates = dyn_states->data();
        ci.pDynamicState = &dyn_ci;
    }
    VkPipelineRenderingCreateInfo rendering{};
    if (dynamic_rendering) {
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &dynamic_color_format;
        rendering.depthAttachmentFormat = dynamic_depth_format;
        if (dynamic_depth_format == VK_FORMAT_D24_UNORM_S8_UINT ||
            dynamic_depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            rendering.stencilAttachmentFormat = dynamic_depth_format;
        ci.pNext = &rendering;
        ci.renderPass = VK_NULL_HANDLE;
    } else {
        ci.renderPass = rp;
    }
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (create_result) *create_result = r;
    if (r != VK_SUCCESS) {
        if (!create_result)
            std::fprintf(stderr, "vkCreateGraphicsPipelines(depth) -> %d\n",
                         static_cast<int>(r));
        return false;
    }
    return true;
}

struct PerspVertex {
    float pos[4];
    float color[4];
};

// Depth-tested pipeline with vec4 clip position + vec4 colour, glslang-built
// persp.vert/persp.frag. Used by the G6.2 perspective-interpolation test.
bool create_perspective_pipeline(GfxContext& ctx, VkRenderPass rp,
                                 VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/persp.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/persp.frag.spv");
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
        0, sizeof(PerspVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(PerspVertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(PerspVertex, color))};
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateGraphicsPipelines(persp) -> %d\n",
                     static_cast<int>(r));
        return false;
    }
    return true;
}

struct Persp2Vertex {
    float pos[4];
    float smooth[4];
    float linear[4];
};

// G6.2 multi-varying pipeline: one smooth vec4 at location 0, one
// noperspective vec4 at location 1, sloped clip-space depth.
bool create_persp2_pipeline(GfxContext& ctx, VkRenderPass rp,
                            VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/persp2.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/persp2.frag.spv");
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
        0, sizeof(Persp2Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[3]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Persp2Vertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Persp2Vertex, smooth))};
    attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(Persp2Vertex, linear))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 3;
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateGraphicsPipelines(persp2) -> %d\n",
                     static_cast<int>(r));
        return false;
    }
    return true;
}

struct DerivVertex {
    float pos[4];
    float smooth[4];
    float linear[4];
};

// G6.2d derivative pipeline: smooth vec4 at location 0, noperspective vec4 at
// location 1, glslang-built deriv.vert/deriv.frag.
bool create_deriv_pipeline(GfxContext& ctx, VkRenderPass rp,
                           VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/deriv.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/deriv.frag.spv");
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
        0, sizeof(DerivVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[3]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(DerivVertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(DerivVertex, smooth))};
    attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(DerivVertex, linear))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 3;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    // Bounded derivative window (16x16): partial quads at every window
    // edge without a 4,096-invocation -O0 Verilator fragment run.
    VkRect2D sc{{24, 24}, {16, 16}};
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateGraphicsPipelines(deriv) -> %d\n",
                     static_cast<int>(r));
        return false;
    }
    return true;
}

VkBuffer make_buffer(GfxContext& ctx, VkDeviceSize size,
                     VkBufferUsageFlags usage, VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, buf, *mem, 0) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return buf;
}

bool run_commands(GfxContext& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit(GfxContext& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

struct QueryResult64 {
    uint64_t value;
    uint32_t available;
    uint32_t pad;
};

QueryResult64 read_query64(GfxContext& ctx, VkQueryPool pool, uint32_t query) {
    QueryResult64 r{};
    VkResult res = vkGetQueryPoolResults(
        ctx.device, pool, query, 1, sizeof r, &r, sizeof r,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(res == (r.available ? VK_SUCCESS : VK_NOT_READY),
           "vkGetQueryPoolResults availability result matches spec");
    return r;
}

bool record_timestamp(GfxContext& ctx, VkQueryPool pool, uint32_t query,
                      bool reset_first) {
    if (!run_commands(ctx)) return false;
    if (reset_first) vkCmdResetQueryPool(ctx.cb, pool, query, 1);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool,
                        query);
    return submit(ctx);
}

// Query-pool increment: timestamp creation/reset/results, monotonicity across
// submissions, availability tracking and the loud negative paths.  Timestamps
// execute on whichever backend the device uses (host steady clock on
// RefBackend, RTL CP TIMESTAMP on SimBackend).
bool test_queries(GfxContext& ctx) {
    constexpr uint32_t kQueries = 4;
    VkQueueFamilyProperties qf{};
    uint32_t qn = 1;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.phys, &qn, &qf);
    EXPECT(qf.timestampValidBits == 64,
           "the queue family advertises 64-bit timestamps");
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.timestampComputeAndGraphics == VK_TRUE,
           "timestampComputeAndGraphics is advertised");
    EXPECT(props.limits.timestampPeriod > 0.0f,
           "timestampPeriod is non-zero");
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = kQueries;
    VkQueryPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &pool));

    // G6.9b: occlusion pools are supported (exact 64-bit counter, precise bit
    // advertised); pipeline-statistics pools still have no bounded counter and
    // must fail loudly.
    VkQueryPool bad_pool = VK_NULL_HANDLE;
    qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad_pool) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "pipeline-statistics query pools are rejected loudly");
    qci.pipelineStatistics = 0;
    qci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qci.queryCount = 2;
    VkQueryPool occ_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &occ_pool));
    VkPhysicalDeviceFeatures feat{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &feat);
    EXPECT(feat.occlusionQueryPrecise == VK_TRUE,
           "occlusionQueryPrecise is advertised for the exact 64-bit counter");
    QueryResult64 occ_before = read_query64(ctx, occ_pool, 0);
    EXPECT(occ_before.available == 0 && occ_before.value == 0,
           "a fresh occlusion query is unavailable/zero");
    uint64_t occ_wait = 0;
    EXPECT(vkGetQueryPoolResults(ctx.device, occ_pool, 0, 1, sizeof occ_wait,
                                 &occ_wait, sizeof occ_wait,
                                 VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WAIT_BIT) ==
               VK_NOT_READY,
           "WAIT_BIT on an unwritten query returns VK_NOT_READY");
    if (!run_commands(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ_pool, 0, 2);
    vkCmdBeginQuery(ctx.cb, occ_pool, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdEndQuery(ctx.cb, occ_pool, 0);
    if (!submit(ctx)) return false;
    QueryResult64 occ_q0 = read_query64(ctx, occ_pool, 0);
    EXPECT(occ_q0.available == 1 && occ_q0.value == 0,
           "an empty occlusion query range is available with count 0");
    QueryResult64 occ_pair[2]{};
    EXPECT(vkGetQueryPoolResults(ctx.device, occ_pool, 0, 2,
                                 sizeof occ_pair, occ_pair, sizeof occ_pair[0],
                                 VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                     VK_QUERY_RESULT_PARTIAL_BIT) == VK_SUCCESS,
           "PARTIAL_BIT read of mixed availability succeeds");
    EXPECT(occ_pair[0].available == 1 && occ_pair[0].value == 0 &&
               occ_pair[1].available == 0,
           "mixed availability reports query 0 ready and query 1 unavailable");
    vkResetQueryPool(ctx.device, occ_pool, 0, 2);
    QueryResult64 occ_reset = read_query64(ctx, occ_pool, 0);
    EXPECT(occ_reset.available == 0 && occ_reset.value == 0,
           "vkResetQueryPool resets an occlusion query");
    vkDestroyQueryPool(ctx.device, occ_pool, nullptr);

    // Before submission the query is unavailable.  The availability bit
    // reports 0 and the call still succeeds.
    QueryResult64 before = read_query64(ctx, pool, 0);
    EXPECT(before.available == 0, "an unwritten query is unavailable");
    uint64_t range_value = 0;
    EXPECT(vkGetQueryPoolResults(ctx.device, pool, kQueries - 1, 2,
                                 sizeof range_value, &range_value, 8,
                                 VK_QUERY_RESULT_64_BIT) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "an out-of-range query read fails loudly");

    // Reset then two timestamps separated by a real host delay so the
    // monotonic relation is unambiguous even at coarse clock resolution.
    if (!run_commands(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 2);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    if (!submit(ctx)) return false;
    QueryResult64 q0 = read_query64(ctx, pool, 0);
    EXPECT(q0.available == 1, "the first timestamp is available after submit");
    EXPECT(q0.value != 0, "the first timestamp is non-zero");

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (!record_timestamp(ctx, pool, 1, false)) return false;
    QueryResult64 q1 = read_query64(ctx, pool, 1);
    EXPECT(q1.available == 1, "the second timestamp is available");
    EXPECT(q1.value > q0.value, "timestamps are monotonically increasing");
    std::printf("queries: timestamp[0]=%llu timestamp[1]=%llu\n",
                static_cast<unsigned long long>(q0.value),
                static_cast<unsigned long long>(q1.value));

    // A 32-bit read is accepted for the same result.
    uint32_t lo = 0;
    EXPECT(vkGetQueryPoolResults(ctx.device, pool, 1, 1, sizeof lo, &lo,
                                 sizeof lo, 0) == VK_SUCCESS,
           "32-bit query results are supported");
    EXPECT(lo == static_cast<uint32_t>(q1.value),
           "the 32-bit result is the low word");

    // Reset through the command buffer: both queries become unavailable and
    // their values read as zero.
    if (!run_commands(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 2);
    if (!submit(ctx)) return false;
    QueryResult64 r0 = read_query64(ctx, pool, 0);
    QueryResult64 r1 = read_query64(ctx, pool, 1);
    EXPECT(r0.available == 0 && r1.available == 0,
           "vkCmdResetQueryPool makes queries unavailable again");
    EXPECT(r0.value == 0 && r1.value == 0,
           "vkCmdResetQueryPool zeroes the query results");

    // A timestamp written after the reset is newer than either earlier value.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!record_timestamp(ctx, pool, 2, false)) return false;
    QueryResult64 q2 = read_query64(ctx, pool, 2);
    EXPECT(q2.available == 1 && q2.value > q1.value,
           "a timestamp after reset keeps increasing");

    // Host reset (Vulkan 1.2 core) has the same effect.
    vkResetQueryPool(ctx.device, pool, 2, 1);
    QueryResult64 h2 = read_query64(ctx, pool, 2);
    EXPECT(h2.available == 0 && h2.value == 0,
           "vkResetQueryPool makes the query unavailable");

    // Out-of-range write/read: the recorder rejects it loudly (no command) and
    // the pool stays usable, so a later valid timestamp still works.
    if (!run_commands(ctx)) return false;
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool,
                        kQueries);
    if (!submit(ctx)) return false;
    QueryResult64 out_of_range = read_query64(ctx, pool, 2);
    EXPECT(out_of_range.available == 0,
           "an out-of-range timestamp write records nothing");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!record_timestamp(ctx, pool, 3, false)) return false;
    QueryResult64 q3 = read_query64(ctx, pool, 3);
    EXPECT(q3.available == 1 && q3.value >= q2.value,
           "the pool remains usable after a rejected write");

    vkDestroyQueryPool(ctx.device, pool, nullptr);
    return true;
}

bool test_clear_and_readback(GfxContext& ctx) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    if (!run_commands(ctx)) return false;
    VkClearColorValue color{};
    color.float32[0] = 0.1f;
    color.float32[1] = 0.2f;
    color.float32[2] = 0.3f;
    color.float32[3] = 1.0f;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(ctx.cb, img.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1,
                         &range);
    if (!submit(ctx)) return false;

    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    const uint8_t* px = static_cast<const uint8_t*>(mapped);
    bool ok = true;
    for (uint32_t i = 0; i < kW * kH; ++i) {
        if (px[i * 4 + 0] != 26 || px[i * 4 + 1] != 51 ||
            px[i * 4 + 2] != 77 || px[i * 4 + 3] != 255) {
            ok = false;
            break;
        }
    }
    EXPECT(ok, "vkCmdClearColorImage wrote 0.1/0.2/0.3/1.0 to every pixel");
    vkUnmapMemory(ctx.device, img.memory);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

bool test_render_pass_clear(GfxContext& ctx, VkRenderPass rp) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    create_framebuffer(ctx, rp, img, &fb);
    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.5f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    const uint8_t* px = static_cast<const uint8_t*>(mapped);
    bool ok = true;
    for (uint32_t i = 0; i < kW * kH; ++i)
        if (px[i * 4 + 1] != 128 || px[i * 4 + 3] != 255) ok = false;
    EXPECT(ok, "render pass loadOp CLEAR cleared the attachment");
    vkUnmapMemory(ctx.device, img.memory);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

std::vector<uint8_t> read_image_pixels(GfxContext& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out;
    VkResult r = vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                             &mapped);
    EXPECT(r == VK_SUCCESS, "vkMapMemory(image) succeeds");
    if (r != VK_SUCCESS) return out;
    const size_t bytes = static_cast<size_t>(kW) * kH * 4;
    out.assign(static_cast<const uint8_t*>(mapped),
               static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return out;
}

// G6.11 Vulkan point/line pixel test. The RTL CTest driver runs this mode on
// the RefBackend and the SimBackend and compares the dumps byte for byte.
// All vertices in a draw share one colour, so smooth interpolation is
// trivially constant and the differential isolates coverage/topology.
bool test_primitives(GfxContext& ctx, VkRenderPass rp, const char* out_path) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    create_framebuffer(ctx, rp, img, &fb);

    auto ndc = [](float p, float extent) {
        return (p - extent * 0.5f) / (extent * 0.5f);
    };
    std::vector<Vertex> verts;
    auto add = [&](float x, float y, float r, float g, float b) {
        Vertex v{};
        v.pos[0] = ndc(x, static_cast<float>(kW));
        v.pos[1] = ndc(y, static_cast<float>(kH));
        v.color[0] = r;
        v.color[1] = g;
        v.color[2] = b;
        verts.push_back(v);
    };
    // Point list: centres (8.5,8.5), (20.5,8.5), a shared pixel corner
    // (8.0,20.0) whose half-open size-1 square selects the lower-left pixel,
    // and an interior point.
    add(8.5f, 8.5f, 1.0f, 0.0f, 0.0f);
    add(20.5f, 8.5f, 1.0f, 0.0f, 0.0f);
    add(8.0f, 20.0f, 1.0f, 0.0f, 0.0f);
    add(40.5f, 40.5f, 1.0f, 0.0f, 0.0f);
    // Line list: horizontal, vertical, diagonal and steep segments.
    add(4.5f, 30.5f, 0.0f, 1.0f, 0.0f);
    add(20.5f, 30.5f, 0.0f, 1.0f, 0.0f);
    add(30.5f, 4.5f, 0.0f, 1.0f, 0.0f);
    add(30.5f, 20.5f, 0.0f, 1.0f, 0.0f);
    add(4.5f, 40.5f, 0.0f, 1.0f, 0.0f);
    add(12.5f, 48.5f, 0.0f, 1.0f, 0.0f);
    add(45.5f, 8.5f, 0.0f, 1.0f, 0.0f);
    add(48.5f, 28.5f, 0.0f, 1.0f, 0.0f);
    // Line strip: three connected segments sharing vertices.
    add(20.5f, 50.5f, 0.0f, 0.0f, 1.0f);
    add(30.5f, 50.5f, 0.0f, 0.0f, 1.0f);
    add(30.5f, 56.5f, 0.0f, 0.0f, 1.0f);
    add(40.5f, 56.5f, 0.0f, 0.0f, 1.0f);

    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VkBuffer vbuf = make_buffer(ctx, verts.size() * sizeof(Vertex),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
    if (!vbuf) return false;
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    std::memcpy(mapped, verts.data(), verts.size() * sizeof(Vertex));
    vkUnmapMemory(ctx.device, vmem);

    VkPipeline point_pipe = VK_NULL_HANDLE;
    VkPipeline line_pipe = VK_NULL_HANDLE;
    VkPipeline strip_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &point_pipe,
                                  VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ||
        !create_graphics_pipeline(ctx, rp, &line_pipe,
                                  VK_PRIMITIVE_TOPOLOGY_LINE_LIST) ||
        !create_graphics_pipeline(ctx, rp, &strip_pipe,
                                  VK_PRIMITIVE_TOPOLOGY_LINE_STRIP))
        return false;

    // Loud negative matrix: culling does not apply to points/lines, MSAA
    // points/lines are unsupported, restart is forbidden on line lists, and
    // wide lines are outside the subset.
    VkPipeline bad = VK_NULL_HANDLE;
    EXPECT(!create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false, true,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_BACK_BIT) &&
               bad == VK_NULL_HANDLE,
           "culling a point pipeline fails loudly");
    EXPECT(!create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, false, true,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_4_BIT) &&
               bad == VK_NULL_HANDLE,
           "4x MSAA lines fail loudly");
    EXPECT(!create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, true, true) &&
               bad == VK_NULL_HANDLE,
           "primitive restart on a line list fails loudly");
    EXPECT(create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, 0.0f) &&
               bad != VK_NULL_HANDLE,
           "lineWidth 0 clamps to the nearest supported width (1.0)");
    if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
    EXPECT(create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, -1.0f) &&
               bad != VK_NULL_HANDLE,
           "negative lineWidth clamps to the nearest supported width (1.0)");
    if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
    EXPECT(!create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, true,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT,
               std::numeric_limits<float>::quiet_NaN()) &&
               bad == VK_NULL_HANDLE,
           "non-finite lineWidth fails loudly");
    EXPECT(create_graphics_pipeline(
               ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false,
               false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
               VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, 8.5f) &&
               bad != VK_NULL_HANDLE,
           "lineWidth above the advertised maximum clamps to 8.0");
    if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);

    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &offset);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, point_pipe);
    vkCmdDraw(ctx.cb, 4, 1, 0, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipe);
    vkCmdDraw(ctx.cb, 8, 1, 4, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, strip_pipe);
    vkCmdDraw(ctx.cb, 4, 1, 12, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> px = read_image_pixels(ctx, img);
    if (px.size() != static_cast<size_t>(kW) * kH * 4) return false;
    auto at = [&](uint32_t x, uint32_t y, int c) {
        return px[(static_cast<size_t>(y) * kW + x) * 4 + c];
    };
    EXPECT(at(8, 8, 0) == 255 && at(8, 8, 1) == 0,
           "point at a pixel centre covers that pixel");
    EXPECT(at(7, 19, 0) == 255 && at(8, 19, 0) == 0 &&
               at(7, 20, 0) == 0 && at(8, 20, 0) == 0,
           "point on a pixel corner selects the lower-left pixel");
    EXPECT(at(10, 30, 1) == 255 && at(10, 30, 0) == 0,
           "horizontal line covers its span");
    EXPECT(at(30, 10, 1) == 255, "vertical line covers its span");
    EXPECT(at(6, 42, 1) == 255, "diagonal line covers its span");
    EXPECT(at(25, 50, 2) == 255 && at(35, 56, 2) == 255,
           "line strip covers both segments");
    uint32_t drawn = 0;
    for (uint32_t i = 0; i < kW * kH; ++i)
        if (px[i * 4] || px[i * 4 + 1] || px[i * 4 + 2]) ++drawn;
    EXPECT(drawn > 60, "points and lines produced fragments");

    FILE* f = std::fopen(out_path, "wb");
    if (!f) {
        ++g_failures;
        return false;
    }
    std::fwrite(px.data(), 1, px.size(), f);
    std::fclose(f);

    vkDestroyPipeline(ctx.device, point_pipe, nullptr);
    vkDestroyPipeline(ctx.device, line_pipe, nullptr);
    vkDestroyPipeline(ctx.device, strip_pipe, nullptr);
    vkDestroyBuffer(ctx.device, vbuf, nullptr);
    vkFreeMemory(ctx.device, vmem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

// G6.11 wide-line Vulkan test: limits, loud rejection matrix, and a directed
// corpus of widths 1/2/3.5/8 across horizontal, vertical, diagonal, steep,
// strip, strip-restart and gradient-interpolated lines. The CPU model below
// mirrors the fixed-point butt-capped rectangle rule implemented by the RTL,
// the RefBackend and tests/test_rasterizer_model.py, so the final image is
// checked exactly against it; the RTL CTest driver additionally requires the
// RefBackend and SimBackend dumps to be byte-identical.
bool test_wide_lines(GfxContext& ctx, VkRenderPass rp, const char* out_path) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(std::fabs(props.limits.lineWidthRange[0] - 1.0f) < 1e-6f &&
               std::fabs(props.limits.lineWidthRange[1] - 8.0f) < 1e-6f,
           "lineWidthRange advertises [1, 8]");
    EXPECT(std::fabs(props.limits.lineWidthGranularity - 1.0f / 16.0f) <
               1e-6f,
           "lineWidthGranularity advertises 1/16");
    EXPECT(props.limits.strictLines == VK_FALSE,
           "strictLines stays false (width-1 diamond-exit path)");
    EXPECT(props.limits.pointSizeRange[0] == 1.0f &&
               props.limits.pointSizeRange[1] == 64.0f,
           "pointSizeRange advertises [1, 64] for the compiler subset");
    {
        VkPhysicalDeviceLineRasterizationFeaturesKHR lf{};
        lf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 lf2{};
        lf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lf2.pNext = &lf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &lf2);
        EXPECT(lf.rectangularLines == VK_TRUE &&
                   lf.bresenhamLines == VK_FALSE &&
                   lf.smoothLines == VK_FALSE &&
                   lf.stippledRectangularLines == VK_FALSE &&
                   lf.stippledBresenhamLines == VK_FALSE &&
                   lf.stippledSmoothLines == VK_FALSE,
               "line rasterization features advertise rectangularLines only");
        VkPhysicalDeviceLineRasterizationPropertiesKHR lp{};
        lp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 lp2{};
        lp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lp2.pNext = &lp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &lp2);
        EXPECT(lp.lineSubPixelPrecisionBits == 4,
               "lineSubPixelPrecisionBits is 4");
    }
    // VK_KHR_line_rasterization static line state: DEFAULT and RECTANGULAR
    // pipelines map to the existing width-1 diamond/wide butt-capped
    // rectangle contract; unsupported modes/stipple/malformed pNext reject.
    VkPipelineRasterizationLineStateCreateInfoKHR line_state{};
    line_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR;
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    {
        VkPipeline p_def = VK_NULL_HANDLE;
        const bool made = create_graphics_pipeline(
            ctx, rp, &p_def, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false,
            false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
            VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, 2.0f, false,
            &line_state);
        EXPECT(made && p_def != VK_NULL_HANDLE,
               "DEFAULT line rasterization pipeline accepted");
        if (p_def) vkDestroyPipeline(ctx.device, p_def, nullptr);
    }
    auto expect_line_reject = [&](const void* raster_pnext,
                                  const char* what) {
        VkPipeline bad = VK_NULL_HANDLE;
        const bool made = create_graphics_pipeline(
            ctx, rp, &bad, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, true,
            false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
            VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, 2.0f, false,
            raster_pnext);
        EXPECT(!made && bad == VK_NULL_HANDLE, what);
        if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
    };
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
    expect_line_reject(&line_state, "BRESENHAM line mode rejected");
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR;
    expect_line_reject(&line_state, "smooth line mode rejected");
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    line_state.stippledLineEnable = VK_TRUE;
    line_state.lineStippleFactor = 1;
    line_state.lineStipplePattern = 0xFFFF;
    expect_line_reject(&line_state, "stippled line state rejected");
    line_state.lineStippleFactor = 0;
    expect_line_reject(&line_state, "invalid stipple factor rejected");
    line_state.stippledLineEnable = VK_FALSE;
    line_state.lineStippleFactor = 0;
    line_state.lineRasterizationMode =
        static_cast<VkLineRasterizationModeKHR>(99);
    expect_line_reject(&line_state, "invalid line mode enum rejected");
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    line_state.stippledLineEnable = static_cast<VkBool32>(2);
    expect_line_reject(&line_state, "non-boolean stipple enable rejected");
    line_state.stippledLineEnable = VK_FALSE;
    VkPipelineRasterizationLineStateCreateInfoKHR line_dup = line_state;
    line_state.pNext = &line_dup;
    expect_line_reject(&line_state, "duplicate line state rejected");
    line_state.pNext = nullptr;
    VkBaseInStructure unknown_raster_pnext{};
    unknown_raster_pnext.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    line_state.pNext = &unknown_raster_pnext;
    expect_line_reject(&line_state, "unknown line pNext rejected");
    line_state.pNext = nullptr;

    // Nearest-supported-width matrix: finite out-of-range values clamp to
    // the advertised [1, 8] range; non-finite values reject; MSAA wide lines
    // remain outside the bounded implementation subset.
    auto expect_reject = [&](const char* what, float width,
                             VkPrimitiveTopology topo,
                             VkSampleCountFlagBits samples) {
        VkPipeline bad = VK_NULL_HANDLE;
        const bool made = create_graphics_pipeline(
            ctx, rp, &bad, topo, false, true, false,
            VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
            VK_CULL_MODE_NONE, samples, width);
        EXPECT(!made && bad == VK_NULL_HANDLE, what);
        if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
    };
    auto expect_clamped = [&](const char* what, float width) {
        VkPipeline clamped = VK_NULL_HANDLE;
        const bool made = create_graphics_pipeline(
            ctx, rp, &clamped, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false,
            false, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
            VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, width);
        EXPECT(made && clamped != VK_NULL_HANDLE, what);
        if (clamped) vkDestroyPipeline(ctx.device, clamped, nullptr);
    };
    expect_clamped("lineWidth 0 clamps to nearest supported width (1.0)",
                   0.0f);
    expect_clamped("negative lineWidth clamps to nearest supported width",
                   -1.0f);
    expect_reject("NaN lineWidth is rejected",
                  std::numeric_limits<float>::quiet_NaN(),
                  VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                  VK_SAMPLE_COUNT_1_BIT);
    expect_clamped("lineWidth above 8 clamps to nearest supported width "
                   "(8.0)",
                   8.5f);
    expect_reject("4x MSAA wide lines are rejected",
                 2.0f, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
                 VK_SAMPLE_COUNT_4_BIT);
    expect_reject("8x MSAA wide lines are rejected",
                 3.5f, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                 VK_SAMPLE_COUNT_8_BIT);
    // Wide adjacency lines share the exact line path and stay accepted.
    VkPipeline adj_probe = VK_NULL_HANDLE;
    const bool adj_ok = create_graphics_pipeline(
        ctx, rp, &adj_probe, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        false, false, false, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE, VK_SAMPLE_COUNT_1_BIT, 2.0f);
    EXPECT(adj_ok && adj_probe != VK_NULL_HANDLE,
           "wide line-list adjacency pipeline is accepted");
    if (adj_probe) vkDestroyPipeline(ctx.device, adj_probe, nullptr);

    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    create_framebuffer(ctx, rp, img, &fb);

    auto ndc = [](float p, float extent) {
        return (p - extent * 0.5f) / (extent * 0.5f);
    };
    struct Seg {
        float ax, ay, bx, by;
        uint8_t r, g, b;
    };
    auto add_seg = [&](std::vector<Vertex>& verts, const Seg& s,
                       float r0, float g0, float b0, float r1, float g1,
                       float b1) {
        Vertex a{};
        a.pos[0] = ndc(s.ax, static_cast<float>(kW));
        a.pos[1] = ndc(s.ay, static_cast<float>(kH));
        a.color[0] = r0; a.color[1] = g0; a.color[2] = b0;
        Vertex b{};
        b.pos[0] = ndc(s.bx, static_cast<float>(kW));
        b.pos[1] = ndc(s.by, static_cast<float>(kH));
        b.color[0] = r1; b.color[1] = g1; b.color[2] = b1;
        verts.push_back(a);
        verts.push_back(b);
    };
    // Gradient line is drawn first; solid-colour coverage draws follow.
    std::vector<Vertex> grad;
    add_seg(grad, {1.5f, 1.0f, 9.5f, 1.0f, 255, 0, 0},
            1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);

    std::vector<Seg> segs_a = {
        {1.5f, 5.0f, 8.5f, 5.0f, 255, 0, 0},
        {12.0f, 2.5f, 12.0f, 8.5f, 0, 255, 0},
        {18.5f, 3.5f, 24.5f, 9.5f, 0, 0, 255},
        {27.5f, 2.5f, 29.0f, 12.5f, 255, 255, 0},
    };
    std::vector<Seg> segs_b = {
        {1.5f, 14.0f, 8.5f, 14.0f, 0, 255, 255},
        {16.0f, 11.5f, 16.0f, 19.5f, 255, 0, 255},
        {2.5f, 20.5f, 10.5f, 28.5f, 255, 255, 0},
        {27.0f, 20.5f, 29.5f, 30.5f, 255, 255, 255},
    };
    std::vector<Seg> segs_c = {
        {1.5f, 24.0f, 7.5f, 24.0f, 0, 255, 255},
        {20.0f, 14.5f, 20.0f, 21.5f, 255, 0, 255},
    };
    std::vector<Seg> segs_e = {
        {2.5f, 25.5f, 5.5f, 25.5f, 0, 0, 255},
        {5.5f, 25.5f, 5.5f, 22.5f, 0, 0, 255},
        {7.5f, 25.5f, 10.5f, 25.5f, 0, 0, 255},
    };
    std::vector<Seg> segs_d = {
        {11.5f, 28.0f, 15.5f, 28.0f, 0, 255, 0},
        {15.5f, 28.0f, 19.5f, 28.0f, 0, 255, 0},
    };
    auto build_verts = [&](const std::vector<Seg>& segs) {
        std::vector<Vertex> v;
        for (const Seg& s : segs) {
            const float r = s.r / 255.0f;
            const float g = s.g / 255.0f;
            const float b = s.b / 255.0f;
            add_seg(v, s, r, g, b, r, g, b);
        }
        return v;
    };
    std::vector<Vertex> va = build_verts(segs_a);
    std::vector<Vertex> vb = build_verts(segs_b);
    std::vector<Vertex> vc = build_verts(segs_c);
    std::vector<Vertex> ve = {{}, {}, {}, {}, {}};
    {
        const float ex[5] = {2.5f, 5.5f, 5.5f, 7.5f, 10.5f};
        const float ey[5] = {25.5f, 25.5f, 22.5f, 25.5f, 25.5f};
        for (int i = 0; i < 5; ++i) {
            ve[i].pos[0] = ndc(ex[i], static_cast<float>(kW));
            ve[i].pos[1] = ndc(ey[i], static_cast<float>(kH));
            ve[i].color[0] = 0.0f;
            ve[i].color[1] = 0.0f;
            ve[i].color[2] = 1.0f;
        }
    }
    std::vector<Vertex> vd = {{}, {}, {}};
    for (int i = 0; i < 3; ++i) {
        vd[i].pos[0] = ndc(11.5f + 4.0f * i, static_cast<float>(kW));
        vd[i].pos[1] = ndc(28.0f, static_cast<float>(kH));
        vd[i].color[0] = 0.0f;
        vd[i].color[1] = 1.0f;
        vd[i].color[2] = 0.0f;
    }
    const uint16_t idx_e[6] = {0, 1, 2, 0xFFFF, 3, 4};

    auto make_vbuf = [&](const std::vector<Vertex>& v,
                         VkBuffer* buf, VkDeviceMemory* mem) {
        *buf = make_buffer(ctx, v.size() * sizeof(Vertex),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mem);
        if (!*buf) return false;
        void* map = nullptr;
        if (vkMapMemory(ctx.device, *mem, 0, VK_WHOLE_SIZE, 0, &map) !=
            VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        std::memcpy(map, v.data(), v.size() * sizeof(Vertex));
        vkUnmapMemory(ctx.device, *mem);
        return true;
    };
    VkBuffer b_grad = VK_NULL_HANDLE, b_a = VK_NULL_HANDLE,
             b_b = VK_NULL_HANDLE, b_c = VK_NULL_HANDLE,
             b_d = VK_NULL_HANDLE, b_e = VK_NULL_HANDLE,
             b_idx = VK_NULL_HANDLE;
    VkDeviceMemory m_grad = VK_NULL_HANDLE, m_a = VK_NULL_HANDLE,
                   m_b = VK_NULL_HANDLE, m_c = VK_NULL_HANDLE,
                   m_d = VK_NULL_HANDLE, m_e = VK_NULL_HANDLE,
                   m_idx = VK_NULL_HANDLE;
    bool ok = make_vbuf(grad, &b_grad, &m_grad) &&
              make_vbuf(va, &b_a, &m_a) &&
              make_vbuf(vb, &b_b, &m_b) &&
              make_vbuf(vc, &b_c, &m_c) &&
              make_vbuf(vd, &b_d, &m_d) &&
              make_vbuf(ve, &b_e, &m_e);
    b_idx = make_buffer(ctx, sizeof idx_e, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                        &m_idx);
    if (b_idx) {
        void* map = nullptr;
        if (vkMapMemory(ctx.device, m_idx, 0, VK_WHOLE_SIZE, 0, &map) ==
            VK_SUCCESS) {
            std::memcpy(map, idx_e, sizeof idx_e);
            vkUnmapMemory(ctx.device, m_idx);
        }
    }
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR;
    VkPipeline p_w2_rect = VK_NULL_HANDLE;
    VkPipeline p_w2 = VK_NULL_HANDLE, p_w2_strip = VK_NULL_HANDLE,
               p_w35 = VK_NULL_HANDLE, p_w35_rst = VK_NULL_HANDLE,
               p_w8 = VK_NULL_HANDLE;
    bool pipes_ok =
        create_graphics_pipeline(ctx, rp, &p_w2,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 2.0f) &&
        create_graphics_pipeline(ctx, rp, &p_w2_rect,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 2.0f, false,
                                 &line_state) &&
        create_graphics_pipeline(ctx, rp, &p_w2_strip,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, false,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 2.0f) &&
        create_graphics_pipeline(ctx, rp, &p_w35,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 3.5f) &&
        create_graphics_pipeline(ctx, rp, &p_w35_rst,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 3.5f) &&
        create_graphics_pipeline(ctx, rp, &p_w8,
                                 VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false,
                                 false, false, VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                                 VK_SAMPLE_COUNT_1_BIT, 8.0f);
    ok = ok && pipes_ok && b_idx != VK_NULL_HANDLE;
    if (!ok) return false;

    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize offset = 0;
    auto draw = [&](VkPipeline pipe, VkBuffer vb) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    };
    draw(p_w2, b_grad);
    vkCmdDraw(ctx.cb, 2, 1, 0, 0);
    draw(p_w2_rect, b_a);
    vkCmdDraw(ctx.cb, static_cast<uint32_t>(va.size()), 1, 0, 0);
    draw(p_w35, b_b);
    vkCmdDraw(ctx.cb, static_cast<uint32_t>(vb.size()), 1, 0, 0);
    draw(p_w8, b_c);
    vkCmdDraw(ctx.cb, static_cast<uint32_t>(vc.size()), 1, 0, 0);
    draw(p_w2_strip, b_d);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    draw(p_w35_rst, b_e);
    vkCmdBindIndexBuffer(ctx.cb, b_idx, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(ctx.cb, 6, 1, 0, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    void* map = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &map) !=
        VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    const uint8_t* px = static_cast<const uint8_t*>(map);
    auto at = [&](uint32_t x, uint32_t y, int c) {
        return px[(static_cast<size_t>(y) * kW + x) * 4 + c];
    };
    // Gradient interpolation along the width-2 line: red at the first pixel,
    // green near the half-open end, blended in the middle.
    EXPECT(at(1, 0, 0) > 240 && at(1, 0, 1) < 16,
           "wide line gradient starts at the provoking endpoint colour");
    EXPECT(at(8, 0, 1) > 200 && at(8, 0, 0) < 64,
           "wide line gradient reaches the second endpoint colour");
    const uint8_t gc = at(4, 0, 1);
    const uint8_t gr = at(4, 0, 0);
    EXPECT(gc > 60 && gc < 200 && gr > 60 && gr < 200,
           "wide line gradient interpolates between the endpoints");

    // CPU fixed-point rectangle coverage model for the solid-colour draws.
    std::vector<uint8_t> expect(static_cast<size_t>(kW) * kH * 4, 0);
    for (uint32_t i = 0; i < kW * kH; ++i) expect[i * 4 + 3] = 255;
    auto paint = [&](const Seg& s, float width) {
        const int64_t axq = wide_q16(s.ax);
        const int64_t ayq = wide_q16(s.ay);
        const int64_t bxq = wide_q16(s.bx);
        const int64_t byq = wide_q16(s.by);
        const int64_t wq = wide_q16(width);
        const wide_i128 dx = static_cast<wide_i128>(bxq) - axq;
        const wide_i128 dy = static_cast<wide_i128>(byq) - ayq;
        const wide_i128 l2 = dx * dx + dy * dy;
        const wide_i128 w2 = static_cast<wide_i128>(wq) * wq;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const int64_t pxf = (static_cast<int64_t>(x) << 16) + 0x8000;
                const int64_t pyf = (static_cast<int64_t>(y) << 16) + 0x8000;
                const wide_i128 qx = static_cast<wide_i128>(pxf) - axq;
                const wide_i128 qy = static_cast<wide_i128>(pyf) - ayq;
                const wide_i128 u = qx * dx + qy * dy;
                const wide_i128 v = dx * qy - dy * qx;
                if (l2 > 0 && u >= 0 && u < l2 &&
                    4 * v * v <= l2 * w2) {
                    const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
                    expect[i] = s.r;
                    expect[i + 1] = s.g;
                    expect[i + 2] = s.b;
                    expect[i + 3] = 255;
                }
            }
        }
    };
    for (const Seg& s : segs_a) paint(s, 2.0f);
    for (const Seg& s : segs_b) paint(s, 3.5f);
    for (const Seg& s : segs_c) paint(s, 8.0f);
    for (const Seg& s : segs_d) paint(s, 2.0f);
    for (const Seg& s : segs_e) paint(s, 3.5f);
    int mismatches = 0;
    int first_bad = -1;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            if (y < 2 && x >= 1 && x <= 8) continue;  // gradient line
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
            for (int c = 0; c < 4; ++c) {
                if (px[i + c] != expect[i + c]) {
                    if (first_bad < 0) first_bad = static_cast<int>(i + c);
                    ++mismatches;
                }
            }
        }
    }
    EXPECT(mismatches == 0, "wide-line solid coverage matches the fixed-point "
                            "rectangle model");
    if (mismatches) {
        std::fprintf(stderr, "wide_lines: %d mismatches, first at byte %d\n",
                     mismatches, first_bad);
    }
    int drawn = 0;
    for (uint32_t i = 0; i < kW * kH; ++i)
        if (px[i * 4] || px[i * 4 + 1] || px[i * 4 + 2]) ++drawn;
    EXPECT(drawn > 100, "wide-line draws cover pixels");
    FILE* f = std::fopen(out_path, "wb");
    if (!f) {
        ++g_failures;
        return false;
    }
    std::fwrite(px, 1, static_cast<size_t>(kW) * kH * 4, f);
    std::fclose(f);
    vkUnmapMemory(ctx.device, img.memory);

    vkDestroyPipeline(ctx.device, p_w2, nullptr);
    vkDestroyPipeline(ctx.device, p_w2_rect, nullptr);
    vkDestroyPipeline(ctx.device, p_w2_strip, nullptr);
    vkDestroyPipeline(ctx.device, p_w35, nullptr);
    vkDestroyPipeline(ctx.device, p_w35_rst, nullptr);
    vkDestroyPipeline(ctx.device, p_w8, nullptr);
    vkDestroyBuffer(ctx.device, b_grad, nullptr);
    vkDestroyBuffer(ctx.device, b_a, nullptr);
    vkDestroyBuffer(ctx.device, b_b, nullptr);
    vkDestroyBuffer(ctx.device, b_c, nullptr);
    vkDestroyBuffer(ctx.device, b_d, nullptr);
    vkDestroyBuffer(ctx.device, b_e, nullptr);
    vkDestroyBuffer(ctx.device, b_idx, nullptr);
    vkFreeMemory(ctx.device, m_grad, nullptr);
    vkFreeMemory(ctx.device, m_a, nullptr);
    vkFreeMemory(ctx.device, m_b, nullptr);
    vkFreeMemory(ctx.device, m_c, nullptr);
    vkFreeMemory(ctx.device, m_d, nullptr);
    vkFreeMemory(ctx.device, m_e, nullptr);
    vkFreeMemory(ctx.device, m_idx, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return mismatches == 0;
}

// G6.1 adjacency pixel test: each adjacency topology draws the same main
// line/triangle geometry as its base topology, once direct and once indexed
// with firstIndex/vertexOffset. Adjacency vertices are placed on-screen at
// distinct positions and would change the image if they were rasterized. The
// RTL CTest driver runs this on RefBackend and SimBackend and compares the
// dumped adjacency images byte for byte.
bool test_adjacency(GfxContext& ctx, VkRenderPass rp, const char* out_path) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;

    struct PairTopo {
        const char* name;
        VkPrimitiveTopology base;
        VkPrimitiveTopology adj;
        std::vector<Vertex> base_verts;
        std::vector<Vertex> adj_verts;
        float color[3];
    };
    auto V = [](float x, float y, float r, float g, float b) {
        Vertex v{};
        v.pos[0] = x;
        v.pos[1] = y;
        v.color[0] = r;
        v.color[1] = g;
        v.color[2] = b;
        return v;
    };
    // Pixel-centre positions (derived from the current target size) keep the
    // width-1 diamond-exit lines off pixel boundaries.
    auto P = [&](float fx, float fy, float r, float g, float b) {
        const float px = std::floor(fx * static_cast<float>(kW)) + 0.5f;
        const float py = std::floor(fy * static_cast<float>(kH)) + 0.5f;
        return V(px / kW * 2.0f - 1.0f, py / kH * 2.0f - 1.0f, r, g, b);
    };
    std::vector<PairTopo> pairs;
    {
        PairTopo p{"line_list_adjacency",
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
                   {}, {}, {1.0f, 0.0f, 0.0f}};
        const float r = p.color[0], g = p.color[1], b = p.color[2];
        Vertex m0 = P(0.125f, 0.25f, r, g, b);
        Vertex m1 = P(0.875f, 0.25f, r, g, b);
        Vertex m2 = P(0.625f, 0.125f, r, g, b);
        Vertex m3 = P(0.625f, 0.875f, r, g, b);
        p.base_verts = {m0, m1, m2, m3};
        p.adj_verts = {P(0.125f, 0.75f, r, g, b), m0, m1,
                       P(0.875f, 0.75f, r, g, b),
                       P(0.125f, 0.625f, r, g, b), m2, m3,
                       P(0.875f, 0.625f, r, g, b)};
        pairs.push_back(p);
    }
    {
        PairTopo p{"line_strip_adjacency",
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY,
                   {}, {}, {0.0f, 1.0f, 0.0f}};
        const float r = p.color[0], g = p.color[1], b = p.color[2];
        Vertex m0 = P(0.125f, 0.125f, r, g, b);
        Vertex m1 = P(0.375f, 0.125f, r, g, b);
        Vertex m2 = P(0.375f, 0.625f, r, g, b);
        Vertex m3 = P(0.875f, 0.625f, r, g, b);
        p.base_verts = {m0, m1, m2, m3};
        p.adj_verts = {P(0.875f, 0.875f, r, g, b), m0, m1, m2, m3,
                       P(0.125f, 0.875f, r, g, b)};
        pairs.push_back(p);
    }
    {
        PairTopo p{"triangle_list_adjacency",
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
                   {}, {}, {0.0f, 0.0f, 1.0f}};
        const float r = p.color[0], g = p.color[1], b = p.color[2];
        Vertex t0 = V(-0.75f, -0.6f, r, g, b);
        Vertex t1 = V(0.75f, -0.6f, r, g, b);
        Vertex t2 = V(0.0f, 0.7f, r, g, b);
        p.base_verts = {t0, t1, t2};
        p.adj_verts = {t0, V(0.8f, 0.7f, r, g, b),
                       t1, V(-0.8f, 0.7f, r, g, b),
                       t2, V(0.0f, -0.75f, r, g, b)};
        pairs.push_back(p);
    }
    {
        PairTopo p{"triangle_strip_adjacency",
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
                   {}, {}, {1.0f, 1.0f, 0.0f}};
        const float r = p.color[0], g = p.color[1], b = p.color[2];
        Vertex b0 = V(-0.75f, -0.6f, r, g, b);
        Vertex b1 = V(-0.1f, -0.6f, r, g, b);
        Vertex b2 = V(-0.75f, 0.5f, r, g, b);
        Vertex b3 = V(-0.1f, 0.5f, r, g, b);
        p.base_verts = {b0, b1, b2, b3};
        p.adj_verts = {b0, V(0.8f, 0.8f, r, g, b),
                       b1, V(0.8f, -0.8f, r, g, b),
                       b2, V(-0.8f, 0.8f, r, g, b),
                       b3, V(0.8f, 0.2f, r, g, b)};
        pairs.push_back(p);
    }

    std::vector<VkPipeline> pipes;
    bool ok = true;
    for (const PairTopo& p : pairs) {
        for (VkPrimitiveTopology t : {p.base, p.adj}) {
            VkPipeline pipe = VK_NULL_HANDLE;
            if (!create_graphics_pipeline(ctx, rp, &pipe, t)) {
                ok = false;
                break;
            }
            pipes.push_back(pipe);
        }
        if (!ok) break;
    }
    if (!ok) return false;

    auto render_case = [&](VkPipeline pipe, const std::vector<Vertex>& verts,
                           const std::vector<uint32_t>* indices,
                           uint32_t first_index, int32_t vertex_offset,
                           std::vector<uint8_t>* out) -> bool {
        VkDeviceMemory vmem = VK_NULL_HANDLE;
        VkBuffer vbuf = make_buffer(ctx, verts.size() * sizeof(Vertex),
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
        if (!vbuf) return false;
        void* map = nullptr;
        if (vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &map) !=
            VK_SUCCESS) { ++g_failures; return false; }
        std::memcpy(map, verts.data(), verts.size() * sizeof(Vertex));
        vkUnmapMemory(ctx.device, vmem);
        VkDeviceMemory imem = VK_NULL_HANDLE;
        VkBuffer ibuf = VK_NULL_HANDLE;
        if (indices) {
            ibuf = make_buffer(ctx, indices->size() * 4,
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &imem);
            if (!ibuf) return false;
            void* imap = nullptr;
            if (vkMapMemory(ctx.device, imem, 0, VK_WHOLE_SIZE, 0, &imap) !=
                VK_SUCCESS) { ++g_failures; return false; }
            std::memcpy(imap, indices->data(), indices->size() * 4);
            vkUnmapMemory(ctx.device, imem);
        }
        bool r = true;
        if (!run_commands(ctx)) r = false;
        VkClearValue clear{};
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &off);
        if (indices) {
            vkCmdBindIndexBuffer(ctx.cb, ibuf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cb,
                             static_cast<uint32_t>(indices->size() - first_index),
                             1, first_index, vertex_offset, 0);
        } else {
            vkCmdDraw(ctx.cb, static_cast<uint32_t>(verts.size()), 1, 0, 0);
        }
        vkCmdEndRenderPass(ctx.cb);
        if (r && !submit(ctx)) r = false;
        if (r) *out = read_image_pixels(ctx, img);
        vkDestroyBuffer(ctx.device, vbuf, nullptr);
        vkFreeMemory(ctx.device, vmem, nullptr);
        if (ibuf) {
            vkDestroyBuffer(ctx.device, ibuf, nullptr);
            vkFreeMemory(ctx.device, imem, nullptr);
        }
        return r && out->size() == static_cast<size_t>(kW) * kH * 4;
    };

    std::vector<uint8_t> all;
    size_t dump_count = 0;
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        const PairTopo& p = pairs[pi];
        VkPipeline base_pipe = pipes[2 * pi];
        VkPipeline adj_pipe = pipes[2 * pi + 1];
        for (int mode = 0; mode < 2; ++mode) {
            bool indexed = mode == 1;
            std::vector<Vertex> bv = p.base_verts;
            std::vector<Vertex> av = p.adj_verts;
            std::vector<uint32_t> bi, ai;
            uint32_t first_index = 0;
            int32_t vertex_offset = 0;
            if (indexed) {
                // Prepend a dummy vertex and index so firstIndex=1 skips it;
                // vertexOffset=1 shifts the 0-based indices onto the real
                // vertices at buffer slots 1..N.
                Vertex dummy{};
                dummy.color[0] = 0.0f;
                dummy.color[1] = 0.0f;
                dummy.color[2] = 0.0f;
                bv.insert(bv.begin(), dummy);
                av.insert(av.begin(), dummy);
                bi.push_back(0);
                for (uint32_t i = 0; i < p.base_verts.size(); ++i)
                    bi.push_back(i);
                ai.push_back(0);
                for (uint32_t i = 0; i < p.adj_verts.size(); ++i)
                    ai.push_back(i);
                first_index = 1;
                vertex_offset = 1;
            }
            std::vector<uint8_t> base_px, adj_px;
            bool r = render_case(base_pipe, bv, indexed ? &bi : nullptr,
                                 first_index, vertex_offset, &base_px);
            r = r && render_case(adj_pipe, av, indexed ? &ai : nullptr,
                                 first_index, vertex_offset, &adj_px);
            if (!r) { ok = false; break; }
            size_t diff = 0;
            uint32_t nonblack = 0;
            for (size_t i = 0; i < base_px.size(); ++i)
                if (base_px[i] != adj_px[i]) ++diff;
            for (size_t i = 0; i + 3 < adj_px.size(); i += 4)
                if (adj_px[i] || adj_px[i + 1] || adj_px[i + 2]) ++nonblack;
            EXPECT(diff == 0,
                   (std::string("adjacency image equals base topology: ") +
                    p.name + (indexed ? " indexed" : " direct")).c_str());
            EXPECT(nonblack > 8,
                   (std::string("adjacency draw covers pixels: ") +
                    p.name + (indexed ? " indexed" : " direct")).c_str());
            std::printf("adjacency %s %s: %u covered pixels, %zu byte "
                        "differences vs base topology\n",
                        p.name, indexed ? "indexed" : "direct", nonblack,
                        diff);
            if (diff || nonblack <= 8) ok = false;
            all.insert(all.end(), adj_px.begin(), adj_px.end());
            ++dump_count;
        }
    }

    // Negative/validation matrix for adjacency topologies.
    {
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, false,
                   true, false, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_UNDEFINED, VK_CULL_MODE_BACK_BIT) &&
                   p == VK_NULL_HANDLE,
               "culling a line-list adjacency pipeline fails loudly");
        p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, false,
                   true, false, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_UNDEFINED, VK_CULL_MODE_FRONT_BIT) &&
                   p == VK_NULL_HANDLE,
               "culling a line-strip adjacency pipeline fails loudly");
        p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, false,
                   true, false, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                   VK_SAMPLE_COUNT_4_BIT) &&
                   p == VK_NULL_HANDLE,
               "4x MSAA line-list adjacency fails loudly");
        p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, false,
                   true, false, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                   VK_SAMPLE_COUNT_4_BIT) &&
                   p == VK_NULL_HANDLE,
               "4x MSAA line-strip adjacency fails loudly");
        // Triangle adjacency shares the triangle culling/MSAA policy.
        p = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                ctx, rp, &p,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, false,
                false, false, VK_FORMAT_R8G8B8A8_UNORM,
                VK_FORMAT_UNDEFINED, VK_CULL_MODE_BACK_BIT))
            vkDestroyPipeline(ctx.device, p, nullptr);
        else
            ok = false;
        p = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                ctx, rp, &p,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, false,
                false, false, VK_FORMAT_R8G8B8A8_UNORM,
                VK_FORMAT_UNDEFINED, VK_CULL_MODE_FRONT_BIT))
            vkDestroyPipeline(ctx.device, p, nullptr);
        else
            ok = false;
        p = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                ctx, VK_NULL_HANDLE, &p,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, false,
                false, true, VK_FORMAT_R8G8B8A8_UNORM,
                VK_FORMAT_UNDEFINED, VK_CULL_MODE_BACK_BIT,
                VK_SAMPLE_COUNT_4_BIT))
            vkDestroyPipeline(ctx.device, p, nullptr);
        else
            ok = false;
        p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, true,
                   true),
               "primitive restart on a line-list adjacency pipeline fails");
        p = VK_NULL_HANDLE;
        EXPECT(!create_graphics_pipeline(
                   ctx, rp, &p,
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, true,
                   true),
               "primitive restart on a triangle-list adjacency pipeline "
               "fails");
        p = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                ctx, rp, &p,
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, true))
            vkDestroyPipeline(ctx.device, p, nullptr);
        else
            ok = false;
    }

    if (out_path) {
        FILE* f = std::fopen(out_path, "wb");
        if (!f) {
            ++g_failures;
            ok = false;
        } else {
            std::fwrite(all.data(), 1, all.size(), f);
            std::fclose(f);
        }
    }
    EXPECT(dump_count == pairs.size() * 2,
           "all direct/indexed adjacency pairs were rendered");

    // Out-of-range trailing adjacency index must fail submit even though the
    // main triangle indices 0,2,4 are all inside the 5-vertex buffer.
    {
        const Vertex five[5] = {
            {{-0.5f, -0.5f}, {1, 0, 0}}, {{0.5f, -0.5f}, {1, 0, 0}},
            {{0.0f, 0.5f}, {1, 0, 0}}, {{-0.5f, 0.5f}, {1, 0, 0}},
            {{0.5f, 0.5f}, {1, 0, 0}},
        };
        VkDeviceMemory vmem = VK_NULL_HANDLE, imem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof five,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
        VkBuffer ib = make_buffer(ctx, 6 * 2,
                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &imem);
        void* vm = nullptr;
        vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &vm);
        std::memcpy(vm, five, sizeof five);
        vkUnmapMemory(ctx.device, vmem);
        const uint16_t window[6] = {0, 1, 2, 3, 4, 5};
        void* im = nullptr;
        vkMapMemory(ctx.device, imem, 0, VK_WHOLE_SIZE, 0, &im);
        std::memcpy(im, window, sizeof window);
        vkUnmapMemory(ctx.device, imem);
        VkPipeline p = VK_NULL_HANDLE;
        if (create_graphics_pipeline(
                ctx, rp, &p,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY)) {
            if (run_commands(ctx)) {
                VkClearValue clear{};
                clear.color.float32[3] = 1.0f;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {kW, kH}};
                rbi.clearValueCount = 1;
                rbi.pClearValues = &clear;
                vkCmdBeginRenderPass(ctx.cb, &rbi,
                                     VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(ctx.cb,
                                  VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                VkDeviceSize off = 0;
                vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
                vkCmdBindIndexBuffer(ctx.cb, ib, 0, VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(ctx.cb, 6, 1, 0, 0, 0);
                vkCmdEndRenderPass(ctx.cb);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
                EXPECT(r != VK_SUCCESS,
                       "out-of-range adjacency vertex fails the submit");
            }
            vkDestroyPipeline(ctx.device, p, nullptr);
        }
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vmem, nullptr);
        vkDestroyBuffer(ctx.device, ib, nullptr);
        vkFreeMemory(ctx.device, imem, nullptr);
    }

    for (VkPipeline p : pipes) vkDestroyPipeline(ctx.device, p, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return ok;
}

void dynamic_begin(GfxContext& ctx, const Image& color,
                   const VkClearValue& clear, bool clear_color = true,
                   int32_t area_w = static_cast<int32_t>(kW),
                   int32_t area_h = static_cast<int32_t>(kH)) {
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = clear_color ? VK_ATTACHMENT_LOAD_OP_CLEAR
                            : VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue = clear;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0},
                     {static_cast<uint32_t>(area_w),
                      static_cast<uint32_t>(area_h)}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(ctx.cb, &ri);
}

bool test_dynamic_rendering(GfxContext& ctx, VkRenderPass rp) {
    Image ref_img, dyn_img, clear_ref, clear_dyn, neg_img;
    if (!create_image(ctx, &ref_img, kW, kH)) return false;
    if (!create_image(ctx, &dyn_img, kW, kH)) return false;
    if (!create_image(ctx, &clear_ref, kW, kH)) return false;
    if (!create_image(ctx, &clear_dyn, kW, kH)) return false;
    if (!create_image(ctx, &neg_img, kW, kH)) return false;

    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, ref_img, &fb)) return false;
    VkFramebuffer clear_fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, clear_ref, &clear_fb)) return false;

    VkPipeline rp_pipe = VK_NULL_HANDLE;
    VkPipeline dyn_pipe = VK_NULL_HANDLE;
    VkPipeline wrong_fmt_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &rp_pipe)) return false;
    if (!create_graphics_pipeline(ctx, VK_NULL_HANDLE, &dyn_pipe,
                                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false,
                                  false, true)) {
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
        return false;
    }
    if (!create_graphics_pipeline(
            ctx, VK_NULL_HANDLE, &wrong_fmt_pipe,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false, true,
            VK_FORMAT_A2B10G10R10_UNORM_PACK32)) {
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
        vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
        return false;
    }

    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kVertices, sizeof(kVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    VkClearValue clear{};
    clear.color.float32[0] = 0.05f;
    clear.color.float32[1] = 0.10f;
    clear.color.float32[2] = 0.20f;
    clear.color.float32[3] = 1.0f;

    // ---- render-pass triangle -------------------------------------------------
    if (!run_commands(ctx)) return false;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // ---- dynamic-rendering triangle ------------------------------------------
    if (!run_commands(ctx)) return false;
    dynamic_begin(ctx, dyn_img, clear);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    const std::vector<uint8_t> ref = read_image_pixels(ctx, ref_img);
    const std::vector<uint8_t> dyn = read_image_pixels(ctx, dyn_img);
    size_t diff = 0;
    size_t nonblack = 0;
    for (size_t i = 0; i + 3 < ref.size(); i += 4) {
        // The clear colour is non-black; count pixels the triangle changed.
        if (ref[i] != 13 || ref[i + 1] != 26 || ref[i + 2] != 51) ++nonblack;
        for (int b = 0; b < 4; ++b)
            if (ref[i + b] != dyn[i + b]) ++diff;
    }
    EXPECT(nonblack > 600, "the dynamic-rendering triangle covers pixels");
    EXPECT(diff == 0, "dynamic-rendering triangle matches the render-pass image");
    std::printf("dynamic_rendering: triangle %zu covered pixels, %zu byte "
                "differences\n", nonblack, diff);

    // ---- clear-only path ------------------------------------------------------
    if (!run_commands(ctx)) return false;
    VkRenderPassBeginInfo crbi{};
    crbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    crbi.renderPass = rp;
    crbi.framebuffer = clear_fb;
    crbi.renderArea = {{0, 0}, {kW, kH}};
    crbi.clearValueCount = 1;
    crbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &crbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;
    if (!run_commands(ctx)) return false;
    dynamic_begin(ctx, clear_dyn, clear);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> cref = read_image_pixels(ctx, clear_ref);
    const std::vector<uint8_t> cdyn = read_image_pixels(ctx, clear_dyn);
    size_t clear_diff = 0;
    for (size_t i = 0; i < cref.size(); ++i)
        if (cref[i] != cdyn[i]) ++clear_diff;
    EXPECT(clear_diff == 0, "dynamic-rendering clear matches the render pass");
    EXPECT(cref[0] == 13 && cref[1] == 26 && cref[2] == 51 && cref[3] == 255,
           "the shared clear colour is packed as expected");
    std::printf("dynamic_rendering: clear %zu byte differences\n", clear_diff);

    // ---- negative: format and pipeline-kind mismatches -----------------------
    VkClearValue red{};
    red.color.float32[0] = 1.0f;
    red.color.float32[3] = 1.0f;
    if (!run_commands(ctx)) return false;
    dynamic_begin(ctx, neg_img, red);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, wrong_fmt_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);  // rejected: format mismatch
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);  // rejected: render-pass pipeline
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> neg = read_image_pixels(ctx, neg_img);
    bool untouched = true;
    for (size_t i = 0; i + 3 < neg.size(); i += 4)
        if (neg[i] != 255 || neg[i + 1] != 0 || neg[i + 2] != 0 ||
            neg[i + 3] != 255)
            untouched = false;
    EXPECT(untouched, "mismatched dynamic pipelines draw nothing");

    // ---- negative: render area must stay inside the attachment ----------------
    if (!run_commands(ctx)) return false;
    dynamic_begin(ctx, neg_img, red, true, static_cast<int32_t>(kW) + 1,
                  static_cast<int32_t>(kH) + 1);  // rejected
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);  // no active rendering
    vkCmdEndRendering(ctx.cb);                 // no active rendering
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> neg2 = read_image_pixels(ctx, neg_img);
    EXPECT(neg2 == neg, "a rejected renderArea leaves the attachment untouched");

    // ---- negative: double begin and a render pass inside dynamic rendering --
    if (!run_commands(ctx)) return false;
    dynamic_begin(ctx, neg_img, red);
    dynamic_begin(ctx, neg_img, clear);  // rejected: already active
    vkCmdEndRendering(ctx.cb);
    dynamic_begin(ctx, neg_img, clear, false);
    VkRenderPassBeginInfo nrbi{};
    nrbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    nrbi.renderPass = rp;
    nrbi.framebuffer = fb;
    nrbi.renderArea = {{0, 0}, {kW, kH}};
    nrbi.clearValueCount = 1;
    nrbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &nrbi, VK_SUBPASS_CONTENTS_INLINE);  // rejected
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, wrong_fmt_pipe, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, clear_fb, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    for (Image* img : {&ref_img, &dyn_img, &clear_ref, &clear_dyn, &neg_img}) {
        vkDestroyImageView(ctx.device, img->view, nullptr);
        vkDestroyImage(ctx.device, img->image, nullptr);
        vkFreeMemory(ctx.device, img->memory, nullptr);
    }
    return true;
}

// Samples 15% of the way from a triangle vertex toward the centroid, where the
// interpolated colour is dominated by that vertex's colour.
void triangle_sample_point(int vertex, int* px, int* py) {
    const float vx[3] = {5.6f, 57.6f, 32.0f};
    const float vy[3] = {5.6f, 5.6f, 57.6f};
    const float cx = (vx[0] + vx[1] + vx[2]) / 3.0f;
    const float cy = (vy[0] + vy[1] + vy[2]) / 3.0f;
    *px = static_cast<int>(std::lround(vx[vertex] + 0.15f * (cx - vx[vertex])));
    *py = static_cast<int>(std::lround(vy[vertex] + 0.15f * (cy - vy[vertex])));
}

bool test_draw_and_readback(GfxContext& ctx, VkRenderPass rp) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipeline)) return false;

    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    const VkDeviceSize readback_size = static_cast<VkDeviceSize>(kW) * kH * 4;
    VkBuffer rb = make_buffer(ctx, readback_size,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kVertices, sizeof(kVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    if (!run_commands(ctx)) return false;
    // Validated no-op layout transition.
    VkImageMemoryBarrier ib{};
    ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    ib.srcAccessMask = 0;
    ib.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = img.image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr,
                         1, &ib);

    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;  // opaque black background
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    if (!submit(ctx)) return false;

    void* rb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &rb_map));
    const uint8_t* px = static_cast<const uint8_t*>(rb_map);
    std::vector<uint8_t> pixels(px, px + readback_size);

    uint32_t nonblack = 0;
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x)
            if (image_pixel_nonblack(pixels, x, y)) ++nonblack;
    EXPECT(nonblack > 600, "triangle covers a plausible pixel count");
    std::printf("graphics_pipeline: triangle covers %u pixels\n", nonblack);

    const int expected_channel[3] = {0, 1, 2};
    const char* names[3] = {"red", "green", "blue"};
    for (int v = 0; v < 3; ++v) {
        int x = 0, y = 0;
        triangle_sample_point(v, &x, &y);
        const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
        const int c = expected_channel[v];
        const int other0 = (c + 1) % 3;
        const int other1 = (c + 2) % 3;
        const bool dominant = pixels[i + c] > 150 &&
                              pixels[i + c] > pixels[i + other0] * 2 &&
                              pixels[i + c] > pixels[i + other1] * 2;
        EXPECT(dominant, (std::string("vertex colour is ") + names[v] +
                          " near the vertex")
                             .c_str());
        EXPECT(pixels[i + 3] == 255, "covered pixels are opaque");
        std::printf("graphics_pipeline: vertex %d (%d,%d) = %u,%u,%u,%u\n", v, x,
                    y, pixels[i + 0], pixels[i + 1], pixels[i + 2],
                    pixels[i + 3]);
    }
    vkUnmapMemory(ctx.device, rb_mem);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

bool create_variant_pipeline(GfxContext& ctx, VkRenderPass rp,
                             const std::string& fs_name,
                             VkFrontFace front_face, VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/" + fs_name);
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
    VkVertexInputBindingDescription binding{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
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
    rs.frontFace = front_face;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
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
        std::fprintf(stderr, "vkCreateGraphicsPipelines(%s) -> %d\n",
                     fs_name.c_str(), static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

bool draw_variant(GfxContext& ctx, VkRenderPass rp,
                  const std::string& fs_name, VkFrontFace front_face,
                  std::vector<uint8_t>* pixels) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_variant_pipeline(ctx, rp, fs_name, front_face, &pipeline))
        return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    const VkDeviceSize readback_size = static_cast<VkDeviceSize>(kW) * kH * 4;
    VkBuffer rb = make_buffer(ctx, readback_size,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kVertices, sizeof(kVertices));
    vkUnmapMemory(ctx.device, vb_mem);
    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    if (!submit(ctx)) return false;
    void* rb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &rb_map));
    const uint8_t* px = static_cast<const uint8_t*>(rb_map);
    pixels->assign(px, px + readback_size);
    vkUnmapMemory(ctx.device, rb_mem);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

struct FlatVertex {
    float pos[2];
};

const FlatVertex kFlatVertices[6] = {
    {{-0.9f, -0.6f}}, {{-0.15f, -0.6f}}, {{-0.5f, 0.6f}},
    {{0.15f, -0.6f}}, {{0.9f, -0.6f}},   {{0.5f, 0.6f}},
};

bool create_flat_pipeline(GfxContext& ctx, VkRenderPass rp,
                          VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                             "/flat_varying.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                             "/flat_varying.frag.spv");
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
    VkVertexInputBindingDescription binding{0, sizeof(FlatVertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr{
        0, 0, VK_FORMAT_R32G32_SFLOAT,
        static_cast<uint32_t>(offsetof(FlatVertex, pos))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 1;
    vis.pVertexAttributeDescriptions = &attr;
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
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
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
        std::fprintf(stderr, "vkCreateGraphicsPipelines(flat) -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

bool draw_flat_varying(GfxContext& ctx, VkRenderPass rp,
                       std::vector<uint8_t>* pixels) {
    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_flat_pipeline(ctx, rp, &pipeline)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kFlatVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    const VkDeviceSize readback_size = static_cast<VkDeviceSize>(kW) * kH * 4;
    VkBuffer rb = make_buffer(ctx, readback_size,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kFlatVertices, sizeof(kFlatVertices));
    vkUnmapMemory(ctx.device, vb_mem);
    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    if (!submit(ctx)) return false;
    void* rb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &rb_map));
    const uint8_t* px = static_cast<const uint8_t*>(rb_map);
    pixels->assign(px, px + readback_size);
    vkUnmapMemory(ctx.device, rb_mem);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}


bool test_shader_breadth(GfxContext& ctx, VkRenderPass rp) {
    std::vector<uint8_t> px;
    if (!draw_variant(ctx, rp, "discard.frag.spv", VK_FRONT_FACE_COUNTER_CLOCKWISE, &px))
        return false;
    uint32_t left_covered = 0, left_lit = 0, right_lit = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
            const bool lit = px[i] || px[i + 1] || px[i + 2];
            if (x < 32) {
                if (lit) ++left_lit;
                // The triangle covers the left half; count non-background
                // pixels only in the clear before discard would be hard, so
                // just assert nothing survived on the left.
                ++left_covered;
            } else if (lit) {
                ++right_lit;
                EXPECT(px[i] == 255 && px[i + 1] == 0 && px[i + 2] == 0,
                       "surviving discard fragment is red");
            }
        }
    }
    EXPECT(left_lit == 0, "discarded left half leaves the clear colour");
    EXPECT(right_lit > 100, "discard keeps the right half covered");
    std::printf("graphics_pipeline: discard kept %u right-half pixels, "
                "%u left-half pixels killed\n",
                right_lit, left_covered);

    // Front-facing: the same triangle is front-facing with CCW and
    // back-facing when the pipeline flips the convention.
    if (!draw_variant(ctx, rp, "frontfacing.frag.spv", VK_FRONT_FACE_COUNTER_CLOCKWISE,
                      &px))
        return false;
    uint32_t front_red = 0, front_blue = 0;
    for (uint32_t i = 0; i < kW * kH; ++i) {
        const size_t p = static_cast<size_t>(i) * 4;
        if (px[p] > 200 && px[p + 1] < 50 && px[p + 2] < 50) ++front_red;
        if (px[p + 2] > 200 && px[p] < 50 && px[p + 1] < 50) ++front_blue;
    }
    EXPECT(front_blue > 100 && front_red == 0,
           "CCW triangle reports gl_FrontFacing=false (back)");
    if (!draw_variant(ctx, rp, "frontfacing.frag.spv", VK_FRONT_FACE_CLOCKWISE,
                      &px))
        return false;
    front_red = front_blue = 0;
    for (uint32_t i = 0; i < kW * kH; ++i) {
        const size_t p = static_cast<size_t>(i) * 4;
        if (px[p] > 200 && px[p + 1] < 50 && px[p + 2] < 50) ++front_red;
        if (px[p + 2] > 200 && px[p] < 50 && px[p + 1] < 50) ++front_blue;
    }
    EXPECT(front_red > 100 && front_blue == 0,
           "CW triangle reports gl_FrontFacing=true (front)");
    std::printf("graphics_pipeline: FrontFacing CW front (red) pixels=%u, "
                "back (blue) pixels=%u\n",
                front_red, front_blue);

    // Flat integer varying: core's default FIRST provoking vertex selects tag
    // 0 on the left triangle (red) and tag 3 on the right triangle (green).
    if (!draw_flat_varying(ctx, rp, &px)) return false;
    uint32_t left_red = 0, left_green = 0, right_red = 0, right_green = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
            const bool red = px[i] > 200 && px[i + 1] < 50 && px[i + 2] < 50;
            const bool green = px[i + 1] > 200 && px[i] < 50 && px[i + 2] < 50;
            if (x < 32) {
                if (red) ++left_red;
                if (green) ++left_green;
            } else {
                if (red) ++right_red;
                if (green) ++right_green;
            }
        }
    }
    EXPECT(left_red > 100 && left_green == 0,
           "flat integer varying forwards the provoking vertex (left/red)");
    EXPECT(right_green > 100 && right_red == 0,
           "flat integer varying forwards the provoking vertex (right/green)");
    std::printf("graphics_pipeline: flat varying left red=%u green=%u, "
                "right red=%u green=%u\n",
                left_red, left_green, right_red, right_green);
    return true;
}

struct DepthVertex {
    float pos[3];
    float color[3];
};

// Two identical screen-space triangles at different clip-space depth.  With
// depth test LESS the near (green, z=0.25) triangle must win over the far
// (red, z=0.75) one regardless of submission order.
const DepthVertex kDepthVertices[6] = {
    // near, green
    {{-0.9f, -0.9f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.9f, -0.9f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.9f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    // far, red
    {{-0.9f, -0.9f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.9f, -0.9f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.0f, 0.9f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};

// G6.3 early-Z geometry: a small near triangle inside a large far one, so
// the far draw is only partially occluded (a wholly occluded draw would take
// the empty-survivor path and prove nothing about partial rejection).
const DepthVertex kEarlyZVertices[6] = {
    // near, green (NDC +-0.5)
    {{-0.5f, -0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.5f, -0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    // far, red (NDC +-0.95)
    {{-0.95f, -0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.95f, -0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.0f, 0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};

// G6.3b Hi-Z: the near triangle covers a wide interior so at least one 8x8
// tile is fully covered; the far triangle has exactly the same footprint.
const DepthVertex kHiZFullVertices[6] = {
    {{-0.98f, -0.98f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.98f, -0.98f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.98f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{-0.98f, -0.98f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.98f, -0.98f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{0.0f, 0.98f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};

// G6.3b depth clamp: z outside [0,1] must be clamped, not clipped away.
const DepthVertex kClampVertices[3] = {
    {{-0.5f, -0.5f, 1.50f}, {0.0f, 0.0f, 1.0f}},
    {{0.5f, -0.5f, 1.50f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 0.5f, 1.50f}, {0.0f, 0.0f, 1.0f}},
};

bool read_color_buffer(GfxContext& ctx, VkDeviceMemory memory,
                       std::vector<uint8_t>* out) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    out->assign(static_cast<uint8_t*>(mapped),
                static_cast<uint8_t*>(mapped) +
                    static_cast<size_t>(kW) * kH * 4);
    vkUnmapMemory(ctx.device, memory);
    return true;
}

bool test_depth_draw(GfxContext& ctx, VkRenderPass rp) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &pipeline, true, true,
                               VK_COMPARE_OP_LESS))
        return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kDepthVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, static_cast<VkDeviceSize>(kW) * kH * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kDepthVertices, sizeof(kDepthVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    auto record_and_submit = [&](uint32_t first_vertex_a,
                                 uint32_t first_vertex_b) -> bool {
        if (!run_commands(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;  // opaque black colour clear
        clears[1].depthStencil.depth = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, 3, 1, first_vertex_a, 0);
        vkCmdDraw(ctx.cb, 3, 1, first_vertex_b, 0);
        vkCmdEndRenderPass(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, color.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                               &region);
        return submit(ctx);
    };

    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    // Far first, then near: the depth test must keep green.
    if (!record_and_submit(3, 0)) return false;
    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "near (green) wins with far drawn first");
    std::printf("depth: far-then-near centre = %u,%u,%u,%u\n", px[center + 0],
                px[center + 1], px[center + 2], px[center + 3]);
    // Near first, then far: the far triangle must be rejected by LESS.
    if (!record_and_submit(0, 3)) return false;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "near (green) wins with near drawn first");
    std::printf("depth: near-then-far centre = %u,%u,%u,%u\n", px[center + 0],
                px[center + 1], px[center + 2], px[center + 3]);

    // Depth buffer: the centre holds the near z (0.25), the corner keeps the
    // 1.0 clear value, proving the depth attachment was cleared and written.
    void* depth_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &depth_map));
    const float* dp = static_cast<const float*>(depth_map);
    const float center_depth = dp[static_cast<size_t>(kH / 2) * kW + kW / 2];
    const float corner_depth = dp[0];
    EXPECT(std::fabs(center_depth - 0.25f) < 1e-4f,
           "depth buffer holds the near fragment depth");
    EXPECT(std::fabs(corner_depth - 1.0f) < 1e-6f,
           "depth buffer was cleared to 1.0 outside the draw");
    std::printf("depth: centre z=%.6f corner z=%.6f\n", center_depth,
                corner_depth);
    vkUnmapMemory(ctx.device, depth.memory);

    // vkCmdClearDepthStencilImage writes the clear depth across the image.
    if (!run_commands(ctx)) return false;
    VkClearDepthStencilValue clear_depth{};
    clear_depth.depth = 0.5f;
    VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(
        ctx.cb, depth.image, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        &clear_depth, 1, &depth_range);
    if (!submit(ctx)) return false;
    void* cleared = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &cleared));
    const float* cd = static_cast<const float*>(cleared);
    EXPECT(cd[0] == 0.5f && cd[kW / 2] == 0.5f && cd[kW * kH - 1] == 0.5f,
           "vkCmdClearDepthStencilImage filled the depth image");
    printf("depth: clear depth image -> z=%.3f\n", cd[0]);
    vkUnmapMemory(ctx.device, depth.memory);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}

bool create_ds_render_pass(GfxContext& ctx, VkFormat depth_format,
                           VkRenderPass* out,
                           VkSampleCountFlagBits samples =
                               VK_SAMPLE_COUNT_1_BIT) {
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = samples;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const bool has_stencil = depth_format == VK_FORMAT_D24_UNORM_S8_UINT ||
                             depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    att[1].format = depth_format;
    att[1].samples = samples;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = has_stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                       : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = has_stencil ? VK_ATTACHMENT_STORE_OP_STORE
                                        : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    sub.pDepthStencilAttachment = &depth_ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = dep.srcStageMask;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

// G6.3c stencil-aware early-Z pixel test on D24S8 and D32S8.
// Seed a centre triangle with depth and stencil 0x02; then a mixed per-fragment
// pass (clear stencil 0x01/depth 1.0 outside passes, seeded centre fails both),
// an all-reject stencil-compare pass (reference 0x09), and a centre pass draw
// (reference 0x02, nearer depth).  The stencil-aware IC early-Z path must
// produce byte-identical colour/depth dumps to the late-Z RefBackend, with the
// final state centre=cyan/stencil2 and outside=red/stencil1.
bool test_earlyz_stencil(GfxContext& ctx, const char* out_path_base) {
    const VkFormat formats[2] = {VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_FORMAT_D32_SFLOAT_S8_UINT};
    const char* suffix[2] = {".d24s8.bin", ".d32s8.bin"};
    for (int fi = 0; fi < 2; ++fi) {
        const VkFormat fmt = formats[fi];
        Image color, depth;
        if (!create_image_format(ctx, &color, kW, kH,
                                 VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT) ||
            !create_image_format(ctx, &depth, kW, kH, fmt,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT))
            return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (!create_ds_render_pass(ctx, fmt, &rp) ||
            !create_depth_framebuffer(ctx, rp, color, depth, &fb))
            return false;

        VkStencilOpState seed_st{};
        seed_st.compareOp = VK_COMPARE_OP_ALWAYS;
        seed_st.passOp = VK_STENCIL_OP_REPLACE;
        seed_st.failOp = VK_STENCIL_OP_KEEP;
        seed_st.depthFailOp = VK_STENCIL_OP_KEEP;
        seed_st.compareMask = 0xFF;
        seed_st.writeMask = 0xFF;
        seed_st.reference = 0x02;
        VkStencilOpState test_st{};
        test_st.compareOp = VK_COMPARE_OP_EQUAL;
        test_st.passOp = VK_STENCIL_OP_KEEP;
        test_st.failOp = VK_STENCIL_OP_KEEP;
        test_st.depthFailOp = VK_STENCIL_OP_KEEP;
        test_st.compareMask = 0xFF;
        test_st.writeMask = 0xFF;
        test_st.reference = 0x01;
        VkStencilOpState centre_state = test_st;
        centre_state.reference = 0x02;
        VkStencilOpState reject_state = test_st;
        reject_state.reference = 0x09;
        // G6.3f invariant stencil states (write mask zero, all ops KEEP).
        VkStencilOpState inv_st{};
        inv_st.compareOp = VK_COMPARE_OP_ALWAYS;
        inv_st.passOp = VK_STENCIL_OP_KEEP;
        inv_st.failOp = VK_STENCIL_OP_KEEP;
        inv_st.depthFailOp = VK_STENCIL_OP_KEEP;
        inv_st.compareMask = 0xFF;
        inv_st.writeMask = 0x00;
        inv_st.reference = 0x00;
        VkStencilOpState stencil_fail_st = inv_st;
        stencil_fail_st.compareOp = VK_COMPARE_OP_EQUAL;
        stencil_fail_st.reference = 0x09;
        VkStencilOpState stencil_pass_st = inv_st;
        stencil_pass_st.compareOp = VK_COMPARE_OP_EQUAL;
        stencil_pass_st.reference = 0x02;
        auto strip = [&](int i, int n) -> VkRect2D {
            const uint32_t w = kW / static_cast<uint32_t>(n);
            return VkRect2D{{static_cast<int32_t>(i * w), 0}, {w, kH}};
        };

        VkPipeline seed_pipe = VK_NULL_HANDLE, mixed_pipe = VK_NULL_HANDLE;
        VkPipeline centre_pipe = VK_NULL_HANDLE, reject_pipe = VK_NULL_HANDLE;
        VkPipeline p_equal = VK_NULL_HANDLE, p_notequal = VK_NULL_HANDLE,
                   p_never = VK_NULL_HANDLE, p_always_bfail = VK_NULL_HANDLE,
                   p_always_bpass = VK_NULL_HANDLE,
                   p_stfail = VK_NULL_HANDLE, p_spass = VK_NULL_HANDLE,
                   p_noteq_write = VK_NULL_HANDLE;
        bool pok = create_depth_pipeline(ctx, rp, &seed_pipe, true, true,
                                         VK_COMPARE_OP_ALWAYS, true, false,
                                         {{0, 0}, {kW, kH}}, 0.0f, 1.0f,
                                         false, false, 0.0f, &seed_st) &&
                   create_depth_pipeline(ctx, rp, &mixed_pipe, true, false,
                                         VK_COMPARE_OP_LESS, true, false,
                                         {{0, 0}, {kW, kH}}, 0.0f, 1.0f,
                                         false, false, 0.0f, &test_st) &&
                   create_depth_pipeline(ctx, rp, &centre_pipe, true, false,
                                         VK_COMPARE_OP_LESS, true, false,
                                         {{0, 0}, {kW, kH}}, 0.0f, 1.0f,
                                         false, false, 0.0f, &centre_state) &&
                   create_depth_pipeline(ctx, rp, &reject_pipe, true, false,
                                         VK_COMPARE_OP_LESS, true, false,
                                         {{0, 0}, {kW, kH}}, 0.0f, 1.0f,
                                         false, false, 0.0f, &reject_state) &&
                   create_depth_pipeline(ctx, rp, &p_equal, true, false,
                                         VK_COMPARE_OP_EQUAL, true, false,
                                         strip(0, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &inv_st) &&
                   create_depth_pipeline(ctx, rp, &p_notequal, true, false,
                                         VK_COMPARE_OP_NOT_EQUAL, true, false,
                                         strip(1, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &inv_st) &&
                   create_depth_pipeline(ctx, rp, &p_never, true, false,
                                         VK_COMPARE_OP_NEVER, true, false,
                                         strip(2, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &inv_st) &&
                   create_depth_pipeline(ctx, rp, &p_always_bfail, true, false,
                                         VK_COMPARE_OP_ALWAYS, true, true,
                                         strip(3, 8), 0.6f, 0.8f, false,
                                         false, 0.0f, &inv_st) &&
                   create_depth_pipeline(ctx, rp, &p_always_bpass, true, false,
                                         VK_COMPARE_OP_ALWAYS, true, true,
                                         strip(4, 8), 0.4f, 0.6f, false,
                                         false, 0.0f, &inv_st) &&
                   create_depth_pipeline(ctx, rp, &p_stfail, true, false,
                                         VK_COMPARE_OP_LESS, true, false,
                                         strip(5, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &stencil_fail_st) &&
                   create_depth_pipeline(ctx, rp, &p_spass, true, false,
                                         VK_COMPARE_OP_LESS, true, false,
                                         strip(6, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &stencil_pass_st) &&
                   create_depth_pipeline(ctx, rp, &p_noteq_write, true, true,
                                         VK_COMPARE_OP_NOT_EQUAL, true, false,
                                         strip(7, 8), 0.0f, 1.0f, false,
                                         false, 0.0f, &inv_st);
        if (!pok) return false;

        std::vector<DepthVertex> verts;
        auto add_tri = [&](float z, float r, float g, float b) {
            const float p[3][2] = {{-0.5f, -0.5f}, {0.5f, -0.5f}, {0.0f, 0.5f}};
            for (int i = 0; i < 3; ++i) {
                DepthVertex v{};
                v.pos[0] = p[i][0];
                v.pos[1] = p[i][1];
                v.pos[2] = z;
                v.color[0] = r;
                v.color[1] = g;
                v.color[2] = b;
                verts.push_back(v);
            }
        };
        auto add_quad = [&](float z, float r, float g, float b) {
            const float p[6][2] = {{-1.0f, -1.0f}, {1.0f, -1.0f},
                                   {1.0f, 1.0f},   {-1.0f, -1.0f},
                                   {1.0f, 1.0f},   {-1.0f, 1.0f}};
            for (int i = 0; i < 6; ++i) {
                DepthVertex v{};
                v.pos[0] = p[i][0];
                v.pos[1] = p[i][1];
                v.pos[2] = z;
                v.color[0] = r;
                v.color[1] = g;
                v.color[2] = b;
                verts.push_back(v);
            }
        };
        add_tri(0.25f, 0.0f, 1.0f, 0.0f);    // 0..2 seed centre (green)
        add_tri(0.125f, 0.0f, 1.0f, 1.0f);   // 3..5 centre pass (cyan)
        add_quad(0.5f, 1.0f, 0.0f, 0.0f);    // 6..11 mixed/all-reject (red)
        const uint32_t red_quad_off = 6;
        const uint32_t base_quad_off = verts.size();
        add_quad(0.25f, 0.25f, 0.25f, 0.25f);  // G6.3f baseline grey
        const uint32_t equal_quad_off = verts.size();
        add_quad(0.25f, 0.0f, 0.0f, 1.0f);     // EQUAL match (blue)
        const uint32_t near_quad_off = verts.size();
        add_quad(0.125f, 0.0f, 1.0f, 0.0f);    // near green

        VkDeviceMemory vmem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, verts.size() * sizeof(DepthVertex),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
        if (!vb) return false;
        void* vmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &vmap));
        std::memcpy(vmap, verts.data(), verts.size() * sizeof(DepthVertex));
        vkUnmapMemory(ctx.device, vmem);

        if (!run_commands(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 1.0f;
        clears[1].depthStencil.stencil = 0x01;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, seed_pipe);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, mixed_pipe);
        vkCmdDraw(ctx.cb, 6, 1, 6, 0);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, reject_pipe);
        vkCmdDraw(ctx.cb, 6, 1, 6, 0);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, centre_pipe);
        vkCmdDraw(ctx.cb, 3, 1, 3, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) return false;

        const size_t color_bytes = static_cast<size_t>(kW) * kH * 4;
        const size_t depth_bytes =
            static_cast<size_t>(kW) * kH * (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT
                                                ? 8
                                                : 4);
        std::vector<uint8_t> color_px, depth_px;
        void* cm = nullptr;
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                             &cm));
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                             &dm));
        color_px.assign(static_cast<uint8_t*>(cm),
                        static_cast<uint8_t*>(cm) + color_bytes);
        depth_px.assign(static_cast<uint8_t*>(dm),
                        static_cast<uint8_t*>(dm) + depth_bytes);
        vkUnmapMemory(ctx.device, color.memory);
        vkUnmapMemory(ctx.device, depth.memory);

        auto pixel = [&](uint32_t x, uint32_t y) -> size_t {
            return (static_cast<size_t>(y) * kW + x);
        };
        const size_t centre = pixel(kW / 2, kH / 2);
        const size_t corner = pixel(0, 0);
        const uint8_t* cc = color_px.data() + centre * 4;
        const uint8_t* oc = color_px.data() + corner * 4;
        EXPECT(cc[0] < 40 && cc[1] > 200 && cc[2] > 200,
               "stencil early-Z centre pass writes cyan");
        EXPECT(oc[0] > 200 && oc[1] < 40 && oc[2] < 40,
               "stencil early-Z mixed pass keeps red outside");
        uint32_t centre_s = 0, corner_s = 0;
        bool depth_ok = false;
        if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            uint32_t cw = 0, ow = 0;
            std::memcpy(&cw, depth_px.data() + centre * 4, 4);
            std::memcpy(&ow, depth_px.data() + corner * 4, 4);
            depth_ok = (cw & 0xFFFFFFu) < (ow & 0xFFFFFFu);
            centre_s = (cw >> 24) & 0xFFu;
            corner_s = (ow >> 24) & 0xFFu;
        } else {
            float cd = 0.0f, od = 0.0f;
            std::memcpy(&cd, depth_px.data() + centre * 8, 4);
            std::memcpy(&od, depth_px.data() + corner * 8, 4);
            depth_ok = cd < od;
            centre_s = depth_px[centre * 8 + 4];
            corner_s = depth_px[corner * 8 + 4];
        }
        EXPECT(depth_ok, "stencil early-Z keeps the near centre depth");
        EXPECT(centre_s == 0x02 && corner_s == 0x01,
               "stencil early-Z preserves centre=2/outside=1 stencil");

        // G6.3f second pass on one stencil format (the D24S8/D32S8 stencil-Hi-Z
        // path is also exercised by the baseline reject draw and the bounded
        // raw RTL jobs): exact non-monotone depth compares and stencil-aware
        // Hi-Z in independent scissor strips. Strip order: EQUAL pass,
        // NOTEQUAL pass, NEVER reject, ALWAYS bounds fail, ALWAYS bounds pass,
        // stencil-all-fail tile reject, stencil-pass Hi-Z pass,
        // NOTEQUAL+depth-write deferred pass. One format keeps the full ICD
        // RTL row bounded; the raw RTL jobs cover both formats/counts.
        if (fi == 0) {
            if (!run_commands(ctx)) return false;
            VkClearValue clears2[2]{};
            clears2[0].color.float32[3] = 1.0f;
            clears2[1].depthStencil.depth = 1.0f;
            clears2[1].depthStencil.stencil = 0x01;
            VkRenderPassBeginInfo rbi2{};
            rbi2.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi2.renderPass = rp;
            rbi2.framebuffer = fb;
            rbi2.renderArea = {{0, 0}, {kW, kH}};
            rbi2.clearValueCount = 2;
            rbi2.pClearValues = clears2;
            vkCmdBeginRenderPass(ctx.cb, &rbi2, VK_SUBPASS_CONTENTS_INLINE);
            off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, seed_pipe);
            vkCmdDraw(ctx.cb, 6, 1, base_quad_off, 0);  // depth .25, stencil 2
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_equal);
            vkCmdDraw(ctx.cb, 6, 1, equal_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_notequal);
            vkCmdDraw(ctx.cb, 6, 1, red_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_never);
            vkCmdDraw(ctx.cb, 6, 1, near_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              p_always_bfail);
            vkCmdDraw(ctx.cb, 6, 1, near_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              p_always_bpass);
            vkCmdDraw(ctx.cb, 6, 1, red_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_stfail);
            vkCmdDraw(ctx.cb, 6, 1, near_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_spass);
            vkCmdDraw(ctx.cb, 6, 1, near_quad_off, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              p_noteq_write);
            vkCmdDraw(ctx.cb, 6, 1, red_quad_off, 0);
            vkCmdEndRenderPass(ctx.cb);
            if (!submit(ctx)) return false;

            void* cm2 = nullptr;
            void* dm2 = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                                 &cm2));
            VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                                 &dm2));
            color_px.assign(static_cast<uint8_t*>(cm2),
                            static_cast<uint8_t*>(cm2) + color_bytes);
            depth_px.assign(static_cast<uint8_t*>(dm2),
                            static_cast<uint8_t*>(dm2) + depth_bytes);
            vkUnmapMemory(ctx.device, color.memory);
            vkUnmapMemory(ctx.device, depth.memory);
            const uint32_t sw = kW / 8;
            const uint32_t sy = kH / 2;
            auto strip_color = [&](uint32_t i) -> const uint8_t* {
                const size_t px = pixel(i * sw + sw / 2, sy);
                return color_px.data() + px * 4;
            };
            auto is_blue = [](const uint8_t* c) {
                return c[0] < 40 && c[1] < 40 && c[2] > 200;
            };
            auto is_red = [](const uint8_t* c) {
                return c[0] > 200 && c[1] < 40 && c[2] < 40;
            };
            auto is_green = [](const uint8_t* c) {
                return c[0] < 40 && c[1] > 200 && c[2] < 40;
            };
            auto is_grey = [](const uint8_t* c) {
                return c[0] > 40 && c[0] < 90 && c[1] > 40 && c[1] < 90 &&
                       c[2] > 40 && c[2] < 90 &&
                       std::abs(int(c[0]) - int(c[1])) < 8 &&
                       std::abs(int(c[0]) - int(c[2])) < 8;
            };
            EXPECT(is_blue(strip_color(0)), "G6.3f EQUAL early-Z exact pass");
            EXPECT(is_red(strip_color(1)), "G6.3f NOTEQUAL early-Z exact pass");
            EXPECT(is_grey(strip_color(2)), "G6.3f NEVER early-Z rejects all");
            EXPECT(is_grey(strip_color(3)), "G6.3f ALWAYS bounds reject");
            EXPECT(is_red(strip_color(4)), "G6.3f ALWAYS bounds pass");
            EXPECT(is_grey(strip_color(5)), "G6.3f stencil all-fail Hi-Z reject");
            EXPECT(is_green(strip_color(6)), "G6.3f stencil-aware Hi-Z pass");
            EXPECT(is_red(strip_color(7)), "G6.3f NOTEQUAL depth-write deferral");
        }

        if (out_path_base && out_path_base[0]) {
            const std::string path =
                std::string(out_path_base) + suffix[fi];
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(color_px.data()),
                    static_cast<std::streamsize>(color_px.size()));
            f.write(reinterpret_cast<const char*>(depth_px.data()),
                    static_cast<std::streamsize>(depth_px.size()));
        }
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vmem, nullptr);
        vkDestroyPipeline(ctx.device, seed_pipe, nullptr);
        vkDestroyPipeline(ctx.device, mixed_pipe, nullptr);
        vkDestroyPipeline(ctx.device, centre_pipe, nullptr);
        vkDestroyPipeline(ctx.device, reject_pipe, nullptr);
        vkDestroyPipeline(ctx.device, p_equal, nullptr);
        vkDestroyPipeline(ctx.device, p_notequal, nullptr);
        vkDestroyPipeline(ctx.device, p_never, nullptr);
        vkDestroyPipeline(ctx.device, p_always_bfail, nullptr);
        vkDestroyPipeline(ctx.device, p_always_bpass, nullptr);
        vkDestroyPipeline(ctx.device, p_stfail, nullptr);
        vkDestroyPipeline(ctx.device, p_spass, nullptr);
        vkDestroyPipeline(ctx.device, p_noteq_write, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, depth.view, nullptr);
        vkDestroyImage(ctx.device, depth.image, nullptr);
        vkFreeMemory(ctx.device, depth.memory, nullptr);
    }
    return true;
}

// G6.3e 4x/8x MSAA per-sample early-Z, stencil-aware rejection, depth
// bounds/bias/clamp and conservative multi-level Hi-Z on the ICD path.
// Runs on the host reference (and a bounded RTL row when AURORA_SIM is set).
bool test_earlyz_msaa(GfxContext& ctx) {
    auto read_raw = [&](const Image& img, size_t bytes,
                        std::vector<uint8_t>* out) -> bool {
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        out->assign(static_cast<const uint8_t*>(mapped),
                    static_cast<const uint8_t*>(mapped) + bytes);
        vkUnmapMemory(ctx.device, img.memory);
        return true;
    };
    auto add_quad = [](std::vector<DepthVertex>& v, float x0, float x1,
                       float y0, float y1, float z, float r, float g,
                       float b) {
        const float p[6][2] = {{x0, y0}, {x1, y0}, {x1, y1},
                               {x0, y0}, {x1, y1}, {x0, y1}};
        for (int i = 0; i < 6; ++i) {
            DepthVertex d{};
            d.pos[0] = p[i][0];
            d.pos[1] = p[i][1];
            d.pos[2] = z;
            d.color[0] = r;
            d.color[1] = g;
            d.color[2] = b;
            v.push_back(d);
        }
    };
    const float off4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
    const float off8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                           0.1875f, 0.0625f, 0.6875f, 0.9375f};
    const float edge = static_cast<float>(kW) / 2.0f + 0.5f;
    const float edge_ndc = 2.0f * edge / static_cast<float>(kW) - 1.0f;

    std::vector<DepthVertex> verts;
    add_quad(verts, -1.0f, edge_ndc, -1.0f, 1.0f, 0.25f, 0.0f, 1.0f, 0.0f);
    const uint32_t seed_off = 0;
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 0.75f, 1.0f, 0.0f, 0.0f);
    const uint32_t far_off = 6;
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 0.125f, 0.0f, 1.0f, 1.0f);
    const uint32_t near_off = 12;
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 0.125f, 0.0f, 0.0f, 1.0f);
    const uint32_t bias_off = 18;
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 1.50f, 1.0f, 1.0f, 1.0f);
    const uint32_t clamp_off = 24;
    // Hi-Z full/partial: near full-screen then far partial/full pair.
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 0.25f, 0.0f, 1.0f, 0.0f);
    const uint32_t hiz_near_off = 30;
    add_quad(verts, -1.0f, 1.0f, -1.0f, 1.0f, 0.75f, 1.0f, 0.0f, 0.0f);
    const uint32_t hiz_far_off = 36;

    const VkFormat formats[2] = {VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_FORMAT_D32_SFLOAT_S8_UINT};
    const bool fast = std::getenv("AURORA_VK_EARLYZ_MSAA_FAST") != nullptr;
    for (int samples : {4, 8}) {
        if (fast && samples != 4) continue;
        const VkSampleCountFlagBits sc =
            samples == 8 ? VK_SAMPLE_COUNT_8_BIT : VK_SAMPLE_COUNT_4_BIT;
        for (int fi = 0; fi < 2; ++fi) {
            if (fast && fi != 0) continue;
            const VkFormat fmt = formats[fi];
            const bool d32 = fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
            Image color, depth;
            if (!create_image_format(ctx, &color, kW, kH,
                                     VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT, sc) ||
                !create_image_format(ctx, &depth, kW, kH, fmt,
                                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                     VK_IMAGE_ASPECT_DEPTH_BIT, sc))
                return false;
            VkRenderPass rp = VK_NULL_HANDLE;
            VkFramebuffer fb = VK_NULL_HANDLE;
            if (!create_ds_render_pass(ctx, fmt, &rp, sc) ||
                !create_depth_framebuffer(ctx, rp, color, depth, &fb))
                return false;
            VkDeviceMemory vmem = VK_NULL_HANDLE;
            VkBuffer vb = make_buffer(ctx, verts.size() * sizeof(DepthVertex),
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      &vmem);
            if (!vb) return false;
            void* vmap = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0,
                                 &vmap));
            std::memcpy(vmap, verts.data(), verts.size() * sizeof(DepthVertex));
            vkUnmapMemory(ctx.device, vmem);

            VkStencilOpState seed_st{};
            seed_st.compareOp = VK_COMPARE_OP_ALWAYS;
            seed_st.passOp = VK_STENCIL_OP_REPLACE;
            seed_st.failOp = VK_STENCIL_OP_KEEP;
            seed_st.depthFailOp = VK_STENCIL_OP_KEEP;
            seed_st.compareMask = 0xFF;
            seed_st.writeMask = 0xFF;
            seed_st.reference = 0x02;
            VkStencilOpState eq_st{};
            eq_st.compareOp = VK_COMPARE_OP_EQUAL;
            eq_st.passOp = VK_STENCIL_OP_KEEP;
            eq_st.failOp = VK_STENCIL_OP_KEEP;
            eq_st.depthFailOp = VK_STENCIL_OP_KEEP;
            eq_st.compareMask = 0xFF;
            eq_st.writeMask = 0xFF;
            eq_st.reference = 0x02;
            VkPipeline p_seed = VK_NULL_HANDLE, p_far = VK_NULL_HANDLE,
                       p_near = VK_NULL_HANDLE, p_bias = VK_NULL_HANDLE,
                       p_clamp = VK_NULL_HANDLE,
                       p_hiz_seed = VK_NULL_HANDLE,
                       p_hiz_test = VK_NULL_HANDLE;
            bool pok =
                create_depth_pipeline(ctx, rp, &p_seed, true, true,
                                      VK_COMPARE_OP_ALWAYS, true, false,
                                      {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false,
                                      false, 0.0f, &seed_st, sc) &&
                create_depth_pipeline(ctx, rp, &p_far, true, false,
                                      VK_COMPARE_OP_LESS, true, false,
                                      {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false,
                                      false, 0.0f, &eq_st, sc) &&
                create_depth_pipeline(ctx, rp, &p_near, true, false,
                                      VK_COMPARE_OP_LESS, true, true,
                                      {{0, 0}, {kW, kH}}, 0.1f, 0.3f, false,
                                      false, 0.0f, &eq_st, sc) &&
                create_depth_pipeline(ctx, rp, &p_bias, true, false,
                                      VK_COMPARE_OP_LESS, false, true,
                                      {{0, 0}, {kW, kH}}, 0.15f, 0.2f, false,
                                      true, d32 ? 268435456.0f : 1048576.0f,
                                      nullptr, sc) &&
                create_depth_pipeline(ctx, rp, &p_clamp, true, false,
                                      VK_COMPARE_OP_ALWAYS, false, true,
                                      {{0, 0}, {kW, kH}}, 0.99f, 1.0f, true,
                                      false, 0.0f, nullptr, sc) &&
                create_depth_pipeline(ctx, rp, &p_hiz_seed, true, true,
                                      VK_COMPARE_OP_LESS, false, false,
                                      {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false,
                                      false, 0.0f, nullptr, sc) &&
                create_depth_pipeline(ctx, rp, &p_hiz_test, true, false,
                                      VK_COMPARE_OP_LESS, false, false,
                                      {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false,
                                      false, 0.0f, nullptr, sc);
            if (!pok) return false;

            auto run_stage = [&](int stage) -> bool {
                if (!run_commands(ctx)) return false;
                VkClearValue clears[2]{};
                clears[0].color.float32[3] = 1.0f;
                clears[1].depthStencil.depth = 1.0f;
                clears[1].depthStencil.stencil = 0x01;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {kW, kH}};
                rbi.clearValueCount = 2;
                rbi.pClearValues = clears;
                vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                VkDeviceSize off = 0;
                vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
                if (stage == 0) {
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS, p_seed);
                    vkCmdDraw(ctx.cb, 6, 1, seed_off, 0);
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS, p_far);
                    vkCmdDraw(ctx.cb, 6, 1, far_off, 0);
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS, p_near);
                    vkCmdDraw(ctx.cb, 6, 1, near_off, 0);
                } else if (stage == 1) {
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS, p_bias);
                    vkCmdDraw(ctx.cb, 6, 1, bias_off, 0);
                } else if (stage == 2) {
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS, p_clamp);
                    vkCmdDraw(ctx.cb, 6, 1, clamp_off, 0);
                } else {
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      p_hiz_seed);
                    vkCmdDraw(ctx.cb, 6, 1, hiz_near_off, 0);
                    vkCmdBindPipeline(ctx.cb,
                                      VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      p_hiz_test);
                    vkCmdDraw(ctx.cb, 6, 1, hiz_far_off, 0);
                }
                vkCmdEndRenderPass(ctx.cb);
                return submit(ctx);
            };

            // Stage 0: stencil-aware mixed pass (far all reject, near
            // per-sample pass). Check every stored sample colour/depth/stencil.
            if (!run_stage(0)) return false;
            std::vector<uint8_t> color_bytes, depth_bytes;
            if (!read_raw(color, static_cast<size_t>(kW) * kH * 4 * samples,
                          &color_bytes) ||
                !read_raw(depth, static_cast<size_t>(kW) * kH *
                                     test_format_bpp(fmt) * samples,
                          &depth_bytes))
                return false;
            uint32_t col_bad = 0, st_bad = 0, dep_bad = 0;
            for (uint32_t y = 0; y < kH; ++y) {
                for (uint32_t x = 0; x < kW; ++x) {
                    const size_t pixel = static_cast<size_t>(y) * kW + x;
                    for (int s = 0; s < samples; ++s) {
                        const float ox = samples == 4 ? off4[s] : off8[s];
                        const bool inside = (x + ox) < edge;
                        const size_t coff = (pixel * samples + s) * 4;
                        const uint8_t want[4] = {
                            static_cast<uint8_t>(inside ? 0 : 0),
                            static_cast<uint8_t>(inside ? 255 : 0),
                            static_cast<uint8_t>(inside ? 255 : 0), 255};
                        if (std::memcmp(color_bytes.data() + coff, want, 4))
                            ++col_bad;
                        if (d32) {
                            const uint8_t* dp = depth_bytes.data() +
                                (pixel * samples + s) * 8;
                            float dv = 0.0f;
                            std::memcpy(&dv, dp, 4);
                            const float want_d = inside ? 0.25f : 1.0f;
                            if (std::fabs(dv - want_d) > 2e-3f) ++dep_bad;
                            if (dp[4] != (inside ? 0x02 : 0x01)) ++st_bad;
                        } else {
                            uint32_t w = 0;
                            std::memcpy(&w, depth_bytes.data() +
                                (pixel * samples + s) * 4, 4);
                            const uint32_t want_d = static_cast<uint32_t>(
                                std::floor((inside ? 0.25 : 1.0) *
                                           16777215.0 + 0.5));
                            if (std::abs(static_cast<int>(
                                    (w & 0xFFFFFFu) - want_d)) > 128)
                                ++dep_bad;
                            if (((w >> 24) & 0xFFu) !=
                                (inside ? 0x02u : 0x01u)) ++st_bad;
                        }
                    }
                }
            }
            EXPECT(col_bad == 0, "MSAA early-Z per-sample colour");
            EXPECT(st_bad == 0, "MSAA stencil-aware early-Z per-sample stencil");
            EXPECT(dep_bad == 0, "MSAA stencil-aware early-Z per-sample depth");

            if (!fast) {
                // Stage 1: depth bounds + constant bias at 4x/8x MSAA.
                if (!run_stage(1)) return false;
                if (!read_raw(
                        color, static_cast<size_t>(kW) * kH * 4 * samples,
                        &color_bytes))
                    return false;
                uint32_t bias_bad = 0;
                for (int p = 0; p < static_cast<int>(kW * kH * samples); ++p) {
                    const uint8_t* c = color_bytes.data() + p * 4;
                    if (c[0] != 0 || c[1] != 0 || c[2] != 255) ++bias_bad;
                }
                EXPECT(bias_bad == 0, "MSAA early-Z bounds+bias per sample");

                // Stage 2: depth clamp saturates z=1.5 to 1.0 inside bounds.
                if (!run_stage(2)) return false;
                if (!read_raw(
                        color, static_cast<size_t>(kW) * kH * 4 * samples,
                        &color_bytes))
                    return false;
                uint32_t clamp_bad = 0;
                for (int p = 0; p < static_cast<int>(kW * kH * samples); ++p) {
                    const uint8_t* c = color_bytes.data() + p * 4;
                    if (c[0] != 255 || c[1] != 255 || c[2] != 255) ++clamp_bad;
                }
                EXPECT(clamp_bad == 0, "MSAA early-Z clamp passes upper bound");
            }

            // Stage 3: conservative multi-level Hi-Z rejects the fully
            // occluded 4x/8x MSAA far quad across every stored sample.
            if (!run_stage(3)) return false;
            if (!read_raw(color, static_cast<size_t>(kW) * kH * 4 * samples,
                          &color_bytes) ||
                !read_raw(depth, static_cast<size_t>(kW) * kH *
                                     test_format_bpp(fmt) * samples,
                          &depth_bytes))
                return false;
            uint32_t hiz_bad = 0, hiz_depth_bad = 0;
            for (int p = 0; p < static_cast<int>(kW * kH * samples); ++p) {
                const uint8_t* c = color_bytes.data() + p * 4;
                if (c[0] != 0 || c[1] != 255 || c[2] != 0) ++hiz_bad;
                if (d32) {
                    float dv = 0.0f;
                    std::memcpy(&dv, depth_bytes.data() + p * 8, 4);
                    if (std::fabs(dv - 0.25f) > 2e-3f) ++hiz_depth_bad;
                } else {
                    uint32_t w = 0;
                    std::memcpy(&w, depth_bytes.data() + p * 4, 4);
                    const uint32_t want_d = static_cast<uint32_t>(
                        std::floor(0.25 * 16777215.0 + 0.5));
                    if (std::abs(static_cast<int>((w & 0xFFFFFFu) - want_d)) >
                        128)
                        ++hiz_depth_bad;
                }
            }
            EXPECT(hiz_bad == 0, "MSAA multi-level Hi-Z rejects far quad");
            EXPECT(hiz_depth_bad == 0, "MSAA Hi-Z preserves near depth");

            vkDestroyBuffer(ctx.device, vb, nullptr);
            vkFreeMemory(ctx.device, vmem, nullptr);
            vkDestroyPipeline(ctx.device, p_seed, nullptr);
            vkDestroyPipeline(ctx.device, p_far, nullptr);
            vkDestroyPipeline(ctx.device, p_near, nullptr);
            vkDestroyPipeline(ctx.device, p_bias, nullptr);
            vkDestroyPipeline(ctx.device, p_clamp, nullptr);
            vkDestroyPipeline(ctx.device, p_hiz_seed, nullptr);
            vkDestroyPipeline(ctx.device, p_hiz_test, nullptr);
            vkDestroyFramebuffer(ctx.device, fb, nullptr);
            vkDestroyRenderPass(ctx.device, rp, nullptr);
            vkDestroyImageView(ctx.device, color.view, nullptr);
            vkDestroyImage(ctx.device, color.image, nullptr);
            vkFreeMemory(ctx.device, color.memory, nullptr);
            vkDestroyImageView(ctx.device, depth.view, nullptr);
            vkDestroyImage(ctx.device, depth.image, nullptr);
            vkFreeMemory(ctx.device, depth.memory, nullptr);
        }
    }
    return true;
}

// G6.3c multi-level conservative Hi-Z pixel test. Full: a full-screen near quad
// writes depth 0.25, then the far quad 0.75 at the same footprint is rejected
// entirely by the 32x32 level-2 tile (16x16 attachment = one L2 tile). Partial:
// the near small triangle covers only the centre and the far large triangle
// keeps the exterior visible; survivors must match the late-Z RefBackend.
bool test_hiz_multi(GfxContext& ctx, VkRenderPass depth_rp,
                    const char* mode, const char* out_path,
                    const char* depth_path) {
    const bool full = std::string(mode) == "full";
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH) ||
        !create_depth_image(ctx, &depth, kW, kH))
        return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, depth_rp, color, depth, &fb))
        return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, depth_rp, &pipeline, true, true,
                               VK_COMPARE_OP_LESS))
        return false;
    std::vector<DepthVertex> verts;
    if (full) {
        const float p[6][2] = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f},
                               {-1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f}};
        for (int i = 0; i < 6; ++i) {
            DepthVertex v{};
            v.pos[0] = p[i][0];
            v.pos[1] = p[i][1];
            v.pos[2] = 0.25f;
            v.color[1] = 1.0f;
            verts.push_back(v);
        }
        for (int i = 0; i < 6; ++i) {
            DepthVertex v = verts[i];
            v.pos[2] = 0.75f;
            v.color[1] = 0.0f;
            v.color[0] = 1.0f;
            verts.push_back(v);
        }
    } else {
        const DepthVertex early[6] = {
            {{-0.5f, -0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
            {{0.5f, -0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
            {{0.0f, 0.5f, 0.25f}, {0.0f, 1.0f, 0.0f}},
            {{-0.95f, -0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
            {{0.95f, -0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
            {{0.0f, 0.95f, 0.75f}, {1.0f, 0.0f, 0.0f}},
        };
        verts.assign(early, early + 6);
    }
    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, verts.size() * sizeof(DepthVertex),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
    if (!vb) return false;
    void* vmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &vmap));
    std::memcpy(vmap, verts.data(), verts.size() * sizeof(DepthVertex));
    vkUnmapMemory(ctx.device, vmem);

    if (!run_commands(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = depth_rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, full ? 6 : 3, 1, 0, 0);
    vkCmdDraw(ctx.cb, full ? 6 : 3, 1, full ? 6 : 3, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, color.memory, &px)) return false;
    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    const size_t corner = (full ? static_cast<size_t>(kH - 2) * kW + (kW - 2)
                                : static_cast<size_t>(3) * kW + 3) * 4;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "multi-level Hi-Z keeps the near (green) fragment");
    if (full) {
        EXPECT(px[corner + 1] > 200 && px[corner + 0] < 40,
               "multi-level Hi-Z rejects the fully occluded far quad");
    } else {
        EXPECT(px[corner + 0] > 200 && px[corner + 1] < 40,
               "multi-level Hi-Z keeps the partially visible far fragment");
    }
    if (out_path && out_path[0]) {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(px.data()),
                static_cast<std::streamsize>(px.size()));
    }
    if (depth_path && depth_path[0]) {
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                             &dm));
        std::ofstream f(depth_path, std::ios::binary);
        f.write(static_cast<const char*>(dm),
                static_cast<std::streamsize>(static_cast<size_t>(kW) * kH *
                                             4));
        vkUnmapMemory(ctx.device, depth.memory);
    }
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vmem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}

// G6.3 early-Z: draw the near triangle, then the far one as a second draw.
// On the RTL backend the second draw's occluded fragments are rejected by a
// depth-test-only ROP pass before the fragment shader. The final colour image
// must be identical to the plain late-Z reference, so the driver compares the
// dump from both backends; the RTL log carries the early-Z counters.
bool test_earlyz(GfxContext& ctx, VkRenderPass rp, const char* out_path) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &pipeline, true, true,
                               VK_COMPARE_OP_LESS))
        return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kEarlyZVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, static_cast<VkDeviceSize>(kW) * kH * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kEarlyZVertices, sizeof(kEarlyZVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    if (!run_commands(ctx)) return false;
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);  // near (green, z=0.25) writes depth
    vkCmdDraw(ctx.cb, 3, 1, 3, 0);  // far (red, z=0.75): early-Z rejects
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    const size_t corner = (static_cast<size_t>(5) * kW + 5) * 4;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "early-Z keeps the near (green) fragment in the overlap");
    EXPECT(px[corner + 0] > 200 && px[corner + 1] < 40,
           "far (red) fragment survives outside the near triangle");
    std::printf("earlyz: centre = %u,%u,%u,%u corner = %u,%u,%u,%u\n",
                px[center + 0], px[center + 1], px[center + 2], px[center + 3],
                px[corner + 0], px[corner + 1], px[corner + 2], px[corner + 3]);
    if (out_path) {
        FILE* f = std::fopen(out_path, "wb");
        if (!f) {
            EXPECT(false, "early-Z image dump opens");
        } else {
            std::fwrite(px.data(), 1, px.size(), f);
            std::fclose(f);
        }
    }

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}

// G6.3b Hi-Z pixel test: draw a near triangle, then either an exactly
// co-located far triangle (fully occluded) or the larger far triangle
// (partially visible). The colour/depth images must match the host reference;
// the RTL log must report Hi-Z tile rejections for the full case.
bool test_hiz(GfxContext& ctx, VkRenderPass rp, const char* out_path,
              const char* depth_path, bool full) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &pipeline, true, true,
                               VK_COMPARE_OP_LESS))
        return false;
    DepthVertex verts[6];
    if (full) {
        // Wide near triangle + the same footprint at z=0.75: every far
        // fragment is occluded and several interior 8x8 tiles are fully
        // covered, so Hi-Z must reject them.
        std::memcpy(verts, kHiZFullVertices, sizeof(verts));
    } else {
        std::memcpy(verts, kEarlyZVertices, 3 * sizeof(DepthVertex));
        std::memcpy(verts + 3, kEarlyZVertices + 3, 3 * sizeof(DepthVertex));
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, static_cast<VkDeviceSize>(kW) * kH * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, verts, sizeof(verts));
    vkUnmapMemory(ctx.device, vb_mem);

    if (!run_commands(ctx)) return false;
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);  // near, writes depth
    vkCmdDraw(ctx.cb, 3, 1, 3, 0);  // far, fully or partially occluded
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    const size_t corner = full
        ? (static_cast<size_t>(kH - 2) * kW + (kW - 2)) * 4
        : (static_cast<size_t>(3) * kW + 3) * 4;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "Hi-Z keeps the near fragment in the overlap");
    if (full) {
        EXPECT(px[corner + 0] < 40 && px[corner + 1] < 40,
               "fully occluded far draw changes no pixel");
    } else {
        EXPECT(px[corner + 0] > 200 && px[corner + 1] < 40,
               "partially visible far fragment survives");
    }
    if (out_path) {
        FILE* f = std::fopen(out_path, "wb");
        if (!f) {
            EXPECT(false, "Hi-Z colour dump opens");
        } else {
            std::fwrite(px.data(), 1, px.size(), f);
            std::fclose(f);
        }
    }
    if (depth_path) {
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0, &dm));
        FILE* f = std::fopen(depth_path, "wb");
        if (!f) {
            EXPECT(false, "Hi-Z depth dump opens");
        } else {
            std::fwrite(dm, 1, static_cast<size_t>(kW) * kH * 4, f);
            std::fclose(f);
        }
        vkUnmapMemory(ctx.device, depth.memory);
    }

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}

// G6.3b depth-state pixel test: inclusive depth bounds, depth clamp and a
// constant bias. Each stage clears the attachments and dumps one image.
bool test_depthstate(GfxContext& ctx, VkRenderPass rp, const char* out_path,
                     const char* depth_path, const char* clamp_out,
                     const char* clamp_depth_path) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kEarlyZVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, static_cast<VkDeviceSize>(kW) * kH * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kEarlyZVertices, sizeof(kEarlyZVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    auto clear_and_draw = [&](VkPipeline pipeline, uint32_t first,
                              uint32_t count, bool extra_draw,
                              uint32_t first2) -> bool {
        if (!run_commands(ctx)) return false;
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
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, count, 1, first, 0);
        if (extra_draw) vkCmdDraw(ctx.cb, count, 1, first2, 0);
        vkCmdEndRenderPass(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, color.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                               &region);
        return submit(ctx);
    };

    // Bounds [0.5,1]: the near z=0.25 is outside, the far z=0.75 passes.
    VkPipeline bounds_pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &bounds_pipeline, true, true,
                               VK_COMPARE_OP_LESS, false, true,
                               {{0, 0}, {kW, kH}}, 0.5f, 1.0f))
        return false;
    if (!clear_and_draw(bounds_pipeline, 0, 3, true, 3)) return false;
    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    EXPECT(px[center + 0] > 200 && px[center + 1] < 40,
           "depth bounds reject the near fragment below the lower bound");
    if (out_path) {
        FILE* f = std::fopen(out_path, "wb");
        if (f) {
            std::fwrite(px.data(), 1, px.size(), f);
            std::fclose(f);
        }
    }
    if (depth_path) {
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0, &dm));
        FILE* f = std::fopen(depth_path, "wb");
        if (f) {
            std::fwrite(dm, 1, static_cast<size_t>(kW) * kH * 4, f);
            std::fclose(f);
        }
        vkUnmapMemory(ctx.device, depth.memory);
    }
    vkDestroyPipeline(ctx.device, bounds_pipeline, nullptr);

    // Clamp + constant bias: z=1.5 is clamped to 1.0 instead of clipped. The
    // constant-factor bias is one raw ULP per unit; 1 MiB units = 1/16 in D24.
    VkPipeline clamp_pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &clamp_pipeline, true, true,
                               VK_COMPARE_OP_LESS_OR_EQUAL, false, false,
                               {{0, 0}, {kW, kH}}, 0.0f, 1.0f, true, true,
                               1048576.0f))
        return false;
    // Reuse the clamp triangle by staging it over the first three vertices.
    void* vm = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vm));
    std::memcpy(vm, kClampVertices, sizeof(kClampVertices));
    vkUnmapMemory(ctx.device, vb_mem);
    if (!clear_and_draw(clamp_pipeline, 0, 3, false, 0)) return false;
    std::vector<uint8_t> clamped;
    if (!read_color_buffer(ctx, rb_mem, &clamped)) return false;
    EXPECT(clamped[center + 2] > 200 && clamped[center + 0] < 40,
           "depth clamp keeps a far-out z fragment and clamps it to 1.0");
    if (clamp_out) {
        FILE* f = std::fopen(clamp_out, "wb");
        if (f) {
            std::fwrite(clamped.data(), 1, clamped.size(), f);
            std::fclose(f);
        }
    }
    if (clamp_depth_path) {
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0, &dm));
        FILE* f = std::fopen(clamp_depth_path, "wb");
        if (f) {
            std::fwrite(dm, 1, static_cast<size_t>(kW) * kH * 4, f);
            std::fclose(f);
        }
        vkUnmapMemory(ctx.device, depth.memory);
    }
    vkDestroyPipeline(ctx.device, clamp_pipeline, nullptr);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}



// G6.2 perspective-interpolation pixel test. One triangle with per-vertex
// 1/w = 1, 1/2, 1/4 and a different colour per vertex. The fragment shader
// band-quantises the varying, so the image encodes where the perspective-
// correct contours land. A screen-linear or v0/flat interpolation produces
// visibly different bands. The test asserts its own CPU reference for every
// strictly interior pixel and the depth buffer, and writes the colour image
// for the ref-vs-RTL byte comparison driver.
bool test_perspective(GfxContext& ctx, VkRenderPass rp) {
    const double sx[3] = {8.0, 56.0, 8.0};
    const double sy[3] = {8.0, 8.0, 56.0};
    const double iw[3] = {1.0, 0.5, 0.25};
    const double col[3][4] = {
        {0.0, 0.0, 0.0, 1.0},
        {1.0, 1.0, 1.0, 1.0},
        {0.5, 0.0, 1.0, 1.0},
    };
    const PerspVertex verts[3] = {
        // ndc (-0.75, 0.75), w = 1
        {{-0.75f, -0.75f, 0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}},
        // ndc (0.75, 0.75), w = 2
        {{1.5f, -1.5f, 1.0f, 2.0f}, {1.0f, 1.0f, 1.0f, 1.0f}},
        // ndc (-0.75, -0.75), w = 4
        {{-3.0f, 3.0f, 2.0f, 4.0f}, {0.5f, 0.0f, 1.0f, 1.0f}},
    };

    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof verts,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, verts, sizeof verts);
    vkUnmapMemory(ctx.device, vb_mem);

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_perspective_pipeline(ctx, rp, &pipeline)) return false;
    if (!run_commands(ctx)) return false;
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    void* cmap = nullptr;
    void* dmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                         &cmap));
    VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &dmap));
    const uint8_t* cp = static_cast<const uint8_t*>(cmap);
    const float* dp = static_cast<const float*>(dmap);

    auto edge = [](double ax, double ay, double bx, double by, double qx,
                   double qy) {
        return (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
    };
    const double area2 = edge(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    auto bands = [](double x) {
        return (x > 0.25 ? 0.25 : 0.0) + (x > 0.50 ? 0.25 : 0.0) +
               (x > 0.75 ? 0.25 : 0.0);
    };
    int compared = 0;
    int bad_color = 0;
    int bad_depth = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const double px = static_cast<double>(x) + 0.5;
            const double py = static_cast<double>(y) + 0.5;
            const double l0 = edge(sx[1], sy[1], sx[2], sy[2], px, py) /
                              area2;
            const double l1 = edge(sx[2], sy[2], sx[0], sy[0], px, py) /
                              area2;
            const double l2 = 1.0 - l0 - l1;
            if (!(l0 > 1e-6 && l1 > 1e-6 && l2 > 1e-6)) continue;
            ++compared;
            const double denom = l0 * iw[0] + l1 * iw[1] + l2 * iw[2];
            uint8_t want[4];
            for (int c = 0; c < 4; ++c) {
                const double num = l0 * iw[0] * col[0][c] +
                                   l1 * iw[1] * col[1][c] +
                                   l2 * iw[2] * col[2][c];
                const double value = num / denom;
                const double q = bands(value);
                want[c] = static_cast<uint8_t>(
                    std::lround(std::min(1.0, std::max(0.0, q)) * 255.0));
            }
            const size_t i = static_cast<size_t>(y) * kW + x;
            if (cp[4 * i] != want[0] || cp[4 * i + 1] != want[1] ||
                cp[4 * i + 2] != want[2] || cp[4 * i + 3] != want[3])
                ++bad_color;
            // z = 0.5 at every vertex, so the whole triangle is depth 0.5.
            if (std::fabs(dp[i] - 0.5f) > 1e-4f) ++bad_depth;
        }
    }
    EXPECT(compared > 500, "the perspective triangle covers an interior");
    EXPECT(bad_color == 0, "perspective-correct bands match the CPU model");
    EXPECT(bad_depth == 0, "perspective depth is constant 0.5");
    const char* out = std::getenv("AURORA_VK_PERSPECTIVE_OUT");
    if (out) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(cp),
                static_cast<std::streamsize>(kW) * kH * 4);
    }
    std::printf("perspective: %d interior pixels, %d colour/%d depth "
                "mismatches\n", compared, bad_color, bad_depth);
    const bool ok = compared > 500 && bad_color == 0 && bad_depth == 0;
    vkUnmapMemory(ctx.device, depth.memory);
    vkUnmapMemory(ctx.device, color.memory);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}

// G6.2 multi-varying + depth-gradient test. One triangle carries a smooth
// vec4 (perspective-correct), a noperspective vec4 (screen-linear) and a
// sloped clip-space depth. It asserts the CPU double-precision reference for
// both interpolation modes and the interpolated depth on every strictly
// interior pixel, and writes the colour image for the ref-vs-RTL driver.
bool test_perspective2(GfxContext& ctx, VkRenderPass rp) {
    const double sx[3] = {8.0, 56.0, 8.0};
    const double sy[3] = {8.0, 8.0, 56.0};
    const double iw[3] = {1.0, 0.8, 1.0 / 1.5};
    const double nz[3] = {0.2, 0.4, 0.8 / 1.5};
    const double smooth[3][4] = {
        {0.0, 0.0, 0.0, 1.0},
        {1.0, 1.0, 1.0, 1.0},
        {0.5, 0.0, 1.0, 1.0},
    };
    const double linear[3][4] = {
        {0.2, 0.8, 0.1, 1.0},
        {0.9, 0.1, 0.6, 1.0},
        {0.0, 0.4, 1.0, 1.0},
    };
    const Persp2Vertex verts[3] = {
        {{-0.75f, -0.75f, 0.2f, 1.0f},
         {0.0f, 0.0f, 0.0f, 1.0f},
         {0.2f, 0.8f, 0.1f, 1.0f}},
        {{0.9375f, -0.9375f, 0.5f, 1.25f},
         {1.0f, 1.0f, 1.0f, 1.0f},
         {0.9f, 0.1f, 0.6f, 1.0f}},
        {{-1.125f, 1.125f, 0.8f, 1.5f},
         {0.5f, 0.0f, 1.0f, 1.0f},
         {0.0f, 0.4f, 1.0f, 1.0f}},
    };

    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof verts,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, verts, sizeof verts);
    vkUnmapMemory(ctx.device, vb_mem);

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_persp2_pipeline(ctx, rp, &pipeline)) return false;
    if (!run_commands(ctx)) return false;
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    void* cmap = nullptr;
    void* dmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                         &cmap));
    VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &dmap));
    const uint8_t* cp = static_cast<const uint8_t*>(cmap);
    const float* dp = static_cast<const float*>(dmap);

    auto edge = [](double ax, double ay, double bx, double by, double qx,
                   double qy) {
        return (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
    };
    const double area2 = edge(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    auto bands = [](double x) {
        return (x > 0.25 ? 0.25 : 0.0) + (x > 0.50 ? 0.25 : 0.0) +
               (x > 0.75 ? 0.25 : 0.0);
    };
    int compared = 0;
    int bad_color = 0;
    int bad_depth = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const double px = static_cast<double>(x) + 0.5;
            const double py = static_cast<double>(y) + 0.5;
            const double l0 = edge(sx[1], sy[1], sx[2], sy[2], px, py) /
                              area2;
            const double l1 = edge(sx[2], sy[2], sx[0], sy[0], px, py) /
                              area2;
            const double l2 = 1.0 - l0 - l1;
            if (!(l0 > 1e-6 && l1 > 1e-6 && l2 > 1e-6)) continue;
            ++compared;
            const double denom = l0 * iw[0] + l1 * iw[1] + l2 * iw[2];
            double smooth_value[4], linear_value[4];
            for (int c = 0; c < 4; ++c) {
                smooth_value[c] =
                    (l0 * iw[0] * smooth[0][c] +
                     l1 * iw[1] * smooth[1][c] +
                     l2 * iw[2] * smooth[2][c]) / denom;
                linear_value[c] = l0 * linear[0][c] + l1 * linear[1][c] +
                                  l2 * linear[2][c];
            }
            const double want_value[4] = {
                bands(smooth_value[0]), bands(smooth_value[1]),
                bands(linear_value[0]), bands(linear_value[1])};
            uint8_t want[4];
            for (int c = 0; c < 4; ++c) {
                want[c] = static_cast<uint8_t>(std::lround(
                    std::min(1.0, std::max(0.0, want_value[c])) * 255.0));
            }
            const size_t i = static_cast<size_t>(y) * kW + x;
            if (cp[4 * i] != want[0] || cp[4 * i + 1] != want[1] ||
                cp[4 * i + 2] != want[2] || cp[4 * i + 3] != want[3])
                ++bad_color;
            const double ndc_z = l0 * nz[0] + l1 * nz[1] + l2 * nz[2];
            const double want_depth = ndc_z;  // viewport depth range [0, 1]
            if (std::fabs(dp[i] - want_depth) > 1e-4f) ++bad_depth;
        }
    }
    EXPECT(compared > 500, "the multi-varying triangle covers an interior");
    EXPECT(bad_color == 0,
           "smooth and noperspective bands match the CPU model");
    EXPECT(bad_depth == 0, "interpolated depth matches the CPU model");
    const char* out = std::getenv("AURORA_VK_PERSPECTIVE2_OUT");
    if (out) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(cp),
                static_cast<std::streamsize>(kW) * kH * 4);
    }
    std::printf("perspective2: %d interior pixels, %d colour/%d depth "
                "mismatches\n", compared, bad_color, bad_depth);
    const bool ok = compared > 500 && bad_color == 0 && bad_depth == 0;
    vkUnmapMemory(ctx.device, depth.memory);
    vkUnmapMemory(ctx.device, color.memory);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}

// G6.2d derivative pixel test. A screen-aligned quad with w = 1 everywhere is
// split into two triangles with distinct varying slopes. The fragment shader
// bands |dFdx|, |dFdy|, fwidth and a noperspective derivative sum, so the
// expected image is an exact per-triangle model. Pixels centred on the shared
// diagonal are skipped (ownership is the rasterizer's top-left rule); every
// other pixel inside the 16x16 scissor window is checked. The window edges are
// partial quads and their derivative neighbours come from covered area outside
// the scissor; run_assembler.py deriv_partial owns the bbox-edge helper case.
bool test_derivatives(GfxContext& ctx, VkRenderPass rp) {
    const float pos[4][4] = {
        {-1.0f, -1.0f, 0.0f, 1.0f},
        {1.0f, -1.0f, 0.0f, 1.0f},
        {-1.0f, 1.0f, 0.0f, 1.0f},
        {1.0f, 1.0f, 0.0f, 1.0f},
    };
    const float smooth[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {12.0f, 12.0f, 0.0f, 0.0f},
        {0.0f, 12.0f, 0.0f, 0.0f},
        {20.0f, 20.0f, 12.0f, 0.0f},
    };
    const float linear[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {8.0f, 8.0f, 8.0f, 0.0f},
        {0.0f, 8.0f, 0.0f, 0.0f},
        {16.0f, 16.0f, 20.0f, 0.0f},
    };
    DerivVertex verts[6];
    auto fill = [&](int dst, int src) {
        std::memcpy(verts[dst].pos, pos[src], sizeof verts[dst].pos);
        std::memcpy(verts[dst].smooth, smooth[src],
                    sizeof verts[dst].smooth);
        std::memcpy(verts[dst].linear, linear[src],
                    sizeof verts[dst].linear);
    };
    fill(0, 0);
    fill(1, 1);
    fill(2, 2);
    fill(3, 1);
    fill(4, 3);
    fill(5, 2);

    Image color;
    if (!create_image(ctx, &color, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, color, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof verts,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, verts, sizeof verts);
    vkUnmapMemory(ctx.device, vb_mem);

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_deriv_pipeline(ctx, rp, &pipeline)) return false;
    if (!run_commands(ctx)) return false;
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    void* cmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                         &cmap));
    const uint8_t* cp = static_cast<const uint8_t*>(cmap);

    // Screen-space triangles: lower (v0,v1,v2), upper (v1,v3,v2).
    const double sx[4] = {0.0, static_cast<double>(kW), 0.0,
                          static_cast<double>(kW)};
    const double sy[4] = {0.0, 0.0, static_cast<double>(kH),
                          static_cast<double>(kH)};
    const int tri[2][3] = {{0, 1, 2}, {1, 3, 2}};
    auto edge = [](double ax, double ay, double bx, double by, double qx,
                   double qy) {
        return (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
    };
    auto weights = [&](int t, double px, double py, double l[3]) -> bool {
        const int* v = tri[t];
        const double area = edge(sx[v[0]], sy[v[0]], sx[v[1]], sy[v[1]],
                                 sx[v[2]], sy[v[2]]);
        l[0] = edge(sx[v[1]], sy[v[1]], sx[v[2]], sy[v[2]], px, py) / area;
        l[1] = edge(sx[v[2]], sy[v[2]], sx[v[0]], sy[v[0]], px, py) / area;
        l[2] = 1.0 - l[0] - l[1];
        return l[0] > 1e-9 && l[1] > 1e-9 && l[2] > 1e-9;
    };
    auto value = [&](const float vary[4][4], int t, int c, double px,
                     double py) {
        double l[3];
        weights(t, px, py, l);
        const int* v = tri[t];
        return l[0] * vary[v[0]][c] + l[1] * vary[v[1]][c] +
               l[2] * vary[v[2]][c];
    };
    auto band = [](double x) {
        return (x > 0.15 ? 0.15 : 0.0) + (x > 0.30 ? 0.15 : 0.0) +
               (x > 0.45 ? 0.15 : 0.0);
    };
    auto byte = [](double b) {
        return static_cast<uint8_t>(std::lround(std::min(1.0, b) * 255.0));
    };
    int compared = 0;
    int edge_pixels = 0;
    int bad_color = 0;
    // The pipeline scissor is [24,40)x[24,40); pixels outside it stay at the
    // clear value and are not part of the derivative image comparison.
    const uint32_t win0 = 24;
    const uint32_t win1 = 40;
    for (uint32_t y = win0; y < win1; ++y) {
        for (uint32_t x = win0; x < win1; ++x) {
            const double px = static_cast<double>(x) + 0.5;
            const double py = static_cast<double>(y) + 0.5;
            double l[3];
            int t = -1;
            if (weights(0, px, py, l))
                t = 0;
            else if (weights(1, px, py, l))
                t = 1;
            if (t < 0) continue;  // shared-diagonal pixel
            ++compared;
            if (x == win1 - 1 || y == win1 - 1) ++edge_pixels;
            const double dx_x = value(smooth, t, 0, px + 1.0, py) -
                                value(smooth, t, 0, px, py);
            const double dy_y = value(smooth, t, 1, px, py + 1.0) -
                                value(smooth, t, 1, px, py);
            const double dx_z = value(smooth, t, 2, px + 1.0, py) -
                                value(smooth, t, 2, px, py);
            const double dy_z = value(smooth, t, 2, px, py + 1.0) -
                                value(smooth, t, 2, px, py);
            const double dx_l = value(linear, t, 2, px + 1.0, py) -
                                value(linear, t, 2, px, py);
            const double dy_l = value(linear, t, 2, px, py + 1.0) -
                                value(linear, t, 2, px, py);
            const uint8_t want[4] = {
                byte(band(std::fabs(dx_x))),
                byte(band(std::fabs(dy_y))),
                byte(band(std::fabs(dx_z) + std::fabs(dy_z))),
                byte(band(std::fabs(dx_l) + std::fabs(dy_l))),
            };
            const size_t i = static_cast<size_t>(y) * kW + x;
            for (int c = 0; c < 4; ++c)
                if (cp[4 * i + c] != want[c]) ++bad_color;
        }
    }
    EXPECT(compared > 200,
           "the derivative window covers most of the scissor");
    EXPECT(edge_pixels > 25,
           "derivative test covers scissor-edge partial quads");
    EXPECT(bad_color == 0, "dFdx/dFdy/fwidth bands match the CPU model");
    const char* out = std::getenv("AURORA_VK_DERIV_OUT");
    if (out) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(cp),
                static_cast<std::streamsize>(kW) * kH * 4);
    }
    std::printf("derivatives: %d pixels (%d scissor-edge), %d colour "
                "mismatches\n", compared, edge_pixels, bad_color);
    const bool ok = compared > 200 && edge_pixels > 25 && bad_color == 0;
    vkUnmapMemory(ctx.device, color.memory);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    return ok;
}


// G6.2 raster-rule pixel test. Two triangles form a square split along its
// diagonal; A owns the diagonal (top-left rule) and is placed farther away
// than B. If the shared edge were shaded twice, B's nearer depth would win
// and both the colour and depth of every diagonal pixel would be wrong.
// Scissor cases verify that the rectangle is applied by the rasterizer rather
// than the host. `AURORA_VK_TEST_WINDING=reverse` reverses both triangles to
// exercise the opposite winding with the same expected image.
struct RuleVertex {
    float pos[3];
    float color[3];
};

bool test_raster_rules(GfxContext& ctx, VkRenderPass rp) {
    const RuleVertex base[6] = {
        // A: lower-right half (x >= y), far (0.75), green.
        {{-0.75f, -0.75f, 0.75f}, {0.0f, 1.0f, 0.0f}},
        {{0.75f, -0.75f, 0.75f}, {0.0f, 1.0f, 0.0f}},
        {{0.75f, 0.75f, 0.75f}, {0.0f, 1.0f, 0.0f}},
        // B: upper-left half (x <= y), near (0.25), red.
        {{-0.75f, -0.75f, 0.25f}, {1.0f, 0.0f, 0.0f}},
        {{-0.75f, 0.75f, 0.25f}, {1.0f, 0.0f, 0.0f}},
        {{0.75f, 0.75f, 0.25f}, {1.0f, 0.0f, 0.0f}},
    };
    RuleVertex verts[6];
    std::memcpy(verts, base, sizeof verts);
    const char* winding = std::getenv("AURORA_VK_TEST_WINDING");
    if (winding && std::strcmp(winding, "reverse") == 0) {
        for (int t = 0; t < 2; ++t) {
            RuleVertex tmp = verts[3 * t + 1];
            verts[3 * t + 1] = verts[3 * t + 2];
            verts[3 * t + 2] = tmp;
        }
    }

    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof verts,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, verts, sizeof verts);
    vkUnmapMemory(ctx.device, vb_mem);

    struct Case {
        const char* name;
        VkRect2D scissor;
    };
    const Case cases[] = {
        {"full", {{0, 0}, {kW, kH}}},
        {"subrect", {{12, 12}, {16, 16}}},
        {"right_bottom_clip", {{40, 40}, {40, 40}}},
    };
    bool ok = true;
    for (const Case& c : cases) {
        VkPipeline pipeline = VK_NULL_HANDLE;
        if (!create_depth_pipeline(ctx, rp, &pipeline, true, true,
                                   VK_COMPARE_OP_LESS, false, false,
                                   c.scissor)) {
            ok = false;
            break;
        }
        if (!run_commands(ctx)) { ok = false; break; }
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
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) { ok = false; break; }

        void* cmap = nullptr;
        void* dmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                             &cmap));
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                             &dmap));
        const uint8_t* cp = static_cast<const uint8_t*>(cmap);
        const float* dp = static_cast<const float*>(dmap);
        const int64_t sx0 = std::max<int64_t>(c.scissor.offset.x, 0);
        const int64_t sy0 = std::max<int64_t>(c.scissor.offset.y, 0);
        const int64_t sx1 = std::min<int64_t>(
            kW, static_cast<int64_t>(c.scissor.offset.x) +
                    c.scissor.extent.width);
        const int64_t sy1 = std::min<int64_t>(
            kH, static_cast<int64_t>(c.scissor.offset.y) +
                    c.scissor.extent.height);
        int covered = 0;
        int bad_color = 0;
        int bad_depth = 0;
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const size_t i = static_cast<size_t>(y) * kW + x;
                const bool in_square = x >= 8 && x < 56 && y >= 8 && y < 56;
                const bool in_scissor = static_cast<int64_t>(x) >= sx0 &&
                                        static_cast<int64_t>(x) < sx1 &&
                                        static_cast<int64_t>(y) >= sy0 &&
                                        static_cast<int64_t>(y) < sy1;
                if (!(in_square && in_scissor)) {
                    if (cp[4 * i] || cp[4 * i + 1] || cp[4 * i + 2])
                        ++bad_color;
                    if (std::fabs(dp[i] - 1.0f) > 1e-6f) ++bad_depth;
                    continue;
                }
                ++covered;
                const bool owner_a = x >= y;  // ties belong to A (top-left)
                const uint8_t want_r = owner_a ? 0 : 255;
                const uint8_t want_g = owner_a ? 255 : 0;
                const float want_d = owner_a ? 0.75f : 0.25f;
                if (cp[4 * i] != want_r || cp[4 * i + 1] != want_g ||
                    cp[4 * i + 2] != 0)
                    ++bad_color;
                if (std::fabs(dp[i] - want_d) > 1e-4f) ++bad_depth;
            }
        }
        const int64_t ix0 = std::max<int64_t>(sx0, 8);
        const int64_t iy0 = std::max<int64_t>(sy0, 8);
        const int64_t ix1 = std::min<int64_t>(sx1, 56);
        const int64_t iy1 = std::min<int64_t>(sy1, 56);
        const int expected = static_cast<int>(
            std::max<int64_t>(0, ix1 - ix0) *
            std::max<int64_t>(0, iy1 - iy0));
        const char* out = std::getenv("AURORA_VK_RASTER_RULES_OUT");
        if (out && std::strcmp(c.name, "full") == 0) {
            std::ofstream f(out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(cp),
                    static_cast<std::streamsize>(kW) * kH * 4);
        }
        vkUnmapMemory(ctx.device, depth.memory);
        vkUnmapMemory(ctx.device, color.memory);
        std::printf("raster_rules %s: %d covered (expected %d), "
                    "%d colour/%d depth mismatches\n", c.name, covered,
                    expected, bad_color, bad_depth);
        EXPECT(covered == expected, "scissor defines the covered pixel count");
        EXPECT(bad_color == 0, "shared edge / scissor colours are exact");
        EXPECT(bad_depth == 0, "shared edge depth is owned once");
        if (covered != expected || bad_color || bad_depth) ok = false;
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
    }

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}

// G6.1b/G6.1c Vulkan pixel test: indexed triangle lists/strips/fans with
// shared vertices, UINT16/UINT32 indices, firstIndex, vertexOffset and
// primitive-restart strip/fan segments. The executable writes the
// concatenated colour images so the RTL driver can require byte-identical
// output from RefBackend and SimBackend.
bool test_indexed(GfxContext& ctx, VkRenderPass rp, const char* out_path) {
    VkPipeline pipes[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipeline restart_pipes[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkPrimitiveTopology topos[3] = {
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
    };
    for (int i = 0; i < 3; ++i)
        if (!create_graphics_pipeline(ctx, rp, &pipes[i], topos[i]))
            return false;
    // G6.1c: separate strip/fan pipelines with primitive restart enabled.
    if (!create_graphics_pipeline(
            ctx, rp, &restart_pipes[0],
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true) ||
        !create_graphics_pipeline(
            ctx, rp, &restart_pipes[1],
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, true))
        return false;

    const Vertex quad[4] = {
        {{-0.75f, -0.6f}, {1.0f, 0.0f, 0.0f}},
        {{0.0f, -0.6f}, {0.0f, 1.0f, 0.0f}},
        {{-0.75f, 0.6f}, {0.0f, 0.0f, 1.0f}},
        {{0.0f, 0.6f}, {1.0f, 1.0f, 0.0f}},
    };
    const Vertex fan[5] = {
        {{0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
        {{-0.75f, -0.6f}, {1.0f, 0.0f, 0.0f}},
        {{0.75f, -0.6f}, {0.0f, 1.0f, 0.0f}},
        {{0.75f, 0.6f}, {0.0f, 0.0f, 1.0f}},
        {{-0.75f, 0.6f}, {1.0f, 1.0f, 0.0f}},
    };
    const Vertex fan_shifted[6] = {
        {{0.9f, 0.9f}, {0.0f, 0.0f, 0.0f}},  // unused by vertexOffset=1
        fan[0], fan[1], fan[2], fan[3], fan[4],
    };

    struct Case {
        VkPrimitiveTopology topology;
        VkIndexType type;
        const Vertex* verts;
        uint32_t vertex_count;
        std::vector<uint32_t> indices;  // full index buffer contents
        uint32_t first_index;
        uint32_t index_count;
        int32_t vertex_offset;
        bool restart;
    };
    const Case cases[] = {
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_INDEX_TYPE_UINT16, quad, 4,
         {0, 1, 2, 2, 1, 3}, 0, 6, 0, false},
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_INDEX_TYPE_UINT32, quad, 4,
         {0xFFFFFFFFu, 0, 1, 2, 2, 1, 3}, 1, 6, 0, false},
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_INDEX_TYPE_UINT16, quad, 4,
         {0, 1, 2, 3}, 0, 4, 0, false},
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_INDEX_TYPE_UINT32,
         fan_shifted, 6, {0, 1, 2, 3, 4}, 0, 5, 1, false},
        // G6.1c: restart splits each draw into two complete segments. The
        // UINT16 reset is 0xFFFF and the UINT32 reset is 0xFFFFFFFF.
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_INDEX_TYPE_UINT16, quad, 4,
         {0, 1, 2, 3, 0xFFFF, 0, 1, 2, 3}, 0, 9, 0, true},
        {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_INDEX_TYPE_UINT32, fan, 5,
         {0, 1, 2, 3, 4, 0xFFFFFFFFu, 0, 1, 2, 3, 4}, 0, 11, 0, true},
    };

    Image color;
    if (!create_image(ctx, &color, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, color, &fb)) return false;

    std::vector<uint8_t> all;
    all.reserve(sizeof(cases) / sizeof(cases[0]) * kW * kH * 4);
    bool ok = true;
    for (const Case& c : cases) {
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof(Vertex) * c.vertex_count,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
        void* vmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vmap));
        std::memcpy(vmap, c.verts, sizeof(Vertex) * c.vertex_count);
        vkUnmapMemory(ctx.device, vb_mem);
        const uint32_t element =
            c.type == VK_INDEX_TYPE_UINT32 ? 4u : 2u;
        VkDeviceMemory ib_mem = VK_NULL_HANDLE;
        VkBuffer ib = make_buffer(ctx, element * c.indices.size(),
                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &ib_mem);
        void* imap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, ib_mem, 0, VK_WHOLE_SIZE, 0, &imap));
        if (element == 2) {
            uint16_t* p = static_cast<uint16_t*>(imap);
            for (size_t i = 0; i < c.indices.size(); ++i)
                p[i] = static_cast<uint16_t>(c.indices[i]);
        } else {
            std::memcpy(imap, c.indices.data(),
                        element * c.indices.size());
        }
        vkUnmapMemory(ctx.device, ib_mem);

        if (!run_commands(ctx)) { ok = false; break; }
        VkClearValue clear{};
        clear.color.float32[0] = 0.0f;
        clear.color.float32[1] = 0.0f;
        clear.color.float32[2] = 0.0f;
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        const int topo_idx =
            c.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                ? 1
                : (c.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ? 2 : 0);
        VkPipeline pipe = c.restart ? restart_pipes[topo_idx - 1]
                                    : pipes[topo_idx];
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdBindIndexBuffer(ctx.cb, ib, 0, c.type);
        vkCmdDrawIndexed(ctx.cb, c.index_count, 1, c.first_index,
                         c.vertex_offset, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) { ok = false; break; }

        void* cmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                             &cmap));
        const uint8_t* px = static_cast<const uint8_t*>(cmap);
        const size_t before = all.size();
        all.insert(all.end(), px, px + kW * kH * 4);
        vkUnmapMemory(ctx.device, color.memory);
        uint32_t nonblack = 0;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            const size_t p = before + static_cast<size_t>(i) * 4;
            if (all[p] || all[p + 1] || all[p + 2]) ++nonblack;
        }
        EXPECT(nonblack > 100, "indexed draw covers the shared-vertex quad");
        std::printf("graphics_pipeline: indexed topology=%d type=%d "
                    "first=%u voff=%d pixels=%u\n",
                    topo_idx, static_cast<int>(c.type), c.first_index,
                    c.vertex_offset, nonblack);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyBuffer(ctx.device, ib, nullptr);
        vkFreeMemory(ctx.device, ib_mem, nullptr);
    }
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    for (VkPipeline p : pipes) vkDestroyPipeline(ctx.device, p, nullptr);
    for (VkPipeline p : restart_pipes)
        vkDestroyPipeline(ctx.device, p, nullptr);
    if (!ok) return false;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_path);
        ++g_failures;
        return false;
    }
    out.write(reinterpret_cast<const char*>(all.data()),
              static_cast<std::streamsize>(all.size()));
    return true;
}

// G6.1b/G6.1c negative matrix: adjacency topologies and list primitive
// restart are rejected at pipeline creation; a draw without a valid index
// buffer is dropped at record time; an out-of-range index fails the submit.
// The last case loses the device, so it runs at the very end.
bool test_indexed_negative(GfxContext& ctx, VkRenderPass rp) {
    bool ok = true;
    {
        VkPipeline p = VK_NULL_HANDLE;
        // Adjacency topologies are supported without a geometry stage; list
        // restart stays rejected while strip restart (including adjacency
        // strips) is accepted.
        ok = ok && create_graphics_pipeline(
                        ctx, rp, &p,
                        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
                        false);
        EXPECT(p != VK_NULL_HANDLE, "triangle strip adjacency accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        ok = ok && create_graphics_pipeline(
                        ctx, rp, &p,
                        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true);
        EXPECT(p != VK_NULL_HANDLE, "primitive restart strip accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        ok = ok && create_graphics_pipeline(
                        ctx, rp, &p,
                        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
                        true);
        EXPECT(p != VK_NULL_HANDLE,
               "primitive restart adjacency strip accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        ok = ok && !create_graphics_pipeline(
                        ctx, rp, &p,
                        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, true);
        EXPECT(p == VK_NULL_HANDLE, "primitive restart list rejected");
        p = VK_NULL_HANDLE;
        ok = ok && !create_graphics_pipeline(
                        ctx, rp, &p,
                        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
                        true, true);
        EXPECT(p == VK_NULL_HANDLE,
               "primitive restart adjacency list rejected");
    }
    Image color;
    if (!create_image(ctx, &color, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, color, &fb)) return false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipe)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(Vertex) * 4,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    const Vertex neg_quad[4] = {
        {{-0.8f, -0.8f}, {1.0f, 0.0f, 0.0f}},
        {{0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
        {{0.0f, 0.8f}, {0.0f, 0.0f, 1.0f}},
        {{0.0f, 0.0f}, {1.0f, 1.0f, 0.0f}},
    };
    void* vmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vmap));
    std::memcpy(vmap, neg_quad, sizeof neg_quad);
    vkUnmapMemory(ctx.device, vb_mem);
    VkDeviceMemory ib_mem = VK_NULL_HANDLE;
    VkBuffer ib = make_buffer(ctx, 6, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                              &ib_mem);
    void* imap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, ib_mem, 0, VK_WHOLE_SIZE, 0, &imap));
    const uint16_t idx[3] = {0, 1, 0xFFFF};
    std::memcpy(imap, idx, sizeof idx);
    vkUnmapMemory(ctx.device, ib_mem);

    auto clear_and_submit = [&](bool bind_index, bool use_bad_type,
                                bool submit_expected_ok,
                                const char* label) -> bool {
        if (!run_commands(ctx)) return false;
        VkClearValue clear{};
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        if (bind_index) {
            vkCmdBindIndexBuffer(ctx.cb, ib, 0,
                                 use_bad_type
                                     ? static_cast<VkIndexType>(99)
                                     : VK_INDEX_TYPE_UINT16);
        }
        vkCmdDrawIndexed(ctx.cb, 3, 1, 0, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_expected_ok) {
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(r != VK_SUCCESS, label);
            return true;
        }
        if (!submit(ctx)) return false;
        void* cmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                             &cmap));
        const uint8_t* px = static_cast<const uint8_t*>(cmap);
        bool black = true;
        for (uint32_t i = 0; i < kW * kH; ++i) {
            const size_t p = static_cast<size_t>(i) * 4;
            if (px[p] || px[p + 1] || px[p + 2]) { black = false; break; }
        }
        vkUnmapMemory(ctx.device, color.memory);
        EXPECT(black, label);
        return true;
    };
    ok = ok && clear_and_submit(false, false, true,
                                "draw without an index buffer is dropped");
    ok = ok && clear_and_submit(true, true, true,
                                "invalid index type is dropped");
    ok = ok && clear_and_submit(true, false, false,
                                "out-of-range index fails the submit");
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, ib, nullptr);
    vkFreeMemory(ctx.device, ib_mem, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    return ok;
}

bool test_d16_depth(GfxContext& ctx) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_image_format(ctx, &depth, kW, kH, VK_FORMAT_D16_UNORM,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_ds_render_pass(ctx, VK_FORMAT_D16_UNORM, &rp)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_depth_pipeline(ctx, rp, &pipeline, true, true,
                               VK_COMPARE_OP_LESS))
        return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kDepthVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, static_cast<VkDeviceSize>(kW) * kH * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kDepthVertices, sizeof(kDepthVertices));
    vkUnmapMemory(ctx.device, vb_mem);
    if (!run_commands(ctx)) return false;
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    // Far first then near: near must win the LESS test.
    vkCmdDraw(ctx.cb, 3, 1, 3, 0);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    if (!submit(ctx)) return false;
    std::vector<uint8_t> px;
    if (!read_color_buffer(ctx, rb_mem, &px)) return false;
    const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    EXPECT(px[center + 1] > 200 && px[center + 0] < 40,
           "D16 depth test keeps near green triangle");

    VkSubresourceLayout layout{};
    VkImageSubresource sub{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0};
    vkGetImageSubresourceLayout(ctx.device, depth.image, &sub, &layout);
    EXPECT(layout.rowPitch == kW * 2,
           "D16 depth row pitch is width*2");
    void* depth_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &depth_map));
    const uint8_t* dp = static_cast<const uint8_t*>(depth_map);
    auto raw_at = [&](uint32_t x, uint32_t y) -> uint16_t {
        uint16_t v = 0;
        std::memcpy(&v, dp + static_cast<size_t>(y) * layout.rowPitch +
                            static_cast<size_t>(x) * 2,
                    2);
        return v;
    };
    const uint16_t center_raw =
        raw_at(static_cast<uint32_t>(kW / 2), static_cast<uint32_t>(kH / 2));
    const uint16_t corner_raw = raw_at(0, 0);
    EXPECT(corner_raw == 65535u,
           "D16 depth clear 1.0 stores 0xFFFF");
    EXPECT(center_raw >= 16383u && center_raw <= 16385u,
           "D16 depth near 0.25 stores 16-bit UNORM");
    std::printf("d16 depth: centre raw=%u corner raw=%u rowPitch=%llu\n",
                static_cast<unsigned>(center_raw),
                static_cast<unsigned>(corner_raw),
                static_cast<unsigned long long>(layout.rowPitch));
    vkUnmapMemory(ctx.device, depth.memory);

    // vkCmdClearDepthStencilImage packs 0.5 as round(0.5*65535)=32768.
    if (!run_commands(ctx)) return false;
    VkClearDepthStencilValue clear_depth{};
    clear_depth.depth = 0.5f;
    VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(
        ctx.cb, depth.image, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        &clear_depth, 1, &depth_range);
    if (!submit(ctx)) return false;
    if (!depth_map) {
        vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0, &depth_map);
    }
    dp = static_cast<const uint8_t*>(depth_map);
    EXPECT(raw_at(0, 0) == 32768u && raw_at(kW - 1, kH - 1) == 32768u,
           "D16 vkCmdClearDepthStencilImage stores 16-bit 0.5");
    vkUnmapMemory(ctx.device, depth.memory);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyBuffer(ctx.device, rb, nullptr);
    vkFreeMemory(ctx.device, rb_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return true;
}

bool test_rgba32f_attachment(GfxContext& ctx) {
    const VkFormat fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
    const VkFormatFeatureFlags want =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_BLIT_DST_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    EXPECT(fp.linearTilingFeatures == want &&
               fp.optimalTilingFeatures == want &&
               fp.bufferFeatures ==
                   (VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT |
                    VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT |
                    VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT),
           "RGBA32F format properties advertise the mandatory colour/sampled/"
           "blit/storage/transfer features plus vertex/uniform-storage-texel "
           "buffer support");
    const VkImageUsageFlags all_attachment_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
               all_attachment_usage, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 && ifp.maxExtent.height == 4096 &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "RGBA32F attachment query is bounded to 1x single-mip/layer");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) == VK_SUCCESS &&
               ifp.sampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                    VK_SAMPLE_COUNT_8_BIT) &&
               ifp.maxArrayLayers == 256,
           "RGBA32F colour attachment query reports 1x/4x/8x and array layers");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_STORAGE_BIT, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "RGBA32F storage-only query is supported and bounded to one mip, "
           "one layer, 1x");

    // Negative image creation: no MSAA and no mip ladder.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage bad = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED &&
                   bad == VK_NULL_HANDLE,
               "RGBA32F 4x MSAA image rejected");
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.mipLevels = 2;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "RGBA32F mipmapped image rejected");
    }

    Image img;
    if (!create_image_format(ctx, &img, kW, kH, fmt, all_attachment_usage,
                             VK_IMAGE_ASPECT_COLOR_BIT))
        return false;

    VkAttachmentDescription att{};
    att.format = fmt;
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
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));

    VkFramebuffer fb = VK_NULL_HANDLE;
    {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &img.view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
    }

    // RGBA32F now supports the mandatory blend feature and bounded 4x MSAA.
    {
        VkPipeline blend_pipe = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(
                   ctx, rp, &blend_pipe, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                   false, false, false, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                   VK_SAMPLE_COUNT_1_BIT, 1.0f, true) &&
                   blend_pipe != VK_NULL_HANDLE,
               "RGBA32F blend pipeline accepted");
        if (blend_pipe)
            vkDestroyPipeline(ctx.device, blend_pipe, nullptr);
        VkPipeline dyn4 = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(
                   ctx, VK_NULL_HANDLE, &dyn4,
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, true, true,
                   fmt, VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                   VK_SAMPLE_COUNT_4_BIT) &&
                   dyn4 != VK_NULL_HANDLE,
               "RGBA32F 4x MSAA dynamic pipeline accepted");
        if (dyn4) vkDestroyPipeline(ctx.device, dyn4, nullptr);
        VkPipeline dyn8 = VK_NULL_HANDLE;
        EXPECT(create_graphics_pipeline(
                   ctx, VK_NULL_HANDLE, &dyn8,
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, true, true,
                   fmt, VK_FORMAT_UNDEFINED, VK_CULL_MODE_NONE,
                   VK_SAMPLE_COUNT_8_BIT) &&
                   dyn8 != VK_NULL_HANDLE,
               "RGBA32F 8x MSAA dynamic pipeline accepted");
        if (dyn8) vkDestroyPipeline(ctx.device, dyn8, nullptr);
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipe))
        return false;

    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VkBuffer vbuf = make_buffer(ctx, sizeof(kVertices),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
    if (!vbuf) return false;
    {
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, kVertices, sizeof(kVertices));
        vkUnmapMemory(ctx.device, vmem);
    }

    const VkDeviceSize readback_bytes =
        static_cast<VkDeviceSize>(kW) * kH * 16;
    VkDeviceMemory rmem = VK_NULL_HANDLE;
    VkBuffer rbuf = make_buffer(ctx, readback_bytes,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rmem);
    if (!rbuf) return false;

    VkClearValue clear{};
    const float clear_rgba[4] = {-1.25f, 0.125f, 2.5f, 0.5f};
    std::memcpy(clear.color.float32, clear_rgba, sizeof clear_rgba);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};

    if (!run_commands(ctx)) return false;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &voff);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbuf, 1,
                           &region);
    if (!submit(ctx)) return false;

    auto same_f32 = [](float a, float b) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        return ua == ub;
    };
    {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
            VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        const float* px = static_cast<const float*>(mapped);
        const uint32_t corner = 0;
        bool clear_ok = true;
        for (int c = 0; c < 4; ++c)
            if (!same_f32(px[corner * 4 + c], clear_rgba[c])) clear_ok = false;
        EXPECT(clear_ok,
               "RGBA32F render-pass clear preserves unclamped float bits");
        const uint32_t center =
            (kH / 2) * kW + (kW / 2);
        const float* cc = px + center * 4;
        bool center_ok = same_f32(cc[3], 1.0f);
        for (int c = 0; c < 3; ++c)
            if (!(cc[c] >= 0.0f && cc[c] <= 1.0f) ||
                same_f32(cc[c], clear_rgba[c]))
                center_ok = false;
        EXPECT(center_ok,
               "RGBA32F fragment shader output interpolates to the target");
        vkUnmapMemory(ctx.device, rmem);
    }

    // Full-image vkCmdClearColorImage on RGBA32F with REMAINING range.
    if (!run_commands(ctx)) return false;
    VkClearColorValue clear2{};
    const float clear2_rgba[4] = {1.5f, -2.25f, 0.125f, 0.5f};
    std::memcpy(clear2.float32, clear2_rgba, sizeof clear2_rgba);
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                  VK_REMAINING_MIP_LEVELS, 0,
                                  VK_REMAINING_ARRAY_LAYERS};
    vkCmdClearColorImage(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                         &clear2, 1, &range);
    vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL, rbuf,
                           1, &region);
    if (!submit(ctx)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
            VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        const float* px = static_cast<const float*>(mapped);
        bool all_ok = true;
        for (uint32_t i = 0; i < kW * kH * 4; ++i) {
            const float want = clear2_rgba[i & 3u];
            if (!same_f32(px[i], want)) {
                all_ok = false;
                break;
            }
        }
        EXPECT(all_ok,
               "RGBA32F vkCmdClearColorImage clears every pixel byte-exact");
        vkUnmapMemory(ctx.device, rmem);
    }

    vkDestroyBuffer(ctx.device, rbuf, nullptr);
    vkFreeMemory(ctx.device, rmem, nullptr);
    vkDestroyBuffer(ctx.device, vbuf, nullptr);
    vkFreeMemory(ctx.device, vmem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return true;
}

// Comprehensive bounded RGBA32F colour-attachment coverage used by the
// RefBackend-vs-RTL differential CTest: render-pass clear/draw/readback,
// per-component write mask, dynamic-rendering CLEAR and LOAD, explicit
// vkCmdClearColorImage, raw IEEE-754 bit preservation and the loud negative
// matrix (blend, MSAA 4x/8x create/render-pass/pipeline, arrays, mips,
// storage/sampled-only usage, unsupported sibling formats).
bool test_rgba32f_comprehensive(GfxContext& ctx, const char* outdir) {
    const VkFormat fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
    const uint32_t W = kW, H = kH;
    const std::string prefix = outdir ? std::string(outdir) : std::string();
    bool ok = true;
    auto write_dump = [&](const std::string& name, const void* data,
                          size_t bytes) {
        if (prefix.empty()) return;
        std::ofstream f(prefix + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data),
                static_cast<std::streamsize>(bytes));
    };
    auto same_f32 = [](float a, float b) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        return ua == ub;
    };
    auto same4 = [&](const float* p, const float e[4]) {
        for (int c = 0; c < 4; ++c)
            if (!same_f32(p[c], e[c])) return false;
        return true;
    };

    // ---- format/limit query contract -------------------------------------
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        const VkFormatFeatureFlags want =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        EXPECT(fp.linearTilingFeatures == want &&
                   fp.optimalTilingFeatures == want &&
                   fp.bufferFeatures ==
                       (VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT |
                        VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT |
                        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT),
               "RGBA32F properties advertise the mandatory colour/sampled/"
               "blit/storage/transfer and texel-buffer features");
        VkImageFormatProperties ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   0, &ifp) == VK_SUCCESS &&
                   ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "RGBA32F linear colour query is 1x single-mip array-capable");
    }

    // ---- negative image/render-pass/pipeline matrix ----------------------
    {
        VkImageCreateInfo base{};
        base.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        base.imageType = VK_IMAGE_TYPE_2D;
        base.format = fmt;
        base.extent = {8, 8, 1};
        base.mipLevels = 1;
        base.arrayLayers = 1;
        base.samples = VK_SAMPLE_COUNT_1_BIT;
        base.tiling = VK_IMAGE_TILING_LINEAR;
        base.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        auto expect_image_fail = [&](const char* what,
                                     const std::function<void(VkImageCreateInfo&)>& edit) {
            VkImageCreateInfo ii = base;
            edit(ii);
            VkImage bad = VK_NULL_HANDLE;
            VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &bad);
            EXPECT(r != VK_SUCCESS && bad == VK_NULL_HANDLE, what);
            if (bad) vkDestroyImage(ctx.device, bad, nullptr);
        };
        {
            VkImageCreateInfo ii = base;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.samples = VK_SAMPLE_COUNT_4_BIT;
            VkImage okimg = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &okimg) ==
                       VK_SUCCESS && okimg != VK_NULL_HANDLE,
                   "RGBA32F optimal 4x image accepted");
            if (okimg) vkDestroyImage(ctx.device, okimg, nullptr);
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            VkImage bad = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad) !=
                       VK_SUCCESS && bad == VK_NULL_HANDLE,
                   "RGBA32F linear 4x image rejected");
        }
        {
            VkImageCreateInfo ii = base;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.samples = VK_SAMPLE_COUNT_8_BIT;
            VkImage okimg = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &okimg) ==
                       VK_SUCCESS && okimg != VK_NULL_HANDLE,
                   "RGBA32F optimal 8x image accepted");
            if (okimg) vkDestroyImage(ctx.device, okimg, nullptr);
        }
        {
            VkImageCreateInfo ii = base;
            ii.arrayLayers = 2;
            VkImage okimg = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &okimg) ==
                       VK_SUCCESS && okimg != VK_NULL_HANDLE,
                   "RGBA32F colour array image accepted");
            if (okimg) vkDestroyImage(ctx.device, okimg, nullptr);
        }
        expect_image_fail("RGBA32F mipmapped image rejected", [](VkImageCreateInfo& ii) {
            ii.mipLevels = 2;
        });
        for (VkImageUsageFlags u :
             {VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT),
              VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT)}) {
            VkImageCreateInfo ii = base;
            ii.usage = u;
            VkImage okimg = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &okimg) ==
                       VK_SUCCESS && okimg != VK_NULL_HANDLE,
                   "RGBA32F mandatory storage/sampled usage accepted");
            if (okimg) vkDestroyImage(ctx.device, okimg, nullptr);
        }
        expect_image_fail("RGBA32F 3D image rejected", [](VkImageCreateInfo& ii) {
            ii.imageType = VK_IMAGE_TYPE_3D;
        });
        VkImageCreateInfo sib = base;
        sib.format = VK_FORMAT_R8_SRGB;
        VkImage bad = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &sib, nullptr, &bad) != VK_SUCCESS &&
                   bad == VK_NULL_HANDLE,
               "unsupported colour format rejected");
    }
    {
        VkAttachmentDescription att{};
        att.format = fmt;
        att.samples = VK_SAMPLE_COUNT_4_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass okrp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &okrp) ==
                   VK_SUCCESS && okrp != VK_NULL_HANDLE,
               "RGBA32F 4x MSAA render pass accepted");
        if (okrp) vkDestroyRenderPass(ctx.device, okrp, nullptr);
    }

    {
        // A resolve attachment requires a 4x/8x colour source, so an RGBA32F
        // 1x colour+resolve render pass must reject.
        VkAttachmentDescription att[2]{};
        for (int i = 0; i < 2; ++i) {
            att[i].format = fmt;
            att[i].samples = VK_SAMPLE_COUNT_1_BIT;
            att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference cref{0,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference rref{1,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pResolveAttachments = &rref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass bad = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &bad) !=
                   VK_SUCCESS && bad == VK_NULL_HANDLE,
               "RGBA32F 1x resolve render pass rejected");
    }

    Image img;
    if (!create_image_format(ctx, &img, W, H, fmt,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT))
        return false;

    VkAttachmentDescription att{};
    att.format = fmt;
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
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));

    VkFramebuffer fb = VK_NULL_HANDLE;
    {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &img.view;
        fbi.width = W;
        fbi.height = H;
        fbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
    }

    // Constant-output fragment shader: both backends must store identical raw
    // float bits for every covered pixel.
    auto make_pipe = [&](VkRenderPass rp_use, bool dynamic,
                         VkFormat dyn_fmt,
                         VkSampleCountFlagBits samples,
                         VkColorComponentFlags mask, bool blend,
                         VkPipeline* out, bool expect_reject) -> bool {
        *out = VK_NULL_HANDLE;
        VkShaderModule vs = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
        VkShaderModule fs = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/rop_style.frag.spv");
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
        VkViewport vp{0.0f, 0.0f, static_cast<float>(W),
                      static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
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
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = blend ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = mask;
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
        VkPipelineRenderingCreateInfo rendering{};
        if (dynamic) {
            rendering.sType =
                VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachmentFormats = &dyn_fmt;
            ci.pNext = &rendering;
            ci.renderPass = VK_NULL_HANDLE;
        } else {
            ci.renderPass = rp_use;
        }
        VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &ci, nullptr, out);
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (r != VK_SUCCESS) {
            if (expect_reject) return false;
            std::fprintf(stderr, "rgba32f pipeline create -> %d\n",
                         static_cast<int>(r));
            ++g_failures;
            return false;
        }
        if (expect_reject) {
            std::fprintf(stderr, "rgba32f pipeline unexpectedly accepted\n");
            ++g_failures;
            vkDestroyPipeline(ctx.device, *out, nullptr);
            *out = VK_NULL_HANDLE;
            return false;
        }
        return true;
    };

    {
        VkPipeline blend_pipe = VK_NULL_HANDLE;
        EXPECT(make_pipe(rp, false, fmt, VK_SAMPLE_COUNT_1_BIT,
                         VK_COLOR_COMPONENT_R_BIT |
                             VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT |
                             VK_COLOR_COMPONENT_A_BIT,
                         true, &blend_pipe, false) &&
                   blend_pipe != VK_NULL_HANDLE,
               "RGBA32F blend pipeline accepted (mandatory BLEND feature)");
        if (blend_pipe) vkDestroyPipeline(ctx.device, blend_pipe, nullptr);
        VkPipeline dyn4 = VK_NULL_HANDLE;
        EXPECT(make_pipe(VK_NULL_HANDLE, true, fmt,
                         VK_SAMPLE_COUNT_4_BIT,
                         VK_COLOR_COMPONENT_R_BIT, false, &dyn4, false) &&
                   dyn4 != VK_NULL_HANDLE,
               "RGBA32F dynamic 4x MSAA pipeline accepted");
        if (dyn4) vkDestroyPipeline(ctx.device, dyn4, nullptr);
        VkPipeline dyn8 = VK_NULL_HANDLE;
        EXPECT(make_pipe(VK_NULL_HANDLE, true, fmt,
                         VK_SAMPLE_COUNT_8_BIT,
                         VK_COLOR_COMPONENT_R_BIT, false, &dyn8, false) &&
                   dyn8 != VK_NULL_HANDLE,
               "RGBA32F dynamic 8x MSAA pipeline accepted");
        if (dyn8) vkDestroyPipeline(ctx.device, dyn8, nullptr);
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipeline mask_pipe = VK_NULL_HANDLE;
    VkPipeline dyn_pipe = VK_NULL_HANDLE;
    if (!make_pipe(rp, false, fmt, VK_SAMPLE_COUNT_1_BIT,
                   VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT |
                       VK_COLOR_COMPONENT_A_BIT,
                   false, &pipe, false))
        return false;
    if (!make_pipe(rp, false, fmt, VK_SAMPLE_COUNT_1_BIT,
                   VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT,
                   false, &mask_pipe, false))
        return false;
    if (!make_pipe(VK_NULL_HANDLE, true, fmt, VK_SAMPLE_COUNT_1_BIT,
                   VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT |
                       VK_COLOR_COMPONENT_A_BIT,
                   false, &dyn_pipe, false))
        return false;

    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VkBuffer vbuf = make_buffer(ctx, sizeof(kVertices),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vmem);
    if (!vbuf) return false;
    {
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vmem, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, kVertices, sizeof(kVertices));
        vkUnmapMemory(ctx.device, vmem);
    }
    const VkDeviceSize readback_bytes =
        static_cast<VkDeviceSize>(W) * H * 16;
    VkDeviceMemory rmem = VK_NULL_HANDLE;
    VkBuffer rbuf = make_buffer(ctx, readback_bytes,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rmem);
    if (!rbuf) return false;
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {W, H, 1};
    auto readback = [&](std::vector<float>& pixels) -> bool {
        pixels.resize(static_cast<size_t>(W) * H * 4);
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
            VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        std::memcpy(pixels.data(), mapped, pixels.size() * sizeof(float));
        vkUnmapMemory(ctx.device, rmem);
        return true;
    };
    const float src_rgba[4] = {0.75f, 0.25f, 0.5f, 0.5f};

    // ---- 1: render-pass CLEAR + replace draw + copy readback ------------
    {
        const float clear_rgba[4] = {-1.25f, 0.125f, 2.5f, 0.5f};
        VkClearValue clear{};
        std::memcpy(clear.color.float32, clear_rgba, sizeof(clear_rgba));
        if (!run_commands(ctx)) return false;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &voff);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbuf, 1,
                               &region);
        if (!submit(ctx)) return false;
        std::vector<float> px;
        if (!readback(px)) return false;
        EXPECT(same4(&px[0], clear_rgba),
               "RGBA32F render-pass clear preserves raw float bits");
        const size_t center = (static_cast<size_t>(H / 2) * W + W / 2) * 4;
        EXPECT(same4(&px[center], src_rgba),
               "RGBA32F fragment shader output stores raw float bits");
        size_t src_count = 0;
        for (uint32_t i = 0; i < W * H; ++i)
            if (same4(&px[static_cast<size_t>(i) * 4], src_rgba))
                ++src_count;
        EXPECT(src_count > 0 && src_count < static_cast<size_t>(W) * H,
               "RGBA32F draw covers a bounded subset of the target");
        write_dump("renderpass.bin", px.data(), px.size() * sizeof(float));
    }

    // ---- 2: per-component write mask keeps unselected destination words --
    {
        const float clear_rgba[4] = {-3.5f, 4.25f, -0.75f, 2.0f};
        const float expect_rgba[4] = {src_rgba[0], clear_rgba[1],
                                       src_rgba[2], clear_rgba[3]};
        VkClearValue clear{};
        std::memcpy(clear.color.float32, clear_rgba, sizeof(clear_rgba));
        if (!run_commands(ctx)) return false;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &voff);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, mask_pipe);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbuf, 1,
                               &region);
        if (!submit(ctx)) return false;
        std::vector<float> px;
        if (!readback(px)) return false;
        EXPECT(same4(&px[0], clear_rgba),
               "RGBA32F masked draw leaves untouched pixels intact");
        const size_t center = (static_cast<size_t>(H / 2) * W + W / 2) * 4;
        EXPECT(same4(&px[center], expect_rgba),
               "RGBA32F R|B write mask preserves G/A destination bits");
        write_dump("mask.bin", px.data(), px.size() * sizeof(float));
    }

    // ---- 3: dynamic rendering CLEAR + draw -------------------------------
    {
        const float clear_rgba[4] = {9.5f, -6.25f, 0.0625f, 1.5f};
        VkClearValue clear{};
        std::memcpy(clear.color.float32, clear_rgba, sizeof(clear_rgba));
        if (!run_commands(ctx)) return false;
        dynamic_begin(ctx, img, clear);
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &voff);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                               rbuf, 1, &region);
        if (!submit(ctx)) return false;
        std::vector<float> px;
        if (!readback(px)) return false;
        EXPECT(same4(&px[0], clear_rgba),
               "RGBA32F dynamic-rendering clear preserves raw float bits");
        const size_t center = (static_cast<size_t>(H / 2) * W + W / 2) * 4;
        EXPECT(same4(&px[center], src_rgba),
               "RGBA32F dynamic-rendering draw stores raw float bits");
        write_dump("dynamic_clear.bin", px.data(), px.size() * sizeof(float));
    }

    // ---- 4: vkCmdClearColorImage + dynamic rendering LOAD ----------------
    {
        const float clear_rgba[4] = {1.5f, -2.25f, 0.125f, 0.5f};
        VkClearColorValue cc{};
        std::memcpy(cc.float32, clear_rgba, sizeof(clear_rgba));
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!run_commands(ctx)) return false;
        vkCmdClearColorImage(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &cc,
                             1, &range);
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = img.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vbuf, &voff);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                               rbuf, 1, &region);
        if (!submit(ctx)) return false;
        std::vector<float> px;
        if (!readback(px)) return false;
        EXPECT(same4(&px[0], clear_rgba),
               "RGBA32F vkCmdClearColorImage preserves raw float bits");
        const size_t center = (static_cast<size_t>(H / 2) * W + W / 2) * 4;
        EXPECT(same4(&px[center], src_rgba),
               "RGBA32F dynamic-rendering LOAD keeps unmodified pixels");
        write_dump("dynamic_load.bin", px.data(), px.size() * sizeof(float));
    }

    vkDestroyBuffer(ctx.device, rbuf, nullptr);
    vkFreeMemory(ctx.device, rmem, nullptr);
    vkDestroyBuffer(ctx.device, vbuf, nullptr);
    vkFreeMemory(ctx.device, vmem, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    vkDestroyPipeline(ctx.device, mask_pipe, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    return ok;
}

// Extended Vulkan 1.1 mandatory colour formats on the RTL ROP path.
// Exercises render-pass clear + full-screen draw, legacy and extended blend
// factors, logic ops, integer/float replace and write masks for the newly
// covered ROP v2 format codes. The driver runs this on RefBackend and the RTL
// SimBackend and compares every attachment dump byte-for-byte.
bool test_extended_rop_formats(GfxContext& ctx, const char* outdir) {
    const uint32_t W = kW, H = kH;
    const std::string prefix = outdir ? std::string(outdir) : std::string();
    bool ok = true;
    auto write_dump = [&](const std::string& name, const void* data,
                          size_t bytes) {
        if (prefix.empty()) return;
        std::ofstream f(prefix + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data),
                static_cast<std::streamsize>(bytes));
    };
    auto bpp_of = [](VkFormat f) -> uint32_t {
        switch (f) {
            case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_UINT:
            case VK_FORMAT_R8_SINT:
                return 1;
            case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R5G6B5_UNORM_PACK16:
            case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
            case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16_SFLOAT:
                return 2;
            case VK_FORMAT_R16G16B16A16_UNORM:
            case VK_FORMAT_R16G16B16A16_SFLOAT:
            case VK_FORMAT_R16G16B16A16_UINT:
            case VK_FORMAT_R16G16B16A16_SINT:
            case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32_SFLOAT:
                return 8;
            case VK_FORMAT_R32G32B32A32_SFLOAT:
            case VK_FORMAT_R32G32B32A32_UINT:
            case VK_FORMAT_R32G32B32A32_SINT:
                return 16;
            default:
                return 4;
        }
    };

    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                              "/vk11_fmt_cover.vert.spv");
    VkShaderModule fs_blend =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                              "/vk11_fmt_blend.frag.spv");
    VkShaderModule fs_u =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                              "/vk11_fmt_int_u.frag.spv");
    VkShaderModule fs_i =
        make_module(ctx, std::string(AURORA_SPV_DIR) +
                              "/vk11_fmt_int_i.frag.spv");
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    if (!vs || !fs_blend || !fs_u || !fs_i) return false;

    struct ExtCase {
        const char* name;
        VkFormat fmt;
        VkShaderModule fs;
        VkColorComponentFlags mask;
        bool blend;
        VkBlendFactor sf, df;
        VkBlendOp cop;
        bool logic;
        VkLogicOp lop;
        bool is_int, is_sint;
        bool alpha_separate = false;
        VkBlendFactor saf = VK_BLEND_FACTOR_ZERO;
        VkBlendFactor daf = VK_BLEND_FACTOR_ZERO;
        VkBlendOp aop = VK_BLEND_OP_ADD;
    };
    const ExtCase cases[] = {
        {"r8_unorm_blend", VK_FORMAT_R8_UNORM, fs_blend, 0xF,
         true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"r8g8_unorm_extblend", VK_FORMAT_R8G8_UNORM, fs_blend, 0x3,
         true, VK_BLEND_FACTOR_SRC_COLOR,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"r5g6b5_unorm_blend", VK_FORMAT_R5G6B5_UNORM_PACK16, fs_blend, 0x7,
         true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"a1r5g5b5_unorm_logic", VK_FORMAT_A1R5G5B5_UNORM_PACK16, fs_blend,
         0xF, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
         VK_BLEND_OP_ADD, true, VK_LOGIC_OP_XOR, false, false},
        {"rgba8_uint_logic", VK_FORMAT_R8G8B8A8_UINT, fs_u, 0x5, false,
         VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, true,
         VK_LOGIC_OP_XOR, true, false},
        {"a2b10g10r10_uint_logic", VK_FORMAT_A2B10G10R10_UINT_PACK32, fs_u,
         0xF, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
         VK_BLEND_OP_ADD, true, VK_LOGIC_OP_AND, true, false},
        {"r16g16_sint_mask", VK_FORMAT_R16G16_SINT, fs_i, 0x1, false,
         VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, true, true},
        {"rgba16_sfloat_replace", VK_FORMAT_R16G16B16A16_SFLOAT, fs_blend,
         0xF, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
         VK_BLEND_OP_ADD, false, VK_LOGIC_OP_COPY, false, false},
        {"r16g16_sfloat_replace", VK_FORMAT_R16G16_SFLOAT, fs_blend, 0x3,
         false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
         false, VK_LOGIC_OP_COPY, false, false},
        {"r32g32_uint_mask", VK_FORMAT_R32G32_UINT, fs_u, 0x2, false,
         VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, true, false},
        {"rgba32_uint_mask", VK_FORMAT_R32G32B32A32_UINT, fs_u, 0x5, false,
         VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, true, false},
        {"rgba16_sfloat_blend", VK_FORMAT_R16G16B16A16_SFLOAT, fs_blend, 0xF,
         true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"rgba16_sfloat_generic_extblend",
         VK_FORMAT_R16G16B16A16_SFLOAT, fs_blend, 0xF, true,
         VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
         VK_BLEND_OP_ADD, false, VK_LOGIC_OP_COPY, false, false, true,
         VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD},
        {"r32_sfloat_src_alpha_blend", VK_FORMAT_R32_SFLOAT, fs_blend, 0x1,
         true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"r16g16_sfloat_subtract", VK_FORMAT_R16G16_SFLOAT, fs_blend, 0x3,
         true, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
         VK_BLEND_OP_SUBTRACT, false, VK_LOGIC_OP_COPY, false, false},
        {"r16_sfloat_src_alpha_blend", VK_FORMAT_R16_SFLOAT, fs_blend, 0x1,
         true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"rgba32f_src_alpha_blend", VK_FORMAT_R32G32B32A32_SFLOAT, fs_blend,
         0xF, true, VK_BLEND_FACTOR_SRC_ALPHA,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false},
        {"rgba32f_subtract", VK_FORMAT_R32G32B32A32_SFLOAT, fs_blend, 0xF,
         true, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
         VK_BLEND_OP_SUBTRACT, false, VK_LOGIC_OP_COPY, false, false},
        {"rgba32f_generic_srccolor", VK_FORMAT_R32G32B32A32_SFLOAT, fs_blend,
         0xF, true, VK_BLEND_FACTOR_SRC_COLOR,
         VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_OP_ADD, false,
         VK_LOGIC_OP_COPY, false, false, true, VK_BLEND_FACTOR_ONE,
         VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD},
    };
    for (const ExtCase& ec : cases) {
        Image img{};
        if (!create_image_format(ctx, &img, W, H, ec.fmt,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT))
            { ok = false; continue; }
        VkAttachmentDescription att{};
        att.format = ec.fmt;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference ref{0,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &img.view;
        fbi.width = W;
        fbi.height = H;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = ec.fs;
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, static_cast<float>(W), static_cast<float>(H),
                      0, 1};
        VkRect2D sc{{0, 0}, {W, H}};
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
        cba.blendEnable = ec.blend ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = ec.sf;
        cba.dstColorBlendFactor = ec.df;
        cba.colorBlendOp = ec.cop;
        cba.srcAlphaBlendFactor = ec.alpha_separate ? ec.saf : ec.sf;
        cba.dstAlphaBlendFactor = ec.alpha_separate ? ec.daf : ec.df;
        cba.alphaBlendOp = ec.alpha_separate ? ec.aop : ec.cop;
        cba.colorWriteMask = ec.mask;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.logicOpEnable = ec.logic ? VK_TRUE : VK_FALSE;
        cbs.logicOp = ec.lop;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkPipelineLayoutCreateInfo pli2{};
        pli2.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli2, nullptr, &pl));
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vis;
        gp.pInputAssemblyState = &ias;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = pl;
        gp.renderPass = rp;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE,
                                                1, &gp, nullptr, &pipe);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: extended format pipeline %s -> %d\n",
                         ec.name, static_cast<int>(pr));
            ++g_failures;
            ok = false;
        } else {
            if (!run_commands(ctx)) return false;
            VkClearValue clear{};
            if (ec.is_sint) {
                clear.color.int32[0] = -11;
                clear.color.int32[1] = 22;
                clear.color.int32[2] = -33;
                clear.color.int32[3] = 44;
            } else if (ec.is_int) {
                clear.color.uint32[0] = 0x0F0F0F0Fu;
                clear.color.uint32[1] = 0x12345678u;
                clear.color.uint32[2] = 0x9ABCDEF0u;
                clear.color.uint32[3] = 0x00FF00FFu;
            } else {
                clear.color.float32[0] = 0.25f;
                clear.color.float32[1] = 0.5f;
                clear.color.float32[2] = 0.75f;
                clear.color.float32[3] = 1.0f;
            }
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {W, H}};
            rbi.clearValueCount = 1;
            rbi.pClearValues = &clear;
            vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdDraw(ctx.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cb);
            if (!submit(ctx)) return false;
            const uint32_t bpp = bpp_of(ec.fmt);
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                            &mapped) != VK_SUCCESS) {
                ++g_failures;
                ok = false;
            } else {
                std::string name = std::string("ext_") + ec.name + ".bin";
                write_dump(name, mapped,
                           static_cast<size_t>(W) * H * bpp);
                vkUnmapMemory(ctx.device, img.memory);
            }
        }
        if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, img.view, nullptr);
        vkDestroyImage(ctx.device, img.image, nullptr);
        vkFreeMemory(ctx.device, img.memory, nullptr);
    }
    // Mixed-width 1x render-pass MRT cases: 8/16-byte secondary targets and
    // float blend targets on the shared two-line source record.
    {
        struct MrtWideCase {
            const char* name;
            std::vector<VkFormat> fmts;
            std::vector<std::array<float, 4>> clears;
            std::vector<uint32_t> masks;
            std::vector<bool> blend;
            std::vector<VkBlendFactor> sf;
            std::vector<VkBlendFactor> df;
            std::vector<VkBlendOp> cop;
        };
        const MrtWideCase mrt_cases[] = {
            {"ext_mrt_rgba8_rgba32f",
             {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32G32B32A32_SFLOAT},
             {{{0.25f, 0.5f, 0.75f, 1.0f}, {0.25f, 0.5f, 0.75f, 1.0f}}},
             {0xF, 0xF}, {false, true},
             {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_ALPHA},
             {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA},
             {VK_BLEND_OP_ADD, VK_BLEND_OP_ADD}},
            {"ext_mrt_rgba8_rgba16f",
             {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT},
             {{{0.25f, 0.5f, 0.75f, 1.0f}, {0.25f, 0.5f, 0.75f, 1.0f}}},
             {0xF, 0xF}, {false, true},
             {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_ALPHA},
             {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA},
             {VK_BLEND_OP_ADD, VK_BLEND_OP_ADD}},
            {"ext_mrt_rgba8_rgba16_unorm",
             {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_UNORM},
             {{{0.25f, 0.5f, 0.75f, 1.0f}, {0.125f, 0.25f, 0.5f, 0.75f}}},
             {0xF, 0xF}, {false, false},
             {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE},
             {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO},
             {VK_BLEND_OP_ADD, VK_BLEND_OP_ADD}},
            {"ext_mrt_rgba32f_rgba8",
             {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM},
             {{{0.25f, 0.5f, 0.75f, 1.0f}, {0.25f, 0.5f, 0.75f, 1.0f}}},
             {0xF, 0xF}, {false, false},
             {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE},
             {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO},
             {VK_BLEND_OP_ADD, VK_BLEND_OP_ADD}},
            {"ext_mrt_rgba8_rgba32f_rgba16_unorm",
             {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32G32B32A32_SFLOAT,
              VK_FORMAT_R16G16B16A16_UNORM},
             {{{0.25f, 0.5f, 0.75f, 1.0f}, {0.25f, 0.5f, 0.75f, 1.0f},
               {0.125f, 0.25f, 0.5f, 0.75f}}},
             {0xF, 0x5, 0xF}, {false, true, false},
             {VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE},
             {VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO},
             {VK_BLEND_OP_ADD, VK_BLEND_OP_MAX, VK_BLEND_OP_ADD}},
        };
        VkShaderModule fs_mrt = make_module(
            ctx, std::string(AURORA_SPV_DIR) + "/mrt.frag.spv");
        if (!fs_mrt) ok = false;
        for (const MrtWideCase& mc : mrt_cases) {
            if (!fs_mrt) break;
            const uint32_t N = static_cast<uint32_t>(mc.fmts.size());
            Image imgs[3]{};
            bool created = true;
            for (uint32_t i = 0; i < N; ++i) {
                if (!create_image_format(ctx, &imgs[i], W, H, mc.fmts[i],
                                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                         VK_IMAGE_ASPECT_COLOR_BIT)) {
                    created = false;
                    break;
                }
            }
            if (!created) {
                ok = false;
                for (uint32_t i = 0; i < N; ++i) {
                    if (imgs[i].view)
                        vkDestroyImageView(ctx.device, imgs[i].view, nullptr);
                    if (imgs[i].image)
                        vkDestroyImage(ctx.device, imgs[i].image, nullptr);
                    if (imgs[i].memory)
                        vkFreeMemory(ctx.device, imgs[i].memory, nullptr);
                }
                continue;
            }
            VkAttachmentDescription att[3]{};
            VkAttachmentReference ref[3]{};
            VkClearValue clears[3]{};
            VkImageView views[3]{};
            for (uint32_t i = 0; i < N; ++i) {
                att[i].format = mc.fmts[i];
                att[i].samples = VK_SAMPLE_COUNT_1_BIT;
                att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                att[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                ref[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
                for (int c = 0; c < 4; ++c)
                    clears[i].color.float32[c] = mc.clears[i][c];
                views[i] = imgs[i].view;
            }
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = N;
            sub.pColorAttachments = ref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = N;
            rpi.pAttachments = att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            VkResult rp_res = vkCreateRenderPass(ctx.device, &rpi, nullptr,
                                                 &rp);
            VkFramebuffer fb = VK_NULL_HANDLE;
            VkFramebufferCreateInfo fbi{};
            if (rp_res == VK_SUCCESS) {
                fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbi.renderPass = rp;
                fbi.attachmentCount = N;
                fbi.pAttachments = views;
                fbi.width = W;
                fbi.height = H;
                fbi.layers = 1;
                if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) !=
                    VK_SUCCESS) {
                    vkDestroyRenderPass(ctx.device, rp, nullptr);
                    rp = VK_NULL_HANDLE;
                }
            }
            VkPipeline pipe = VK_NULL_HANDLE;
            if (rp && fb) {
                VkPipelineShaderStageCreateInfo stages[2]{};
                stages[0].sType =
                    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
                stages[0].module = vs;
                stages[0].pName = "main";
                stages[1] = stages[0];
                stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                stages[1].module = fs_mrt;
                VkPipelineVertexInputStateCreateInfo vis{};
                vis.sType =
                    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
                VkPipelineInputAssemblyStateCreateInfo ias{};
                ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
                ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkViewport vp{0, 0, static_cast<float>(W),
                              static_cast<float>(H), 0, 1};
                VkRect2D sc{{0, 0}, {W, H}};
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
                VkPipelineColorBlendAttachmentState cba[3]{};
                for (uint32_t i = 0; i < N; ++i) {
                    cba[i].blendEnable = mc.blend[i] ? VK_TRUE : VK_FALSE;
                    cba[i].srcColorBlendFactor = mc.sf[i];
                    cba[i].dstColorBlendFactor = mc.df[i];
                    cba[i].colorBlendOp = mc.cop[i];
                    cba[i].srcAlphaBlendFactor = mc.sf[i];
                    cba[i].dstAlphaBlendFactor = mc.df[i];
                    cba[i].alphaBlendOp = mc.cop[i];
                    cba[i].colorWriteMask = mc.masks[i];
                }
                VkPipelineColorBlendStateCreateInfo cbs{};
                cbs.sType =
                    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                cbs.attachmentCount = N;
                cbs.pAttachments = cba;
                VkGraphicsPipelineCreateInfo gp{};
                gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
                gp.stageCount = 2;
                gp.pStages = stages;
                gp.pVertexInputState = &vis;
                gp.pInputAssemblyState = &ias;
                gp.pViewportState = &vps;
                gp.pRasterizationState = &rs;
                gp.pMultisampleState = &ms;
                gp.pColorBlendState = &cbs;
                gp.layout = layout;
                gp.renderPass = rp;
                VkResult pr = vkCreateGraphicsPipelines(
                    ctx.device, VK_NULL_HANDLE, 1, &gp, nullptr, &pipe);
                if (pr != VK_SUCCESS) {
                    std::fprintf(stderr,
                                 "FAIL: %s pipeline create -> %d\n",
                                 mc.name, static_cast<int>(pr));
                    ++g_failures;
                    ok = false;
                }
            } else {
                std::fprintf(stderr, "FAIL: %s render pass/framebuffer\n",
                             mc.name);
                ++g_failures;
                ok = false;
            }
            if (pipe) {
                if (!run_commands(ctx)) return false;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {W, H}};
                rbi.clearValueCount = N;
                rbi.pClearValues = clears;
                vkCmdBeginRenderPass(ctx.cb, &rbi,
                                     VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe);
                vkCmdDraw(ctx.cb, 3, 1, 0, 0);
                vkCmdEndRenderPass(ctx.cb);
                if (!submit(ctx)) return false;
                for (uint32_t i = 0; i < N; ++i) {
                    void* mapped = nullptr;
                    if (vkMapMemory(ctx.device, imgs[i].memory, 0,
                                    VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
                        ++g_failures;
                        ok = false;
                    } else {
                        const size_t bytes =
                            static_cast<size_t>(W) * H * bpp_of(mc.fmts[i]);
                        write_dump(std::string(mc.name) + "_att" +
                                       std::to_string(i) + ".bin",
                                   mapped, bytes);
                        vkUnmapMemory(ctx.device, imgs[i].memory);
                    }
                }
                vkDestroyPipeline(ctx.device, pipe, nullptr);
            }
            if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
            if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
            for (uint32_t i = 0; i < N; ++i) {
                if (imgs[i].view)
                    vkDestroyImageView(ctx.device, imgs[i].view, nullptr);
                if (imgs[i].image)
                    vkDestroyImage(ctx.device, imgs[i].image, nullptr);
                if (imgs[i].memory)
                    vkFreeMemory(ctx.device, imgs[i].memory, nullptr);
            }
        }
        vkDestroyShaderModule(ctx.device, fs_mrt, nullptr);
    }

    // 8x MSAA RGBA32F attachment: two 64-byte lines per pixel; exercises the
    // generic extended write path on both backends.
    {
        Image msaa{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        ii.extent = {W, H, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_8_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &msaa.image) !=
            VK_SUCCESS) {
            EXPECT(false, "8x RGBA32F optimal image create");
            ok = false;
        } else {
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, msaa.image, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr,
                                      &msaa.memory));
            VK_CHECK(vkBindImageMemory(ctx.device, msaa.image, msaa.memory,
                                       0));
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = msaa.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = ii.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr,
                                       &msaa.view));
            VkAttachmentDescription att{};
            att.format = ii.format;
            att.samples = VK_SAMPLE_COUNT_8_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkAttachmentReference ref{0,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &msaa.view;
            fbi.width = W;
            fbi.height = H;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vs;
            stages[0].pName = "main";
            stages[1] = stages[0];
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs_blend;
            VkPipelineVertexInputStateCreateInfo vis{};
            vis.sType =
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            VkPipelineInputAssemblyStateCreateInfo ias{};
            ias.sType =
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, static_cast<float>(W),
                          static_cast<float>(H), 0, 1};
            VkRect2D sc{{0, 0}, {W, H}};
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
            ms.rasterizationSamples = VK_SAMPLE_COUNT_8_BIT;
            ms.sampleShadingEnable = VK_FALSE;
            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cbs{};
            cbs.sType =
                VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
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
            gp.pColorBlendState = &cbs;
            gp.layout = layout;
            gp.renderPass = rp;
            VkPipeline pipe = VK_NULL_HANDLE;
            if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp,
                                          nullptr, &pipe) != VK_SUCCESS) {
                EXPECT(false, "8x RGBA32F pipeline create");
                ok = false;
            } else {
                if (!run_commands(ctx)) return false;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {W, H}};
                VkClearValue clear{};
                clear.color.float32[0] = 1.0f;
                clear.color.float32[1] = 2.0f;
                clear.color.float32[2] = 3.0f;
                clear.color.float32[3] = 4.0f;
                rbi.clearValueCount = 1;
                rbi.pClearValues = &clear;
                vkCmdBeginRenderPass(ctx.cb, &rbi,
                                     VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe);
                vkCmdDraw(ctx.cb, 3, 1, 0, 0);
                vkCmdEndRenderPass(ctx.cb);
                if (!submit(ctx)) {
                    ok = false;
                } else {
                    void* mapped = nullptr;
                    if (vkMapMemory(ctx.device, msaa.memory, 0, VK_WHOLE_SIZE,
                                    0, &mapped) != VK_SUCCESS) {
                        ++g_failures;
                        ok = false;
                    } else {
                        write_dump("ext_rgba32f_8x.bin", mapped,
                                   static_cast<size_t>(W) * H * 8 * 16);
                        vkUnmapMemory(ctx.device, msaa.memory);
                    }
                }
            }
            if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
            vkDestroyFramebuffer(ctx.device, fb, nullptr);
            vkDestroyRenderPass(ctx.device, rp, nullptr);
            vkDestroyImageView(ctx.device, msaa.view, nullptr);
            vkDestroyImage(ctx.device, msaa.image, nullptr);
            vkFreeMemory(ctx.device, msaa.memory, nullptr);
        }
    }
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs_blend, nullptr);
    vkDestroyShaderModule(ctx.device, fs_u, nullptr);
    vkDestroyShaderModule(ctx.device, fs_i, nullptr);
    return ok;
}

bool test_unsupported(GfxContext& ctx, VkRenderPass rp) {
    // Optimal tiling.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "optimal tiling accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }
    // Unsupported format.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8_SRGB;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "unsupported image format rejected");
    }
    // 2x samples are outside the fixed 1x/4x subset.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_2_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "2x multisampled image rejected (only fixed-pattern 4x)");
    }
    // G6.9: two colour attachments (no depth reference) are now a valid
    // render pass. Five are outside the bounded subset (covered by test_mrt).
    {
        VkAttachmentDescription att[2]{};
        for (auto& a : att) {
            a.format = VK_FORMAT_R8G8B8A8_UNORM;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference ref[2] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                        {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 2;
        sub.pColorAttachments = ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass out = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &out) ==
                   VK_SUCCESS,
               "two colour attachments accepted (G6.9 MRT)");
        if (out) vkDestroyRenderPass(ctx.device, out, nullptr);
    }
    // G6.8: D24_UNORM_S8_UINT and D32_SFLOAT_S8_UINT are ROP v2 depth/
    // stencil attachments; D16_UNORM is a host-backed 1x depth attachment.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_D24_UNORM_S8_UINT;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "D24_UNORM_S8_UINT depth/stencil image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.format = VK_FORMAT_D16_UNORM;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "D16_UNORM 1x depth image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        // D16 depth is bounded to 1x; combined depth+sampled usage is legal
        // because the format advertises SAMPLED_IMAGE_BIT, while combining
        // depth attachment with STORAGE still rejects loudly.
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) != VK_SUCCESS,
               "D16_UNORM MSAA depth image rejected");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) == VK_SUCCESS,
               "D16_UNORM combined depth+sampled usage accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) != VK_SUCCESS,
               "D16_UNORM combined depth+storage usage rejected");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }
    // A depth format with colour-attachment usage is rejected.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_D32_SFLOAT;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "D32_SFLOAT with COLOR_ATTACHMENT usage rejected");
    }
    // A colour image with DEPTH_STENCIL_ATTACHMENT usage is rejected.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "RGBA8 with DEPTH_STENCIL_ATTACHMENT usage rejected");
    }
    // Vulkan allows depth test/write state when the render pass has no depth
    // attachment; those tests are skipped at draw time rather than rejecting
    // pipeline creation.
    {
        VkPipeline p = VK_NULL_HANDLE;
        create_depth_pipeline(ctx, rp, &p, true, true, VK_COMPARE_OP_LESS);
        EXPECT(p != VK_NULL_HANDLE,
               "depth test without a depth attachment accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Stencil state on a depth-only attachment is accepted and ignored by
    // the fragment operations; depth bounds are supported (G6.3b), while an
    // out-of-range bound must fail loudly.
    {
        VkRenderPass depth_rp = VK_NULL_HANDLE;
        if (!create_depth_render_pass(ctx, &depth_rp)) return false;
        VkPipeline p = VK_NULL_HANDLE;
        create_depth_pipeline(ctx, depth_rp, &p, true, true,
                              VK_COMPARE_OP_LESS, true, false);
        EXPECT(p != VK_NULL_HANDLE,
               "stencil testing on depth-only attachment accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        create_depth_pipeline(ctx, depth_rp, &p, true, true,
                              VK_COMPARE_OP_LESS, false, true,
                              {{0, 0}, {kW, kH}}, 0.25f, 0.75f);
        EXPECT(p != VK_NULL_HANDLE, "depth bounds pipeline accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
        create_depth_pipeline(ctx, depth_rp, &p, true, true,
                              VK_COMPARE_OP_LESS, false, true,
                              {{0, 0}, {kW, kH}}, 0.9f, 0.1f);
        EXPECT(p == VK_NULL_HANDLE, "inverted depth bounds rejected");
        vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
    }
    // Geometry shader stage in a graphics pipeline.
    {
        VkShaderModule vs =
            make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
        VkShaderModule fs =
            make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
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
        stages[1].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.layout = layout;
        ci.renderPass = rp;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                         nullptr, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "geometry stage rejected");
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    }
    // Image->buffer copy with a region outside the image.
    {
        Image img;
        if (!create_image(ctx, &img, kW, kH)) return false;
        VkDeviceMemory rb_mem = VK_NULL_HANDLE;
        VkBuffer rb = make_buffer(ctx, 64 * 64 * 4,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW + 4, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                               &region);
        // The ICD logs and drops the invalid region; submit must still succeed
        // (it is recording-time validation, not a device fault).
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        vkDestroyBuffer(ctx.device, rb, nullptr);
        vkFreeMemory(ctx.device, rb_mem, nullptr);
        vkDestroyImageView(ctx.device, img.view, nullptr);
        vkDestroyImage(ctx.device, img.image, nullptr);
        vkFreeMemory(ctx.device, img.memory, nullptr);
    }
    return true;
}

}  // namespace


// G6.9: up to four colour attachments on the 1x path. The RTL driver runs
// this mode on RefBackend and SimBackend and requires every dumped attachment
// to match byte for byte. `AURORA_VK_MRT_OUT` selects the dump directory.
bool test_mrt(GfxContext& ctx, const char* outdir) {
    const uint32_t W = 32, H = 32;
    bool ok = true;
    std::string out_prefix = outdir ? std::string(outdir) : std::string();
    auto write_out = [&](const std::string& name, const void* data,
                         size_t bytes) {
        if (out_prefix.empty()) return;
        std::ofstream f(out_prefix + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data),
                static_cast<std::streamsize>(bytes));
    };
    auto u8 = [](float v) {
        if (!(v > 0.0f)) return uint8_t(0);
        if (v >= 1.0f) return uint8_t(255);
        return static_cast<uint8_t>(std::lround(v * 255.0f));
    };
    auto map_img = [&](Image& img) -> uint8_t* {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return nullptr;
        return static_cast<uint8_t*>(p);
    };
    auto unmap_img = [&](Image& img) {
        vkUnmapMemory(ctx.device, img.memory);
    };

    const VkFormat formats[4] = {
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UNORM,
    };
    const float clears[4][4] = {
        {0.50f, 0.25f, 0.125f, 1.0f},
        {0.10f, 0.20f, 0.30f, 0.80f},
        {0.20f, 0.40f, 0.60f, 0.80f},  // LOAD: pre-filled before the pass
        {0.0f, 0.0f, 0.0f, 0.0f},      // DONT_CARE: initialized to zero
    };
    const VkAttachmentLoadOp load_ops[4] = {
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_DONT_CARE};

    Image colors[4];
    Image depth;
    for (int i = 0; i < 4; ++i) {
        ok = create_image_format(ctx, &colors[i], W, H, formats[i],
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT) && ok;
    }
    ok = create_image_format(ctx, &depth, W, H, VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT) && ok;
    if (!ok) return false;
    // Attachment 2 uses loadOp LOAD: seed its raw RGBA8 bytes directly so the
    // preserved value is independent of the clear/format conversion path.
    const uint8_t prefill[4] = {0x33, 0x66, 0x99, 0xCC};
    {
        uint8_t* p = map_img(colors[2]);
        if (!p) return false;
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x)
                std::memcpy(p + (static_cast<size_t>(y) * W + x) * 4,
                            prefill, 4);
        unmap_img(colors[2]);
    }

    VkAttachmentDescription att[5]{};
    for (int i = 0; i < 4; ++i) {
        att[i].format = formats[i];
        att[i].samples = VK_SAMPLE_COUNT_1_BIT;
        att[i].loadOp = load_ops[i];
        att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    att[4].format = VK_FORMAT_D32_SFLOAT;
    att[4].samples = VK_SAMPLE_COUNT_1_BIT;
    att[4].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[4].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[4].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[4].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[4].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[4].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference cref[4]{};
    for (int i = 0; i < 4; ++i)
        cref[i] = {static_cast<uint32_t>(i),
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{4,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 4;
    sub.pColorAttachments = cref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 5;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    ok = vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) == VK_SUCCESS && ok;

    VkImageView views[5] = {colors[0].view, colors[1].view, colors[2].view,
                            colors[3].view, depth.view};
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 5;
    fbi.pAttachments = views;
    fbi.width = W;
    fbi.height = H;
    fbi.layers = 1;
    ok = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) == VK_SUCCESS && ok;

    VkShaderModule vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/mrt.frag.spv");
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
    VkVertexInputBindingDescription bind{0, sizeof(Vertex),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2]{};
    vattrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex, pos))};
    vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                 static_cast<uint32_t>(offsetof(Vertex, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0, 1};
    VkRect2D sc{{0, 0}, {W, H}};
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba[4]{};
    cba[0].blendEnable = VK_FALSE;
    cba[0].colorWriteMask = 0xF;
    // Generic factor/op matrix on the RGB10A2 secondary target.
    cba[1].blendEnable = VK_TRUE;
    cba[1].srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    cba[1].dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba[1].colorBlendOp = VK_BLEND_OP_ADD;
    cba[1].srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    cba[1].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba[1].alphaBlendOp = VK_BLEND_OP_ADD;
    cba[1].colorWriteMask = 0x7;  // RGB only: alpha keeps the destination
    // Generic factor/op matrix on the sRGB secondary target.
    cba[2].blendEnable = VK_TRUE;
    cba[2].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
    cba[2].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    cba[2].colorBlendOp = VK_BLEND_OP_SUBTRACT;
    cba[2].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    cba[2].dstAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
    cba[2].alphaBlendOp = VK_BLEND_OP_MIN;
    cba[2].colorWriteMask = 0xF;
    cba[3].blendEnable = VK_FALSE;
    cba[3].colorWriteMask = 0x5;  // R and B only
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 4;
    cbs.pAttachments = cba;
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
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gp, nullptr, &pipe);
    EXPECT(pr == VK_SUCCESS, "MRT graphics pipeline created");
    ok = pr == VK_SUCCESS && ok;

    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    if (vb) {
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &vb_map));
        std::memcpy(vb_map, kVertices, sizeof(kVertices));
        vkUnmapMemory(ctx.device, vb_mem);
    }

    if (!run_commands(ctx)) return false;
    VkClearValue cvals[5]{};
    for (int i = 0; i < 4; ++i)
        for (int c = 0; c < 4; ++c) cvals[i].color.float32[c] = clears[i][c];
    cvals[4].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {W, H}};
    rbi.clearValueCount = 5;
    rbi.pClearValues = cvals;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // ---- host self-checks on covered / uncovered pixels -------------------
    const uint32_t cx = W / 2, cy = H / 2;   // inside the triangle
    const uint32_t ox = 1, oy = 1;           // outside
    uint8_t* c0 = map_img(colors[0]);
    uint8_t* c1 = map_img(colors[1]);
    uint8_t* c2 = map_img(colors[2]);
    uint8_t* c3 = map_img(colors[3]);
    if (!c0 || !c1 || !c2 || !c3) {
        ok = false;
    } else {
        const size_t i = (static_cast<size_t>(cy) * W + cx) * 4;
        const size_t o = (static_cast<size_t>(oy) * W + ox) * 4;
        // Attachment 0: no blend, full mask -> the shader's constant colour.
        EXPECT(c0[i + 0] == u8(0.25f) && c0[i + 1] == u8(0.50f) &&
                   c0[i + 2] == u8(0.75f) && c0[i + 3] == 255,
               "MRT attachment 0 centre equals the constant output");
        // Uncovered pixels keep each attachment's load/clear behaviour.
        EXPECT(c0[o + 0] == u8(clears[0][0]) &&
                   c0[o + 1] == u8(clears[0][1]) &&
                   c0[o + 2] == u8(clears[0][2]) &&
                   c0[o + 3] == u8(clears[0][3]),
               "MRT attachment 0 keeps its clear value outside the triangle");
        EXPECT(c2[o + 0] == prefill[0] && c2[o + 1] == prefill[1] &&
                   c2[o + 2] == prefill[2] && c2[o + 3] == prefill[3],
               "MRT attachment 2 LOAD preserves the pre-fill outside the "
               "triangle");
        // Attachment 3: R|B write mask, no blend. G and A keep the zero
        // destination; R/B come from the varying shader output.
        EXPECT(c3[i + 1] == 0 && c3[i + 3] == 0 && c3[i + 0] != 0 &&
                   c3[i + 2] != 0,
               "MRT attachment 3 honours the per-target R|B write mask");
        EXPECT(std::memcmp(c1 + i, c0 + i, 4) != 0,
               "MRT attachment 1 differs from attachment 0");
        EXPECT(std::memcmp(c2 + i, c0 + i, 4) != 0,
               "MRT attachment 2 differs from attachment 0");
        write_out("mrt_att0.bin", c0, static_cast<size_t>(W) * H * 4);
        write_out("mrt_att1.bin", c1, static_cast<size_t>(W) * H * 4);
        write_out("mrt_att2.bin", c2, static_cast<size_t>(W) * H * 4);
        write_out("mrt_att3.bin", c3, static_cast<size_t>(W) * H * 4);
        unmap_img(colors[0]);
        unmap_img(colors[1]);
        unmap_img(colors[2]);
        unmap_img(colors[3]);
    }

    // ---- negative cases ---------------------------------------------------
    {
        // Five colour attachments are outside the bounded subset.
        VkAttachmentDescription a5[5]{};
        VkAttachmentReference r5[5]{};
        for (int i = 0; i < 5; ++i) {
            a5[i].format = VK_FORMAT_R8G8B8A8_UNORM;
            a5[i].samples = VK_SAMPLE_COUNT_1_BIT;
            a5[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a5[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a5[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a5[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a5[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            a5[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            r5[i] = {static_cast<uint32_t>(i),
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        }
        VkSubpassDescription s5{};
        s5.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        s5.colorAttachmentCount = 5;
        s5.pColorAttachments = r5;
        VkRenderPassCreateInfo r5i{};
        r5i.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        r5i.attachmentCount = 5;
        r5i.pAttachments = a5;
        r5i.subpassCount = 1;
        r5i.pSubpasses = &s5;
        VkRenderPass out = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &r5i, nullptr, &out) !=
                   VK_SUCCESS,
               "five colour attachments are rejected");
        // A framebuffer whose view format differs from the render pass.
        VkFramebuffer badfb = VK_NULL_HANDLE;
        VkImageView badviews[5] = {colors[0].view, colors[0].view,
                                   colors[2].view, colors[3].view,
                                   depth.view};
        VkFramebufferCreateInfo bfi = fbi;
        bfi.pAttachments = badviews;
        EXPECT(vkCreateFramebuffer(ctx.device, &bfi, nullptr, &badfb) !=
                   VK_SUCCESS,
               "MRT framebuffer rejects a mismatched colour view format");
        // A framebuffer with one colour attachment missing.
        VkFramebufferCreateInfo mfi = fbi;
        mfi.attachmentCount = 4;
        EXPECT(vkCreateFramebuffer(ctx.device, &mfi, nullptr, &badfb) !=
                   VK_SUCCESS,
               "MRT framebuffer rejects a missing colour attachment");
    }
    // G6.12/G6.5c: MRT + 4x MSAA supports mixed RGBA8/RGB10A2/sRGB8_ALPHA8
    // targets (RGBA16 is attachment 0 only); a secondary RGBA16 target stays
    // rejected loudly at render-pass creation. The full differential is
    // covered by test_mrt_msaa and test_msaa_breadth.
    {
        VkAttachmentDescription att[2]{};
        for (int i = 0; i < 2; ++i) {
            att[i].format = i == 0 ? VK_FORMAT_R8G8B8A8_UNORM
                                   : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            att[i].samples = VK_SAMPLE_COUNT_4_BIT;
            att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference mr[2] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
        VkSubpassDescription msd{};
        msd.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        msd.colorAttachmentCount = 2;
        msd.pColorAttachments = mr;
        VkRenderPassCreateInfo mri{};
        mri.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        mri.attachmentCount = 2;
        mri.pAttachments = att;
        mri.subpassCount = 1;
        mri.pSubpasses = &msd;
        VkRenderPass mrp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &mri, nullptr, &mrp) ==
                   VK_SUCCESS,
               "MRT 4x MSAA with a mixed RGB10A2 target is accepted");
        if (mrp) vkDestroyRenderPass(ctx.device, mrp, nullptr);
        att[1].format = VK_FORMAT_R16G16B16A16_UNORM;
        mrp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &mri, nullptr, &mrp) !=
                   VK_SUCCESS,
               "MRT 4x MSAA with an RGBA16 secondary target is rejected");
        if (mrp) vkDestroyRenderPass(ctx.device, mrp, nullptr);
    }

    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
    if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
    for (int i = 0; i < 4; ++i) {
        if (colors[i].view) vkDestroyImageView(ctx.device, colors[i].view, nullptr);
        if (colors[i].image) vkDestroyImage(ctx.device, colors[i].image, nullptr);
        if (colors[i].memory) vkFreeMemory(ctx.device, colors[i].memory, nullptr);
    }
    if (depth.view) vkDestroyImageView(ctx.device, depth.view, nullptr);
    if (depth.image) vkDestroyImage(ctx.device, depth.image, nullptr);
    if (depth.memory) vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}


// G6.9 dynamic-rendering MRT increment: 1..4 colour attachments and an
// optional shared D32 depth attachment through vkCmdBeginRendering/
// vkCmdEndRendering.  The test renders the same depth-tested near/far pair
// through the render-pass and dynamic-rendering front ends on the active
// backend and requires byte-identical colour and depth attachments.
struct DynMrtSpec {
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE;
    VkClearValue clear{};
    uint8_t prefill = 0x5A;
    bool blend = false;
    VkBlendFactor src_factor = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_factor = VK_BLEND_FACTOR_ZERO;
    VkBlendOp blend_op = VK_BLEND_OP_ADD;
    VkColorComponentFlags mask = 0xF;
};

VkResult create_dynmrt_pipeline(
    GfxContext& ctx, VkRenderPass rp, bool dynamic_rendering,
    const std::vector<VkFormat>& formats, VkSampleCountFlagBits samples,
    const std::vector<DynMrtSpec>& specs, VkFormat depth_format,
    VkFormat stencil_format, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/mrt_depth.frag.spv");
    if (!vs || !fs) {
        if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult lr = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
    if (lr != VK_SUCCESS) {
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
        return lr;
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
    VkVertexInputBindingDescription bind{0, sizeof(DepthVertex),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(DepthVertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(DepthVertex, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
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
    ms.rasterizationSamples = samples;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba[5]{};
    for (size_t i = 0; i < specs.size() && i < 5; ++i) {
        const DynMrtSpec& sp = specs[i];
        cba[i].blendEnable = sp.blend ? VK_TRUE : VK_FALSE;
        cba[i].srcColorBlendFactor = sp.src_factor;
        cba[i].dstColorBlendFactor = sp.dst_factor;
        cba[i].colorBlendOp = sp.blend_op;
        cba[i].srcAlphaBlendFactor = sp.src_factor;
        cba[i].dstAlphaBlendFactor = sp.dst_factor;
        cba[i].alphaBlendOp = sp.blend_op;
        cba[i].colorWriteMask = sp.mask;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(specs.size());
    cbs.pAttachments = cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkPipelineRenderingCreateInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    if (dynamic_rendering) {
        ri.colorAttachmentCount = static_cast<uint32_t>(formats.size());
        ri.pColorAttachmentFormats =
            formats.empty() ? nullptr : formats.data();
        ri.depthAttachmentFormat = depth_format;
        ri.stencilAttachmentFormat = stencil_format;
        ci.pNext = &ri;
        ci.renderPass = VK_NULL_HANDLE;
    } else {
        ci.renderPass = rp;
    }
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return r;
}

bool run_dynamic_mrt_case(GfxContext& ctx, const char* outdir,
                          const std::string& tag,
                          const std::vector<DynMrtSpec>& specs,
                          VkSampleCountFlagBits samples) {
    const uint32_t W = kW, H = kH;
    const uint32_t N = static_cast<uint32_t>(specs.size());
    const uint32_t sample_count = samples == VK_SAMPLE_COUNT_4_BIT ? 4u
                                : samples == VK_SAMPLE_COUNT_8_BIT ? 8u
                                                                   : 1u;
    bool ok = true;
    Image dyn_colors[4], rp_colors[4], dyn_depth, rp_depth;
    for (uint32_t i = 0; i < N; ++i) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ok = create_image_format(ctx, &dyn_colors[i], W, H, specs[i].format,
                                 usage, VK_IMAGE_ASPECT_COLOR_BIT, samples) &&
             ok;
        ok = create_image_format(ctx, &rp_colors[i], W, H, specs[i].format,
                                 usage, VK_IMAGE_ASPECT_COLOR_BIT, samples) &&
             ok;
    }
    ok = create_image_format(ctx, &dyn_depth, W, H, VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT, samples) &&
         ok;
    ok = create_image_format(ctx, &rp_depth, W, H, VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT, samples) &&
         ok;
    if (!ok) return false;

    auto fill_image = [&](Image& img, uint8_t pattern, bool zero) {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        std::memset(p, zero ? 0 : pattern,
                    static_cast<size_t>(W) * H *
                        (test_format_bpp(VK_FORMAT_R32_SFLOAT) *
                         sample_count));
        vkUnmapMemory(ctx.device, img.memory);
        return true;
    };
    (void)fill_image;
    auto fill_bytes = [&](Image& img, size_t bytes, uint8_t pattern,
                          bool zero) {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        if (zero) std::memset(p, 0, bytes);
        else std::memset(p, pattern, bytes);
        vkUnmapMemory(ctx.device, img.memory);
        return true;
    };
    for (uint32_t i = 0; i < N; ++i) {
        const size_t bytes = static_cast<size_t>(W) * H *
                             test_format_bpp(specs[i].format) * sample_count;
        const bool zero = specs[i].load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        const uint8_t pattern =
            specs[i].load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ? 0x5Au
                                                           : specs[i].prefill;
        ok = fill_bytes(dyn_colors[i], bytes, pattern, zero) && ok;
        ok = fill_bytes(rp_colors[i], bytes, pattern, zero) && ok;
    }
    ok = fill_bytes(dyn_depth, static_cast<size_t>(W) * H * 4 * sample_count,
                    0x5Au, true) &&
         ok;
    ok = fill_bytes(rp_depth, static_cast<size_t>(W) * H * 4 * sample_count,
                    0x5Au, true) &&
         ok;
    if (!ok) return false;

    // Render pass equivalent: colour 0..N-1 + shared D32 depth.
    std::vector<VkAttachmentDescription> att(N + 1);
    for (uint32_t i = 0; i < N; ++i) {
        att[i].format = specs[i].format;
        att[i].samples = samples;
        att[i].loadOp = specs[i].load_op;
        att[i].storeOp = specs[i].store_op;
        att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    att[N].format = VK_FORMAT_D32_SFLOAT;
    att[N].samples = samples;
    att[N].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[N].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[N].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[N].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[N].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[N].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    std::vector<VkAttachmentReference> cref(N);
    for (uint32_t i = 0; i < N; ++i)
        cref[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        N, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = N;
    sub.pColorAttachments = cref.data();
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = N + 1;
    rpi.pAttachments = att.data();
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    ok = vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) == VK_SUCCESS &&
         ok;
    if (!ok) return false;
    std::vector<VkImageView> views;
    for (uint32_t i = 0; i < N; ++i) views.push_back(rp_colors[i].view);
    views.push_back(rp_depth.view);
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = static_cast<uint32_t>(views.size());
    fbi.pAttachments = views.data();
    fbi.width = W;
    fbi.height = H;
    fbi.layers = 1;
    if (vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) != VK_SUCCESS) {
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        return false;
    }

    std::vector<VkFormat> formats;
    for (const DynMrtSpec& sp : specs) formats.push_back(sp.format);
    VkPipeline rp_pipe = VK_NULL_HANDLE, dyn_pipe = VK_NULL_HANDLE;
    ok = create_dynmrt_pipeline(ctx, rp, false, formats, samples, specs,
                                VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED,
                                &rp_pipe) == VK_SUCCESS &&
         ok;
    ok = create_dynmrt_pipeline(ctx, VK_NULL_HANDLE, true, formats, samples,
                                specs, VK_FORMAT_D32_SFLOAT,
                                VK_FORMAT_UNDEFINED, &dyn_pipe) == VK_SUCCESS &&
         ok;
    if (!ok) {
        if (rp_pipe) vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
        if (dyn_pipe) vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        return false;
    }

    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kEarlyZVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    if (!vb || vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map) !=
                   VK_SUCCESS) {
        return false;
    }
    std::memcpy(vb_map, kEarlyZVertices, sizeof(kEarlyZVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    // ---- render-pass run ---------------------------------------------------
    if (!run_commands(ctx)) return false;
    std::vector<VkClearValue> clears(N + 1);
    for (uint32_t i = 0; i < N; ++i) clears[i] = specs[i].clear;
    clears[N].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {W, H}};
    rbi.clearValueCount = N + 1;
    rbi.pClearValues = clears.data();
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, rp_pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    // ---- dynamic-rendering run ---------------------------------------------
    if (!run_commands(ctx)) return false;
    VkRenderingAttachmentInfo ca[4]{};
    for (uint32_t i = 0; i < N; ++i) {
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[i].imageView = dyn_colors[i].view;
        ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[i].loadOp = specs[i].load_op;
        ca[i].storeOp = specs[i].store_op;
        ca[i].clearValue = specs[i].clear;
    }
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = dyn_depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da.clearValue.depthStencil.depth = 1.0f;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {W, H}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = N;
    ri.pColorAttachments = ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    auto read_raw = [&](const Image& img, size_t bytes) {
        std::vector<uint8_t> out;
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return out;
        out.assign(static_cast<const uint8_t*>(p),
                   static_cast<const uint8_t*>(p) + bytes);
        vkUnmapMemory(ctx.device, img.memory);
        return out;
    };
    auto write_dump = [&](const std::string& name, const void* data,
                          size_t bytes) {
        if (!outdir || !outdir[0]) return;
        std::ofstream f(std::string(outdir) + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data),
                static_cast<std::streamsize>(bytes));
    };
    size_t total_color_diff = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const size_t bytes = static_cast<size_t>(W) * H *
                             test_format_bpp(specs[i].format) * sample_count;
        std::vector<uint8_t> dyn = read_raw(dyn_colors[i], bytes);
        std::vector<uint8_t> rp_data = read_raw(rp_colors[i], bytes);
        if (dyn.size() != bytes || rp_data.size() != bytes) return false;
        size_t diff = 0;
        for (size_t b = 0; b < bytes; ++b)
            if (dyn[b] != rp_data[b]) ++diff;
        total_color_diff += diff;
        EXPECT(diff == 0,
               (tag + " colour attachment " + std::to_string(i) +
                " dynamic rendering equals the render pass byte-for-byte")
                   .c_str());
        // Each target must be non-uniform (covered geometry vs clear/prefill)
        // and carry its own write mask/blend/format path.
        const size_t px = test_format_bpp(specs[i].format) * sample_count;
        bool varied = false;
        for (size_t p = px; p + px <= bytes; p += px)
            if (std::memcmp(dyn.data() + p, dyn.data(), px) != 0) {
                varied = true;
                break;
            }
        EXPECT(varied, (tag + " colour attachment " + std::to_string(i) +
                        " contains covered and uncovered pixels")
                           .c_str());
        write_dump(tag + "_dynamic_att" + std::to_string(i) + ".bin",
                   dyn.data(), bytes);
        write_dump(tag + "_renderpass_att" + std::to_string(i) + ".bin",
                   rp_data.data(), bytes);
    }
    const size_t depth_bytes =
        static_cast<size_t>(W) * H * sample_count * 4;
    std::vector<uint8_t> dyn_depth_px = read_raw(dyn_depth, depth_bytes);
    std::vector<uint8_t> rp_depth_px = read_raw(rp_depth, depth_bytes);
    if (dyn_depth_px.size() != depth_bytes ||
        rp_depth_px.size() != depth_bytes)
        return false;
    size_t depth_diff = 0;
    for (size_t b = 0; b < depth_bytes; ++b)
        if (dyn_depth_px[b] != rp_depth_px[b]) ++depth_diff;
    EXPECT(depth_diff == 0,
           (tag + " shared D32 depth matches the render pass byte-for-byte")
               .c_str());
    size_t near_depth = 0, far_depth = 0;
    for (size_t b = 0; b + 4 <= depth_bytes; b += 4) {
        float d = 0.0f;
        std::memcpy(&d, dyn_depth_px.data() + b, 4);
        if (std::fabs(d - 0.25f) < 1e-3f) ++near_depth;
        else if (std::fabs(d - 0.75f) < 1e-3f) ++far_depth;
    }
    EXPECT(near_depth > 0 && far_depth > 0,
           (tag + " depth test keeps the near green triangle over the far "
                  "red triangle while the far triangle remains outside it")
               .c_str());
    write_dump(tag + "_dynamic_depth.bin", dyn_depth_px.data(), depth_bytes);
    write_dump(tag + "_renderpass_depth.bin", rp_depth_px.data(),
               depth_bytes);
    std::printf("dynamic_rendering_mrt: %s attachments=%u samples=%u "
                "dynamic-vs-renderpass colour diffs=%zu depth diffs=%zu "
                "near-samples=%zu far-samples=%zu\n",
                tag.c_str(), N, sample_count, total_color_diff, depth_diff,
                near_depth, far_depth);

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    vkDestroyPipeline(ctx.device, rp_pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    auto destroy = [&](Image* img) {
        if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
        if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
        if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
        *img = Image{};
    };
    for (uint32_t i = 0; i < N; ++i) {
        destroy(&dyn_colors[i]);
        destroy(&rp_colors[i]);
    }
    destroy(&dyn_depth);
    destroy(&rp_depth);
    return ok;
}

bool test_dynamic_rendering_mrt(GfxContext& ctx, const char* outdir) {
    bool ok = true;
    std::vector<DynMrtSpec> two(2);
    two[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    two[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    two[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    two[0].clear.color.float32[0] = 0.50f;
    two[0].clear.color.float32[1] = 0.25f;
    two[0].clear.color.float32[2] = 0.125f;
    two[0].clear.color.float32[3] = 1.0f;
    two[0].mask = 0xF;
    two[1].format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    two[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    two[1].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    two[1].prefill = 0x33;
    two[1].blend = true;
    two[1].src_factor = VK_BLEND_FACTOR_SRC_ALPHA;
    two[1].dst_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    two[1].blend_op = VK_BLEND_OP_ADD;
    two[1].mask = 0x7;
    ok = run_dynamic_mrt_case(ctx, outdir, "dyn_mrt2_1x", two,
                              VK_SAMPLE_COUNT_1_BIT) &&
         ok;

    std::vector<DynMrtSpec> four(4);
    four[0].format = VK_FORMAT_R16G16B16A16_UNORM;
    four[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    four[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    four[0].clear.color.float32[0] = 0.25f;
    four[0].clear.color.float32[1] = 0.50f;
    four[0].clear.color.float32[2] = 0.75f;
    four[0].clear.color.float32[3] = 1.0f;
    four[0].mask = 0xF;
    four[1].format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    four[1].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    four[1].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    four[1].clear.color.float32[0] = 0.10f;
    four[1].clear.color.float32[1] = 0.20f;
    four[1].clear.color.float32[2] = 0.30f;
    four[1].clear.color.float32[3] = 0.80f;
    four[1].blend = true;
    four[1].src_factor = VK_BLEND_FACTOR_SRC_ALPHA;
    four[1].dst_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    four[1].blend_op = VK_BLEND_OP_ADD;
    four[1].mask = 0x7;
    four[2].format = VK_FORMAT_R8G8B8A8_SRGB;
    four[2].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    four[2].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    four[2].prefill = 0x55;
    four[2].blend = true;
    four[2].src_factor = VK_BLEND_FACTOR_ONE;
    four[2].dst_factor = VK_BLEND_FACTOR_ONE;
    four[2].blend_op = VK_BLEND_OP_ADD;
    four[2].mask = 0xB;
    four[3].format = VK_FORMAT_R8G8B8A8_UNORM;
    four[3].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    four[3].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    four[3].mask = 0x5;
    ok = run_dynamic_mrt_case(ctx, outdir, "dyn_mrt4_1x", four,
                              VK_SAMPLE_COUNT_1_BIT) &&
         ok;

    // G6.12: 2 RGBA8 targets at 4x MSAA sharing D32 depth, no resolve
    // attachment.  The render-pass MRT+MSAA path and dynamic rendering share
    // the same batched per-sample ROP job.
    std::vector<DynMrtSpec> msaa2(2);
    msaa2[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    msaa2[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    msaa2[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    msaa2[0].clear.color.float32[0] = 0.25f;
    msaa2[0].clear.color.float32[1] = 0.50f;
    msaa2[0].clear.color.float32[2] = 0.75f;
    msaa2[0].clear.color.float32[3] = 1.0f;
    msaa2[0].mask = 0xF;
    msaa2[1].format = VK_FORMAT_R8G8B8A8_UNORM;
    msaa2[1].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    msaa2[1].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    msaa2[1].clear.color.float32[0] = 0.75f;
    msaa2[1].clear.color.float32[1] = 0.25f;
    msaa2[1].clear.color.float32[2] = 0.50f;
    msaa2[1].clear.color.float32[3] = 0.50f;
    msaa2[1].mask = 0xF;
    if (!std::getenv("AURORA_VK_DYNAMIC_MRT_NO_MSAA")) {
        ok = run_dynamic_mrt_case(ctx, outdir, "dyn_mrt2_4x", msaa2,
                                  VK_SAMPLE_COUNT_4_BIT) &&
             ok;
    }
    return ok;
}

bool test_dynamic_rendering_mrt_negative(GfxContext& ctx) {
    const uint32_t W = kW, H = kH;
    Image red_img, other_img, small_img, depth_img, small_depth, msaa_color,
        msaa_depth, d24s8_depth;
    bool ok = true;
    ok = create_image_format(ctx, &red_img, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT) &&
         ok;
    ok = create_image_format(ctx, &other_img, W, H,
                             VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT) &&
         ok;
    ok = create_image_format(ctx, &small_img, W / 2, H,
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT) &&
         ok;
    ok = create_image_format(ctx, &depth_img, W, H,
                             VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT) &&
         ok;
    ok = create_image_format(ctx, &small_depth, W / 2, H,
                             VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT) &&
         ok;
    ok = create_image_format(ctx, &msaa_color, W, H,
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_SAMPLE_COUNT_4_BIT) &&
         ok;
    ok = create_image_format(ctx, &msaa_depth, W, H,
                             VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT,
                             VK_SAMPLE_COUNT_4_BIT) &&
         ok;
    Image rgba8_second;
    ok = create_image_format(ctx, &rgba8_second, W, H,
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT) &&
         ok;
    ok = create_image_format(ctx, &d24s8_depth, W, H,
                             VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT) &&
         ok;
    if (!ok) return false;

    // G6.9g: secondary command buffers allocate for the bounded render-pass
    // draw-only inheritance/execution subset; unsupported dynamic-rendering
    // execution and validation cases are covered by test_secondary_commands.
    {
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        EXPECT(vkAllocateCommandBuffers(ctx.device, &ai, &sec) == VK_SUCCESS,
               "secondary command buffers allocate for render-pass inheritance");
        if (sec != VK_NULL_HANDLE)
            vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &sec);
    }

    // Pipeline-compatibility matrix at creation: colour count, unsupported
    // format/RGBA16 secondary, combined depth/stencil, stencil attachment and
    // MSAA non-RGBA8.
    {
        auto try_pipeline = [&](const std::vector<VkFormat>& formats,
                                VkSampleCountFlagBits samples,
                                VkFormat depth_format,
                                VkFormat stencil_format) {
            std::vector<DynMrtSpec> specs(formats.size());
            for (size_t i = 0; i < specs.size(); ++i)
                specs[i].format = formats[i];
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = create_dynmrt_pipeline(
                ctx, VK_NULL_HANDLE, true, formats, samples, specs,
                depth_format, stencil_format, &p);
            if (r == VK_SUCCESS) {
                EXPECT(p != VK_NULL_HANDLE,
                       "successful dynamic pipeline creation returns a handle");
                if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            } else {
                EXPECT(p == VK_NULL_HANDLE,
                       "rejected dynamic pipeline returns no handle");
            }
            return r;
        };
        EXPECT(try_pipeline({}, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_D32_SFLOAT,
                            VK_FORMAT_UNDEFINED) == VK_SUCCESS,
               "dynamic pipeline with zero colour attachments accepted");
        std::vector<VkFormat> five(
            5, VK_FORMAT_R8G8B8A8_UNORM);
        EXPECT(try_pipeline(five, VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED) !=
                   VK_SUCCESS,
               "dynamic pipeline with five colour attachments rejected");
        std::vector<VkFormat> rgba16_secondary = {
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_R16G16B16A16_UNORM};
        EXPECT(try_pipeline(rgba16_secondary, VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED) !=
                   VK_SUCCESS,
               "dynamic pipeline rejects RGBA16 in a secondary target");
        EXPECT(try_pipeline({VK_FORMAT_D32_SFLOAT}, VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED) !=
                   VK_SUCCESS,
               "dynamic pipeline rejects a non-colour attachment format");
        EXPECT(try_pipeline({VK_FORMAT_R8G8B8A8_UNORM},
                            VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_FORMAT_UNDEFINED) != VK_SUCCESS,
               "dynamic pipeline rejects D24S8 without a matching stencil "
               "format");
        EXPECT(try_pipeline({VK_FORMAT_R8G8B8A8_UNORM},
                            VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_FORMAT_D24_UNORM_S8_UINT) == VK_SUCCESS,
               "dynamic pipeline accepts D24S8 with matching stencil format");
        EXPECT(try_pipeline({VK_FORMAT_R8G8B8A8_UNORM},
                            VK_SAMPLE_COUNT_1_BIT,
                            VK_FORMAT_D24_UNORM_S8_UINT,
                            VK_FORMAT_D32_SFLOAT_S8_UINT) != VK_SUCCESS,
               "dynamic pipeline rejects mismatched depth/stencil formats");
        EXPECT(try_pipeline({VK_FORMAT_R8G8B8A8_UNORM},
                            VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_D32_SFLOAT,
                            VK_FORMAT_D24_UNORM_S8_UINT) != VK_SUCCESS,
               "dynamic pipeline rejects stencil format on a depth-only "
               "attachment loudly");
        EXPECT(try_pipeline({VK_FORMAT_A2B10G10R10_UNORM_PACK32},
                            VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_D32_SFLOAT,
                            VK_FORMAT_UNDEFINED) == VK_SUCCESS,
               "dynamic pipeline accepts 4x MSAA RGB10A2 colour");
        EXPECT(try_pipeline({VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_UNORM},
                            VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_D32_SFLOAT,
                            VK_FORMAT_UNDEFINED) != VK_SUCCESS,
               "dynamic pipeline rejects 4x MSAA RGBA16 secondary target");
        VkResult good = try_pipeline(
            {VK_FORMAT_R8G8B8A8_UNORM,
             VK_FORMAT_A2B10G10R10_UNORM_PACK32},
            VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_UNDEFINED);
        EXPECT(good == VK_SUCCESS,
               "dynamic pipeline accepts 2 mixed colour attachments + D32");
    }

    // vkCmdBeginRendering validation matrix.  Every rejected call must leave
    // no active rendering and must not clear the seeded attachment.
    {
        const size_t bytes = static_cast<size_t>(W) * H * 4;
        uint8_t seed = 0x7E;
        void* p = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, red_img.memory, 0, VK_WHOLE_SIZE, 0,
                             &p));
        std::memset(p, seed, bytes);
        vkUnmapMemory(ctx.device, red_img.memory);
        auto make_attachment = [&](VkImageView view,
                                   VkImageLayout layout =
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            VkRenderingAttachmentInfo a{};
            a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            a.imageView = view;
            a.imageLayout = layout;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.clearValue.color.float32[0] = 1.0f;
            a.clearValue.color.float32[3] = 1.0f;
            return a;
        };
        auto try_begin = [&](VkRenderingInfo& ri) {
            vkCmdBeginRendering(ctx.cb, &ri);
        };
        if (!run_commands(ctx)) return false;
        VkRenderingAttachmentInfo one = make_attachment(red_img.view);
        VkRenderingInfo base{};
        base.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        base.renderArea = {{0, 0}, {W, H}};
        base.layerCount = 1;
        base.colorAttachmentCount = 1;
        base.pColorAttachments = &one;
        // zero and five colour attachments
        {
            VkRenderingInfo ri = base;
            ri.colorAttachmentCount = 0;
            ri.pColorAttachments = nullptr;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo five[5];
            for (int i = 0; i < 5; ++i) five[i] = one;
            VkRenderingInfo ri = base;
            ri.colorAttachmentCount = 5;
            ri.pColorAttachments = five;
            try_begin(ri);
        }
        // mismatched extents and sample counts between colour attachments
        {
            VkRenderingAttachmentInfo pair[2] = {
                one, make_attachment(small_img.view)};
            VkRenderingInfo ri = base;
            ri.colorAttachmentCount = 2;
            ri.pColorAttachments = pair;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo pair[2] = {
                one, make_attachment(msaa_color.view)};
            VkRenderingInfo ri = base;
            ri.colorAttachmentCount = 2;
            ri.pColorAttachments = pair;
            try_begin(ri);
        }
        // wrong layout / loadOp / storeOp / resolve / bad sType
        {
            VkRenderingAttachmentInfo bad = make_attachment(
                red_img.view, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo bad = one;
            bad.loadOp = static_cast<VkAttachmentLoadOp>(99);
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo bad = one;
            bad.storeOp = static_cast<VkAttachmentStoreOp>(99);
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo bad = one;
            bad.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo bad = one;
            bad.resolveMode = VK_RESOLVE_MODE_NONE;
            bad.resolveImageView = other_img.view;
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo bad = one;
            bad.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            VkRenderingInfo ri = base;
            ri.pColorAttachments = &bad;
            try_begin(ri);
        }
        // render area outside the attachment, multiview, layers, flags
        {
            VkRenderingInfo ri = base;
            ri.renderArea = {{0, 0}, {W + 1, H}};
            try_begin(ri);
        }
        {
            VkRenderingInfo ri = base;
            ri.viewMask = 1;
            try_begin(ri);
        }
        {
            VkRenderingInfo ri = base;
            ri.layerCount = 2;
            try_begin(ri);
        }
        for (VkRenderingFlags f :
             {VK_RENDERING_SUSPENDING_BIT, VK_RENDERING_RESUMING_BIT}) {
            VkRenderingInfo ri = base;
            ri.flags = f;
            try_begin(ri);
        }
        // depth layout / extent / samples / resolve / loadOp
        {
            VkRenderingAttachmentInfo d = make_attachment(
                d24s8_depth.view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            d.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            VkRenderingInfo ri = base;
            ri.pDepthAttachment = &d;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo d = make_attachment(
                small_depth.view,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            VkRenderingInfo ri = base;
            ri.pDepthAttachment = &d;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo d = make_attachment(
                depth_img.view,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            VkRenderingInfo ri = base;
            ri.pColorAttachments = nullptr;
            VkRenderingAttachmentInfo c = make_attachment(msaa_color.view);
            ri.pColorAttachments = &c;
            ri.colorAttachmentCount = 1;
            ri.pDepthAttachment = &d;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo d = make_attachment(
                depth_img.view,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            d.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            VkRenderingInfo ri = base;
            ri.pDepthAttachment = &d;
            try_begin(ri);
        }
        {
            VkRenderingAttachmentInfo d = make_attachment(
                depth_img.view,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            d.loadOp = static_cast<VkAttachmentLoadOp>(99);
            VkRenderingInfo ri = base;
            ri.pDepthAttachment = &d;
            try_begin(ri);
        }
        // stencil attachment present
        {
            VkRenderingAttachmentInfo s = make_attachment(
                d24s8_depth.view,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            VkRenderingInfo ri = base;
            ri.pStencilAttachment = &s;
            try_begin(ri);
        }
        // vkCmdEndRendering with no active rendering is rejected.
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> px(bytes);
        VK_CHECK(vkMapMemory(ctx.device, red_img.memory, 0, VK_WHOLE_SIZE, 0,
                             &p));
        std::memcpy(px.data(), p, bytes);
        vkUnmapMemory(ctx.device, red_img.memory);
        bool untouched = true;
        for (uint8_t b : px)
            if (b != seed) untouched = false;
        EXPECT(untouched,
               "all rejected vkCmdBeginRendering calls leave the attachment "
               "untouched");
    }

    // Pipeline draw-time compatibility: mismatched count/format/sample count
    // are rejected at vkCmdDraw and write nothing.
    {
        std::vector<DynMrtSpec> specs2(2);
        specs2[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        specs2[1].format = VK_FORMAT_R8G8B8A8_UNORM;
        specs2[0].load_op = specs2[1].load_op =
            VK_ATTACHMENT_LOAD_OP_CLEAR;
        VkPipeline wrong_two = VK_NULL_HANDLE, wrong_four = VK_NULL_HANDLE,
                   wrong_samples = VK_NULL_HANDLE;
        ok = create_dynmrt_pipeline(
                 ctx, VK_NULL_HANDLE, true,
                 {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM},
                 VK_SAMPLE_COUNT_1_BIT, specs2, VK_FORMAT_D32_SFLOAT,
                 VK_FORMAT_UNDEFINED, &wrong_two) == VK_SUCCESS &&
             ok;
        std::vector<DynMrtSpec> specs4(4);
        for (int i = 0; i < 4; ++i) {
            specs4[i].format = VK_FORMAT_R8G8B8A8_UNORM;
            specs4[i].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        }
        ok = create_dynmrt_pipeline(
                 ctx, VK_NULL_HANDLE, true,
                 {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
                 VK_SAMPLE_COUNT_1_BIT, specs4, VK_FORMAT_D32_SFLOAT,
                 VK_FORMAT_UNDEFINED, &wrong_four) == VK_SUCCESS &&
             ok;
        std::vector<DynMrtSpec> specs_msaa(2);
        specs_msaa[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        specs_msaa[1].format = VK_FORMAT_R8G8B8A8_UNORM;
        specs_msaa[0].load_op = specs_msaa[1].load_op =
            VK_ATTACHMENT_LOAD_OP_CLEAR;
        ok = create_dynmrt_pipeline(
                 ctx, VK_NULL_HANDLE, true,
                 {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
                 VK_SAMPLE_COUNT_4_BIT, specs_msaa, VK_FORMAT_D32_SFLOAT,
                 VK_FORMAT_UNDEFINED, &wrong_samples) == VK_SUCCESS &&
             ok;
        if (!ok) return false;
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof(kEarlyZVertices),
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                  &vb_mem);
        void* vbm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vbm));
        std::memcpy(vbm, kEarlyZVertices, sizeof(kEarlyZVertices));
        vkUnmapMemory(ctx.device, vb_mem);
        auto reset_red = [&](Image& img) {
            void* p = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                                 &p));
            std::memset(p, 0x7E, static_cast<size_t>(W) * H * 4);
            vkUnmapMemory(ctx.device, img.memory);
            return true;
        };
        reset_red(red_img);
        reset_red(rgba8_second);
        if (!run_commands(ctx)) return false;
        VkRenderingAttachmentInfo ca[2] = {};
        ca[0].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[0].imageView = red_img.view;
        ca[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca[0].clearValue.color.float32[0] = 1.0f;
        ca[0].clearValue.color.float32[3] = 1.0f;
        ca[1] = ca[0];
        ca[1].imageView = rgba8_second.view;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth_img.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 2;
        ri.pColorAttachments = ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, wrong_two);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);  // format mismatch at attachment 1
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, wrong_four);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);  // count mismatch
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          wrong_samples);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);  // sample-count mismatch
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        const uint8_t red_rgba8[4] = {255, 0, 0, 255};
        for (Image* img : {&red_img, &rgba8_second}) {
            void* p = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, img->memory, 0,
                                 VK_WHOLE_SIZE, 0, &p));
            const uint8_t* q = static_cast<const uint8_t*>(p);
            bool only_clear = true;
            for (uint32_t i = 0; i < W * H; ++i) {
                const uint8_t* px = q + static_cast<size_t>(i) * 4;
                if (std::memcmp(px, red_rgba8, 4) != 0)
                    only_clear = false;
            }
            vkUnmapMemory(ctx.device, img->memory);
            EXPECT(only_clear,
                   "mismatched dynamic MRT pipeline draws nothing");
        }
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyPipeline(ctx.device, wrong_samples, nullptr);
        vkDestroyPipeline(ctx.device, wrong_four, nullptr);
        vkDestroyPipeline(ctx.device, wrong_two, nullptr);
    }

    // Active dynamic rendering at vkEndCommandBuffer is rejected loudly;
    // ending it makes the command buffer end cleanly.
    {
        if (!run_commands(ctx)) return false;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = red_img.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        EXPECT(vkEndCommandBuffer(ctx.cb) != VK_SUCCESS,
               "vkEndCommandBuffer rejects active dynamic rendering");
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;

        // vkCmdBeginRendering / vkCmdEndRendering outside a recording
        // command buffer are rejected (and leave no active state).
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdEndRendering(ctx.cb);
        if (!run_commands(ctx)) return false;
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
    }

    // G6.5c: 4x MSAA RGB10A2 colour is accepted including transfer usage.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage bad = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad) == VK_SUCCESS,
               "4x MSAA RGB10A2 image is accepted");
        if (bad) vkDestroyImage(ctx.device, bad, nullptr);
        ii.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad) == VK_SUCCESS,
               "4x MSAA RGB10A2 transfer image is accepted");
        if (bad) vkDestroyImage(ctx.device, bad, nullptr);
    }
    std::printf("dynamic_rendering_mrt: negative validation matrix PASS\n");

    auto destroy = [&](Image* img) {
        if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
        if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
        if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
        *img = Image{};
    };
    destroy(&red_img);
    destroy(&other_img);
    destroy(&small_img);
    destroy(&rgba8_second);
    destroy(&depth_img);
    destroy(&small_depth);
    destroy(&msaa_color);
    destroy(&msaa_depth);
    destroy(&d24s8_depth);
    return ok;
}

bool test_rop_v2(GfxContext& ctx, const char* outdir) {
    const uint32_t W = 32, H = 32;
    bool ok = true;
    std::string out_prefix = outdir ? std::string(outdir) : std::string();

    auto write_out = [&](const std::string& name, const void* data, size_t bytes) {
        if (out_prefix.empty()) return;
        std::ofstream f(out_prefix + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    };

    auto create_rp = [&](VkFormat color_fmt, bool has_depth,
                         VkFormat depth_fmt, VkRenderPass* out) -> bool {
        VkAttachmentDescription att[2]{};
        att[0].format = color_fmt;
        att[0].samples = VK_SAMPLE_COUNT_1_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{0,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        if (has_depth) {
            att[1].format = depth_fmt;
            att[1].samples = VK_SAMPLE_COUNT_1_BIT;
            att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            const bool stencil = depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                 depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
            att[1].stencilLoadOp = stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                           : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att[1].stencilStoreOp = stencil
                                        ? VK_ATTACHMENT_STORE_OP_STORE
                                        : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att[1].finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            sub.pDepthStencilAttachment = &dref;
        }
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = has_depth ? 2u : 1u;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        return vkCreateRenderPass(ctx.device, &rpi, nullptr, out) == VK_SUCCESS;
    };

    auto create_fbo = [&](VkRenderPass rp, const Image& color,
                          const Image* depth, VkFramebuffer* out) -> bool {
        VkImageView views[2] = {color.view,
                                depth ? depth->view : VK_NULL_HANDLE};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = depth ? 2u : 1u;
        fbi.pAttachments = views;
        fbi.width = W;
        fbi.height = H;
        fbi.layers = 1;
        return vkCreateFramebuffer(ctx.device, &fbi, nullptr, out) == VK_SUCCESS;
    };

    auto map_image = [&](const Image& img) -> uint8_t* {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return nullptr;
        return static_cast<uint8_t*>(p);
    };
    auto unmap_image = [&](const Image& img) {
        vkUnmapMemory(ctx.device, img.memory);
    };

    auto depth24 = [](float d) {
        return static_cast<uint32_t>(
            std::floor(static_cast<double>(d) * 16777215.0 + 0.5));
    };
    auto u16 = [](float v) {
        if (!(v > 0.0f)) return uint32_t(0);
        if (v >= 1.0f) return uint32_t(65535);
        return static_cast<uint32_t>(std::lround(v * 65535.0f));
    };
    auto u10 = [](float v) {
        if (!(v > 0.0f)) return uint32_t(0);
        if (v >= 1.0f) return uint32_t(1023);
        return static_cast<uint32_t>(std::lround(v * 1023.0f));
    };
    auto u2 = [](float v) {
        if (!(v > 0.0f)) return uint32_t(0);
        if (v >= 1.0f) return uint32_t(3);
        return static_cast<uint32_t>(std::lround(v * 3.0f));
    };

    // ---- fast clear: colour formats + D24S8 / D32S8 depth/stencil ----------
    struct ClearCase {
        const char* name;
        VkFormat color;
        VkFormat depth;
        float c[4];
        float d;
        uint8_t s;
    };
    const ClearCase clear_cases[] = {
        {"rgba8_d24s8", VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_D24_UNORM_S8_UINT, {0.25f, 0.5f, 0.75f, 1.0f}, 0.25f, 0x5A},
        {"rgb10a2_d24s8", VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         VK_FORMAT_D24_UNORM_S8_UINT, {0.25f, 0.5f, 0.75f, 1.0f}, 0.5f, 0x33},
        {"srgb8_d24s8", VK_FORMAT_R8G8B8A8_SRGB,
         VK_FORMAT_D24_UNORM_S8_UINT, {0.25f, 0.5f, 0.75f, 1.0f}, 0.75f, 0x77},
        {"rgba16_d32s8", VK_FORMAT_R16G16B16A16_UNORM,
         VK_FORMAT_D32_SFLOAT_S8_UINT, {0.25f, 0.5f, 0.75f, 1.0f}, 0.75f, 0x21},
    };
    for (const ClearCase& cc : clear_cases) {
        Image color{}, depth{};
        if (!create_image_format(ctx, &color, W, H, cc.color,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT) ||
            !create_image_format(ctx, &depth, W, H, cc.depth,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT)) {
            ok = false;
            continue;
        }
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        ok = create_rp(cc.color, true, cc.depth, &rp) && ok;
        ok = create_fbo(rp, color, &depth, &fb) && ok;
        if (!run_commands(ctx)) return false;
        VkClearValue clears[2]{};
        for (int i = 0; i < 4; ++i) clears[0].color.float32[i] = cc.c[i];
        clears[1].depthStencil.depth = cc.d;
        clears[1].depthStencil.stencil = cc.s;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) return false;

        const uint32_t bpp = test_format_bpp(cc.color);
        uint8_t* cp = map_image(color);
        uint8_t* dp = map_image(depth);
        if (!cp || !dp) {
            ok = false;
            if (cp) unmap_image(color);
            if (dp) unmap_image(depth);
        } else {
            uint32_t w0 = 0, w1 = 0;
            if (cc.color == VK_FORMAT_R8G8B8A8_UNORM) {
                w0 = 64u | (128u << 8) | (191u << 16) | (255u << 24);
                EXPECT(std::memcmp(cp, &w0, 4) == 0,
                       "RGBA8 fast clear matches the linear 8-bit value");
            } else if (cc.color == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
                w0 = u10(cc.c[0]) | (u10(cc.c[1]) << 10) |
                     (u10(cc.c[2]) << 20) | (u2(cc.c[3]) << 30);
                EXPECT(std::memcmp(cp, &w0, 4) == 0,
                       "RGB10A2 fast clear packs the 10:10:10:2 fields");
            } else if (cc.color == VK_FORMAT_R16G16B16A16_UNORM) {
                w0 = u16(cc.c[0]) | (u16(cc.c[1]) << 16);
                w1 = u16(cc.c[2]) | (u16(cc.c[3]) << 16);
                EXPECT(std::memcmp(cp, &w0, 4) == 0 &&
                           std::memcmp(cp + 4, &w1, 4) == 0,
                       "RGBA16 fast clear writes two 16-bit word pairs");
            } else {
                EXPECT(cp[3] == 255 && (cp[0] || cp[1] || cp[2]),
                       "sRGB fast clear encodes RGB and keeps linear alpha");
            }
            if (cc.depth == VK_FORMAT_D24_UNORM_S8_UINT) {
                const uint32_t packed = depth24(cc.d) | (uint32_t(cc.s) << 24);
                EXPECT(std::memcmp(dp, &packed, 4) == 0,
                       "D24S8 fast clear writes depth+stencil in one word");
            } else {
                float d = 0.0f;
                std::memcpy(&d, dp, 4);
                EXPECT(std::fabs(d - cc.d) < 1e-6f && dp[4] == cc.s,
                       "D32S8 fast clear writes float depth + stencil byte");
            }
            write_out(std::string("clear_") + cc.name + "_color.bin", cp,
                      static_cast<size_t>(W) * H * bpp);
            write_out(std::string("clear_") + cc.name + "_depth.bin", dp,
                      static_cast<size_t>(W) * H * test_format_bpp(cc.depth));
            unmap_image(color);
            unmap_image(depth);
        }
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, depth.view, nullptr);
        vkDestroyImage(ctx.device, depth.image, nullptr);
        vkFreeMemory(ctx.device, depth.memory, nullptr);
    }

    // ---- styled triangle: src-alpha blend, stencil INCR, write mask R ------
    Image color{}, depth{};
    ok = create_image_format(ctx, &color, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT) && ok;
    ok = create_image_format(ctx, &depth, W, H,
                             VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_DEPTH_BIT) && ok;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = create_rp(VK_FORMAT_R8G8B8A8_UNORM, true,
                   VK_FORMAT_D24_UNORM_S8_UINT, &rp) && ok;
    ok = create_fbo(rp, color, &depth, &fb) && ok;

    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/rop_style.frag.spv");
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ok = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout) ==
             VK_SUCCESS && ok;

    auto make_pipeline = [&](VkRenderPass pipeline_rp, bool blend,
                             VkColorComponentFlags mask, bool depth_test,
                             bool depth_write, bool stencil,
                             uint8_t stencil_ref, VkStencilOp pass_op,
                             VkStencilOp fail_op, VkBlendFactor src_factor,
                             VkBlendFactor dst_factor, bool split_stencil,
                             VkPipeline* out) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkVertexInputBindingDescription binding{0, sizeof(Vertex),
                                                VK_VERTEX_INPUT_RATE_VERTEX};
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
        VkViewport vp{0.0f, 0.0f, static_cast<float>(W),
                      static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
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
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;
        ds.stencilTestEnable = stencil ? VK_TRUE : VK_FALSE;
        ds.front.compareOp = VK_COMPARE_OP_EQUAL;
        ds.front.failOp = fail_op;
        ds.front.depthFailOp = VK_STENCIL_OP_KEEP;
        ds.front.passOp = pass_op;
        ds.front.compareMask = 0xFF;
        ds.front.writeMask = 0xFF;
        ds.front.reference = stencil_ref;
        ds.back = ds.front;
        if (split_stencil) ds.back.passOp = VK_STENCIL_OP_ZERO;
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = blend ? VK_TRUE : VK_FALSE;
        cba.srcColorBlendFactor = src_factor;
        cba.dstColorBlendFactor = dst_factor;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = src_factor;
        cba.dstAlphaBlendFactor = dst_factor;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = mask;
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
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &cbs;
        ci.layout = layout;
        ci.renderPass = pipeline_rp;
        return vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                         nullptr, out) == VK_SUCCESS;
    };

    VkPipeline pipe_a = VK_NULL_HANDLE, pipe_b = VK_NULL_HANDLE;
    ok = make_pipeline(rp, true, 0xF, true, true, true, 0x07,
                       VK_STENCIL_OP_INCREMENT_AND_CLAMP, VK_STENCIL_OP_KEEP,
                       VK_BLEND_FACTOR_SRC_ALPHA,
                       VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, false, &pipe_a) &&
         ok;
    ok = make_pipeline(rp, false, VK_COLOR_COMPONENT_R_BIT, false, false, true,
                       0x08, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                       VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, false,
                       &pipe_b) && ok;

    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    std::memcpy(vb_map, kVertices, sizeof(kVertices));
    vkUnmapMemory(ctx.device, vb_mem);

    if (!run_commands(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[0] = 0.25f;
    clears[0].color.float32[1] = 0.5f;
    clears[0].color.float32[2] = 0.75f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 0.25f;
    clears[1].depthStencil.stencil = 0x07;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {W, H}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_a);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_b);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    uint8_t* cp = map_image(color);
    uint8_t* dp = map_image(depth);
    if (!cp || !dp) {
        ok = false;
        if (cp) unmap_image(color);
        if (dp) unmap_image(depth);
    } else {
        const size_t center = (static_cast<size_t>(16) * W + 16) * 4;
        const uint8_t* c = cp + center;
        EXPECT(c[0] == 191 && c[1] == 96 && c[2] == 159 && c[3] == 191,
               "styled pixel blends src-alpha then applies the R-only mask");
        const uint32_t center_depth = *reinterpret_cast<uint32_t*>(dp +
            (static_cast<size_t>(16) * W + 16) * 4);
        EXPECT((center_depth & 0xFFFFFFu) == 0,
               "styled draw wrote the near depth");
        EXPECT((center_depth >> 24) == 8,
               "stencil INCR advanced the cleared reference to 8");
        const size_t corner = 0;
        EXPECT(cp[corner * 4] == 64 && cp[corner * 4 + 1] == 128 &&
                   cp[corner * 4 + 2] == 191 && cp[corner * 4 + 3] == 255,
               "outside the triangle keeps the fast-clear colour");
        const uint32_t corner_depth =
            *reinterpret_cast<uint32_t*>(dp + corner * 4);
        EXPECT((corner_depth & 0xFFFFFFu) == depth24(0.25f) &&
                   (corner_depth >> 24) == 7,
               "outside the triangle keeps the cleared depth/stencil");
        write_out("styled_color.bin", cp, static_cast<size_t>(W) * H * 4);
        write_out("styled_depth.bin", dp, static_cast<size_t>(W) * H * 4);
        unmap_image(color);
        unmap_image(depth);
    }

    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    if (pipe_a) vkDestroyPipeline(ctx.device, pipe_a, nullptr);
    if (pipe_b) vkDestroyPipeline(ctx.device, pipe_b, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);

    // ---- loud rejection of unsupported ROP v2 combinations ----------------
    {
        // The styled pipeline objects above are already released; rebuild the
        // shader/layout inputs the pipeline helper captures.
        vs = make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
        fs = make_module(ctx, std::string(AURORA_SPV_DIR) + "/rop_style.frag.spv");
        layout = VK_NULL_HANDLE;
        ok = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout) ==
                 VK_SUCCESS && ok;
        VkRenderPass d32rp = VK_NULL_HANDLE;
        VkRenderPass d24rp = VK_NULL_HANDLE;
        ok = create_rp(VK_FORMAT_R8G8B8A8_UNORM, true,
                       VK_FORMAT_D32_SFLOAT, &d32rp) && ok;
        ok = create_rp(VK_FORMAT_R8G8B8A8_UNORM, true,
                       VK_FORMAT_D24_UNORM_S8_UINT, &d24rp) && ok;
        VkPipeline bad = VK_NULL_HANDLE;
        // A depth-only D32 render pass has no stencil attachment; stencil
        // test enable/op state is ignored by the pipeline and remains valid.
        EXPECT(make_pipeline(d32rp, false, 0xF, false, false, true, 0,
                             VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                             VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
                             false, &bad),
               "stencil state with D32_SFLOAT is accepted");
        if (bad) { vkDestroyPipeline(ctx.device, bad, nullptr); bad = VK_NULL_HANDLE; }
        EXPECT(!make_pipeline(d24rp, true, 0xF, false, false, false, 0,
                              VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                              static_cast<VkBlendFactor>(999),
                              VK_BLEND_FACTOR_ONE, false, &bad),
               "an invalid blend factor is rejected");
        if (bad) { vkDestroyPipeline(ctx.device, bad, nullptr); bad = VK_NULL_HANDLE; }
        EXPECT(!make_pipeline(d24rp, false, 0xF, false, false, true, 7,
                              VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                              VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
                              true, &bad),
               "different front/back stencil state is rejected");
        if (bad) { vkDestroyPipeline(ctx.device, bad, nullptr); }
        if (d32rp) vkDestroyRenderPass(ctx.device, d32rp, nullptr);
        if (d24rp) vkDestroyRenderPass(ctx.device, d24rp, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
        if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
        layout = VK_NULL_HANDLE;
        fs = vs = VK_NULL_HANDLE;
    }
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImage bad_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad_img) ==
                   VK_SUCCESS,
               "A2B10G10R10_UNORM sampled image accepted (mandatory format)");
        if (bad_img) vkDestroyImage(ctx.device, bad_img, nullptr);
        bad_img = VK_NULL_HANDLE;
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad_img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "A2B10G10R10_UNORM storage usage rejected loudly");
        if (bad_img) vkDestroyImage(ctx.device, bad_img, nullptr);
        ii.format = VK_FORMAT_D24_UNORM_S8_UINT;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        bad_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad_img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "depth/stencil images cannot be colour attachments");
        if (bad_img) vkDestroyImage(ctx.device, bad_img, nullptr);
    }
    // The host rop_v2_host row also covers the extended 1.1 formats without
    // writing into the RTL differential attachment dumps.
    if (!std::getenv("AURORA_VK_ROP_V2_OUT") &&
        !std::getenv("AURORA_VK_ROP_FORMATS")) {
        ok = test_extended_rop_formats(ctx, nullptr) && ok;
    }
    return ok;
}
// G6.10 instancing: per-instance divisor attributes + gl_InstanceIndex.
// A pipeline is created per divisor so the executable can compare divisor 1
// and divisor 2 on the same mesh. The vertex shader translates by the
// per-instance vec4 and encodes gl_InstanceIndex in green, so an ignored
// firstInstance or a divisor that fetches the wrong record changes pixels.
bool create_instancing_pipeline(GfxContext& ctx, VkRenderPass rp,
                                VkPipeline* out, uint32_t divisor,
                                uint32_t inst_stride = 4 * sizeof(float),
                                bool expect_reject = false) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/instancing.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/instancing.frag.spv");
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

    VkVertexInputBindingDescription binding[2]{};
    binding[0] = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    binding[1] = {1, inst_stride, VK_VERTEX_INPUT_RATE_INSTANCE};
    VkVertexInputAttributeDescription attrs[3]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, color))};
    attrs[2] = {2, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    VkVertexInputBindingDivisorDescriptionEXT divisor_desc{1, divisor};
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state{};
    divisor_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT;
    divisor_state.vertexBindingDivisorCount = 1;
    divisor_state.pVertexBindingDivisors = &divisor_desc;
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.pNext = &divisor_state;
    vis.vertexBindingDescriptionCount = 2;
    vis.pVertexBindingDescriptions = binding;
    vis.vertexAttributeDescriptionCount = 3;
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
    cba.colorWriteMask = 0xF;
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
        if (!expect_reject) {
            std::fprintf(stderr, "vkCreateGraphicsPipelines(instancing) -> %d\n",
                         static_cast<int>(r));
            ++g_failures;
        }
        return false;
    }
    return true;
}

bool test_instancing(GfxContext& ctx, const char* out_path) {
    const uint32_t W = kW, H = kH;
    bool ok = true;

    VkRenderPass rp = VK_NULL_HANDLE;
    Image img;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp) || !create_image(ctx, &img, W, H) ||
        !create_framebuffer(ctx, rp, img, &fb)) {
        return false;
    }
    VkPipeline pipe1 = VK_NULL_HANDLE, pipe2 = VK_NULL_HANDLE;
    ok = create_instancing_pipeline(ctx, rp, &pipe1, 1) && ok;
    ok = create_instancing_pipeline(ctx, rp, &pipe2, 2) && ok;
    // Real limits and loud rejection: divisor above the advertised maximum and
    // a per-instance vec4 that overruns a smaller binding stride.
    VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT div_props{};
    div_props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &div_props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &props2);
    EXPECT(div_props.maxVertexAttribDivisor >= 2,
           "reported maxVertexAttribDivisor covers divisor 2");
    VkPipeline bad = VK_NULL_HANDLE;
    EXPECT(!create_instancing_pipeline(ctx, rp, &bad,
                                       div_props.maxVertexAttribDivisor + 1,
                                       16, true),
           "divisor above maxVertexAttribDivisor is rejected");
    VkPipeline big_div = VK_NULL_HANDLE;
    EXPECT(create_instancing_pipeline(ctx, rp, &big_div,
                                      div_props.maxVertexAttribDivisor, 16,
                                      false),
           "Vulkan 1.2 maximum divisor 65535 accepted");
    if (big_div) vkDestroyPipeline(ctx.device, big_div, nullptr);
    VkPipeline small_stride = VK_NULL_HANDLE;
    EXPECT(create_instancing_pipeline(ctx, rp, &small_stride, 1, 8, true),
           "static vertex attribute extent beyond binding stride is allowed");
    if (small_stride) {
        vkDestroyPipeline(ctx.device, small_stride, nullptr);
        small_stride = VK_NULL_HANDLE;
    }

    // Per-vertex triangle and 12 per-instance vec4 records.
    const size_t inst_count = 12;
    std::vector<float> inst(inst_count * 4);
    for (size_t i = 0; i < inst_count; ++i) {
        inst[i * 4 + 0] = -0.5f + 0.125f * static_cast<float>(i);
        inst[i * 4 + 1] = -0.25f + 0.0625f * static_cast<float>(i);
        inst[i * 4 + 2] = static_cast<float>(i + 1) / 16.0f;
        inst[i * 4 + 3] = 0.0f;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, ib_mem = VK_NULL_HANDLE,
                   idx_mem = VK_NULL_HANDLE, ind_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkBuffer ib = make_buffer(ctx, inst.size() * sizeof(float),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &ib_mem);
    const uint16_t indices[3] = {0, 1, 2};
    VkBuffer idx_buf = make_buffer(ctx, sizeof(indices),
                                   VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &idx_mem);
    VkBuffer ind_buf = make_buffer(ctx, sizeof(VkDrawIndexedIndirectCommand),
                                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                   &ind_mem);
    auto upload = [&](VkDeviceMemory mem, const void* data,
                      size_t bytes) -> bool {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        std::memcpy(p, data, bytes);
        vkUnmapMemory(ctx.device, mem);
        return true;
    };
    if (!upload(vb_mem, kVertices, sizeof(kVertices)) ||
        !upload(ib_mem, inst.data(), inst.size() * sizeof(float)) ||
        !upload(idx_mem, indices, sizeof(indices)))
        return false;

    VkClearValue clear{};
    clear.color.float32[0] = 0.1f;
    clear.color.float32[1] = 0.2f;
    clear.color.float32[2] = 0.3f;
    clear.color.float32[3] = 1.0f;
    auto clear_u8 = [](float v) {
        if (!(v > 0.0f)) return uint8_t(0);
        if (v >= 1.0f) return uint8_t(255);
        return static_cast<uint8_t>(std::lround(v * 255.0f));
    };

    auto render = [&](VkPipeline pipe, bool indexed, bool indirect,
                      uint32_t instance_count, uint32_t first_instance,
                      uint32_t index_count, uint32_t first_index,
                      int32_t vertex_offset) -> bool {
        if (!run_commands(ctx)) return false;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize offsets[2] = {0, 0};
        VkBuffer vbufs[2] = {vb, ib};
        vkCmdBindVertexBuffers(ctx.cb, 0, 2, vbufs, offsets);
        if (indexed)
            vkCmdBindIndexBuffer(ctx.cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
        if (indirect) {
            void* p = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, ind_mem, 0, VK_WHOLE_SIZE, 0, &p));
            if (indexed) {
                VkDrawIndexedIndirectCommand a{};
                a.indexCount = index_count;
                a.instanceCount = instance_count;
                a.firstIndex = first_index;
                a.vertexOffset = vertex_offset;
                a.firstInstance = first_instance;
                std::memcpy(p, &a, sizeof a);
            } else {
                VkDrawIndirectCommand a{};
                a.vertexCount = 3;
                a.instanceCount = instance_count;
                a.firstVertex = 0;
                a.firstInstance = first_instance;
                std::memcpy(p, &a, sizeof a);
            }
            vkUnmapMemory(ctx.device, ind_mem);
            if (indexed)
                vkCmdDrawIndexedIndirect(ctx.cb, ind_buf, 0, 1, 0);
            else
                vkCmdDrawIndirect(ctx.cb, ind_buf, 0, 1, 0);
        } else if (indexed) {
            vkCmdDrawIndexed(ctx.cb, index_count, instance_count, first_index,
                             vertex_offset, first_instance);
        } else {
            vkCmdDraw(ctx.cb, 3, instance_count, 0, first_instance);
        }
        vkCmdEndRenderPass(ctx.cb);
        return submit(ctx);
    };
    auto read_img = [&]() -> std::vector<uint8_t> {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return {};
        std::vector<uint8_t> pixels(
            static_cast<size_t>(W) * H * 4);
        std::memcpy(pixels.data(), p, pixels.size());
        vkUnmapMemory(ctx.device, img.memory);
        return pixels;
    };

    struct Case {
        const char* name;
        VkPipeline pipe;
        uint32_t instances;
        uint32_t first_instance;
        bool indexed;
        bool indirect;
        bool expect_empty;
    };
    const Case cases[] = {
        {"single", pipe1, 1, 0, false, false, false},
        {"three", pipe1, 3, 0, false, false, false},
        {"four_first2", pipe1, 4, 2, false, false, false},
        {"four_divisor2", pipe2, 4, 1, false, false, false},
        {"indexed_three", pipe1, 3, 0, true, false, false},
        {"indirect_three", pipe1, 3, 1, false, true, false},
        {"indirect_indexed", pipe1, 3, 1, true, true, false},
        {"zero_instances", pipe1, 0, 0, false, false, true},
        {"over_limit", pipe1, 65, 0, false, false, true},
    };
    std::vector<uint8_t> all;
    for (const Case& c : cases) {
        if (!render(c.pipe, c.indexed, c.indirect, c.instances,
                    c.first_instance, 3, 0, 0)) {
            ok = false;
            continue;
        }
        std::vector<uint8_t> pixels = read_img();
        if (pixels.empty()) {
            ok = false;
            continue;
        }
        const uint8_t bg[4] = {clear_u8(0.1f), clear_u8(0.2f),
                               clear_u8(0.3f), 255};
        bool any_drawn = false;
        bool any_clear_mismatch = false;
        for (size_t i = 0; i < pixels.size(); i += 4) {
            const bool is_bg = std::memcmp(pixels.data() + i, bg, 4) == 0;
            any_drawn = any_drawn || !is_bg;
            any_clear_mismatch = any_clear_mismatch || is_bg;
        }
        if (c.expect_empty) {
            EXPECT(!any_drawn, (std::string("instancing ") + c.name +
                                " leaves the cleared image unchanged")
                                   .c_str());
        } else {
            EXPECT(any_drawn, (std::string("instancing ") + c.name +
                               " covers pixels").c_str());
        }
        EXPECT(any_clear_mismatch, (std::string("instancing ") + c.name +
                                    " keeps the clear background").c_str());
        if (c.indirect) {
            if (!render(c.pipe, c.indexed, false, c.instances,
                        c.first_instance, 3, 0, 0)) {
                ok = false;
            } else if (read_img() != pixels) {
                EXPECT(false, (std::string("instancing ") + c.name +
                               " direct and indirect images differ").c_str());
                ok = false;
            } else {
                std::printf("  instancing %s: direct == indirect\n", c.name);
            }
        }
        all.insert(all.end(), pixels.begin(), pixels.end());
        std::printf("  instancing %s: %u instance(s), firstInstance %u, %s%s\n",
                    c.name, c.instances, c.first_instance,
                    c.indexed ? "indexed" : "list",
                    c.indirect ? ", indirect" : "");
    }
    if (out_path && !out_path[0]) out_path = nullptr;
    if (out_path) {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(all.data()),
                static_cast<std::streamsize>(all.size()));
    }
    // Final zero-count check: an indirect draw with instanceCount=0 is a
    // recorded no-op and must leave the clear image unchanged.
    if (render(pipe1, false, true, 0, 0, 3, 0, 0)) {
        const std::vector<uint8_t> pixels = read_img();
        const uint8_t bg[4] = {clear_u8(0.1f), clear_u8(0.2f),
                               clear_u8(0.3f), 255};
        bool drawn = false;
        for (size_t i = 0; i < pixels.size(); i += 4)
            drawn = drawn || std::memcmp(pixels.data() + i, bg, 4) != 0;
        EXPECT(!drawn, "indirect zero instanceCount is a no-op");
    }
    if (pipe1) vkDestroyPipeline(ctx.device, pipe1, nullptr);
    if (pipe2) vkDestroyPipeline(ctx.device, pipe2, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    std::printf("test_graphics instancing: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// VK_EXT/VK_KHR_vertex_attribute_divisor semantics:
//  * EXT spec 3 and KHR spec 1 advertised; both feature bits and the KHR
//    supportsNonZeroFirstInstance property are truthful;
//  * divisor N fetches firstInstance + floor((instanceIndex-firstInstance)/N)
//    (firstInstance is NOT divided by N);
//  * divisor 0 repeats the firstInstance record for every instance;
//  * divisor 2 instancing works through vkCmdDrawIndirect identically to
//    vkCmdDraw;
//  * pipelines using divisor > 1 or 0 are rejected loudly unless the
//    corresponding feature bits were enabled with the extension.
bool test_vertex_divisor(GfxContext& ctx, VkRenderPass rp) {
    bool ok = true;
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        uint32_t ext_ver = 0, khr_ver = 0;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_vertex_attribute_divisor") == 0)
                ext_ver = e.specVersion;
            if (std::strcmp(e.extensionName,
                            "VK_KHR_vertex_attribute_divisor") == 0)
                khr_ver = e.specVersion;
        }
        EXPECT(ext_ver == 3, "VK_EXT_vertex_attribute_divisor spec version 3");
        EXPECT(khr_ver == 1, "VK_KHR_vertex_attribute_divisor spec version 1");
    }
    {
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f.vertexAttributeInstanceRateDivisor == VK_TRUE &&
                   f.vertexAttributeInstanceRateZeroDivisor == VK_TRUE,
               "both vertex attribute divisor feature bits advertised true");
        VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT pe{};
        pe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT;
        VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR pk{};
        pk.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR;
        pe.pNext = &pk;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &pe;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(pe.maxVertexAttribDivisor >= 65535 &&
                   pk.maxVertexAttribDivisor == pe.maxVertexAttribDivisor,
               "EXT and KHR maxVertexAttribDivisor cover 65535");
        EXPECT(pk.supportsNonZeroFirstInstance == VK_TRUE,
               "KHR supportsNonZeroFirstInstance advertised true");
    }

    Image img{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_image(ctx, &img, kW, kH);
    ok = ok && create_framebuffer(ctx, rp, img, &fb);
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, inst_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    constexpr uint32_t kRecords = 24;
    VkBuffer inst_buf = make_buffer(
        ctx, kRecords * 4 * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        &inst_mem);
    void* vb_map = nullptr;
    void* inst_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    VK_CHECK(vkMapMemory(ctx.device, inst_mem, 0, VK_WHOLE_SIZE, 0,
                         &inst_map));
    std::memcpy(vb_map, kVertices, sizeof(kVertices));

    auto clear_records = [&]() {
        std::memset(inst_map, 0, kRecords * 4 * sizeof(float));
    };
    auto set_record = [&](uint32_t i, float x, float y, float z) {
        float* rec = static_cast<float*>(inst_map) + i * 4;
        rec[0] = x;
        rec[1] = y;
        rec[2] = z;
        rec[3] = 0.0f;
    };

    VkPipeline pipe0 = VK_NULL_HANDLE, pipe2 = VK_NULL_HANDLE,
               pipe4 = VK_NULL_HANDLE, pipe16 = VK_NULL_HANDLE;
    ok = ok && create_instancing_pipeline(ctx, rp, &pipe0, 0);
    ok = ok && create_instancing_pipeline(ctx, rp, &pipe2, 2);
    ok = ok && create_instancing_pipeline(ctx, rp, &pipe4, 4);
    ok = ok && create_instancing_pipeline(ctx, rp, &pipe16, 16);

    auto render = [&](VkPipeline pipe, uint32_t instances,
                      uint32_t first_instance, VkBuffer indirect,
                      std::vector<uint8_t>* out) -> bool {
        if (!run_commands(ctx)) return false;
        VkClearValue clear{};
        clear.color.float32[0] = 0.0f;
        clear.color.float32[1] = 0.0f;
        clear.color.float32[2] = 0.0f;
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize offsets[2] = {0, 0};
        VkBuffer bufs[2] = {vb, inst_buf};
        vkCmdBindVertexBuffers(ctx.cb, 0, 2, bufs, offsets);
        if (indirect)
            vkCmdDrawIndirect(ctx.cb, indirect, 0, 1, 0);
        else
            vkCmdDraw(ctx.cb, 3, instances, 0, first_instance);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) return false;
        *out = read_image_pixels(ctx, img);
        return true;
    };
    auto expect_pixel = [&](const std::vector<uint8_t>& px, uint32_t x,
                            uint32_t y, int exp_r, int exp_g,
                            const char* what) {
        if (px.size() != static_cast<size_t>(kW) * kH * 4) {
            EXPECT(false, what);
            return;
        }
        const uint8_t* p =
            px.data() + (static_cast<size_t>(y) * kW + x) * 4;
        const int dr = std::abs(static_cast<int>(p[0]) - exp_r);
        const int dg = std::abs(static_cast<int>(p[1]) - exp_g);
        EXPECT(dr <= 1 && dg <= 1 && p[3] == 255,
               what);
    };
    auto unorm = [](uint32_t v) {
        return static_cast<int>(std::lround((v / 16.0) * 255.0));
    };

    // A: divisor 16 with firstInstance 10 fetches record 10 (not record 0).
    clear_records();
    set_record(10, 0.0f, 0.0f, 1.0f);
    {
        std::vector<uint8_t> px;
        ok = ok && render(pipe16, 1, 10, VK_NULL_HANDLE, &px);
        expect_pixel(px, kW / 2, kH / 2, 255, unorm(10),
                     "divisor 16 firstInstance 10 fetches record 10");
    }
    // B: divisor 0 repeats the firstInstance record for every instance.
    clear_records();
    set_record(10, 0.0f, 0.0f, 1.0f);
    {
        std::vector<uint8_t> px;
        ok = ok && render(pipe0, 1, 10, VK_NULL_HANDLE, &px);
        expect_pixel(px, kW / 2, kH / 2, 255, unorm(10),
                     "divisor 0 fetches firstInstance record 10");
    }
    // C: divisor 4 with firstInstance 3 fetches record 3 (not record 0).
    clear_records();
    set_record(3, 0.0f, 0.0f, 1.0f);
    {
        std::vector<uint8_t> px;
        ok = ok && render(pipe4, 1, 3, VK_NULL_HANDLE, &px);
        expect_pixel(px, kW / 2, kH / 2, 255, unorm(3),
                     "divisor 4 firstInstance 3 fetches record 3");
    }
    // D: divisor 2, firstInstance 4, 4 instances: instances 0/1 fetch record
    // 4 (left), instances 2/3 fetch record 5 (right).  Both direct and
    // indirect draws must produce the identical image.
    clear_records();
    set_record(4, -0.5f, 0.0f, 1.0f);
    set_record(5, 0.5f, 0.0f, 1.0f);
    {
        std::vector<uint8_t> direct;
        ok = ok && render(pipe2, 4, 4, VK_NULL_HANDLE, &direct);
        expect_pixel(direct, kW / 4, kH / 2, 255, unorm(5),
                     "divisor 2 firstInstance 4 draws left record 4 for "
                     "instances 0/1");
        expect_pixel(direct, (kW * 3) / 4, kH / 2, 255, unorm(7),
                     "divisor 2 firstInstance 4 draws right record 5 for "
                     "instances 2/3");
        VkDeviceMemory ind_mem = VK_NULL_HANDLE;
        VkBuffer ind_buf = make_buffer(ctx, sizeof(VkDrawIndirectCommand),
                                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                       &ind_mem);
        void* ind_map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, ind_mem, 0, VK_WHOLE_SIZE, 0,
                             &ind_map));
        VkDrawIndirectCommand cmd{};
        cmd.vertexCount = 3;
        cmd.instanceCount = 4;
        cmd.firstVertex = 0;
        cmd.firstInstance = 4;
        std::memcpy(ind_map, &cmd, sizeof cmd);
        std::vector<uint8_t> indirect;
        ok = ok && render(pipe2, 0, 0, ind_buf, &indirect);
        EXPECT(direct == indirect,
               "divisor 2 direct and indirect draws are byte-identical");
        vkUnmapMemory(ctx.device, ind_mem);
        vkDestroyBuffer(ctx.device, ind_buf, nullptr);
        vkFreeMemory(ctx.device, ind_mem, nullptr);
    }

    // Feature gating: divisor > 1 needs the rate-divisor feature and
    // divisor 0 needs the zero-divisor feature; both require the extension.
    auto create_probe_device = [&](const char* ext_name, bool rate,
                                   bool zero, bool bad_bool,
                                   VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
        f.vertexAttributeInstanceRateDivisor =
            bad_bool ? static_cast<VkBool32>(2)
                     : (rate ? VK_TRUE : VK_FALSE);
        f.vertexAttributeInstanceRateZeroDivisor =
            zero ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext_name ? 1u : 0u;
        dci.ppEnabledExtensionNames = ext_name ? &ext_name : nullptr;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_probe_device("VK_EXT_vertex_attribute_divisor", true,
                                   false, false, &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "EXT divisor device creates with rate feature only");
        if (d) {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = d;
            VkPipeline p2 = VK_NULL_HANDLE, p0 = VK_NULL_HANDLE;
            EXPECT(create_instancing_pipeline(tc, rp, &p2, 2, 16, false),
                   "divisor 2 pipeline accepted with rate feature");
            EXPECT(!create_instancing_pipeline(tc, rp, &p0, 0, 16, true) &&
                       p0 == VK_NULL_HANDLE,
                   "divisor 0 pipeline rejected without zero-divisor feature");
            if (p2) vkDestroyPipeline(d, p2, nullptr);
            if (p0) vkDestroyPipeline(d, p0, nullptr);
            vkDestroyDevice(d, nullptr);
        }
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_probe_device("VK_KHR_vertex_attribute_divisor", true,
                                   true, false, &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "KHR divisor device creates with both features");
        if (d) {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = d;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_instancing_pipeline(tc, rp, &p, 0, 16, false),
                   "KHR divisor 0 pipeline accepted with zero feature");
            if (p) vkDestroyPipeline(d, p, nullptr);
            vkDestroyDevice(d, nullptr);
        }
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_probe_device(nullptr, true, true, false, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
               "divisor features require the extension to be enabled");
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_probe_device(nullptr, false, false, false, &d) ==
                       VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "device without divisor extension/features creates");
        if (d) {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = d;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(!create_instancing_pipeline(tc, rp, &p, 2, 16, true) &&
                       p == VK_NULL_HANDLE,
                   "divisor 2 pipeline rejected without rate feature");
            if (p) vkDestroyPipeline(d, p, nullptr);
            vkDestroyDevice(d, nullptr);
        }
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_probe_device("VK_EXT_vertex_attribute_divisor", true,
                                   true, true, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
               "non-boolean divisor feature value rejected");
    }

    if (pipe0) vkDestroyPipeline(ctx.device, pipe0, nullptr);
    if (pipe2) vkDestroyPipeline(ctx.device, pipe2, nullptr);
    if (pipe4) vkDestroyPipeline(ctx.device, pipe4, nullptr);
    if (pipe16) vkDestroyPipeline(ctx.device, pipe16, nullptr);
    vkUnmapMemory(ctx.device, inst_mem);
    vkUnmapMemory(ctx.device, vb_mem);
    vkDestroyBuffer(ctx.device, inst_buf, nullptr);
    vkFreeMemory(ctx.device, inst_mem, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (img.view) vkDestroyImageView(ctx.device, img.view, nullptr);
    if (img.image) vkDestroyImage(ctx.device, img.image, nullptr);
    if (img.memory) vkFreeMemory(ctx.device, img.memory, nullptr);
    std::printf("test_graphics vertex_divisor: %s\n",
                (ok && g_failures == 0) ? "PASS" : "FAIL");
    return ok;
}


// S6.5 bounded shader/format/state breadth: dynamic viewport/scissor/line/
// cull/front-face/depth commands, multi-draw indirect host arrays, format/
// limit/feature queries and the unsupported-extension/dynamic-state loud
// rejection matrix.
bool test_state_breadth(GfxContext& ctx) {
    bool ok = true;
    // ---- format/limit/feature queries ------------------------------------
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, exts.data());
        bool found_multi = false;
        auto has = [&](const char* name) {
            for (const auto& e : exts)
                if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        found_multi = has("VK_EXT_multi_draw");
        EXPECT(found_multi, "VK_EXT_multi_draw advertised");
        EXPECT(has("VK_KHR_shader_subgroup_extended_types") &&
                   has("VK_EXT_subgroup_size_control") &&
                   has("VK_KHR_variable_pointers") &&
                   has("VK_EXT_shader_atomic_float") &&
                   has("VK_EXT_shader_atomic_float2"),
               "bounded subgroup extended types, subgroup size control, "
               "variable pointers and scalar float32 atomics advertised");
        VkPhysicalDeviceMultiDrawFeaturesEXT mf{};
        mf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT;
        VkPhysicalDeviceMultiDrawPropertiesEXT mp{};
        mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &mp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(mp.maxMultiDrawCount == 64 &&
                   p2.properties.limits.maxDrawIndirectCount == 0xFFFFu,
               "multi-draw limit 64 and Vulkan 1.2 indirect count minimum "
               "65535 reported");
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &mf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(mf.multiDraw == VK_TRUE, "multiDraw feature advertised");
        EXPECT(f2.features.wideLines == VK_TRUE,
               "wideLines feature advertised for the bounded 1..8 line path");
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R8G8B8A8_SINT,
                                            &fp);
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
                   (fp.linearTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) &&
                   (fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                   !(fp.linearTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT),
               "RGBA8_SINT format query echoes storage/transfer/sampled, no atomics");
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        vkGetPhysicalDeviceFormatProperties2(ctx.phys, VK_FORMAT_R8G8B8A8_SINT,
                                             &fp2);
        EXPECT(fp2.formatProperties.linearTilingFeatures ==
                   fp.linearTilingFeatures,
               "formatProperties2 echoes formatProperties");
        VkFormatProperties rgba32f{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_R32G32B32A32_SFLOAT,
                                            &rgba32f);
        const VkFormatFeatureFlags rgba32f_want =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        EXPECT(rgba32f.linearTilingFeatures == rgba32f_want &&
                   rgba32f.optimalTilingFeatures == rgba32f_want &&
                   rgba32f.bufferFeatures ==
                       (VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT |
                        VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT |
                        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT),
               "RGBA32F format query reports the mandatory colour/sampled/"
               "blit/storage/transfer and texel-buffer features");
        VkImageFormatProperties ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R8G8B8A8_SINT, VK_IMAGE_TYPE_2D,
                   VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                   &ifp) == VK_SUCCESS &&
                   ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "storage+sampled RGBA8_SINT combination is supported and "
               "bounded to one mip/layer/1x");
    }
    // ---- unsupported extension loud rejection matrix ---------------------
    {
        const char* bad_exts[] = {
            "VK_EXT_mesh_shader",
            "VK_EXT_transform_feedback",
        };
        for (const char* ext : bad_exts) {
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
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                       VK_ERROR_EXTENSION_NOT_PRESENT,
                   (std::string("unsupported extension refused: ") + ext).c_str());
            if (d) vkDestroyDevice(d, nullptr);
        }
    }
    // ---- dynamic state pipeline creation --------------------------------
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));

    auto make_pipe = [&](const std::vector<VkDynamicState>& dyn,
                         bool expect_ok) -> VkPipeline {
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
        VkViewport static_vp{0.0f, 0.0f, static_cast<float>(kW),
                             static_cast<float>(kH), 0.0f, 1.0f};
        VkRect2D static_sc{{0, 0}, {kW, kH}};
        bool dv = false, ds = false;
        for (VkDynamicState st : dyn) {
            if (st == VK_DYNAMIC_STATE_VIEWPORT) dv = true;
            if (st == VK_DYNAMIC_STATE_SCISSOR) ds = true;
        }
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = dv ? nullptr : &static_vp;
        vps.scissorCount = 1;
        vps.pScissors = ds ? nullptr : &static_sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo dss{};
        dss.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        dss.depthTestEnable = VK_FALSE;
        dss.depthWriteEnable = VK_FALSE;
        dss.depthCompareOp = VK_COMPARE_OP_ALWAYS;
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
        VkPipelineDynamicStateCreateInfo dsi{};
        dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsi.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dsi.pDynamicStates = dyn.empty() ? nullptr : dyn.data();
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &fmt;
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vis;
        ci.pInputAssemblyState = &ias;
        ci.pViewportState = &vps;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &dss;
        ci.pColorBlendState = &cbs;
        ci.pDynamicState = dyn.empty() ? nullptr : &dsi;
        ci.layout = layout;
        ci.pNext = &ri;
        VkPipeline out = VK_NULL_HANDLE;
        VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &ci, nullptr, &out);
        if (expect_ok) {
            EXPECT(r == VK_SUCCESS && out != VK_NULL_HANDLE,
                   "dynamic-state pipeline created");
        } else {
            EXPECT(r != VK_SUCCESS && out == VK_NULL_HANDLE,
                   "unsupported dynamic state rejected loudly");
        }
        return out;
    };
    {
        VkPipeline bad2 = make_pipe(
            {VK_DYNAMIC_STATE_SAMPLE_MASK_EXT}, false);
        if (bad2) vkDestroyPipeline(ctx.device, bad2, nullptr);
        // Core dynamic rasterizerDiscardEnable is implemented and must be
        // accepted at pipeline creation.
        VkPipeline discard =
            make_pipe({VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE}, true);
        if (discard) vkDestroyPipeline(ctx.device, discard, nullptr);
    }
    const std::vector<VkDynamicState> all_dyn = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP};
    VkPipeline pipe = make_pipe(all_dyn, true);
    if (!pipe) return false;

    Image img;
    if (!create_image(ctx, &img, kW, kH)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(kVertices),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vmap));
    std::memcpy(vmap, kVertices, sizeof(kVertices));
    vkUnmapMemory(ctx.device, vb_mem);
    VkClearValue clear_black{};
    clear_black.color.float32[3] = 1.0f;
    auto clear_is_black = [&](const std::vector<uint8_t>& px) {
        for (size_t i = 0; i < px.size(); i += 4)
            if (px[i] || px[i + 1] || px[i + 2]) return false;
        return true;
    };
    // Missing dynamic state rejects the draw and leaves the clear image.
    run_commands(ctx);
    dynamic_begin(ctx, img, clear_black);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);  // rejected: dynamic unset
    vkCmdEndRendering(ctx.cb);
    submit(ctx);
    EXPECT(clear_is_black(read_image_pixels(ctx, img)),
           "unset dynamic state rejects draw (image stays clear)");

    // Invalid dynamic state setters reject without corrupting state.
    run_commands(ctx);
    VkViewport bad_vp{0, 0, 0, 1, 0, 1};
    vkCmdSetViewport(ctx.cb, 0, 1, &bad_vp);
    VkRect2D bad_sc{{0, 0}, {0, 0}};
    vkCmdSetScissor(ctx.cb, 0, 1, &bad_sc);
    vkCmdSetLineWidth(ctx.cb, std::numeric_limits<float>::quiet_NaN());
    vkCmdSetCullMode(ctx.cb, static_cast<VkCullModeFlags>(0x10));
    vkCmdSetFrontFace(ctx.cb, static_cast<VkFrontFace>(7));
    vkCmdSetDepthCompareOp(ctx.cb, static_cast<VkCompareOp>(99));
    vkEndCommandBuffer(ctx.cb);

    // Positive scissored/viewport-limited dynamic draw.
    run_commands(ctx);
    dynamic_begin(ctx, img, clear_black);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    VkViewport vp{8.0f, 8.0f, 32.0f, 32.0f, 0.0f, 1.0f};
    VkRect2D sc{{8, 8}, {16, 16}};
    vkCmdSetViewport(ctx.cb, 0, 1, &vp);
    vkCmdSetScissor(ctx.cb, 0, 1, &sc);
    vkCmdSetLineWidth(ctx.cb, 2.0f);
    vkCmdSetCullMode(ctx.cb, VK_CULL_MODE_NONE);
    vkCmdSetFrontFace(ctx.cb, VK_FRONT_FACE_CLOCKWISE);
    vkCmdSetDepthTestEnable(ctx.cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(ctx.cb, VK_FALSE);
    vkCmdSetDepthCompareOp(ctx.cb, VK_COMPARE_OP_LESS);
    vkCmdDraw(ctx.cb, kVertexCount, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    submit(ctx);
    {
        const std::vector<uint8_t> px = read_image_pixels(ctx, img);
        uint32_t inside = 0, outside_drawn = 0;
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
                const bool drawn = px[i] || px[i + 1] || px[i + 2];
                const bool in = x >= 8 && x < 24 && y >= 8 && y < 24;
                if (!in && drawn) ++outside_drawn;
                if (in && drawn) ++inside;
            }
        EXPECT(inside > 0 && outside_drawn == 0,
               "dynamic viewport/scissor bounds drawing to the scissor");
    }
    // ---- multi-draw indirect host arrays ---------------------------------
    VkViewport vp_full{0.0f, 0.0f, static_cast<float>(kW),
                       static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc_full{{0, 0}, {kW, kH}};
    auto run_multi = [&](const std::vector<uint8_t>& image_out,
                         const std::function<void()>& record) {
        run_commands(ctx);
        dynamic_begin(ctx, img, clear_black);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdSetViewport(ctx.cb, 0, 1, &vp_full);
        vkCmdSetScissor(ctx.cb, 0, 1, &sc_full);
        vkCmdSetLineWidth(ctx.cb, 1.0f);
        vkCmdSetCullMode(ctx.cb, VK_CULL_MODE_NONE);
        vkCmdSetFrontFace(ctx.cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        vkCmdSetDepthTestEnable(ctx.cb, VK_FALSE);
        vkCmdSetDepthWriteEnable(ctx.cb, VK_FALSE);
        vkCmdSetDepthCompareOp(ctx.cb, VK_COMPARE_OP_ALWAYS);
        record();
        vkCmdEndRendering(ctx.cb);
        submit(ctx);
        return read_image_pixels(ctx, img);
    };
    std::vector<Vertex> two_tris(6);
    const float left_x[3] = {-0.9f, -0.1f, -0.5f};
    const float right_x[3] = {0.1f, 0.9f, 0.5f};
    for (int i = 0; i < 3; ++i) {
        two_tris[i] = kVertices[i];
        two_tris[i].pos[0] = left_x[i];
        two_tris[3 + i] = kVertices[i];
        two_tris[3 + i].pos[0] = right_x[i];
    }
    VkDeviceMemory vb2_mem = VK_NULL_HANDLE;
    VkBuffer vb2 = make_buffer(ctx, two_tris.size() * sizeof(Vertex),
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb2_mem);
    void* vb2_map = nullptr;
    vkMapMemory(ctx.device, vb2_mem, 0, VK_WHOLE_SIZE, 0, &vb2_map);
    std::memcpy(vb2_map, two_tris.data(), two_tris.size() * sizeof(Vertex));
    vkUnmapMemory(ctx.device, vb2_mem);
    VkMultiDrawInfoEXT infos[2] = {{0, 3}, {3, 3}};
    // Swap vertex buffer inside record via extra helper: use a lambda that
    // binds vb2 explicitly after base bind (overrides binding 0).
    const std::vector<uint8_t> multi_img = run_multi({}, [&]() {
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb2, &off);
        vkCmdDrawMultiEXT(ctx.cb, 2, infos, 1, 0, sizeof(VkMultiDrawInfoEXT));
    });
    const std::vector<uint8_t> single_img = run_multi({}, [&]() {
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb2, &off);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    });
    auto count_drawn = [&](const std::vector<uint8_t>& px) {
        size_t n = 0;
        for (size_t i = 0; i < px.size(); i += 4)
            if (px[i] || px[i + 1] || px[i + 2]) ++n;
        return n;
    };
    EXPECT(count_drawn(multi_img) > count_drawn(single_img) + 50,
           "vkCmdDrawMultiEXT executes both triangles");
    // Indexed multi-draw equals non-indexed multi-draw.
    std::vector<uint16_t> idx = {0, 1, 2, 3, 4, 5};
    VkDeviceMemory ib_mem = VK_NULL_HANDLE;
    VkBuffer ib = make_buffer(ctx, idx.size() * 2,
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &ib_mem);
    void* ib_map = nullptr;
    vkMapMemory(ctx.device, ib_mem, 0, VK_WHOLE_SIZE, 0, &ib_map);
    std::memcpy(ib_map, idx.data(), idx.size() * 2);
    vkUnmapMemory(ctx.device, ib_mem);
    VkMultiDrawIndexedInfoEXT iinfos[2] = {{0, 3, 0}, {3, 3, 0}};
    const std::vector<uint8_t> multi_idx_img = run_multi({}, [&]() {
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb2, &off);
        vkCmdBindIndexBuffer(ctx.cb, ib, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawMultiIndexedEXT(ctx.cb, 2, iinfos, 1, 0,
                                 sizeof(VkMultiDrawIndexedInfoEXT), nullptr);
    });
    EXPECT(multi_idx_img == multi_img,
           "vkCmdDrawMultiIndexedEXT matches non-indexed multi-draw byte-exact");
    // Negative matrix: count 65, short/unaligned stride and null array.
    const std::vector<uint8_t> neg_img = run_multi({}, [&]() {
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb2, &off);
        vkCmdDrawMultiEXT(ctx.cb, 65, infos, 1, 0, sizeof(VkMultiDrawInfoEXT));
        vkCmdDrawMultiEXT(ctx.cb, 2, infos, 1, 0, 4);
        vkCmdDrawMultiEXT(ctx.cb, 1, nullptr, 1, 0, sizeof(VkMultiDrawInfoEXT));
        vkCmdDrawMultiIndexedEXT(ctx.cb, 65, iinfos, 1, 0,
                                 sizeof(VkMultiDrawIndexedInfoEXT), nullptr);
    });
    EXPECT(clear_is_black(neg_img),
           "invalid multi-draw arguments are rejected loudly");
    vkDestroyBuffer(ctx.device, ib, nullptr);
    vkFreeMemory(ctx.device, ib_mem, nullptr);
    vkDestroyBuffer(ctx.device, vb2, nullptr);
    vkFreeMemory(ctx.device, vb2_mem, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyImageView(ctx.device, img.view, nullptr);
    vkDestroyImage(ctx.device, img.image, nullptr);
    vkFreeMemory(ctx.device, img.memory, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    std::printf("state_breadth: dynamic state + multi-draw + queries %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// VK_EXT_depth_clip_control bounded negativeOneToOne test (host + RTL).
//
// Covers extension/feature pipeline gating, viewport-state pNext validation,
// clip-space z near/far planes and NDC->window depth mapping, depth
// test/write/clear and 4x MSAA D32 depth resolve.  When outdir is non-null
// (AURORA_VK_DEPTH_CLIP_CONTROL_OUT) every scenario dumps its colour/depth
// attachment(s) for the RefBackend-vs-RTL differential.
bool test_depth_clip_control(GfxContext& ctx, VkRenderPass rp,
                             const char* outdir) {
    Image color, depth;
    if (!create_image(ctx, &color, kW, kH)) return false;
    if (!create_depth_image(ctx, &depth, kW, kH)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_depth_framebuffer(ctx, rp, color, depth, &fb)) return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, 12 * sizeof(DepthVertex),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));

    auto map_bytes = [&](VkDeviceMemory mem, size_t bytes,
                         std::vector<uint8_t>* out) -> bool {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        out->assign(static_cast<const uint8_t*>(p),
                    static_cast<const uint8_t*>(p) + bytes);
        vkUnmapMemory(ctx.device, mem);
        return true;
    };
    auto write_dump = [&](const std::string& name,
                          const std::vector<uint8_t>& bytes) {
        if (!outdir || !*outdir) return;
        std::ofstream f(std::string(outdir) + "/" + name,
                        std::ios::binary);
        if (f) {
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        }
    };
    auto read_color = [&](std::vector<uint8_t>* out) {
        return map_bytes(color.memory,
                         static_cast<size_t>(kW) * kH * 4, out);
    };
    auto read_depth = [&](std::vector<uint8_t>* out) {
        return map_bytes(depth.memory,
                         static_cast<size_t>(kW) * kH * 4, out);
    };
    auto dump_attachments = [&](const std::string& tag) {
        std::vector<uint8_t> px, dp;
        if (read_color(&px)) write_dump(tag + "_color.bin", px);
        if (read_depth(&dp)) write_dump(tag + "_depth.bin", dp);
    };

    auto fill_quad = [](DepthVertex* v, float z, float r, float g, float b,
                        float extent) {
        const float xs[6] = {-extent, extent, extent,
                             -extent, extent, -extent};
        const float ys[6] = {-extent, -extent, extent,
                             -extent, extent, extent};
        for (int i = 0; i < 6; ++i) {
            v[i].pos[0] = xs[i];
            v[i].pos[1] = ys[i];
            v[i].pos[2] = z;
            v[i].color[0] = r;
            v[i].color[1] = g;
            v[i].color[2] = b;
        }
    };
    auto stage_quad = [&](float z, float r, float g, float b,
                          float extent = 0.5f) {
        DepthVertex v[6];
        fill_quad(v, z, r, g, b, extent);
        std::memcpy(vb_map, v, sizeof v);
        return 6u;
    };
    auto draw_scene = [&](VkPipeline pipeline, uint32_t count,
                          float clear_depth, float clear_r = 0.0f,
                          float clear_g = 0.0f,
                          float clear_b = 0.0f) -> bool {
        if (!run_commands(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[0] = clear_r;
        clears[0].color.float32[1] = clear_g;
        clears[0].color.float32[2] = clear_b;
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = clear_depth;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, count, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        return submit(ctx);
    };
    auto draw_pair = [&](VkPipeline pipeline, float clear_depth,
                         float z0, float r0, float g0, float b0,
                         float z1, float r1, float g1, float b1) -> bool {
        DepthVertex v[12];
        fill_quad(&v[0], z0, r0, g0, b0, 0.5f);
        fill_quad(&v[6], z1, r1, g1, b1, 0.5f);
        std::memcpy(vb_map, v, sizeof v);
        if (!run_commands(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = clear_depth;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdDraw(ctx.cb, 6, 1, 6, 0);
        vkCmdEndRenderPass(ctx.cb);
        return submit(ctx);
    };

    const size_t center =
        (static_cast<size_t>(kH / 2) * kW + kW / 2) * 4;
    auto pixel_is = [&](const std::vector<uint8_t>& px, size_t off, int r,
                        int g, int b) {
        return px.size() > off + 3 && px[off + 0] == r &&
               px[off + 1] == g && px[off + 2] == b &&
               px[off + 3] == 255;
    };
    auto drawn_pixels = [&](const std::vector<uint8_t>& px) {
        size_t n = 0;
        for (size_t i = 0; i + 3 < px.size(); i += 4)
            if (px[i] || px[i + 1] || px[i + 2]) ++n;
        return n;
    };
    auto depth_at = [&](const std::vector<uint8_t>& dp, size_t off) {
        float d = 0.0f;
        if (dp.size() > off + 3) std::memcpy(&d, dp.data() + off, 4);
        return d;
    };

    VkPipelineViewportDepthClipControlCreateInfoEXT dc_false{};
    dc_false.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT;
    dc_false.negativeOneToOne = VK_FALSE;
    VkPipelineViewportDepthClipControlCreateInfoEXT dc_true = dc_false;
    dc_true.negativeOneToOne = VK_TRUE;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_enabled{};
    dclip_enabled.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT;
    dclip_enabled.depthClipEnable = VK_TRUE;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_disabled =
        dclip_enabled;
    dclip_disabled.depthClipEnable = VK_FALSE;

    auto make_pipe = [&](VkPipeline* out, const void* pnext, bool depth_test,
                         bool depth_write, VkCompareOp compare,
                         VkSampleCountFlagBits samples, bool dyn,
                         VkFormat color_fmt, VkFormat depth_fmt,
                         VkResult* result = nullptr,
                         const void* raster_pnext = nullptr) -> bool {
        return create_depth_pipeline(
            ctx, rp, out, depth_test, depth_write, compare, false, false,
            {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f, nullptr,
            samples, pnext, dyn, color_fmt, depth_fmt, result, raster_pnext);
    };

    bool ok = true;
    VkPipeline p_false_write = VK_NULL_HANDLE;
    VkPipeline p_true_write = VK_NULL_HANDLE;
    VkPipeline p_true_less = VK_NULL_HANDLE;
    VkPipeline p_dclip_true = VK_NULL_HANDLE;
    VkPipeline p_dclip_false = VK_NULL_HANDLE;
    VkPipeline p_dclip_false_neg = VK_NULL_HANDLE;
    VkPipeline p_dclip_true_neg = VK_NULL_HANDLE;
    VkPipeline p_clamp_dclip_true = VK_NULL_HANDLE;
    VkPipeline p_clamp_dclip_false = VK_NULL_HANDLE;
    ok = ok && make_pipe(&p_false_write, &dc_false, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
    ok = ok && make_pipe(&p_true_write, &dc_true, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
    ok = ok && make_pipe(&p_true_less, &dc_true, true, true,
                         VK_COMPARE_OP_LESS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED);
    ok = ok && make_pipe(&p_dclip_true, nullptr, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
                         nullptr, &dclip_enabled);
    ok = ok && make_pipe(&p_dclip_false, nullptr, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
                         nullptr, &dclip_disabled);
    ok = ok && make_pipe(&p_dclip_false_neg, &dc_true, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
                         nullptr, &dclip_disabled);
    ok = ok && make_pipe(&p_dclip_true_neg, &dc_true, true, true,
                         VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT, false,
                         VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED,
                         nullptr, &dclip_enabled);
    {
        VkResult r = VK_SUCCESS;
        ok = ok && create_depth_pipeline(
                       ctx, rp, &p_clamp_dclip_true, true, true,
                       VK_COMPARE_OP_ALWAYS, false, false,
                       {{0, 0}, {kW, kH}}, 0.0f, 1.0f, true, false, 0.0f,
                       nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r,
                       &dclip_enabled);
        ok = ok && create_depth_pipeline(
                       ctx, rp, &p_clamp_dclip_false, true, true,
                       VK_COMPARE_OP_ALWAYS, false, false,
                       {{0, 0}, {kW, kH}}, 0.0f, 1.0f, true, false, 0.0f,
                       nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r,
                       &dclip_disabled);
    }
    if (!ok) {
        vkUnmapMemory(ctx.device, vb_mem);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        return false;
    }

    // ---- depth mapping (clip-space z -> window depth) ---------------------
    struct DepthCase {
        const char* name;
        VkPipeline pipe;
        bool neg;
        float z;
        float expect;
        int r, g, b;
    };
    const DepthCase depth_cases[] = {
        {"default_z0", p_false_write, false, 0.0f, 0.0f, 0, 255, 0},
        {"default_z05", p_false_write, false, 0.5f, 0.5f, 0, 0, 255},
        {"default_z1", p_false_write, false, 1.0f, 1.0f, 255, 0, 0},
        {"true_znear", p_true_write, true, -1.0f, 0.0f, 255, 0, 255},
        {"true_zneg05", p_true_write, true, -0.5f, 0.25f, 0, 255, 0},
        {"true_z0", p_true_write, true, 0.0f, 0.5f, 0, 0, 255},
        {"true_z05", p_true_write, true, 0.5f, 0.75f, 255, 255, 0},
        {"true_zfar", p_true_write, true, 1.0f, 1.0f, 0, 255, 255},
    };
    for (const DepthCase& c : depth_cases) {
        const float clear_depth = 0.125f;
        if (!draw_scene(c.pipe, stage_quad(c.z, c.r / 255.0f,
                                           c.g / 255.0f, c.b / 255.0f),
                        clear_depth))
            return false;
        std::vector<uint8_t> px, dp;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(pixel_is(px, center, c.r, c.g, c.b),
               (std::string("depth mapping colour ") + c.name).c_str());
        const float got = depth_at(dp, center);
        EXPECT(std::fabs(got - c.expect) < 1e-4f,
               (std::string("depth mapping value ") + c.name + " got " +
                std::to_string(got) + " want " + std::to_string(c.expect))
                   .c_str());
        const float corner = depth_at(dp, 0);
        EXPECT(std::fabs(corner - clear_depth) < 1e-6f,
               (std::string("depth clear outside draw ") + c.name).c_str());
        dump_attachments(c.name);
    }

    // ---- near/far clip planes and crossing-triangle clipping --------------
    {
        const float clear_depth = 0.125f;
        // Default near clip: z=-0.5 is discarded entirely.
        if (!draw_scene(p_false_write,
                        stage_quad(-0.5f, 0.0f, 1.0f, 0.0f), clear_depth))
            return false;
        std::vector<uint8_t> px, dp;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(drawn_pixels(px) == 0,
               "negativeOneToOne=false clips z=-0.5 at the near plane");
        EXPECT(std::fabs(depth_at(dp, center) - clear_depth) < 1e-6f,
               "clipped default near geometry leaves clear depth");
        dump_attachments("false_near_clip");

        // Far clip applies to both modes.
        for (int mode = 0; mode < 2; ++mode) {
            VkPipeline pipe = mode ? p_true_write : p_false_write;
            if (!draw_scene(pipe, stage_quad(1.5f, 1.0f, 0.0f, 0.0f),
                            clear_depth))
                return false;
            std::vector<uint8_t> cpx, cdp;
            if (!read_color(&cpx) || !read_depth(&cdp)) return false;
            EXPECT(drawn_pixels(cpx) == 0,
                   (std::string("far-plane z=1.5 clipped (neg=") +
                    (mode ? "true" : "false") + ")")
                       .c_str());
            dump_attachments(mode ? "true_far_clip"
                                  : "false_far_clip");
        }
        // negativeOneToOne=true clips z=-1.5 at its near plane z=-w.
        if (!draw_scene(p_true_write,
                        stage_quad(-1.5f, 0.0f, 1.0f, 1.0f), clear_depth))
            return false;
        std::vector<uint8_t> px_clip, dp_clip;
        if (!read_color(&px_clip) || !read_depth(&dp_clip)) return false;
        EXPECT(drawn_pixels(px_clip) == 0,
               "negativeOneToOne=true clips z=-1.5 at the near plane");
        dump_attachments("true_near_clip");

        // Crossing the near plane: one vertex at z=-0.5, two at z=0.5.
        auto stage_cross = [&](float z_out, float z_in) {
            DepthVertex v[3] = {
                {{0.0f, 0.8f, z_out}, {0.0f, 1.0f, 0.0f}},
                {{-0.8f, -0.8f, z_in}, {0.0f, 1.0f, 0.0f}},
                {{0.8f, -0.8f, z_in}, {0.0f, 1.0f, 0.0f}},
            };
            std::memcpy(vb_map, v, sizeof v);
            return 3u;
        };
        if (!draw_scene(p_false_write, stage_cross(-0.5f, 0.5f),
                        clear_depth))
            return false;
        std::vector<uint8_t> default_cross;
        if (!read_color(&default_cross)) return false;
        const size_t default_count = drawn_pixels(default_cross);
        EXPECT(default_count > 0 && default_count < kW * kH,
               "default mode clips near-crossing triangle to a partial "
               "polygon");
        dump_attachments("false_near_cross");
        if (!draw_scene(p_true_write, stage_cross(-0.5f, 0.5f),
                        clear_depth))
            return false;
        std::vector<uint8_t> true_cross;
        if (!read_color(&true_cross)) return false;
        const size_t true_count = drawn_pixels(true_cross);
        EXPECT(true_count > default_count,
               "negativeOneToOne=true keeps the z=-0.5 vertex inside the "
               "clip volume");
        dump_attachments("true_near_cross");
        // Crossing the far plane clips partially in both modes.
        for (int mode = 0; mode < 2; ++mode) {
            VkPipeline pipe = mode ? p_true_write : p_false_write;
            if (!draw_scene(pipe, stage_cross(1.5f, 0.5f), clear_depth))
                return false;
            std::vector<uint8_t> cpx;
            if (!read_color(&cpx)) return false;
            const size_t count = drawn_pixels(cpx);
            EXPECT(count > 0 && count < kW * kH,
                   (std::string("far-crossing triangle clips partially "
                                "(neg=") +
                    (mode ? "true" : "false") + ")")
                       .c_str());
            dump_attachments(mode ? "true_far_cross"
                                  : "false_far_cross");
        }
    }

    // ---- VK_EXT_depth_clip_enable and negativeOneToOne composition ------
    {
        const float clear_depth = 0.125f;
        auto run_clip = [&](VkPipeline pipe, float z, bool expect_drawn,
                            float expect_depth, const char* tag) -> bool {
            if (!draw_scene(pipe, stage_quad(z, 0.0f, 1.0f, 0.0f),
                            clear_depth))
                return false;
            std::vector<uint8_t> px, dp;
            if (!read_color(&px) || !read_depth(&dp)) return false;
            if (expect_drawn) {
                EXPECT(drawn_pixels(px) > 0 &&
                           pixel_is(px, center, 0, 255, 0),
                       (std::string(tag) + " draws the green quad").c_str());
                EXPECT(std::fabs(depth_at(dp, center) - expect_depth) < 1e-4f,
                       (std::string(tag) + " writes clamped/mapped depth")
                           .c_str());
            } else {
                EXPECT(drawn_pixels(px) == 0,
                       (std::string(tag) + " clips the quad").c_str());
                EXPECT(std::fabs(depth_at(dp, center) - clear_depth) < 1e-6f,
                       (std::string(tag) + " preserves clear depth").c_str());
            }
            dump_attachments(tag);
            return true;
        };
        if (!run_clip(p_dclip_true, 1.5f, false, 0.0f,
                      "dclip_true_far_clip") ||
            !run_clip(p_dclip_true, -0.5f, false, 0.0f,
                      "dclip_true_near_clip") ||
            !run_clip(p_dclip_false, 1.5f, true, 1.0f,
                      "dclip_false_far_clamp") ||
            !run_clip(p_dclip_false, -0.5f, true, 0.0f,
                      "dclip_false_near_clamp") ||
            !run_clip(p_dclip_false_neg, -1.5f, true, 0.0f,
                      "dclip_false_neg_far_clamp") ||
            !run_clip(p_dclip_false_neg, -0.5f, true, 0.25f,
                      "dclip_false_neg_depth_map") ||
            !run_clip(p_dclip_true_neg, -1.5f, false, 0.0f,
                      "dclip_true_neg_near_clip") ||
            !run_clip(p_dclip_true_neg, -0.5f, true, 0.25f,
                      "dclip_true_neg_inside") ||
            !run_clip(p_clamp_dclip_true, 1.5f, false, 0.0f,
                      "depthclamp_dclip_true_clip") ||
            !run_clip(p_clamp_dclip_false, 1.5f, true, 1.0f,
                      "depthclamp_dclip_false_clamp"))
            return false;
    }

    // ---- depth test / write / clear interaction ---------------------------
    {
        const int green_c[3] = {0, 255, 0};
        const int red_c[3] = {255, 0, 0};
        // Far then near with LESS: near (z=-0.5 -> depth .25) wins over far
        // (z=0.5 -> depth .75) in one render pass.
        if (!draw_pair(p_true_less, 1.0f,
                       0.5f, 1.0f, 0.0f, 0.0f,
                       -0.5f, 0.0f, 1.0f, 0.0f))
            return false;
        std::vector<uint8_t> px, dp;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(pixel_is(px, center, green_c[0], green_c[1], green_c[2]),
               "true mode depth LESS keeps the nearer transformed depth");
        EXPECT(std::fabs(depth_at(dp, center) - 0.25f) < 1e-4f,
               "depth buffer writes the winning 0.25 depth");
        EXPECT(std::fabs(depth_at(dp, 0) - 1.0f) < 1e-6f,
               "depth clear outside the draw is preserved");
        dump_attachments("true_depth_less_far_near");

        // Near then far: the far draw must be rejected by LESS.
        if (!draw_pair(p_true_less, 1.0f,
                       -0.5f, 0.0f, 1.0f, 0.0f,
                       0.5f, 1.0f, 0.0f, 0.0f))
            return false;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(pixel_is(px, center, green_c[0], green_c[1], green_c[2]),
               "true mode far draw fails LESS against the near depth");
        EXPECT(std::fabs(depth_at(dp, center) - 0.25f) < 1e-4f,
               "rejected far draw does not overwrite depth");
        dump_attachments("true_depth_less_near_far");

        // Equal-depth reject: z=0 maps to 0.5 under negativeOneToOne.  Use
        // the 24-bit grid value 0x7FFFFF/16777215 (float 0x3effffff) as the
        // clear so the RTL rasterizer's 24-bit floor (0x7FFFFF) equals the
        // RTL clear raw (round of the same grid value) while the host
        // reference keeps clear 0x3effffff and fragment depth 0.5, making
        // both backends reject the equal/just-greater fragment under LESS;
        // z=-0.5 maps to 0.25 and passes.
        const float equal_clear =
            static_cast<float>(0x7FFFFFu) / 16777215.0f;
        if (!draw_scene(p_true_less,
                        stage_quad(0.0f, 1.0f, 0.0f, 0.0f), equal_clear,
                        0.0f, 0.0f, 1.0f))
            return false;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(pixel_is(px, center, 0, 0, 255),
               "depth clear 0x7FFFFF rejects equal z=0 (depth 0.5) under "
               "LESS");
        EXPECT(std::fabs(depth_at(dp, center) - equal_clear) < 1e-6f,
               "rejected equal-depth fragment preserves cleared depth");
        dump_attachments("true_clear_reject");
        if (!draw_scene(p_true_less,
                        stage_quad(-0.5f, 0.0f, 1.0f, 0.0f), equal_clear,
                        0.0f, 0.0f, 1.0f))
            return false;
        if (!read_color(&px) || !read_depth(&dp)) return false;
        EXPECT(pixel_is(px, center, 0, 255, 0),
               "depth 0.25 passes LESS against the 0x7FFFFF clear");
        EXPECT(std::fabs(depth_at(dp, center) - 0.25f) < 1e-4f,
               "passing fragment overwrites cleared depth with 0.25");
        (void)red_c;
    }

    // ---- 4x MSAA D32 depth resolve semantics ------------------------------
    {
        Image c4, d4, dr;
        if (!create_image_format(ctx, &c4, kW, kH,
                                 VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT,
                                 VK_SAMPLE_COUNT_4_BIT) ||
            !create_image_format(ctx, &d4, kW, kH, VK_FORMAT_D32_SFLOAT,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT,
                                 VK_SAMPLE_COUNT_4_BIT) ||
            !create_image_format(ctx, &dr, kW, kH, VK_FORMAT_D32_SFLOAT,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT)) {
            return false;
        }
        VkPipeline p_dyn_true = VK_NULL_HANDLE;
        VkPipeline p_dyn_false = VK_NULL_HANDLE;
        if (!make_pipe(&p_dyn_true, &dc_true, true, true,
                       VK_COMPARE_OP_LESS, VK_SAMPLE_COUNT_4_BIT, true,
                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT) ||
            !make_pipe(&p_dyn_false, &dc_false, true, true,
                       VK_COMPARE_OP_LESS, VK_SAMPLE_COUNT_4_BIT, true,
                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT)) {
            return false;
        }
        auto resolve_case = [&](VkPipeline pipe, const std::string& tag,
                                float expect) {
            stage_quad(0.0f, 0.0f, 1.0f, 0.0f, 1.0f);
            if (!run_commands(ctx)) return false;
            VkRenderingAttachmentInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca.imageView = c4.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color.float32[3] = 1.0f;
            VkRenderingAttachmentInfo da{};
            da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            da.imageView = d4.view;
            da.imageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            da.resolveImageView = dr.view;
            da.resolveImageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil.depth = 0.875f;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {kW, kH}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(ctx.cb, &ri);
            VkDeviceSize offset = 0;
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
            vkCmdDraw(ctx.cb, 6, 1, 0, 0);
            vkCmdEndRendering(ctx.cb);
            if (!submit(ctx)) return false;
            std::vector<uint8_t> bytes;
            if (!map_bytes(dr.memory,
                           static_cast<size_t>(kW) * kH * 4, &bytes))
                return false;
            write_dump(tag + ".bin", bytes);
            bool all = true;
            for (size_t i = 0; i + 3 < bytes.size(); i += 4) {
                float d = 0.0f;
                std::memcpy(&d, bytes.data() + i, 4);
                if (std::fabs(d - expect) > 1e-4f) all = false;
            }
            EXPECT(all, ("4x D32 depth resolve AVERAGE = " +
                         std::to_string(expect) + " (" + tag + ")")
                            .c_str());
            return true;
        };
        if (!resolve_case(p_dyn_true, "resolve_depth_true", 0.5f) ||
            !resolve_case(p_dyn_false, "resolve_depth_false", 0.0f))
            return false;
        vkDestroyPipeline(ctx.device, p_dyn_true, nullptr);
        vkDestroyPipeline(ctx.device, p_dyn_false, nullptr);
        vkDestroyImageView(ctx.device, c4.view, nullptr);
        vkDestroyImage(ctx.device, c4.image, nullptr);
        vkFreeMemory(ctx.device, c4.memory, nullptr);
        vkDestroyImageView(ctx.device, d4.view, nullptr);
        vkDestroyImage(ctx.device, d4.image, nullptr);
        vkFreeMemory(ctx.device, d4.memory, nullptr);
        vkDestroyImageView(ctx.device, dr.view, nullptr);
        vkDestroyImage(ctx.device, dr.image, nullptr);
        vkFreeMemory(ctx.device, dr.memory, nullptr);
    }

    // ---- pipeline pNext validation and feature/extension gating -----------
    {
        VkResult r = VK_SUCCESS;
        VkPipeline bad = VK_NULL_HANDLE;
        VkPipelineViewportDepthClipControlCreateInfoEXT bad_bool = dc_true;
        bad_bool.negativeOneToOne = static_cast<VkBool32>(2);
        EXPECT(!make_pipe(&bad, &bad_bool, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "non-boolean negativeOneToOne rejected");
        VkPipelineViewportDepthClipControlCreateInfoEXT dup_a = dc_false;
        VkPipelineViewportDepthClipControlCreateInfoEXT dup_b = dc_true;
        dup_a.pNext = &dup_b;
        bad = VK_NULL_HANDLE;
        EXPECT(!make_pipe(&bad, &dup_a, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "duplicate depth clip control pNext rejected");
        VkPipelineColorBlendStateCreateInfo unknown{};
        unknown.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        bad = VK_NULL_HANDLE;
        EXPECT(!make_pipe(&bad, &unknown, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r) &&
                   r == VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "unsupported viewport-state pNext rejected loudly");

        // Rasterization-state pNext validation for VK_EXT_depth_clip_enable.
        VkPipelineRasterizationDepthClipStateCreateInfoEXT bad_raster_bool =
            dclip_enabled;
        bad_raster_bool.depthClipEnable = static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT(!make_pipe(&bad, nullptr, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r, &bad_raster_bool) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "non-boolean raster depthClipEnable rejected");
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dup_raster_a =
            dclip_enabled;
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dup_raster_b =
            dclip_disabled;
        dup_raster_a.pNext = &dup_raster_b;
        bad = VK_NULL_HANDLE;
        EXPECT(!make_pipe(&bad, nullptr, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r, &dup_raster_a) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "duplicate raster depth clip pNext rejected");
        VkPipelineMultisampleStateCreateInfo unknown_raster{};
        unknown_raster.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        bad = VK_NULL_HANDLE;
        EXPECT(!make_pipe(&bad, nullptr, false, true,
                          VK_COMPARE_OP_ALWAYS, VK_SAMPLE_COUNT_1_BIT,
                          false, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_FORMAT_UNDEFINED, &r, &unknown_raster) &&
                   r == VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "unsupported rasterization-state pNext rejected loudly");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto probe_device = [&](bool enable_ext, bool enable_feature,
                                VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            const char* exts[] = {"VK_EXT_depth_clip_control"};
            VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
            dcc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
            dcc.depthClipControl = enable_feature ? VK_TRUE : VK_FALSE;
            VkPhysicalDeviceFeatures2 pf2{};
            pf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            if (enable_feature) pf2.pNext = &dcc;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = enable_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = enable_ext ? exts : nullptr;
            dci.pNext = enable_feature ? static_cast<void*>(&pf2) : nullptr;
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        VkDevice no_ext = VK_NULL_HANDLE;
        VK_CHECK(probe_device(false, false, &no_ext));
        VkDevice no_feat = VK_NULL_HANDLE;
        VK_CHECK(probe_device(true, false, &no_feat));
        VkDevice with_feat = VK_NULL_HANDLE;
        VK_CHECK(probe_device(true, true, &with_feat));
        VkResult r_noext = VK_SUCCESS;
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = no_ext;
            VkPipeline p = VK_NULL_HANDLE;
            const bool made = create_depth_pipeline(
                tc, rp, &p, false, true, VK_COMPARE_OP_ALWAYS, false, false,
                {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f, nullptr,
                VK_SAMPLE_COUNT_1_BIT, &dc_false, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_noext);
            EXPECT(!made && r_noext == VK_ERROR_FEATURE_NOT_PRESENT && p == nullptr,
                   "depth clip control pNext requires the extension");
            if (p) vkDestroyPipeline(no_ext, p, nullptr);
        }
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = no_feat;
            VkPipeline p_false = VK_NULL_HANDLE;
            VkResult r_false = VK_SUCCESS;
            const bool made_false = create_depth_pipeline(
                tc, rp, &p_false, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, &dc_false, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_false);
            EXPECT(made_false && p_false != VK_NULL_HANDLE,
                   "negativeOneToOne=false accepted with extension alone");
            if (p_false) vkDestroyPipeline(no_feat, p_false, nullptr);
            VkPipeline p_true = VK_NULL_HANDLE;
            VkResult r_true = VK_SUCCESS;
            const bool made_true = create_depth_pipeline(
                tc, rp, &p_true, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, &dc_true, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_true);
            EXPECT(!made_true && r_true == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_true == nullptr,
                   "negativeOneToOne=true requires the depthClipControl "
                   "feature");
            if (p_true) vkDestroyPipeline(no_feat, p_true, nullptr);
        }
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = with_feat;
            VkPipeline p_true = VK_NULL_HANDLE;
            VkResult r_true = VK_SUCCESS;
            const bool made_true = create_depth_pipeline(
                tc, rp, &p_true, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, &dc_true, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_true);
            EXPECT(made_true && p_true != VK_NULL_HANDLE,
                   "negativeOneToOne=true accepted with extension+feature");
            if (p_true) vkDestroyPipeline(with_feat, p_true, nullptr);
        }
        vkDestroyDevice(no_ext, nullptr);
        vkDestroyDevice(no_feat, nullptr);
        vkDestroyDevice(with_feat, nullptr);
    }
    // VK_EXT_depth_clip_enable static pNext gating: extension is required for
    // the structure, non-default FALSE requires the depthClipEnable feature.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto probe_dce_device = [&](bool enable_ext, bool enable_feature,
                                    VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            const char* exts[] = {"VK_EXT_depth_clip_enable"};
            VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
            dce.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
            dce.depthClipEnable = enable_feature ? VK_TRUE : VK_FALSE;
            VkPhysicalDeviceFeatures2 pf2{};
            pf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            if (enable_feature) pf2.pNext = &dce;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = enable_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = enable_ext ? exts : nullptr;
            dci.pNext = enable_feature ? static_cast<void*>(&pf2) : nullptr;
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        VkDevice no_ext = VK_NULL_HANDLE;
        VK_CHECK(probe_dce_device(false, false, &no_ext));
        VkDevice no_feat = VK_NULL_HANDLE;
        VK_CHECK(probe_dce_device(true, false, &no_feat));
        VkDevice with_feat = VK_NULL_HANDLE;
        VK_CHECK(probe_dce_device(true, true, &with_feat));
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = no_ext;
            VkPipeline p = VK_NULL_HANDLE;
            VkResult rr = VK_SUCCESS;
            const bool made = create_depth_pipeline(
                tc, rp, &p, false, true, VK_COMPARE_OP_ALWAYS, false, false,
                {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f, nullptr,
                VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &rr,
                &dclip_disabled);
            EXPECT(!made && rr == VK_ERROR_FEATURE_NOT_PRESENT && p == nullptr,
                   "depth clip enable pNext requires the extension");
            if (p) vkDestroyPipeline(no_ext, p, nullptr);
        }
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = no_feat;
            VkPipeline p_true = VK_NULL_HANDLE;
            VkResult r_true = VK_SUCCESS;
            const bool made_true = create_depth_pipeline(
                tc, rp, &p_true, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_true,
                &dclip_enabled);
            EXPECT(made_true && p_true != VK_NULL_HANDLE,
                   "depthClipEnable=TRUE accepted with extension alone");
            if (p_true) vkDestroyPipeline(no_feat, p_true, nullptr);
            VkPipeline p_false = VK_NULL_HANDLE;
            VkResult r_false = VK_SUCCESS;
            const bool made_false = create_depth_pipeline(
                tc, rp, &p_false, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_false,
                &dclip_disabled);
            EXPECT(!made_false && r_false == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_false == nullptr,
                   "depthClipEnable=FALSE requires the depthClipEnable "
                   "feature");
            if (p_false) vkDestroyPipeline(no_feat, p_false, nullptr);
        }
        {
            GfxContext tc;
            tc.phys = ctx.phys;
            tc.device = with_feat;
            VkPipeline p_false = VK_NULL_HANDLE;
            VkResult r_false = VK_SUCCESS;
            const bool made_false = create_depth_pipeline(
                tc, rp, &p_false, false, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, &r_false,
                &dclip_disabled);
            EXPECT(made_false && p_false != VK_NULL_HANDLE,
                   "depthClipEnable=FALSE accepted with extension+feature");
            if (p_false) vkDestroyPipeline(with_feat, p_false, nullptr);
        }
        vkDestroyDevice(no_ext, nullptr);
        vkDestroyDevice(no_feat, nullptr);
        vkDestroyDevice(with_feat, nullptr);
    }

    vkUnmapMemory(ctx.device, vb_mem);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipeline(ctx.device, p_false_write, nullptr);
    vkDestroyPipeline(ctx.device, p_true_write, nullptr);
    vkDestroyPipeline(ctx.device, p_true_less, nullptr);
    vkDestroyPipeline(ctx.device, p_dclip_true, nullptr);
    vkDestroyPipeline(ctx.device, p_dclip_false, nullptr);
    vkDestroyPipeline(ctx.device, p_dclip_false_neg, nullptr);
    vkDestroyPipeline(ctx.device, p_dclip_true_neg, nullptr);
    vkDestroyPipeline(ctx.device, p_clamp_dclip_true, nullptr);
    vkDestroyPipeline(ctx.device, p_clamp_dclip_false, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}

// VK_EXT_depth_bias_control static/dynamic representation, exact flag,
// 4x MSAA resolve, reset and secondary command-buffer coverage (host + RTL).
bool test_depth_bias_control(GfxContext& ctx, const char* outdir) {
    auto map_bytes = [&](VkDeviceMemory mem, size_t bytes,
                         std::vector<uint8_t>* out) -> bool {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        out->assign(static_cast<const uint8_t*>(p),
                    static_cast<const uint8_t*>(p) + bytes);
        vkUnmapMemory(ctx.device, mem);
        return true;
    };
    auto write_dump = [&](const std::string& name,
                          const std::vector<uint8_t>& bytes) {
        if (!outdir || !*outdir) return;
        std::ofstream f(std::string(outdir) + "/" + name,
                        std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
    };
    auto depth_bpp = [](VkFormat fmt) -> size_t {
        return fmt == VK_FORMAT_D16_UNORM ? 2u
               : fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8u
                                                    : 4u;
    };
    auto depth_norm = [](const std::vector<uint8_t>& raw, VkFormat fmt,
                         uint32_t x, uint32_t y) -> double {
        const size_t pix = static_cast<size_t>(y) * kW + x;
        if (fmt == VK_FORMAT_D32_SFLOAT ||
            fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            float d = 0.0f;
            const size_t off =
                pix * (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8u : 4u);
            std::memcpy(&d, raw.data() + off, 4);
            return d;
        }
        if (fmt == VK_FORMAT_D16_UNORM) {
            uint16_t v = 0;
            std::memcpy(&v, raw.data() + pix * 2, 2);
            return static_cast<double>(v) / 65535.0;
        }
        uint32_t w = 0;
        std::memcpy(&w, raw.data() + pix * 4, 4);
        return static_cast<double>(w & 0xFFFFFFu) / 16777215.0;
    };
    auto green_at = [](const std::vector<uint8_t>& px, uint32_t x,
                       uint32_t y) {
        const size_t off = (static_cast<size_t>(y) * kW + x) * 4;
        return px.size() > off + 3 && px[off] == 0 && px[off + 1] == 255 &&
               px[off + 2] == 0 && px[off + 3] == 255;
    };
    DepthVertex quad[6]{};
    const float qp[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                            {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        quad[i].pos[0] = qp[i][0];
        quad[i].pos[1] = qp[i][1];
        quad[i].pos[2] = 0.25f;
        quad[i].color[0] = 0.0f;
        quad[i].color[1] = 1.0f;
        quad[i].color[2] = 0.0f;
    }
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof quad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vb_mem);
    if (!vb) return false;
    void* vmap = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vmap));
    std::memcpy(vmap, quad, sizeof quad);
    vkUnmapMemory(ctx.device, vb_mem);

    auto render_dyn = [&](const std::string& name, VkFormat dfmt,
                          VkSampleCountFlagBits samples,
                          const void* raster_pnext, float constant,
                          bool dynamic_bias, double expect_depth) -> bool {
        const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        const bool msaa = samples != VK_SAMPLE_COUNT_1_BIT;
        const size_t depth_bytes =
            static_cast<size_t>(kW) * kH * depth_bpp(dfmt);
        Image color{}, depth{}, cres{}, dres{};
        if (!create_image_format(ctx, &color, kW, kH, cfmt,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, samples) ||
            !create_image_format(ctx, &depth, kW, kH, dfmt,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT, samples))
            return false;
        if (msaa) {
            if (!create_image_format(ctx, &cres, kW, kH, cfmt,
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT) ||
                !create_image_format(ctx, &dres, kW, kH, dfmt,
                                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                     VK_IMAGE_ASPECT_DEPTH_BIT))
                return false;
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        std::vector<VkDynamicState> dyn;
        if (dynamic_bias) {
            dyn = {VK_DYNAMIC_STATE_DEPTH_BIAS,
                   VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE};
        }
        if (!create_depth_pipeline(
                ctx, VK_NULL_HANDLE, &pipe, true, true,
                VK_COMPARE_OP_ALWAYS, false, false, {{0, 0}, {kW, kH}},
                0.0f, 1.0f, false, true, constant, nullptr, samples,
                nullptr, true, cfmt, dfmt, nullptr, raster_pnext,
                dynamic_bias ? &dyn : nullptr)) {
            return false;
        }
        if (!run_commands(ctx)) return false;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (msaa) {
            ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            ca.resolveImageView = cres.view;
            ca.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        ca.clearValue.color.float32[0] = 32.0f / 255.0f;
        ca.clearValue.color.float32[1] = 64.0f / 255.0f;
        ca.clearValue.color.float32[2] = 96.0f / 255.0f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (msaa) {
            da.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            da.resolveImageView = dres.view;
            da.resolveImageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        da.clearValue.depthStencil.depth = 0.95f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        if (dynamic_bias) {
            VkDepthBiasInfoEXT info{};
            info.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT;
            info.depthBiasConstantFactor = constant;
            VkDepthBiasRepresentationInfoEXT rep{};
            rep.sType =
                VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
            rep.depthBiasRepresentation =
                VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT;
            info.pNext = &rep;
            vkCmdSetDepthBias2EXT(ctx.cb, &info);
            vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
        }
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> px, dp;
        if (!map_bytes(msaa ? cres.memory : color.memory,
                       static_cast<size_t>(kW) * kH * 4, &px) ||
            !map_bytes(msaa ? dres.memory : depth.memory, depth_bytes, &dp))
            return false;
        EXPECT(green_at(px, kW / 2, kH / 2),
               (name + " writes green").c_str());
        EXPECT(std::fabs(depth_norm(dp, dfmt, kW / 2, kH / 2) -
                         expect_depth) < 2e-4,
               (name + " exact depth").c_str());
        write_dump(name + "_color.bin", px);
        write_dump(name + "_depth.bin", dp);
        vkResetCommandBuffer(ctx.cb, 0);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, depth.view, nullptr);
        vkDestroyImage(ctx.device, depth.image, nullptr);
        vkFreeMemory(ctx.device, depth.memory, nullptr);
        if (msaa) {
            vkDestroyImageView(ctx.device, cres.view, nullptr);
            vkDestroyImage(ctx.device, cres.image, nullptr);
            vkFreeMemory(ctx.device, cres.memory, nullptr);
            vkDestroyImageView(ctx.device, dres.view, nullptr);
            vkDestroyImage(ctx.device, dres.image, nullptr);
            vkFreeMemory(ctx.device, dres.memory, nullptr);
        }
        return true;
    };

    VkDepthBiasRepresentationInfoEXT rep_float{};
    rep_float.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
    rep_float.depthBiasRepresentation =
        VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT;
    VkDepthBiasRepresentationInfoEXT rep_unorm{};
    rep_unorm.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
    rep_unorm.depthBiasRepresentation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
    VkDepthBiasRepresentationInfoEXT rep_exact{};
    rep_exact.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
    rep_exact.depthBiasRepresentation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    rep_exact.depthBiasExact = VK_TRUE;

    bool ok = true;
    ok = render_dyn("dbc_float_d24s8", VK_FORMAT_D24_UNORM_S8_UINT,
                    VK_SAMPLE_COUNT_1_BIT, &rep_float, 0.125f, false,
                    0.375) &&
         ok;
    ok = render_dyn("dbc_unorm_d32s8", VK_FORMAT_D32_SFLOAT_S8_UINT,
                    VK_SAMPLE_COUNT_1_BIT, &rep_unorm, 1048576.0f, false,
                    0.3125) &&
         ok;
    ok = render_dyn("dbc_exact_d24s8", VK_FORMAT_D24_UNORM_S8_UINT,
                    VK_SAMPLE_COUNT_1_BIT, &rep_exact, 0.5f, false,
                    0.25) &&
         ok;
    ok = render_dyn("dbc_msaa4_float_d24s8",
                    VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT,
                    &rep_float, 0.125f, false, 0.375) &&
         ok;
    ok = render_dyn("dbc_msaa4_float_d32s8",
                    VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_4_BIT,
                    &rep_float, 0.125f, false, 0.375) &&
         ok;
    ok = render_dyn("dbc_dynamic_float_d24s8",
                    VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT,
                    nullptr, 0.125f, true, 0.375) &&
         ok;

    // Pipeline pNext validation on the extension-enabled device.
    {
        VkPipeline bad = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        VkDepthBiasRepresentationInfoEXT badbool = rep_float;
        badbool.depthBiasExact = static_cast<VkBool32>(2);
        EXPECT(!create_depth_pipeline(
                    ctx, VK_NULL_HANDLE, &bad, false, true,
                    VK_COMPARE_OP_ALWAYS, false, false,
                    {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                    nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, true,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    VK_FORMAT_D24_UNORM_S8_UINT, &r, &badbool) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "non-boolean depthBiasExact pNext rejected");
        VkDepthBiasRepresentationInfoEXT badenum = rep_float;
        badenum.depthBiasRepresentation =
            static_cast<VkDepthBiasRepresentationEXT>(42);
        bad = VK_NULL_HANDLE;
        r = VK_SUCCESS;
        EXPECT(!create_depth_pipeline(
                    ctx, VK_NULL_HANDLE, &bad, false, true,
                    VK_COMPARE_OP_ALWAYS, false, false,
                    {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                    nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, true,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    VK_FORMAT_D24_UNORM_S8_UINT, &r, &badenum) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "out-of-range representation enum rejected");
        VkDepthBiasRepresentationInfoEXT dup = rep_float;
        VkDepthBiasRepresentationInfoEXT first = rep_float;
        first.pNext = &dup;
        bad = VK_NULL_HANDLE;
        r = VK_SUCCESS;
        EXPECT(!create_depth_pipeline(
                    ctx, VK_NULL_HANDLE, &bad, false, true,
                    VK_COMPARE_OP_ALWAYS, false, false,
                    {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                    nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, true,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    VK_FORMAT_D24_UNORM_S8_UINT, &r, &first) &&
                   r == VK_ERROR_INITIALIZATION_FAILED &&
                   bad == VK_NULL_HANDLE,
               "duplicate representation pNext rejected");
    }

    // Reset and secondary command-buffer dynamic depth-bias snapshots.
    {
        Image color{}, depth{};
        if (!create_image_format(ctx, &color, kW, kH,
                                 VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT) ||
            !create_depth_image(ctx, &depth, kW, kH))
            return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (!create_depth_render_pass(ctx, &rp) ||
            !create_depth_framebuffer(ctx, rp, color, depth, &fb))
            return false;
        std::vector<VkDynamicState> dyn = {
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE};
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!create_depth_pipeline(
                ctx, rp, &pipe, true, true, VK_COMPARE_OP_ALWAYS, false,
                false, {{0, 0}, {kW, kH}}, 0.0f, 1.0f, false, false, 0.0f,
                nullptr, VK_SAMPLE_COUNT_1_BIT, nullptr, false,
                VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, nullptr,
                nullptr, &dyn))
            return false;
        auto begin_pass = [&](VkCommandBuffer cb) {
            VkClearValue clears[2]{};
            clears[0].color.float32[0] = 32.0f / 255.0f;
            clears[0].color.float32[1] = 64.0f / 255.0f;
            clears[0].color.float32[2] = 96.0f / 255.0f;
            clears[0].color.float32[3] = 1.0f;
            clears[1].depthStencil.depth = 0.95f;
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {kW, kH}};
            rbi.clearValueCount = 2;
            rbi.pClearValues = clears;
            vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        };
        auto read_out = [&](std::vector<uint8_t>* px,
                            std::vector<uint8_t>* dp) {
            return map_bytes(color.memory,
                             static_cast<size_t>(kW) * kH * 4, px) &&
                   map_bytes(depth.memory,
                             static_cast<size_t>(kW) * kH * 4, dp);
        };
        auto set_bias = [&](VkCommandBuffer cb) {
            VkDepthBiasInfoEXT info{};
            info.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT;
            info.depthBiasConstantFactor = 0.125f;
            VkDepthBiasRepresentationInfoEXT rep{};
            rep.sType =
                VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
            rep.depthBiasRepresentation =
                VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT;
            info.pNext = &rep;
            vkCmdSetDepthBias2EXT(cb, &info);
            vkCmdSetDepthBiasEnable(cb, VK_TRUE);
        };
        // Reset clears the dynamic depth bias values: the next draw rejects.
        if (!run_commands(ctx)) return false;
        begin_pass(ctx.cb);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        set_bias(ctx.cb);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        if (!run_commands(ctx)) return false;
        begin_pass(ctx.cb);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> px, dp;
        if (!read_out(&px, &dp)) return false;
        EXPECT(!green_at(px, kW / 2, kH / 2),
               "reset clears dynamic depth bias snapshot");
        EXPECT(std::fabs(depth_norm(dp, VK_FORMAT_D32_SFLOAT, kW / 2,
                                    kH / 2) -
                         0.95) < 2e-4,
               "reset draw leaves clear depth");
        vkResetCommandBuffer(ctx.cb, 0);
        // Command-pool reset also clears the dynamic depth bias snapshot.
        if (!run_commands(ctx)) return false;
        begin_pass(ctx.cb);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        set_bias(ctx.cb);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VK_CHECK(vkResetCommandPool(ctx.device, ctx.pool, 0));
        if (!run_commands(ctx)) return false;
        begin_pass(ctx.cb);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit(ctx)) return false;
        if (!read_out(&px, &dp)) return false;
        EXPECT(!green_at(px, kW / 2, kH / 2),
               "pool reset clears dynamic depth bias snapshot");
        EXPECT(std::fabs(depth_norm(dp, VK_FORMAT_D32_SFLOAT, kW / 2,
                                    kH / 2) -
                         0.95) < 2e-4,
               "pool reset draw leaves clear depth");
        vkResetCommandBuffer(ctx.cb, 0);
        // Secondary command buffer records its own dynamic snapshot.
        VkCommandBufferAllocateInfo sai{};
        sai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        sai.commandPool = ctx.pool;
        sai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        sai.commandBufferCount = 1;
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &sai, &sec));
        auto record_sec = [&](bool set) -> bool {
            VkCommandBufferInheritanceInfo ih{};
            ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            ih.renderPass = rp;
            ih.subpass = 0;
            ih.framebuffer = fb;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &ih;
            VK_CHECK(vkBeginCommandBuffer(sec, &bi));
            vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindVertexBuffers(sec, 0, 1, &vb, &off);
            if (set)
                set_bias(sec);
            else
                vkCmdSetDepthBiasEnable(sec, VK_TRUE);
            vkCmdDraw(sec, 6, 1, 0, 0);
            VK_CHECK(vkEndCommandBuffer(sec));
            return true;
        };
        auto run_sec = [&]() {
            if (!run_commands(ctx)) return false;
            VkClearValue clears[2]{};
            clears[0].color.float32[0] = 32.0f / 255.0f;
            clears[0].color.float32[1] = 64.0f / 255.0f;
            clears[0].color.float32[2] = 96.0f / 255.0f;
            clears[0].color.float32[3] = 1.0f;
            clears[1].depthStencil.depth = 0.95f;
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {kW, kH}};
            rbi.clearValueCount = 2;
            rbi.pClearValues = clears;
            vkCmdBeginRenderPass(
                ctx.cb, &rbi,
                VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            vkCmdExecuteCommands(ctx.cb, 1, &sec);
            vkCmdEndRenderPass(ctx.cb);
            if (!submit(ctx)) return false;
            return true;
        };
        if (!record_sec(false)) return false;
        if (!run_sec()) return false;
        if (!read_out(&px, &dp)) return false;
        EXPECT(!green_at(px, kW / 2, kH / 2),
               "secondary missing dynamic depth bias rejects draw");
        vkResetCommandBuffer(sec, 0);
        if (!record_sec(true)) return false;
        if (!run_sec()) return false;
        if (!read_out(&px, &dp)) return false;
        EXPECT(green_at(px, kW / 2, kH / 2),
               "secondary dynamic depth bias snapshot writes green");
        EXPECT(std::fabs(depth_norm(dp, VK_FORMAT_D32_SFLOAT, kW / 2,
                                    kH / 2) -
                         0.375) < 2e-4,
               "secondary FLOAT depth bias snapshot writes biased depth");
        write_dump("dbc_secondary_color.bin", px);
        write_dump("dbc_secondary_depth.bin", dp);
        vkResetCommandBuffer(ctx.cb, 0);
        vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &sec);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, depth.view, nullptr);
        vkDestroyImage(ctx.device, depth.image, nullptr);
        vkFreeMemory(ctx.device, depth.memory, nullptr);
    }
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    return ok;
}


// VK_EXT_depth_range_unrestricted end-to-end depth transform/depth-state
// contract on a fixed-point D24_UNORM_S8_UINT depth attachment.
bool test_depth_range_unrestricted(GfxContext& ctx, const char* outdir) {
    Image color{}, depth{};
    if (!create_image_format(ctx, &color, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    if (!create_image_format(
            ctx, &depth, kW, kH, VK_FORMAT_D24_UNORM_S8_UINT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, 6u * sizeof(DepthVertex),
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    void* vb_map = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    auto stage_quad = [&](float z, float r, float g, float b) {
        DepthVertex v[6];
        const float xs[6] = {-0.95f, 0.95f, 0.95f, -0.95f, 0.95f, -0.95f};
        const float ys[6] = {-0.95f, -0.95f, 0.95f, -0.95f, 0.95f, 0.95f};
        for (int i = 0; i < 6; ++i) {
            v[i].pos[0] = xs[i];
            v[i].pos[1] = ys[i];
            v[i].pos[2] = z;
            v[i].color[0] = r;
            v[i].color[1] = g;
            v[i].color[2] = b;
        }
        std::memcpy(vb_map, v, sizeof v);
    };
    auto write_dump = [&](const std::string& name,
                          const std::vector<uint8_t>& bytes) {
        if (!outdir || !*outdir) return;
        std::ofstream f(std::string(outdir) + "/" + name,
                        std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
    };
    auto read_attachment = [&](VkDeviceMemory mem, size_t bytes,
                               std::vector<uint8_t>* out) -> bool {
        void* p = nullptr;
        if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &p) !=
            VK_SUCCESS)
            return false;
        out->assign(static_cast<const uint8_t*>(p),
                    static_cast<const uint8_t*>(p) + bytes);
        vkUnmapMemory(ctx.device, mem);
        return true;
    };
    auto make_pipe = [&](VkViewport vp, bool depth_test, bool depth_write,
                         VkCompareOp compare, bool depth_clamp, bool bounds,
                         float bmin, float bmax, bool bias_enable,
                         float bias_const, VkResult* res) -> VkPipeline {
        VkPipeline p = VK_NULL_HANDLE;
        if (!create_depth_pipeline(
                ctx, VK_NULL_HANDLE, &p, depth_test, depth_write, compare,
                false, bounds, {{0, 0}, {kW, kH}}, bmin, bmax, depth_clamp,
                bias_enable, bias_const, nullptr, VK_SAMPLE_COUNT_1_BIT,
                nullptr, true, VK_FORMAT_R8G8B8A8_UNORM,
                VK_FORMAT_D24_UNORM_S8_UINT, res, nullptr, nullptr, &vp))
            return VK_NULL_HANDLE;
        return p;
    };
    auto draw_case = [&](VkPipeline pipe, uint32_t count, float clear_depth,
                         float z, float r, float g, float b,
                         bool expect_drawn, float expect_depth,
                         const char* tag) -> bool {
        if (count) stage_quad(z, r, g, b);
        if (!run_commands(ctx)) return false;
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
        da.clearValue.depthStencil.depth = clear_depth;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        if (pipe && count) {
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
            vkCmdDraw(ctx.cb, count, 1, 0, 0);
        }
        vkCmdEndRendering(ctx.cb);
        if (!submit(ctx)) return false;
        std::vector<uint8_t> px, dp;
        if (!read_attachment(color.memory,
                             static_cast<size_t>(kW) * kH * 4, &px) ||
            !read_attachment(depth.memory,
                             static_cast<size_t>(kW) * kH * 4, &dp))
            return false;
        write_dump(std::string(tag) + "_color.bin", px);
        write_dump(std::string(tag) + "_depth.bin", dp);
        const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2);
        const uint8_t* cpx = px.data() + center * 4;
        const uint32_t word =
            *reinterpret_cast<const uint32_t*>(dp.data() + center * 4);
        const double got_depth =
            static_cast<double>(word & 0xFFFFFFu) / 16777215.0;
        if (expect_drawn) {
            EXPECT(cpx[0] == static_cast<uint8_t>(r * 255.0f) &&
                       cpx[1] == static_cast<uint8_t>(g * 255.0f) &&
                       cpx[2] == static_cast<uint8_t>(b * 255.0f) &&
                       cpx[3] == 255,
                   (std::string("depth_range_unrestricted colour ") + tag)
                       .c_str());
        } else {
            EXPECT(cpx[0] == 0 && cpx[1] == 0 && cpx[2] == 0 &&
                       cpx[3] == 255,
                   (std::string("depth_range_unrestricted clear colour ") +
                    tag)
                       .c_str());
        }
        EXPECT(std::fabs(got_depth - expect_depth) < 2e-4,
               (std::string("depth_range_unrestricted depth ") + tag +
                " got " + std::to_string(got_depth) + " want " +
                std::to_string(expect_depth))
                   .c_str());
        return true;
    };

    VkResult pr = VK_SUCCESS;
    const VkViewport vp_min{-1.0f, 0.0f, static_cast<float>(kW),
                            static_cast<float>(kH), -1.0f, 1.0f};
    const VkViewport vp_max{0.0f, 0.0f, static_cast<float>(kW),
                            static_cast<float>(kH), 0.0f, 2.0f};
    const VkViewport vp_inv{0.0f, 0.0f, static_cast<float>(kW),
                            static_cast<float>(kH), 1.5f, -0.5f};
    bool ok = true;
    VkPipeline p_min =
        make_pipe(vp_min, true, true, VK_COMPARE_OP_LESS, false, false, 0.0f,
                  1.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_min != VK_NULL_HANDLE;
    VkPipeline p_max =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_LESS, false, false, 0.0f,
                  1.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_max != VK_NULL_HANDLE;
    VkPipeline p_inv =
        make_pipe(vp_inv, true, true, VK_COMPARE_OP_LESS, false, false, 0.0f,
                  1.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_inv != VK_NULL_HANDLE;
    VkPipeline p_clamp =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_LESS, true, false, 0.0f,
                  1.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_clamp != VK_NULL_HANDLE;
    VkPipeline p_noclamp =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_LESS, false, false, 0.0f,
                  1.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_noclamp != VK_NULL_HANDLE;
    VkPipeline p_bias =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_ALWAYS, false, false,
                  0.0f, 1.0f, true, 1677722.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_bias != VK_NULL_HANDLE;
    VkPipeline p_bfail =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_ALWAYS, false, true,
                  2.0f, 3.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_bfail != VK_NULL_HANDLE;
    VkPipeline p_bpass =
        make_pipe(vp_max, true, true, VK_COMPARE_OP_ALWAYS, false, true,
                  -1.0f, 2.0f, false, 0.0f, &pr);
    ok = ok && pr == VK_SUCCESS && p_bpass != VK_NULL_HANDLE;
    EXPECT(ok, "depth range unrestricted pipelines created");
    if (!ok) {
        if (p_min) vkDestroyPipeline(ctx.device, p_min, nullptr);
        if (p_max) vkDestroyPipeline(ctx.device, p_max, nullptr);
        if (p_inv) vkDestroyPipeline(ctx.device, p_inv, nullptr);
        if (p_clamp) vkDestroyPipeline(ctx.device, p_clamp, nullptr);
        if (p_noclamp) vkDestroyPipeline(ctx.device, p_noclamp, nullptr);
        if (p_bias) vkDestroyPipeline(ctx.device, p_bias, nullptr);
        if (p_bfail) vkDestroyPipeline(ctx.device, p_bfail, nullptr);
        if (p_bpass) vkDestroyPipeline(ctx.device, p_bpass, nullptr);
        vkUnmapMemory(ctx.device, vb_mem);
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        return false;
    }

    ok = ok && draw_case(p_min, 6, 1.0f, 0.75f, 0.0f, 1.0f, 0.0f, true,
                         0.5f, "viewport_min_out");
    ok = ok && draw_case(p_max, 6, 1.0f, 0.25f, 0.0f, 1.0f, 0.0f, true,
                         0.5f, "viewport_max_out");
    ok = ok && draw_case(p_inv, 6, 1.0f, 0.5f, 0.0f, 1.0f, 0.0f, true,
                         0.5f, "viewport_inverted");
    ok = ok && draw_case(p_clamp, 6, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, true,
                         0.0f, "viewport_clamp_on");
    ok = ok && draw_case(p_noclamp, 6, 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, false,
                         1.0f, "viewport_clamp_off");
    ok = ok && draw_case(p_bias, 6, 1.0f, 0.25f, 1.0f, 1.0f, 0.0f, true,
                         0.6f, "viewport_bias");
    ok = ok && draw_case(p_bfail, 6, 1.0f, 0.25f, 0.0f, 1.0f, 0.0f, false,
                         1.0f, "bounds_above_one_reject");
    ok = ok && draw_case(p_bpass, 6, 1.0f, 0.25f, 0.0f, 1.0f, 0.0f, true,
                         0.5f, "bounds_out_of_range_pass");
    ok = ok && draw_case(VK_NULL_HANDLE, 0, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                         false, 1.0f, "clear_depth_out_of_range");

    vkDestroyPipeline(ctx.device, p_min, nullptr);
    vkDestroyPipeline(ctx.device, p_max, nullptr);
    vkDestroyPipeline(ctx.device, p_inv, nullptr);
    vkDestroyPipeline(ctx.device, p_clamp, nullptr);
    vkDestroyPipeline(ctx.device, p_noclamp, nullptr);
    vkDestroyPipeline(ctx.device, p_bias, nullptr);
    vkDestroyPipeline(ctx.device, p_bfail, nullptr);
    vkDestroyPipeline(ctx.device, p_bpass, nullptr);
    vkUnmapMemory(ctx.device, vb_mem);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyImageView(ctx.device, color.view, nullptr);
    vkDestroyImage(ctx.device, color.image, nullptr);
    vkFreeMemory(ctx.device, color.memory, nullptr);
    vkDestroyImageView(ctx.device, depth.view, nullptr);
    vkDestroyImage(ctx.device, depth.image, nullptr);
    vkFreeMemory(ctx.device, depth.memory, nullptr);
    return ok;
}

int main() {
    // Optional square target size for the directed early-Z mode.  The RTL
    // full-GPU model is slow (~400-800 cycles/s on the -O0 build), so the
    // earlyz_rtl CTest runs 32x32; every other mode keeps the 64x64 default.
    if (const char* size = std::getenv("AURORA_VK_GRAPHICS_SIZE")) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(size, &end, 10);
        if (end != size && *end == '\0' && v >= 8 && v <= 4096)
            kW = kH = static_cast<uint32_t>(v);
        else
            std::fprintf(stderr,
                         "test_graphics: ignoring bad "
                         "AURORA_VK_GRAPHICS_SIZE='%s'\n",
                         size);
    }
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_graphics: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("physical device: %s\n", props.deviceName);
    VkRenderPass rp = VK_NULL_HANDLE;
    bool ok = create_render_pass(ctx, &rp);
    VkRenderPass depth_rp = VK_NULL_HANDLE;
    const char* breadth_only = std::getenv("AURORA_GRAPHICS_BREADTH_ONLY");
    ok = ok && create_depth_render_pass(ctx, &depth_rp);
    if (std::getenv("AURORA_VK_DEPTH_CLIP_CONTROL")) {
        // VK_EXT_depth_clip_control negativeOneToOne matrix (host RefBackend
        // and RTL SimBackend differential); dumps to
        // AURORA_VK_DEPTH_CLIP_CONTROL_OUT when set.
        const char* out = std::getenv("AURORA_VK_DEPTH_CLIP_CONTROL_OUT");
        ok = ok && test_depth_clip_control(ctx, depth_rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics depth_clip_control: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_DEPTH_RANGE_UNRESTRICTED")) {
        const char* out =
            std::getenv("AURORA_VK_DEPTH_RANGE_UNRESTRICTED_OUT");
        ok = ok && test_depth_range_unrestricted(ctx, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics depth_range_unrestricted: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_DEPTH_BIAS_CONTROL")) {
        const char* out = std::getenv("AURORA_VK_DEPTH_BIAS_CONTROL_OUT");
        ok = ok && test_depth_bias_control(ctx, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics depth_bias_control: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_INSTANCING")) {
        const char* out = std::getenv("AURORA_VK_INSTANCING_OUT");
        ok = ok && test_instancing(
            ctx, out ? out : "instancing.bin");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        return ok ? 0 : 1;
    }

    if (std::getenv("AURORA_VK_DYNAMIC_MRT")) {
        // G6.9 dynamic-rendering MRT: 1..4 colour attachments + shared depth,
        // byte-exact against the equivalent render pass, then the validation
        // matrix.  The RTL driver runs this mode on both backends and compares
        // the dumped attachments byte-for-byte.
        ok = ok && test_dynamic_rendering_mrt(
                       ctx, std::getenv("AURORA_VK_DYNAMIC_MRT_OUT"));
        ok = ok && test_dynamic_rendering_mrt_negative(ctx);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics dynamic_rendering_mrt: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_MRT")) {
        // G6.9: four colour attachments, per-target blend/mask and clear/load.
        ok = ok && test_mrt(ctx, std::getenv("AURORA_VK_MRT_OUT"));
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics mrt: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_ROP_V2")) {
        // G6.8: ROP v2 formats, blend, stencil, fast clear and write masks
        // through vkCmdDraw. The RTL driver runs this on ref and sim and
        // compares the dumped attachments byte for byte.
        ok = ok && test_rop_v2(ctx, std::getenv("AURORA_VK_ROP_V2_OUT"));
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics rop_v2: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_WIDE_LINES")) {
        const char* out = std::getenv("AURORA_VK_WIDE_LINES_OUT");
        if (!out) out = "wide_lines.bin";
        ok = ok && test_wide_lines(ctx, rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics wide_lines: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_PRIMITIVES")) {
        // G6.11 point/line pixel test. The RTL CTest driver runs this on the
        // RefBackend and the SimBackend and compares the dumps byte for byte.
        const char* out = std::getenv("AURORA_VK_PRIMITIVES_OUT");
        if (!out) out = "primitives.bin";
        ok = ok && test_primitives(ctx, rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics primitives: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_ADJACENCY")) {
        // G6.1 adjacency topology pixel/validation test. The RTL CTest driver
        // runs this on RefBackend and SimBackend and compares dumps byte for
        // byte.
        const char* out = std::getenv("AURORA_VK_ADJACENCY_OUT");
        if (!out) out = "adjacency.bin";
        ok = ok && test_adjacency(ctx, rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics adjacency: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_RASTER_RULES")) {
        // G6.2 fast path: only the top-left/scissor pixel test. The RTL CTest
        // driver runs this with AURORA_VK_BACKEND=ref and =sim.
        ok = ok && test_raster_rules(ctx, depth_rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics raster_rules: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_DERIV")) {
        // G6.2d dFdx/dFdy/fwidth pixel test; the RTL driver runs this on both
        // backends and compares the images byte for byte.
        ok = ok && test_derivatives(ctx, rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics deriv: PASS\n");
        return 0;
    }
    if (const char* mode = std::getenv("AURORA_VK_HIZ_MULTI")) {
        // G6.3c multi-level conservative Hi-Z: full-screen occluded quad and
        // partially visible triangle pair on both backends.
        const char* out = std::getenv("AURORA_VK_HIZ_MULTI_OUT");
        const char* dout = std::getenv("AURORA_VK_HIZ_MULTI_DEPTH_OUT");
        const std::string m(mode);
        if (m == "both") {
            ok = ok && test_hiz_multi(ctx, depth_rp, "full", nullptr, nullptr);
            ok = ok && test_hiz_multi(ctx, depth_rp, "partial", nullptr,
                                      nullptr);
        } else {
            ok = ok && test_hiz_multi(ctx, depth_rp, mode, out, dout);
        }
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics hiz_multi: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_EARLYZ_MSAA")) {
        // G6.3e 4x/8x MSAA per-sample early-Z, stencil, bounds/bias/clamp.
        ok = ok && test_earlyz_msaa(ctx);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics earlyz_msaa: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_EARLYZ_STENCIL")) {
        // G6.3c stencil-aware early-Z on D24S8/D32S8 through the RTL path.
        const char* out = std::getenv("AURORA_VK_EARLYZ_STENCIL_OUT");
        ok = ok && test_earlyz_stencil(ctx, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics earlyz_stencil: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_EARLYZ")) {
        // G6.3 early-Z: near draw then far draw with LESS depth. The RTL
        // driver runs this on ref and sim and compares the colour dumps byte
        // for byte; the RTL log must show rejected fragments.
        const char* out = std::getenv("AURORA_VK_EARLYZ_OUT");
        if (!out) out = "earlyz.bin";
        ok = ok && test_earlyz(ctx, depth_rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics earlyz: PASS\n");
        return 0;
    }
    if (const char* mode = std::getenv("AURORA_VK_HIZ_MODE")) {
        // G6.3b: fully occluded or partially visible far draw under Hi-Z.
        const bool full = std::string(mode) == "full";
        const char* out = std::getenv("AURORA_VK_HIZ_OUT");
        const char* dout = std::getenv("AURORA_VK_HIZ_DEPTH_OUT");
        if (!out) out = "hiz.bin";
        ok = ok && test_hiz(ctx, depth_rp, out, dout, full);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics hiz: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_DEPTHSTATE")) {
        // G6.3b: inclusive depth bounds + depth clamp/constant bias.
        const char* out = std::getenv("AURORA_VK_DEPTHSTATE_OUT");
        const char* dout = std::getenv("AURORA_VK_DEPTHSTATE_DEPTH_OUT");
        const char* cout = std::getenv("AURORA_VK_DEPTHSTATE_CLAMP_OUT");
        const char* cdout = std::getenv("AURORA_VK_DEPTHSTATE_CLAMP_DEPTH_OUT");
        if (!out) out = "depthstate.bin";
        ok = ok && test_depthstate(ctx, depth_rp, out, dout, cout, cdout);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics depthstate: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_PERSPECTIVE2")) {
        // G6.2 multi-varying + noperspective + depth-gradient pixel test; the
        // RTL driver runs this on both backends and compares byte for byte.
        ok = ok && test_perspective2(ctx, depth_rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics perspective2: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_PERSPECTIVE")) {
        // G6.2 perspective-correct varying pixel test; the RTL driver runs
        // this on both backends and compares the images byte for byte.
        ok = ok && test_perspective(ctx, depth_rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics perspective: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_INDEXED_NEGATIVE")) {
        // G6.1b negative matrix; the last case loses the device, so it is a
        // separate process from the positive indexed draws.
        ok = ok && test_indexed_negative(ctx, rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics indexed_negative: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_INDEXED")) {
        // G6.1b indexed list/strip/fan pixel test; the RTL driver runs this on
        // both backends and compares the concatenated images byte for byte.
        const char* out = std::getenv("AURORA_VK_INDEXED_OUT");
        if (!out) out = "indexed.bin";
        ok = ok && test_indexed(ctx, rp, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics indexed: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_DYNAMIC_RENDERING")) {
        // Dynamic-rendering triangle/clear vs the render-pass path, plus the
        // format/pipeline/renderArea/state negative matrix.  The RTL driver
        // runs this mode on both backends.
        ok = ok && test_dynamic_rendering(ctx, rp);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics dynamic_rendering: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_QUERIES")) {
        // Timestamp query pool + negative creation/read matrix.  The RTL
        // driver runs this mode on both backends.
        ok = ok && test_queries(ctx);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics queries: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_RGBA32F")) {
        // Bounded 128-bit RGBA32F colour attachment differential: render-pass
        // and dynamic-rendering clear/draw/readback, write mask, explicit
        // clear and negative matrix on both RefBackend and RTL.
        ok = ok && test_rgba32f_comprehensive(
                       ctx, std::getenv("AURORA_VK_RGBA32F_OUT"));
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics rgba32f: PASS\n");
        return 0;
    }
    if (const char* out = std::getenv("AURORA_VK_ROP_FORMATS")) {
        ok = ok && test_extended_rop_formats(ctx, out);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics rop_formats: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_STATE_BREADTH")) {
        ok = ok && test_state_breadth(ctx);
        if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
        vkDestroyDevice(ctx.device, nullptr);
        vkDestroyInstance(ctx.instance, nullptr);
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released (no leaks)");
        if (!ok || g_failures) return 1;
        std::printf("test_graphics state_breadth: PASS\n");
        return 0;
    }
    if (breadth_only && breadth_only[0] && breadth_only[0] != '0') {
        ok = ok && test_shader_breadth(ctx, rp);
    } else {
        ok = ok && test_clear_and_readback(ctx);
        ok = ok && test_render_pass_clear(ctx, rp);
        ok = ok && test_draw_and_readback(ctx, rp);
        ok = ok && test_shader_breadth(ctx, rp);
        ok = ok && test_depth_draw(ctx, depth_rp);
        ok = ok && test_depth_clip_control(ctx, depth_rp, nullptr);
        ok = ok && test_depth_range_unrestricted(ctx, nullptr);
        ok = ok && test_d16_depth(ctx);
        ok = ok && test_dynamic_rendering(ctx, rp);
        ok = ok && test_queries(ctx);
        ok = ok && test_rgba32f_attachment(ctx);
        ok = ok && test_vertex_divisor(ctx, rp);
        ok = ok && test_unsupported(ctx, rp);
    }

    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (depth_rp) vkDestroyRenderPass(ctx.device, depth_rp, nullptr);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);

    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_graphics: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_graphics: PASS\n");
    return 0;
}
