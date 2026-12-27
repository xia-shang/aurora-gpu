// P5 graphics dynamic state (viewport/scissor/line width) breadth, exact
// inline/static/secondary equivalence and loud negative validation.
#include <vulkan/vulkan.h>

#include <cmath>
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
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,       \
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
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.depthClamp = VK_TRUE;
        feat.depthBiasClamp = VK_TRUE;
        feat.fillModeNonSolid = VK_TRUE;
        feat.largePoints = VK_TRUE;
        feat.independentBlend = VK_TRUE;
        feat.dualSrcBlend = VK_TRUE;
        feat.logicOp = VK_TRUE;
        feat.multiViewport = VK_TRUE;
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
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    size_t bytes = kW * kH * 4;
};

bool create_image(Ctx& ctx, VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect, Image* out) {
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
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->bytes = req.size;
    return true;
}

bool create_color(Ctx& ctx, Image* out) {
    if (!create_image(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, out))
        return false;
    out->bytes = kW * kH * 4;
    return true;
}

bool create_depth(Ctx& ctx, VkFormat format, Image* out) {
    return create_image(ctx, format,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_DEPTH_BIT, out);
}

std::vector<uint8_t> clear_bytes() {
    std::vector<uint8_t> clear(static_cast<size_t>(kW) * kH * 4);
    for (size_t i = 0; i < clear.size(); i += 4) {
        clear[i] = 32;
        clear[i + 1] = 64;
        clear[i + 2] = 96;
        clear[i + 3] = 128;
    }
    return clear;
}

bool all_pixels_are(const std::vector<uint8_t>& img, uint8_t r, uint8_t g,
                    uint8_t b, uint8_t a) {
    if (img.size() != static_cast<size_t>(kW) * kH * 4) return false;
    for (size_t i = 0; i < img.size(); i += 4)
        if (img[i] != r || img[i + 1] != g || img[i + 2] != b ||
            img[i + 3] != a)
            return false;
    return true;
}

std::vector<uint8_t> read_image(Ctx& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(img.bytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, img.bytes);
        vkUnmapMemory(ctx.device, img.memory);
    } else {
        ++g_failures;
    }
    return out;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};
struct Vertex3 {
    float pos[3];
    float color[3];
};

bool make_vertex_buffer(Ctx& ctx, const std::vector<Vertex3>& verts,
                        Buffer* out, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = verts.size() * sizeof(Vertex3);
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
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, verts.data(), verts.size() * sizeof(Vertex3));
    vkUnmapMemory(ctx.device, out->memory);
    return true;
}

bool make_vertex_buffer_u16(Ctx& ctx, const std::vector<uint16_t>& idx,
                            Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = idx.size() * sizeof(uint16_t);
    bi.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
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
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, idx.data(), idx.size() * sizeof(uint16_t));
    vkUnmapMemory(ctx.device, out->memory);
    return true;
}

bool make_quad(Ctx& ctx, Buffer* out) {
    std::vector<Vertex3> verts(6);
    const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                           {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        verts[i].pos[0] = q[i][0];
        verts[i].pos[1] = q[i][1];
        verts[i].pos[2] = 0.5f;
        verts[i].color[0] = 0.25f;
        verts[i].color[1] = 0.5f;
        verts[i].color[2] = 0.75f;
    }
    return make_vertex_buffer(ctx, verts, out, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
}

bool make_quad_color_depth(Ctx& ctx, float depth, float r, float g, float b,
                           Buffer* out) {
    std::vector<Vertex3> verts(6);
    const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                           {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        verts[i].pos[0] = q[i][0];
        verts[i].pos[1] = q[i][1];
        verts[i].pos[2] = depth;
        verts[i].color[0] = r;
        verts[i].color[1] = g;
        verts[i].color[2] = b;
    }
    return make_vertex_buffer(ctx, verts, out, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
}
void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkShaderModule module(Ctx& ctx, const std::string& name) {
    auto blob = read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    VkShaderModule m = VK_NULL_HANDLE;
    if (blob.empty()) {
        ++g_failures;
        return m;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

struct PipeSpec {
    const char* vert = "depth_tri.vert.spv";
    const char* frag = "depth_tri.frag.spv";
    VkFormat attr0_format = VK_FORMAT_R32G32B32_SFLOAT;
    VkFormat attr1_format = VK_FORMAT_R32G32B32_SFLOAT;
    bool instance_binding_stride0 = false;
    VkViewport vp{0, 0, kW, kH, 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    float line_width = 1.0f;
    std::vector<VkDynamicState> dynamic_states;
    bool dynamic_states_null = false;
    VkPipelineDynamicStateCreateInfo override_ds{};
    bool use_override_ds = false;
    bool null_state_arrays = false;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool primitive_restart = false;
    uint32_t binding_stride = sizeof(Vertex3);
    bool use_ds = false;
    VkPipelineDepthStencilStateCreateInfo ds{};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format = VK_FORMAT_UNDEFINED;
    bool depth_bias_enable = false;
    float depth_bias_constant = 0.0f;
    bool blend_enable = false;
    VkBlendOp blend_op = VK_BLEND_OP_ADD;
    VkBlendFactor src_color_blend = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_color_blend = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor src_alpha_blend = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_alpha_blend = VK_BLEND_FACTOR_ZERO;
};
VkResult create_pipe(Ctx& ctx, const PipeSpec& spec, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = module(ctx, spec.vert);
    VkShaderModule fs = module(ctx, spec.frag);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) return r;
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription bindings[2] = {
        {0, spec.binding_stride, VK_VERTEX_INPUT_RATE_VERTEX},
        {1, 0, VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, spec.attr0_format, 0},
        {1, spec.instance_binding_stride0 ? 1u : 0u, spec.attr1_format,
         12}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount =
        spec.instance_binding_stride0 ? 2u : 1u;
    vis.pVertexBindingDescriptions = bindings;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = spec.topology;
    ias.primitiveRestartEnable =
        spec.primitive_restart ? VK_TRUE : VK_FALSE;
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.scissorCount = 1;
    if (!spec.null_state_arrays) {
        vps.pViewports = &spec.vp;
        vps.pScissors = &spec.sc;
    }
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = spec.line_width;
    rs.depthBiasEnable = spec.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = spec.depth_bias_constant;
    rs.depthBiasSlopeFactor = 0.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = spec.blend_enable ? VK_TRUE : VK_FALSE;
    cba.colorBlendOp = spec.blend_op;
    cba.alphaBlendOp = spec.blend_op;
    cba.srcColorBlendFactor = spec.src_color_blend;
    cba.dstColorBlendFactor = spec.dst_color_blend;
    cba.srcAlphaBlendFactor = spec.src_alpha_blend;
    cba.dstAlphaBlendFactor = spec.dst_alpha_blend;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = static_cast<uint32_t>(spec.dynamic_states.size());
    dyn.pDynamicStates =
        spec.dynamic_states_null ? nullptr : spec.dynamic_states.data();
    VkPipelineDepthStencilStateCreateInfo dsinfo = spec.ds;
    dsinfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = spec.use_ds ? &dsinfo : nullptr;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &fmt;
    pri.depthAttachmentFormat = spec.depth_format;
    pri.stencilAttachmentFormat = spec.stencil_format;
    ci.pNext = &pri;
    if (spec.use_override_ds)
        ci.pDynamicState = &spec.override_ds;
    else if (spec.dynamic_states_null || !spec.dynamic_states.empty())
        ci.pDynamicState = &dyn;
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r;
}

bool begin(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}
bool submit(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}
void reset(Ctx& ctx) { (void)vkResetCommandBuffer(ctx.cb, 0); }

const float kClear[4] = {0.125f, 0.25f, 0.375f, 0.5f};

void begin_rendering(VkCommandBuffer cb, VkImageView view,
                     VkRenderingFlags flags, VkRenderingAttachmentInfo* ca,
                     VkRenderingInfo* ri) {
    ca->sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca->imageView = view;
    ca->imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int i = 0; i < 4; ++i) ca->clearValue.color.float32[i] = kClear[i];
    ri->sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri->flags = flags;
    ri->pNext = nullptr;
    ri->renderArea = {{0, 0}, {kW, kH}};
    ri->layerCount = 1;
    ri->colorAttachmentCount = 1;
    ri->pColorAttachments = ca;
    ri->pDepthAttachment = nullptr;
    ri->pStencilAttachment = nullptr;
}

void begin_rendering_ds(VkCommandBuffer cb, VkImageView view,
                        VkImageView depth_view, bool has_stencil,
                        float clear_depth, uint32_t clear_stencil,
                        VkRenderingAttachmentInfo* ca,
                        VkRenderingAttachmentInfo* da,
                        VkRenderingAttachmentInfo* sa, VkRenderingInfo* ri) {
    begin_rendering(cb, view, 0, ca, ri);
    da->sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da->imageView = depth_view;
    da->imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    da->clearValue.depthStencil.depth = clear_depth;
    da->clearValue.depthStencil.stencil = clear_stencil;
    ri->pDepthAttachment = da;
    if (has_stencil) {
        *sa = *da;
        sa->clearValue.depthStencil.depth = clear_depth;
        sa->clearValue.depthStencil.stencil = clear_stencil;
        ri->pStencilAttachment = sa;
    }
}

bool test_dynamic_state(Ctx& ctx) {
    Image target_static, target_dyn, target_sec;
    if (!create_color(ctx, &target_static) ||
        !create_color(ctx, &target_dyn) || !create_color(ctx, &target_sec))
        return false;
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;
    PipeSpec static_spec;
    static_spec.vp = {2.0f, 1.0f, 4.0f, 2.0f, 0.0f, 1.0f};
    static_spec.sc = {{0, 0}, {8, 4}};
    static_spec.line_width = 1.0f;
    VkPipeline p_static = VK_NULL_HANDLE;
    if (create_pipe(ctx, static_spec, &p_static) != VK_SUCCESS) {
        EXPECT(false, "static pipeline created");
        return false;
    }
    PipeSpec dyn_spec;
    dyn_spec.dynamic_states = {VK_DYNAMIC_STATE_VIEWPORT,
                               VK_DYNAMIC_STATE_SCISSOR,
                               VK_DYNAMIC_STATE_LINE_WIDTH};
    dyn_spec.null_state_arrays = true;
    VkPipeline p_dyn = VK_NULL_HANDLE;
    if (create_pipe(ctx, dyn_spec, &p_dyn) != VK_SUCCESS) {
        EXPECT(false, "dynamic pipeline created");
        return false;
    }
    // Dynamic-state pipeline acceptance and malformed/unsupported negatives.
    {
        PipeSpec blend_dyn;
        blend_dyn.dynamic_states = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipeline p_blend = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, blend_dyn, &p_blend) == VK_SUCCESS &&
                   p_blend != VK_NULL_HANDLE,
               "BLEND_CONSTANTS dynamic state pipeline created");
        if (p_blend) vkDestroyPipeline(ctx.device, p_blend, nullptr);
        blend_dyn.dynamic_states.push_back(
            VK_DYNAMIC_STATE_BLEND_CONSTANTS);
        p_blend = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, blend_dyn, &p_blend) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p_blend == VK_NULL_HANDLE,
               "duplicate BLEND_CONSTANTS dynamic state rejected");
        PipeSpec bad;
        bad.dynamic_states = {
            VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, &p) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "unsupported dynamic state is rejected loudly");
        bad = PipeSpec{};
        bad.dynamic_states = {VK_DYNAMIC_STATE_VIEWPORT};
        bad.dynamic_states_null = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, &p) == VK_ERROR_INITIALIZATION_FAILED,
               "null pDynamicStates rejected");
        bad = PipeSpec{};
        bad.dynamic_states = {VK_DYNAMIC_STATE_VIEWPORT,
                              VK_DYNAMIC_STATE_VIEWPORT};
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, &p) == VK_ERROR_FEATURE_NOT_PRESENT,
               "duplicate dynamic state rejected");
        bad = PipeSpec{};
        bad.dynamic_states = {VK_DYNAMIC_STATE_SCISSOR};
        bad.null_state_arrays = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, &p) == VK_ERROR_FEATURE_NOT_PRESENT,
               "missing static scissor with dynamic viewport rejected");
        bad = PipeSpec{};
        bad.override_ds.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;  // wrong sType
        bad.use_override_ds = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, &p) == VK_ERROR_INITIALIZATION_FAILED,
               "bad dynamic state sType rejected");
    }

    // Static reference render.
    if (!begin(ctx)) return false;
    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    begin_rendering(ctx.cb, target_static.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_static);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    auto static_bytes = read_image(ctx, target_static);

    // Dynamic pipeline without vkCmdSetViewport/Scissor/LineWidth: the draw is
    // rejected at record time; only the clear background remains.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target_dyn.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    {
        auto got = read_image(ctx, target_dyn);
        std::vector<uint8_t> clear(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < clear.size(); i += 4) {
            clear[i] = 32;
            clear[i + 1] = 64;
            clear[i + 2] = 96;
            clear[i + 3] = 128;
        }
        EXPECT(got == clear,
               "dynamic draw without state is rejected leaving clear "
               "background");
    }

    // Dynamic state with valid values, negative setters ignored, then draw;
    // byte-identical to the static viewport/scissor pipeline.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target_dyn.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    VkViewport vp = {2.0f, 1.0f, 4.0f, 2.0f, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {8, 4}};
    vkCmdSetViewport(ctx.cb, 0, 1, &vp);
    vkCmdSetScissor(ctx.cb, 0, 1, &sc);
    vkCmdSetLineWidth(ctx.cb, 1.0f);
    // Invalid calls must not disturb the valid state.
    VkViewport bad_vp = vp;
    bad_vp.width = 0.0f;
    vkCmdSetViewport(ctx.cb, 1, 1, &vp);
    vkCmdSetViewport(ctx.cb, 0, 2, &vp);
    vkCmdSetViewport(ctx.cb, 0, 1, nullptr);
    vkCmdSetViewport(ctx.cb, 0, 1, &bad_vp);
    bad_vp = vp;
    bad_vp.minDepth = -0.5f;
    vkCmdSetViewport(ctx.cb, 0, 1, &bad_vp);
    VkRect2D bad_sc{{-1, 0}, {8, 4}};
    vkCmdSetScissor(ctx.cb, 1, 1, &sc);
    vkCmdSetScissor(ctx.cb, 0, 2, &sc);
    vkCmdSetScissor(ctx.cb, 0, 1, nullptr);
    vkCmdSetScissor(ctx.cb, 0, 1, &bad_sc);
    // Non-finite lineWidth is rejected without disturbing the valid state;
    // finite widths outside [1, 8] clamp to the nearest supported width.
    vkCmdSetLineWidth(ctx.cb, std::nanf(""));
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    auto dyn_bytes = read_image(ctx, target_dyn);
    EXPECT(dyn_bytes == static_bytes,
           "dynamic viewport/scissor/line-width render matches the static "
           "pipeline byte-for-byte");

    // Secondary command buffer records dynamic state and draw; executing it
    // matches the inline output.
    VkCommandBuffer sec = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &sec));
    VkCommandBufferInheritanceRenderingInfo iri{};
    iri.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    iri.colorAttachmentCount = 1;
    iri.pColorAttachmentFormats = &fmt;
    iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih.renderPass = VK_NULL_HANDLE;
    ih.framebuffer = VK_NULL_HANDLE;
    ih.pNext = &iri;
    VkCommandBufferBeginInfo sec_bi{};
    sec_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    sec_bi.pInheritanceInfo = &ih;
    VK_CHECK(vkBeginCommandBuffer(sec, &sec_bi));
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    vkCmdSetViewport(sec, 0, 1, &vp);
    vkCmdSetScissor(sec, 0, 1, &sc);
    vkCmdSetLineWidth(sec, 1.0f);
    vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
    vkCmdDraw(sec, 6, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec));
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target_sec.view,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, &ca,
                    &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdExecuteCommands(ctx.cb, 1, &sec);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    auto sec_bytes = read_image(ctx, target_sec);
    EXPECT(sec_bytes == static_bytes,
           "secondary dynamic state draw matches the static/inline output");

    // Secondary dynamic pipeline draw without setting required state is
    // rejected; executing it leaves only the clear background.
    VkCommandBuffer sec_bad = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &sec_bad));
    VK_CHECK(vkBeginCommandBuffer(sec_bad, &sec_bi));
    vkCmdBindPipeline(sec_bad, VK_PIPELINE_BIND_POINT_GRAPHICS, p_dyn);
    vkCmdBindVertexBuffers(sec_bad, 0, 1, &vb.buffer, &off);
    vkCmdDraw(sec_bad, 6, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec_bad));
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target_sec.view,
                    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, &ca,
                    &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdExecuteCommands(ctx.cb, 1, &sec_bad);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    {
        auto got = read_image(ctx, target_sec);
        std::vector<uint8_t> clear(static_cast<size_t>(kW) * kH * 4);
        for (size_t i = 0; i < clear.size(); i += 4) {
            clear[i] = 32;
            clear[i + 1] = 64;
            clear[i + 2] = 96;
            clear[i + 3] = 128;
        }
        EXPECT(got == clear,
               "secondary dynamic draw without required state rejected");
    }

    vkDestroyPipeline(ctx.device, p_static, nullptr);
    vkDestroyPipeline(ctx.device, p_dyn, nullptr);
    vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
    vkFreeMemory(ctx.device, vb.memory, nullptr);
    destroy_image(ctx, &target_static);
    destroy_image(ctx, &target_dyn);
    destroy_image(ctx, &target_sec);
    std::printf("test_dynamic_state: PASS\n");
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

// Slice 1: dynamic stencil state breadth (test enable, ops, compare/write
// masks, reference), full pass-through to the depth/stencil ROP and loud
// negatives.
bool test_dynamic_stencil(Ctx& ctx) {
    Image pass_t, fail_t, depth;
    if (!create_color(ctx, &pass_t) || !create_color(ctx, &fail_t) ||
        !create_depth(ctx, VK_FORMAT_D24_UNORM_S8_UINT, &depth))
        return false;
    Buffer red, green;
    if (!make_quad_color_depth(ctx, 0.5f, 1.0f, 0.0f, 0.0f, &red) ||
        !make_quad_color_depth(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &green))
        return false;
    PipeSpec spec;
    spec.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.stencil_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.use_ds = true;
    spec.dynamic_states = {
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic stencil pipeline created");
        return false;
    }
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;

    // Positive: draw red with REPLACE/reference 0xA0/writeMask 0xF0 over
    // cleared stencil 0x05 (=> 0xA5), then draw green only if EQUAL/reference
    // 0xA5/compareMask 0xFF passes.  Invalid setters in between are ignored.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering_ds(ctx.cb, pass_t.view, depth.view, true, 1.0f, 0x05, &ca,
                       &da, &sa, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &red.buffer, &off);
    vkCmdSetStencilTestEnable(ctx.cb, VK_TRUE);
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilCompareMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    // Equal front/back mask/reference calls accept the per-face spelling and
    // collapse to the ROP's single shared stencil state.
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_FRONT_BIT, 0xF0);
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_BACK_BIT, 0xF0);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_FRONT_BIT, 0xA0);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_BACK_BIT, 0xA0);
    // Invalid calls must not disturb the valid dynamic state.
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_BIT,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_ZERO,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_NEVER);
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      static_cast<VkStencilOp>(99), VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, static_cast<VkCompareOp>(99));
    vkCmdSetStencilCompareMask(ctx.cb, static_cast<VkStencilFaceFlags>(0), 0);
    vkCmdSetStencilWriteMask(ctx.cb, static_cast<VkStencilFaceFlags>(0x4), 0);
    vkCmdSetStencilReference(ctx.cb, static_cast<VkStencilFaceFlags>(0), 0);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &green.buffer, &off);
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL);
    vkCmdSetStencilCompareMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xA5);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    auto pass_img = read_image(ctx, pass_t);
    EXPECT(all_pixels_are(pass_img, 0, 255, 0, 255),
           "dynamic stencil ops/masks/reference sequence produces green");

    // Negative gating: compare EQUAL against cleared stencil 0x00 must fail,
    // proving test enable/compare/reference are applied (nonzero draw would
    // leave green otherwise).
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering_ds(ctx.cb, fail_t.view, depth.view, true, 1.0f, 0x00, &ca,
                       &da, &sa, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &green.buffer, &off);
    vkCmdSetStencilTestEnable(ctx.cb, VK_TRUE);
    vkCmdSetStencilOp(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL);
    vkCmdSetStencilCompareMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xA5);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, fail_t) == clear_bytes(),
           "dynamic stencil compare failure rejects draw");

    // Negative: declared dynamic stencil state missing at draw is rejected.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering_ds(ctx.cb, pass_t.view, depth.view, true, 1.0f, 0x00, &ca,
                       &da, &sa, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &green.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, pass_t) == clear_bytes(),
           "dynamic stencil missing state rejected loudly");

    // Negative pipeline creation: duplicate dynamic stencil state.
    PipeSpec dup = spec;
    dup.dynamic_states.push_back(VK_DYNAMIC_STATE_STENCIL_REFERENCE);
    VkPipeline dup_pipe = VK_NULL_HANDLE;
    EXPECT(create_pipe(ctx, dup, &dup_pipe) == VK_ERROR_FEATURE_NOT_PRESENT &&
               dup_pipe == VK_NULL_HANDLE,
           "duplicate dynamic stencil state rejected");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &red);
    destroy_buffer(ctx, &green);
    destroy_image(ctx, &pass_t);
    destroy_image(ctx, &fail_t);
    destroy_image(ctx, &depth);
    std::printf("dynamic stencil: PASS\n");
    return true;
}

// Slice 2: dynamic depth bounds and depth bias (bounded constant bias with
// slope/clamp 0) with invalid-setter and missing-state rejection.
bool test_dynamic_depth_bounds(Ctx& ctx) {
    Image pass_t, fail_t, depth;
    if (!create_color(ctx, &pass_t) || !create_color(ctx, &fail_t) ||
        !create_depth(ctx, VK_FORMAT_D32_SFLOAT, &depth))
        return false;
    Buffer green;
    if (!make_quad_color_depth(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &green))
        return false;
    PipeSpec spec;
    spec.depth_format = VK_FORMAT_D32_SFLOAT;
    spec.use_ds = true;
    spec.dynamic_states = {
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth bounds pipeline created");
        return false;
    }
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;
    auto record_common = [&](Ctx& c, Image* t) {
        reset(c);
        if (!begin(c)) return false;
        begin_rendering_ds(c.cb, t->view, depth.view, false, 1.0f, 0, &ca, &da,
                           &sa, &ri);
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(c.cb, 0, 1, &green.buffer, &off);
        vkCmdSetDepthTestEnable(c.cb, VK_TRUE);
        vkCmdSetDepthWriteEnable(c.cb, VK_FALSE);
        vkCmdSetDepthCompareOp(c.cb, VK_COMPARE_OP_LESS);
        return true;
    };

    // Positive: depth 0.5 passes bounds [0.4, 0.6]; invalid bounds ignored.
    if (!record_common(ctx, &pass_t)) return false;
    vkCmdSetDepthBoundsTestEnable(ctx.cb, VK_TRUE);
    vkCmdSetDepthBounds(ctx.cb, 0.4f, 0.6f);
    vkCmdSetDepthBounds(ctx.cb, 0.9f, 0.2f);
    vkCmdSetDepthBounds(ctx.cb, -1.0f, 2.0f);
    vkCmdSetDepthBounds(ctx.cb, std::nanf(""), 1.0f);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, pass_t), 0, 255, 0, 255),
           "dynamic depth bounds pass draws green");

    // Negative: bounds [0.6, 0.9] reject depth 0.5.
    if (!record_common(ctx, &fail_t)) return false;
    vkCmdSetDepthBoundsTestEnable(ctx.cb, VK_TRUE);
    vkCmdSetDepthBounds(ctx.cb, 0.6f, 0.9f);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, fail_t) == clear_bytes(),
           "dynamic depth bounds reject out-of-range fragment");

    // Negative: missing dynamic bounds values rejected at draw.
    if (!record_common(ctx, &pass_t)) return false;
    vkCmdSetDepthBoundsTestEnable(ctx.cb, VK_TRUE);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, pass_t) == clear_bytes(),
           "dynamic depth bounds missing values rejected loudly");

    // Negative: depth bounds without a depth attachment rejected.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, pass_t.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &green.buffer, &off);
    vkCmdSetDepthTestEnable(ctx.cb, VK_FALSE);
    vkCmdSetDepthWriteEnable(ctx.cb, VK_FALSE);
    vkCmdSetDepthCompareOp(ctx.cb, VK_COMPARE_OP_ALWAYS);
    vkCmdSetDepthBoundsTestEnable(ctx.cb, VK_TRUE);
    vkCmdSetDepthBounds(ctx.cb, 0.0f, 1.0f);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, pass_t) == clear_bytes(),
           "dynamic depth bounds without depth attachment rejected");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &green);
    destroy_image(ctx, &pass_t);
    destroy_image(ctx, &fail_t);
    destroy_image(ctx, &depth);
    std::printf("dynamic depth bounds: PASS\n");
    return true;
}

bool test_dynamic_depth_bias(Ctx& ctx) {
    Image pass_t, fail_t, depth;
    if (!create_color(ctx, &pass_t) || !create_color(ctx, &fail_t) ||
        !create_depth(ctx, VK_FORMAT_D24_UNORM_S8_UINT, &depth))
        return false;
    Buffer green;
    if (!make_quad_color_depth(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &green))
        return false;
    PipeSpec spec;
    spec.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.stencil_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.use_ds = true;
    spec.dynamic_states = {
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth bias pipeline created");
        return false;
    }
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;
    auto record_common = [&](Ctx& c, Image* t) {
        reset(c);
        if (!begin(c)) return false;
        begin_rendering_ds(c.cb, t->view, depth.view, true, 0.49f, 0, &ca, &da,
                           &sa, &ri);
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(c.cb, 0, 1, &green.buffer, &off);
        vkCmdSetDepthTestEnable(c.cb, VK_TRUE);
        vkCmdSetDepthWriteEnable(c.cb, VK_FALSE);
        vkCmdSetDepthCompareOp(c.cb, VK_COMPARE_OP_LESS);
        return true;
    };

    // Positive: source depth 0.5 + (-1e6 raw units) is nearer than clear 0.5
    // so LESS passes; non-zero slope is accepted (the flat quad has m = 0),
    // and invalid clamp/non-finite bias calls are ignored.
    if (!record_common(ctx, &pass_t)) return false;
    vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
    vkCmdSetDepthBias(ctx.cb, -1000000.0f, 0.0f, 2.0f);
    vkCmdSetDepthBias(ctx.cb, 5.0f, 0.0f, std::nanf(""));
    vkCmdSetDepthBias(ctx.cb, 5.0f, -1.0f, 0.0f);
    vkCmdSetDepthBias(ctx.cb, std::nanf(""), 0.0f, 0.0f);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, pass_t), 0, 255, 0, 255),
           "dynamic depth bias applies constant raw bias");

    // Negative: bias disabled restores equal depth and LESS rejects.
    if (!record_common(ctx, &fail_t)) return false;
    vkCmdSetDepthBias(ctx.cb, -1000000.0f, 0.0f, 0.0f);
    vkCmdSetDepthBiasEnable(ctx.cb, VK_FALSE);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, fail_t) == clear_bytes(),
           "dynamic depth bias disable restores unbiased compare");

    // Negative: missing dynamic bias value rejected.
    if (!record_common(ctx, &pass_t)) return false;
    vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, pass_t) == clear_bytes(),
           "dynamic depth bias missing value rejected loudly");

    // Negative: missing depth bias enable rejected.
    if (!record_common(ctx, &pass_t)) return false;
    vkCmdSetDepthBias(ctx.cb, -1000000.0f, 0.0f, 0.0f);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, pass_t) == clear_bytes(),
           "dynamic depth bias missing enable rejected loudly");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &green);
    destroy_image(ctx, &pass_t);
    destroy_image(ctx, &fail_t);
    destroy_image(ctx, &depth);
    std::printf("dynamic depth bias: PASS\n");
    return true;
}

// Slice 3: dynamic primitive topology and primitive restart.
bool test_dynamic_topology_restart(Ctx& ctx) {
    Image target;
    if (!create_color(ctx, &target)) return false;
    std::vector<Vertex3> pts;
    const int pix[3][2] = {{1, 1}, {4, 2}, {6, 3}};
    for (int i = 0; i < 3; ++i) {
        Vertex3 v{};
        v.pos[0] = (static_cast<float>(pix[i][0]) + 0.5f) / kW * 2.0f - 1.0f;
        v.pos[1] = (static_cast<float>(pix[i][1]) + 0.5f) / kH * 2.0f - 1.0f;
        v.pos[2] = 0.5f;
        v.color[0] = 0.0f;
        v.color[1] = 1.0f;
        v.color[2] = 0.0f;
        pts.push_back(v);
        pts.push_back(v);
    }
    Buffer point_vb;
    if (!make_vertex_buffer(ctx, pts, &point_vb,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
        return false;
    PipeSpec spec;
    spec.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    spec.dynamic_states = {VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                           VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic topology pipeline created");
        return false;
    }
    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &point_vb.buffer, &off);
    vkCmdSetPrimitiveTopology(ctx.cb, VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
    // Patch topology is outside the subset and ignored (does not disturb).
    vkCmdSetPrimitiveTopology(ctx.cb, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
    vkCmdSetPrimitiveRestartEnable(ctx.cb, VK_FALSE);
    vkCmdDraw(ctx.cb, static_cast<uint32_t>(pts.size()), 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    auto got = read_image(ctx, target);
    std::vector<uint8_t> expect = clear_bytes();
    for (int i = 0; i < 3; ++i) {
        const size_t o =
            (static_cast<size_t>(pix[i][1]) * kW + pix[i][0]) * 4;
        expect[o + 0] = 0;
        expect[o + 1] = 255;
        expect[o + 2] = 0;
        expect[o + 3] = 255;
    }
    EXPECT(got == expect,
           "dynamic topology POINT_LIST produced exact point pixels");

    // Negative: primitive restart on a non-strip topology rejected; patch
    // topology rejected as geometry/tessellation boundary.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &point_vb.buffer, &off);
    vkCmdSetPrimitiveTopology(ctx.cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetPrimitiveRestartEnable(ctx.cb, VK_TRUE);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdSetPrimitiveTopology(ctx.cb, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
    vkCmdSetPrimitiveRestartEnable(ctx.cb, VK_FALSE);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic restart on list and patch topology rejected loudly");

    // Positive primitive restart: indexed TRIANGLE_STRIP with restart index
    // 0xFFFF draws the quad twice; without restart 0xFFFF is out of range.
    std::vector<Vertex3> quad(4);
    const float q4[4][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        quad[i].pos[0] = q4[i][0];
        quad[i].pos[1] = q4[i][1];
        quad[i].pos[2] = 0.5f;
        quad[i].color[0] = 0.0f;
        quad[i].color[1] = 1.0f;
        quad[i].color[2] = 0.0f;
    }
    Buffer quad_vb, ib;
    if (!make_vertex_buffer(ctx, quad, &quad_vb,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) ||
        !make_vertex_buffer_u16(ctx, {0, 1, 2, 3, 0xFFFF, 0, 1, 2, 3}, &ib))
        return false;
    PipeSpec strip_spec;
    strip_spec.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    strip_spec.dynamic_states = {VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
    VkPipeline strip_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, strip_spec, &strip_pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic restart strip pipeline created");
        return false;
    }
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, strip_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad_vb.buffer, &off);
    vkCmdBindIndexBuffer(ctx.cb, ib.buffer, 0, VK_INDEX_TYPE_UINT16);
    vkCmdSetPrimitiveRestartEnable(ctx.cb, VK_TRUE);
    vkCmdDrawIndexed(ctx.cb, 9, 1, 0, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, target), 0, 255, 0, 255),
           "dynamic primitive restart draws full indexed strip twice");

    // Negative: missing dynamic primitive restart state rejected.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, strip_pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad_vb.buffer, &off);
    vkCmdBindIndexBuffer(ctx.cb, ib.buffer, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(ctx.cb, 9, 1, 0, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic primitive restart missing state rejected loudly");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyPipeline(ctx.device, strip_pipe, nullptr);
    destroy_buffer(ctx, &point_vb);
    destroy_buffer(ctx, &quad_vb);
    destroy_buffer(ctx, &ib);
    destroy_image(ctx, &target);
    std::printf("dynamic topology/restart: PASS\n");
    return true;
}

// Slice 4: dynamic vertex input binding stride + viewport/scissor count forms.
bool test_dynamic_stride_viewport_count(Ctx& ctx) {
    Image target;
    if (!create_color(ctx, &target)) return false;
    Buffer quad;
    if (!make_quad_color_depth(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &quad))
        return false;
    PipeSpec spec;
    spec.binding_stride = 32;  // static stride ignored by dynamic override
    spec.null_state_arrays = true;
    spec.dynamic_states = {VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
                           VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                           VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic stride/viewport-count pipeline created");
        return false;
    }
    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    const VkDeviceSize stride24 = sizeof(Vertex3);
    const VkDeviceSize stride16 = 16;
    const VkDeviceSize stride0 = 0;
    const VkDeviceSize size = VK_WHOLE_SIZE;

    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewportWithCount(ctx.cb, 1, &vp);
    vkCmdSetScissorWithCount(ctx.cb, 1, &sc);
    // Invalid count/array calls ignored without corrupting valid state.
    vkCmdSetViewportWithCount(ctx.cb, 0, &vp);
    vkCmdSetViewportWithCount(ctx.cb, 2, &vp);
    vkCmdSetViewportWithCount(ctx.cb, 1, nullptr);
    VkViewport bad_vp = vp;
    bad_vp.width = -1.0f;
    vkCmdSetViewportWithCount(ctx.cb, 1, &bad_vp);
    vkCmdSetScissorWithCount(ctx.cb, 0, &sc);
    vkCmdSetScissorWithCount(ctx.cb, 2, &sc);
    vkCmdSetScissorWithCount(ctx.cb, 1, nullptr);
    VkRect2D bad_sc{{-1, 0}, {kW, kH}};
    vkCmdSetScissorWithCount(ctx.cb, 1, &bad_sc);
    vkCmdBindVertexBuffers2(ctx.cb, 0, 1, &quad.buffer, &off, nullptr,
                            &stride24);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, target), 0, 255, 0, 255),
           "dynamic stride + viewport/scissor count render matches full quad");

    // Negative: missing dynamic stride rejected.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewportWithCount(ctx.cb, 1, &vp);
    vkCmdSetScissorWithCount(ctx.cb, 1, &sc);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic stride missing state rejected loudly");

    // Negative: stride smaller than attribute range rejected at draw.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewportWithCount(ctx.cb, 1, &vp);
    vkCmdSetScissorWithCount(ctx.cb, 1, &sc);
    vkCmdBindVertexBuffers2(ctx.cb, 0, 1, &quad.buffer, &off, nullptr,
                            &stride16);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic stride attribute overrun rejected loudly");

    // Negative: zero stride, pSizes non-null and missing viewport count.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetViewportWithCount(ctx.cb, 1, &vp);
    vkCmdSetScissorWithCount(ctx.cb, 1, &sc);
    vkCmdBindVertexBuffers2(ctx.cb, 0, 1, &quad.buffer, &off, &size, &stride24);
    vkCmdBindVertexBuffers2(ctx.cb, 0, 1, &quad.buffer, &off, nullptr,
                            &stride0);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic stride zero/pSizes rejected loudly");

    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdSetScissorWithCount(ctx.cb, 1, &sc);
    vkCmdBindVertexBuffers2(ctx.cb, 0, 1, &quad.buffer, &off, nullptr,
                            &stride24);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic viewport-with-count missing state rejected loudly");

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &quad);
    destroy_image(ctx, &target);
    std::printf("dynamic stride/viewport-count: PASS\n");
    return true;
}

// Slice 6: vkCmdSetBlendConstants / VK_DYNAMIC_STATE_BLEND_CONSTANTS.
// The four floats are stored on the command buffer and snapshotted per draw.
// Both the legacy ROP blend-mode subset (SRC_ALPHA) and the generic
// CONSTANT_COLOR/CONSTANT_ALPHA factor path are exercised; the latter is
// accepted on the host RefBackend and the RTL default profile.
bool test_dynamic_blend_constants(Ctx& ctx) {
    Image target;
    if (!create_color(ctx, &target)) return false;
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;

    PipeSpec spec;
    spec.dynamic_states = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    spec.blend_enable = true;
    spec.blend_op = VK_BLEND_OP_ADD;
    spec.src_color_blend = VK_BLEND_FACTOR_SRC_ALPHA;
    spec.dst_color_blend = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    spec.src_alpha_blend = VK_BLEND_FACTOR_SRC_ALPHA;
    spec.dst_alpha_blend = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic blend-constants pipeline created");
        return false;
    }

    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;

    // Declared dynamic state missing at draw: rejected loudly, clear remains.
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "dynamic blend constants missing state rejected loudly");

    // Positive: setter records the latest four values and the draw renders
    // with the supported SRC_ALPHA blend factors (source alpha is 1.0, so
    // the quad output is unchanged and fully covers the target).
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    const float bc_first[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    const float bc_other[4] = {1.0f, 0.0f, 0.5f, 0.25f};
    vkCmdSetBlendConstants(ctx.cb, bc_first);
    vkCmdSetBlendConstants(ctx.cb, bc_other);
    vkCmdSetBlendConstants(ctx.cb, bc_first);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, target), 64, 128, 191, 255),
           "dynamic blend constants snapshot draws with live blend state");

    // Constant blend factors are part of the generic Vulkan blend factor
    // matrix and are accepted on both the host and RTL backends.
    PipeSpec constant_spec;
    constant_spec.dynamic_states = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    constant_spec.blend_enable = true;
    constant_spec.blend_op = VK_BLEND_OP_ADD;
    constant_spec.src_color_blend = VK_BLEND_FACTOR_CONSTANT_COLOR;
    constant_spec.dst_color_blend = VK_BLEND_FACTOR_ONE;
    constant_spec.src_alpha_blend = VK_BLEND_FACTOR_CONSTANT_ALPHA;
    constant_spec.dst_alpha_blend = VK_BLEND_FACTOR_ONE;
    VkPipeline bad = VK_NULL_HANDLE;
    EXPECT(create_pipe(ctx, constant_spec, &bad) == VK_SUCCESS &&
               bad != VK_NULL_HANDLE,
           "constant blend factors accepted on the generic blend path");
    if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_image(ctx, &target);
    std::printf("dynamic blend constants: PASS\n");
    return true;
}

// Slice 5: geometry/tessellation decision remains an explicit loud-rejection
// boundary (patch topology rejected; hardware GS/TS stays unadvertised).
bool test_geometry_decision_boundary(Ctx& ctx) {
    Image target;
    if (!create_color(ctx, &target)) return false;
    Buffer vb;
    if (!make_quad(ctx, &vb)) return false;
    PipeSpec spec;
    spec.dynamic_states = {VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) return false;
    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    VkDeviceSize off = 0;
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdSetPrimitiveTopology(ctx.cb, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(read_image(ctx, target) == clear_bytes(),
           "geometry/tessellation patch topology rejected loudly");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_image(ctx, &target);
    std::printf("geometry decision boundary: PASS\n");
    return true;
}

// Vertex-fetch defaults: a vec2 attribute feeding a vec4 shader input must
// supply the missing z/w components as (0,1), and a static INSTANCE-rate
// binding with stride 0 must fetch element 0 repeatedly.
bool test_vertex_fetch_defaults(Ctx& ctx) {
    Image target;
    if (!create_color(ctx, &target)) return false;
    Buffer vb;
    if (!make_quad_color_depth(ctx, 0.0f, 1.0f, 0.0f, 0.0f, &vb))
        return false;
    PipeSpec spec;
    spec.vert = "vec4_default.vert.spv";
    spec.attr0_format = VK_FORMAT_R32G32_SFLOAT;
    spec.instance_binding_stride0 = true;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, &pipe) != VK_SUCCESS) return false;
    VkRenderingAttachmentInfo ca{};
    VkRenderingInfo ri{};
    reset(ctx);
    if (!begin(ctx)) return false;
    begin_rendering(ctx.cb, target.view, 0, &ca, &ri);
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkBuffer bufs[2] = {vb.buffer, vb.buffer};
    VkDeviceSize offs[2] = {0, 0};
    vkCmdBindVertexBuffers(ctx.cb, 0, 2, bufs, offs);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, target), 255, 0, 0, 255),
           "vec2 attribute defaults vec4 z/w to 0/1 and instance-rate "
           "stride 0 reads element 0");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_image(ctx, &target);
    std::printf("vertex fetch defaults: PASS\n");
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) return 1;
    bool ok = test_dynamic_state(ctx);
    ok = test_dynamic_stencil(ctx) && ok;
    ok = test_dynamic_depth_bounds(ctx) && ok;
    ok = test_dynamic_depth_bias(ctx) && ok;
    ok = test_dynamic_topology_restart(ctx) && ok;
    ok = test_dynamic_stride_viewport_count(ctx) && ok;
    ok = test_dynamic_blend_constants(ctx) && ok;
    ok = test_geometry_decision_boundary(ctx) && ok;
    ok = test_vertex_fetch_defaults(ctx) && ok;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD has no live objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_dynamic_state: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_dynamic_state: PASS\n");
    return 0;
}
