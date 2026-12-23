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
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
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
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    size_t bytes = kW * kH * 4;
};

bool create_color(Ctx& ctx, Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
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
bool make_quad(Ctx& ctx, Buffer* out) {
    Vertex3 verts[6];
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
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof(verts);
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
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
    std::memcpy(mapped, verts, sizeof(verts));
    vkUnmapMemory(ctx.device, out->memory);
    return true;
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
    const char* frag = "depth_tri.frag.spv";
    VkViewport vp{0, 0, kW, kH, 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    float line_width = 1.0f;
    std::vector<VkDynamicState> dynamic_states;
    bool dynamic_states_null = false;
    VkPipelineDynamicStateCreateInfo override_ds{};
    bool use_override_ds = false;
    bool null_state_arrays = false;
};
VkResult create_pipe(Ctx& ctx, const PipeSpec& spec, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = module(ctx, "depth_tri.vert.spv");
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
    VkVertexInputBindingDescription bind{0, sizeof(Vertex3),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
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
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineDynamicStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    ds.dynamicStateCount = static_cast<uint32_t>(spec.dynamic_states.size());
    ds.pDynamicStates =
        spec.dynamic_states_null ? nullptr : spec.dynamic_states.data();
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &fmt;
    ci.pNext = &pri;
    if (spec.use_override_ds)
        ci.pDynamicState = &spec.override_ds;
    else if (spec.dynamic_states_null || !spec.dynamic_states.empty())
        ci.pDynamicState = &ds;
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
    ri->renderArea = {{0, 0}, {kW, kH}};
    ri->layerCount = 1;
    ri->colorAttachmentCount = 1;
    ri->pColorAttachments = ca;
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
    // Negative pipeline creation: unsupported/malformed dynamic state forms.
    {
        PipeSpec bad;
        bad.dynamic_states = {VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE};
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
    vkCmdSetLineWidth(ctx.cb, 0.5f);
    vkCmdSetLineWidth(ctx.cb, 9.0f);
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

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) return 1;
    bool ok = test_dynamic_state(ctx);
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
