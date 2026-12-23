// Batch 14 X4: bounded dynamic viewport/scissor state, vertex-format matrix,
// primitive/state negative capabilities and RefBackend/RTL byte-exact output.
//
// AURORA_VK_DYNSTATE_OUT writes the 16x16 dynamic draw dump for the RTL driver.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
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

constexpr uint32_t kW = 16;
constexpr uint32_t kH = 16;
constexpr size_t kImageBytes = kW * kH * 4;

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

    bool init(bool expect_empty = true) {
        EXPECT(!expect_empty || aurora_icd_live_objects() == 0,
               "ICD starts with live objects");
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
    VkFramebuffer fb = VK_NULL_HANDLE;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 VkBuffer* out, VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, out));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, *out, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, *out, *mem, 0));
    return true;
}

void destroy_buffer(Ctx& ctx, VkBuffer b, VkDeviceMemory m) {
    if (b) vkDestroyBuffer(ctx.device, b, nullptr);
    if (m) vkFreeMemory(ctx.device, m, nullptr);
}

bool create_target(Ctx& ctx, VkRenderPass rp, Image* out) {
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
    vi.format = ii.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &out->view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &out->fb));
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->fb) vkDestroyFramebuffer(ctx.device, img->fb, nullptr);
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
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = 1;
    sp.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sp;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpci, nullptr, out));
    return true;
}

struct PipelineOpts {
    VkViewport viewport{0.0f, 0.0f, static_cast<float>(kW),
                        static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {kW, kH}};
    std::vector<VkDynamicState> dynamic_state;
    VkFormat attr0_format = VK_FORMAT_R32G32_SFLOAT;
    VkFormat attr1_format = VK_FORMAT_R32G32B32_SFLOAT;
    uint32_t attr1_location = 1;
    uint32_t attr1_offset = 8;
    uint32_t stride = 20;
    uint32_t viewport_count = 1;
    uint32_t scissor_count = 1;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool restart = false;
    VkPolygonMode polygon = VK_POLYGON_MODE_FILL;
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    float line_width = 1.0f;
    uint32_t divisor = 0;
    bool input_rate_instance = false;
    bool null_dynamic_array = false;
    bool missing_attr_binding = false;
    bool explicit_divisor_state = false;
};

bool create_pipeline(Ctx& ctx, VkRenderPass rp, VkPipelineLayout layout,
                     VkShaderModule vs, VkShaderModule fs,
                     const PipelineOpts& o, VkPipeline* out,
                     VkResult* result = nullptr) {
    *out = VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bindings[1]{};
    bindings[0].binding = 0;
    bindings[0].stride = o.stride;
    bindings[0].inputRate = o.input_rate_instance
                                ? VK_VERTEX_INPUT_RATE_INSTANCE
                                : VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0].location = 0;
    attrs[0].binding = 0;
    attrs[0].format = o.attr0_format;
    attrs[0].offset = 0;
    attrs[1].location = o.attr1_location;
    attrs[1].binding = o.missing_attr_binding ? 1 : 0;
    attrs[1].format = o.attr1_format;
    attrs[1].offset = o.attr1_offset;

    VkPipelineVertexInputDivisorStateCreateInfoEXT ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT;
    VkVertexInputBindingDivisorDescriptionEXT ddesc{};
    ddesc.binding = 0;
    ddesc.divisor = o.divisor;
    if (o.explicit_divisor_state) {
        ds.vertexBindingDivisorCount = 1;
        ds.pVertexBindingDivisors = &ddesc;
    }

    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = bindings;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    vis.pNext = o.explicit_divisor_state ? &ds : nullptr;

    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = o.topology;
    ias.primitiveRestartEnable = o.restart ? VK_TRUE : VK_FALSE;

    bool dyn_vp = false, dyn_sc = false;
    for (VkDynamicState d : o.dynamic_state) {
        if (d == VK_DYNAMIC_STATE_VIEWPORT) dyn_vp = true;
        if (d == VK_DYNAMIC_STATE_SCISSOR) dyn_sc = true;
    }
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = o.viewport_count;
    vps.scissorCount = o.scissor_count;
    vps.pViewports = dyn_vp ? nullptr : &o.viewport;
    vps.pScissors = dyn_sc ? nullptr : &o.scissor;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = o.polygon;
    rs.cullMode = o.cull;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = o.line_width;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;

    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = static_cast<uint32_t>(o.dynamic_state.size());
    dyn.pDynamicStates = (o.null_dynamic_array || o.dynamic_state.empty())
                             ? nullptr
                             : o.dynamic_state.data();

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
    ci.pDynamicState = (o.dynamic_state.empty() && !o.null_dynamic_array)
                           ? nullptr
                           : &dyn;
    ci.layout = layout;
    ci.renderPass = rp;
    ci.subpass = 0;
    const VkResult r =
        vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    if (result) *result = r;
    return r == VK_SUCCESS;
}

bool create_layout(Ctx& ctx, VkPipelineLayout* out) {
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, out));
    return true;
}

bool make_module(Ctx& ctx, const char* name, VkShaderModule* out) {
    const std::vector<uint8_t> code =
        read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    if (code.empty() || (code.size() % 4) != 0) return false;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VK_CHECK(vkCreateShaderModule(ctx.device, &ci, nullptr, out));
    return true;
}

struct Vertex {
    float pos[2];
    float color[3];
};

// Renders kImageBytes into `out`.  Static mode binds pipe[0]/pipe[1] before
// each draw; dynamic mode binds pipe[0] and emits vkCmdSetViewport/Scissor for
// each draw.  `mode`: 0 static sequence, 1 dynamic sequence, 2 clear only,
// 3 missing-dynamic-state (draw must be rejected at record time), 4 dynamic
// sequence with invalid setters injected after each valid setter.
bool render(Ctx& ctx, VkRenderPass rp, Image& target, VkBuffer vb,
            VkPipeline pipe0, VkPipeline pipe1, int mode,
            const VkViewport vp[2], const VkRect2D sc[2], VkBuffer rb,
            VkDeviceMemory rb_mem, std::vector<uint8_t>* out) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clear{};
    clear.color = {{0.02f, 0.03f, 0.04f, 1.0f}};
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = target.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    if (mode != 2) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe0);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        for (int d = 0; d < 2; ++d) {
            if (mode == 0 && d == 1)
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe1);
            if (mode == 1 || mode == 4) {
                vkCmdSetViewport(ctx.cb, 0, 1, &vp[d]);
                vkCmdSetScissor(ctx.cb, 0, 1, &sc[d]);
                if (mode == 4) {
                    VkViewport two_vp[2] = {vp[d], vp[d]};
                    VkViewport bad_vp = vp[d];
                    bad_vp.width = 0.0f;
                    VkViewport nan_vp = vp[d];
                    nan_vp.x = std::numeric_limits<float>::quiet_NaN();
                    VkRect2D two_sc[2] = {sc[d], sc[d]};
                    VkRect2D bad_sc = sc[d];
                    bad_sc.offset.x = -1;
                    vkCmdSetViewport(ctx.cb, 1, 1, &vp[d]);
                    vkCmdSetViewport(ctx.cb, 0, 2, two_vp);
                    vkCmdSetViewport(ctx.cb, 0, 1, &bad_vp);
                    vkCmdSetViewport(ctx.cb, 0, 1, &nan_vp);
                    vkCmdSetScissor(ctx.cb, 1, 1, &sc[d]);
                    vkCmdSetScissor(ctx.cb, 0, 2, two_sc);
                    vkCmdSetScissor(ctx.cb, 0, 1, &bad_sc);
                }
            }
            if (mode != 3) vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        }
    }
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, target.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + kImageBytes);
    vkUnmapMemory(ctx.device, rb_mem);
    return true;
}

bool run_tests() {
    Ctx ctx;
    if (!ctx.init()) return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{};
    bool ok = create_render_pass(ctx, &rp) && create_target(ctx, rp, &target);
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    ok = ok && create_layout(ctx, &layout) &&
         make_module(ctx, "triangle.vert.spv", &vs) &&
         make_module(ctx, "triangle.frag.spv", &fs);
    VkBuffer vb = VK_NULL_HANDLE, rb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    ok = ok && make_buffer(ctx, 3 * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           &vb, &vb_mem) &&
         make_buffer(ctx, kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb,
                     &rb_mem);
    if (!ok) {
        destroy_buffer(ctx, vb, vb_mem);
        destroy_buffer(ctx, rb, rb_mem);
        if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        destroy_image(ctx, &target);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        ctx.destroy();
        return false;
    }
    {
        const Vertex verts[3] = {
            {{-1.0f, -1.0f}, {1.0f, 0.0f, 0.0f}},
            {{3.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},
            {{-1.0f, 3.0f}, {0.0f, 0.0f, 1.0f}},
        };
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
    }

    // --- dynamic viewport/scissor positive sequence + static reference ----
    PipelineOpts base{};
    const VkViewport vps[2] = {
        {2.0f, 2.0f, 12.0f, 12.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f},
    };
    const VkRect2D scs[2] = {
        {{4, 4}, {8, 8}},
        {{1, 1}, {14, 14}},
    };
    PipelineOpts p0 = base;
    p0.viewport = vps[0];
    p0.scissor = scs[0];
    PipelineOpts p1 = base;
    p1.viewport = vps[1];
    p1.scissor = scs[1];
    PipelineOpts dyn = base;
    dyn.dynamic_state = {VK_DYNAMIC_STATE_VIEWPORT,
                         VK_DYNAMIC_STATE_SCISSOR};
    VkPipeline pipe0 = VK_NULL_HANDLE, pipe1 = VK_NULL_HANDLE,
               pipe_dyn = VK_NULL_HANDLE;
    ok = ok && create_pipeline(ctx, rp, layout, vs, fs, p0, &pipe0) &&
         create_pipeline(ctx, rp, layout, vs, fs, p1, &pipe1) &&
         create_pipeline(ctx, rp, layout, vs, fs, dyn, &pipe_dyn);
    std::vector<uint8_t> static_img, dyn_img;
    if (ok) {
        // Mode 4 emits the same dynamic setter sequence as mode 1 and then
        // injects invalid setters; matching the static reference proves both
        // the dynamic state path and that invalid setters were ignored.
        ok = ok && render(ctx, rp, target, vb, pipe0, pipe1, 0, vps, scs,
                          rb, rb_mem, &static_img) &&
             render(ctx, rp, target, vb, pipe_dyn, pipe_dyn, 4, vps, scs,
                    rb, rb_mem, &dyn_img);
        const bool dyn_ok = dyn_img == static_img;
        EXPECT(dyn_ok,
               "dynamic viewport/scissor sequence matches static reference");
        if (dyn_ok)
            std::printf("ok   dynamic viewport/scissor sequence matches "
                        "static reference: %zu bytes exact\n",
                        dyn_img.size());
        ok = ok && dyn_ok;
        EXPECT(dyn_ok, "dynamic invalid setter values ignored");
        if (dyn_ok)
            std::printf("ok   dynamic invalid setter values ignored\n");
    }

    // --- missing dynamic state: fresh submission is clear-only -------------
    {
        std::vector<uint8_t> clear_ref, clear_only;
        if (ok) {
            ok = ok && render(ctx, rp, target, vb, pipe0, pipe0, 2, vps, scs,
                              rb, rb_mem, &clear_ref) &&
                 render(ctx, rp, target, vb, pipe_dyn, pipe_dyn, 3, vps, scs,
                        rb, rb_mem, &clear_only);
            bool rejected = clear_ref == clear_only;
            EXPECT(rejected, "dynamic missing state rejected loudly");
            if (rejected)
                std::printf("ok   dynamic missing state rejected loudly\n");
            ok = ok && rejected;
        }
    }

    // --- unsupported/duplicate dynamic state creation matrix --------------
    {
        auto expect_pipeline_fail = [&](const char* what,
                                        const PipelineOpts& o) -> bool {
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = VK_SUCCESS;
            create_pipeline(ctx, rp, layout, vs, fs, o, &p, &r);
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        for (VkDynamicState ds : {VK_DYNAMIC_STATE_CULL_MODE,
                                  VK_DYNAMIC_STATE_FRONT_FACE,
                                  VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                                  VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                                  VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
                                  VK_DYNAMIC_STATE_LINE_WIDTH,
                                  VK_DYNAMIC_STATE_DEPTH_BIAS,
                                  VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                                  VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
                                  VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK}) {
            PipelineOpts o = base;
            o.dynamic_state = {ds};
            char label[128];
            std::snprintf(label, sizeof label,
                          "unsupported dynamic state %d rejected loudly",
                          static_cast<int>(ds));
            ok = ok && expect_pipeline_fail(label, o);
        }
        PipelineOpts dup = base;
        dup.dynamic_state = {VK_DYNAMIC_STATE_VIEWPORT,
                             VK_DYNAMIC_STATE_VIEWPORT};
        ok = ok && expect_pipeline_fail("duplicate dynamic viewport rejected loudly",
                                        dup);
        PipelineOpts dup2 = base;
        dup2.dynamic_state = {VK_DYNAMIC_STATE_SCISSOR,
                              VK_DYNAMIC_STATE_SCISSOR};
        ok = ok && expect_pipeline_fail("duplicate dynamic scissor rejected loudly",
                                        dup2);
        PipelineOpts nullarr = base;
        nullarr.dynamic_state = {VK_DYNAMIC_STATE_VIEWPORT};
        nullarr.null_dynamic_array = true;
        ok = ok && expect_pipeline_fail("null dynamic state array rejected loudly",
                                        nullarr);
        PipelineOpts vp2 = base;
        vp2.viewport_count = 2;
        ok = ok && expect_pipeline_fail("two viewport slots rejected loudly",
                                        vp2);
        PipelineOpts sc2 = base;
        sc2.scissor_count = 2;
        ok = ok && expect_pipeline_fail("two scissor slots rejected loudly",
                                        sc2);
    }

    // --- vertex-format and state negative capability matrix ---------------
    {
        auto expect_ok = [&](const char* what, const PipelineOpts& o) -> bool {
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = VK_SUCCESS;
            create_pipeline(ctx, rp, layout, vs, fs, o, &p, &r);
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            EXPECT(r == VK_SUCCESS, what);
            if (r == VK_SUCCESS)
                std::printf("ok   %s accepted\n", what);
            return r == VK_SUCCESS;
        };
        auto expect_fail = [&](const char* what,
                               const PipelineOpts& o) -> bool {
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = VK_SUCCESS;
            create_pipeline(ctx, rp, layout, vs, fs, o, &p, &r);
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        const VkFormat good_fmts[] = {
            VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
            VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
        for (VkFormat f : good_fmts) {
            PipelineOpts o = base;
            o.attr0_format = f;
            o.stride = 32;
            o.attr1_offset = 16;
            ok = ok && expect_ok("supported vertex format accepted", o);
        }
        for (VkFormat f : {VK_FORMAT_R8G8B8A8_UNORM,
                           VK_FORMAT_R16G16_SFLOAT,
                           VK_FORMAT_R32_SINT,
                           VK_FORMAT_R32G32B32_SINT,
                           VK_FORMAT_R16G16B16A16_SNORM}) {
            PipelineOpts o = base;
            o.attr0_format = f;
            ok = ok && expect_fail("unsupported vertex format rejected", o);
        }
        PipelineOpts st = base;
        st.stride = 0;
        ok = ok && expect_fail("zero vertex stride rejected loudly", st);
        st.stride = 2049;
        ok = ok && expect_fail("oversized vertex stride rejected loudly", st);
        PipelineOpts over = base;
        over.attr1_offset = 17;
        ok = ok && expect_fail("attribute stride overrun rejected loudly",
                               over);
        PipelineOpts miss = base;
        miss.missing_attr_binding = true;
        ok = ok && expect_fail("missing attribute binding rejected loudly",
                               miss);
        PipelineOpts loc = base;
        loc.attr1_location = 16;
        ok = ok && expect_fail("attribute location 16 rejected loudly", loc);
        PipelineOpts vdiv = base;
        vdiv.explicit_divisor_state = true;
        vdiv.divisor = 1;
        ok = ok && expect_fail("vertex-rate divisor rejected loudly", vdiv);
        PipelineOpts idiv0 = base;
        idiv0.input_rate_instance = true;
        idiv0.explicit_divisor_state = true;
        idiv0.divisor = 0;
        ok = ok && expect_fail("instance-rate divisor 0 rejected loudly",
                               idiv0);
        PipelineOpts idiv1 = base;
        idiv1.input_rate_instance = true;
        idiv1.explicit_divisor_state = true;
        idiv1.divisor = 1;
        ok = ok && expect_ok("instance-rate divisor 1 accepted", idiv1);
        PipelineOpts idiv33 = base;
        idiv33.input_rate_instance = true;
        idiv33.explicit_divisor_state = true;
        idiv33.divisor = 33;
        ok = ok && expect_fail("divisor 33 rejected loudly", idiv33);

        PipelineOpts patch = base;
        patch.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        ok = ok && expect_fail("patch-list topology rejected loudly", patch);
        PipelineOpts restart_list = base;
        restart_list.restart = true;
        ok = ok && expect_fail("primitive restart on list rejected loudly",
                               restart_list);
        PipelineOpts restart_strip = base;
        restart_strip.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        restart_strip.restart = true;
        ok = ok && expect_ok("primitive restart on triangle strip accepted",
                             restart_strip);
        PipelineOpts poly = base;
        poly.polygon = VK_POLYGON_MODE_LINE;
        ok = ok && expect_fail("line polygon mode rejected loudly", poly);
        PipelineOpts cull = base;
        cull.cull = static_cast<VkCullModeFlags>(0x8);
        ok = ok && expect_fail("invalid cull mode bits rejected loudly", cull);
        for (float w : {0.0f, 9.0f,
                        std::numeric_limits<float>::quiet_NaN()}) {
            PipelineOpts lw = base;
            lw.line_width = w;
            ok = ok && expect_fail("invalid line width rejected loudly", lw);
        }
        PipelineOpts lw4 = base;
        lw4.line_width = 4.0f;
        ok = ok && expect_ok("line width 4 accepted", lw4);
        if (ok)
            std::printf("ok   vertex format/state matrix: %u supported + "
                        "negative capabilities\n",
                        static_cast<unsigned>(sizeof(good_fmts) /
                                              sizeof(good_fmts[0])));
    }

    if (ok) {
        const char* out_path = std::getenv("AURORA_VK_DYNSTATE_OUT");
        if (out_path && *out_path) {
            std::ofstream out(out_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(dyn_img.data()),
                      static_cast<std::streamsize>(dyn_img.size()));
            ok = static_cast<bool>(out);
        }
    }
    if (pipe0) vkDestroyPipeline(ctx.device, pipe0, nullptr);
    if (pipe1) vkDestroyPipeline(ctx.device, pipe1, nullptr);
    if (pipe_dyn) vkDestroyPipeline(ctx.device, pipe_dyn, nullptr);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "dynamic state test leaves no live ICD objects");
    return ok && g_failures == 0;
}

}  // namespace

int main() {
    const bool ok = run_tests();
    if (!ok) {
        std::fprintf(stderr, "test_dynamic_state: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dynamic_state: PASS\n");
    return 0;
}
