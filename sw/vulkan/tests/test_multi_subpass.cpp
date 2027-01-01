// G6.9g.2 bounded multi-subpass render-pass composition and input/preserve
// attachment breadth (RefBackend + RTL).
//
// Implements the bounded increment on top of G6.9g single-subpass render-pass
// secondary command buffers:
//   * render passes with 1..4 subpasses, arbitrary attachment order, per-subpass
//     colour/depth references, per-subpass resolve attachments, input
//     attachments referencing 1x RGBA8_UNORM colour/resolve attachments,
//     unused/preserve attachments and bounded ordered subpass dependencies;
//   * framebuffer/descriptor/pipeline validation for input attachments
//     (VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT + InputAttachmentIndex SPIR-V
//     lowering to an exact per-pixel texel read);
//   * multi-subpass inline vs secondary command-buffer execution (per-subpass
//     inheritance and vkCmdNextSubpass(2)) producing byte-identical output;
//   * a loud validation matrix for unsupported subpass/input/preserve/resolve/
//     dependency/pipeline forms with no partial mutation.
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
constexpr size_t kColorBytes = static_cast<size_t>(kW) * kH * 4;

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

    VkCommandBuffer allocate(VkCommandBufferLevel level) {
        VkCommandBuffer out = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = level;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &ai, &out) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return out;
    }
};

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
    ii.samples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                              : (samples == 8 ? VK_SAMPLE_COUNT_8_BIT
                                              : VK_SAMPLE_COUNT_1_BIT);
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
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (format == VK_FORMAT_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
    } else if (format == VK_FORMAT_D24_UNORM_S8_UINT ||
               format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    } else if (format == VK_FORMAT_D32_SFLOAT ||
               format == VK_FORMAT_D16_UNORM ||
               format == VK_FORMAT_X8_D24_UNORM_PACK32) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS)
        return false;
    out->format = format;
    out->samples = samples;
    return true;
}

bool create_aspect_view(GfxContext& ctx, const Image& img,
                        VkImageAspectFlags aspect, VkImageView* out) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    const VkResult r = vkCreateImageView(ctx.device, &vi, nullptr, out);
    EXPECT(r == VK_SUCCESS, "aspect image view created");
    return r == VK_SUCCESS;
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

bool write_image_bytes(GfxContext& ctx, const Image& img,
                       const std::vector<uint8_t>& bytes) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, bytes.data(), bytes.size());
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kQuadVerts = 6;
const Vertex3 kFullMid[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.5f}, {0.0f, 0.0f, 0.0f}},
};

struct VertexBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

bool create_vertex_buffer(GfxContext& ctx, VertexBuffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof(kFullMid);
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
    std::memcpy(mapped, kFullMid, sizeof(kFullMid));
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

VkDescriptorSetLayout create_input_layout(GfxContext& ctx,
                                          VkDescriptorType type) {
    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 1;
    bind.descriptorType = type;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = 1;
    ci.pBindings = &bind;
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VkResult r = vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &l);
    EXPECT(r == VK_SUCCESS, "input attachment set layout created");
    return l;
}

VkPipelineLayout create_pipeline_layout(GfxContext& ctx,
                                        VkDescriptorSetLayout dsl) {
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = dsl ? 1u : 0u;
    ci.pSetLayouts = dsl ? &dsl : nullptr;
    VkPipelineLayout l = VK_NULL_HANDLE;
    VkResult r = vkCreatePipelineLayout(ctx.device, &ci, nullptr, &l);
    EXPECT(r == VK_SUCCESS, "pipeline layout created");
    return l;
}

VkResult create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                                  uint32_t subpass, const char* frag_name,
                                  VkPipelineLayout layout,
                                  uint32_t color_count, bool depth_test,
                                  VkPipeline* out,
                                  VkSampleCountFlagBits samples =
                                      VK_SAMPLE_COUNT_1_BIT) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/" + frag_name);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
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
    ms.rasterizationSamples = samples;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(color_count);
    for (auto& c : cbas) {
        c.blendEnable = VK_FALSE;
        c.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                           VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT |
                           VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = color_count;
    cbs.pAttachments = cbas.data();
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
    gp.subpass = subpass;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r;
}

void begin_pass(GfxContext& ctx, VkRenderPass rp, VkFramebuffer fb,
                VkSubpassContents contents) {
    VkClearValue clears[4]{};
    for (int i = 0; i < 3; ++i) {
        clears[i].color.float32[0] = 0.125f;
        clears[i].color.float32[1] = 0.25f;
        clears[i].color.float32[2] = 0.375f;
        clears[i].color.float32[3] = 1.0f;
    }
    clears[3].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 4;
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

std::string g_outdir;

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

VkAttachmentDescription color_attachment(VkFormat format,
                                         VkSampleCountFlagBits samples) {
    VkAttachmentDescription a{};
    a.format = format;
    a.samples = samples;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    return a;
}

VkAttachmentDescription depth_attachment(VkSampleCountFlagBits samples) {
    VkAttachmentDescription a{};
    a.format = VK_FORMAT_D32_SFLOAT;
    a.samples = samples;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    a.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    return a;
}

struct MultiPass {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    Image att[3];
    Image depth;
    VkPipeline pipe0 = VK_NULL_HANDLE;
    VkPipeline pipe1 = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_input = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkPipelineLayout layout0 = VK_NULL_HANDLE;
    VkPipelineLayout layout1 = VK_NULL_HANDLE;
    VertexBuffer vb;
};

bool create_multipass(GfxContext& ctx, MultiPass* m) {
    for (int i = 0; i < 3; ++i)
        if (!create_image(ctx, &m->att[i], VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              (i == 0 ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
                                      : 0)))
            return false;
    if (!create_image(ctx, &m->depth, VK_FORMAT_D32_SFLOAT, 1,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return false;
    VkAttachmentDescription atts[4] = {
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        depth_attachment(VK_SAMPLE_COUNT_1_BIT),
    };
    VkAttachmentReference c0{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference c2{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference c1{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference in0{
        0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkAttachmentReference sub0_colors[2] = {c0, c2};
    VkSubpassDescription subs[2]{};
    subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[0].colorAttachmentCount = 2;
    subs[0].pColorAttachments = sub0_colors;
    subs[0].pDepthStencilAttachment = &dref;
    subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[1].colorAttachmentCount = 1;
    subs[1].pColorAttachments = &c1;
    subs[1].inputAttachmentCount = 1;
    subs[1].pInputAttachments = &in0;
    uint32_t preserve[1] = {2};
    subs[1].preserveAttachmentCount = 1;
    subs[1].pPreserveAttachments = preserve;
    VkSubpassDependency deps[3]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = 1;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    deps[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    deps[2].srcSubpass = 1;
    deps[2].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[2].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[2].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[2].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 4;
    rpi.pAttachments = atts;
    rpi.subpassCount = 2;
    rpi.pSubpasses = subs;
    rpi.dependencyCount = 3;
    rpi.pDependencies = deps;
    VkResult rr = vkCreateRenderPass(ctx.device, &rpi, nullptr, &m->rp);
    EXPECT(rr == VK_SUCCESS, "multi-subpass render pass created");
    if (rr != VK_SUCCESS) return false;

    VkImageView views[4] = {m->att[0].view, m->att[1].view, m->att[2].view,
                            m->depth.view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = m->rp;
    fbi.attachmentCount = 4;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &m->fb));

    m->layout0 = create_pipeline_layout(ctx, VK_NULL_HANDLE);
    m->dsl_input =
        create_input_layout(ctx, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
    m->layout1 = create_pipeline_layout(ctx, m->dsl_input);
    VK_CHECK(create_graphics_pipeline(ctx, m->rp, 0, "subpass_mrt.frag.spv",
                                      m->layout0, 2, true, &m->pipe0));
    VK_CHECK(create_graphics_pipeline(ctx, m->rp, 1, "subpass_input.frag.spv",
                                      m->layout1, 1, false, &m->pipe1));

    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    ps.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr,
                                    &m->dpool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = m->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &m->dsl_input;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &m->dset));
    VkDescriptorImageInfo ii{};
    ii.sampler = VK_NULL_HANDLE;
    ii.imageView = m->att[0].view;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = m->dset;
    w.dstBinding = 1;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    if (!create_vertex_buffer(ctx, &m->vb)) return false;
    return true;
}

bool check_outputs(const std::vector<uint8_t>& a0,
                   const std::vector<uint8_t>& a1,
                   const std::vector<uint8_t>& a2,
                   const std::vector<uint8_t>& depth, const char* label) {
    if (a0.size() != kColorBytes || a1.size() != kColorBytes ||
        a2.size() != kColorBytes || depth.size() != kColorBytes) {
        std::fprintf(stderr, "FAIL: %s image sizes wrong\n", label);
        ++g_failures;
        return false;
    }
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t off = (static_cast<size_t>(y) * kW + x) * 4;
            const uint8_t r =
                static_cast<uint8_t>(std::lround((x + 0.5) / 8.0 * 255.0));
            const uint8_t g =
                static_cast<uint8_t>(std::lround((y + 0.5) / 4.0 * 255.0));
            const uint8_t want0[4] = {r, g, 64, 255};
            const uint8_t want1[4] = {64, g, r, 255};
            const uint8_t want2[4] = {191, 128, 64, 255};
            for (int c = 0; c < 4; ++c) {
                if (a0[off + c] != want0[c] || a1[off + c] != want1[c] ||
                    a2[off + c] != want2[c]) {
                    std::fprintf(stderr,
                                 "FAIL: %s pixel (%u,%u) got %u,%u,%u,%u "
                                 "want %u,%u,%u,%u (att2 %u,%u,%u,%u)\n",
                                 label, x, y, a0[off], a0[off + 1],
                                 a0[off + 2], a0[off + 3], want0[0],
                                 want0[1], want0[2], want0[3], a2[off],
                                 a2[off + 1], a2[off + 2], a2[off + 3]);
                    ++g_failures;
                    return false;
                }
            }
            float d = 0.0f;
            std::memcpy(&d, depth.data() + off, 4);
            if (std::fabs(d - 0.5f) > 1.0f / 16777215.0f) {
                std::fprintf(stderr, "FAIL: %s depth (%u,%u) got %f\n",
                             label, x, y, static_cast<double>(d));
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

bool test_positive_and_dumps(GfxContext& ctx) {
    MultiPass m;
    if (!create_multipass(ctx, &m)) return false;
    VkDeviceSize off = 0;

    // ---- inline multi-subpass pass with record-time no-op rejections ----
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, m.rp, m.fb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    // Ending before the last subpass and an invalid contents enum are rejected
    // without recording anything.
    vkCmdEndRenderPass(ctx.cb);
    vkCmdNextSubpass(ctx.cb, static_cast<VkSubpassContents>(7));
    // Render-pass-2 transition with a bad sType/pNext is rejected loudly.
    VkSubpassBeginInfo bad_begin{};
    bad_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    VkSubpassEndInfo bad_end{};
    bad_end.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO;
    vkCmdNextSubpass2(ctx.cb, &bad_begin, &bad_end);
    vkCmdNextSubpass2(ctx.cb, &bad_begin, nullptr);
    vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
    // A pipeline created for subpass 0 cannot draw in subpass 1; the rejected
    // draw records nothing and the valid subpass-1 draw below still runs.
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe1);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m.layout1, 0, 1, &m.dset, 0, nullptr);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> a0_in, a1_in, a2_in, d_in;
    if (!read_image(ctx, m.att[0], &a0_in) ||
        !read_image(ctx, m.att[1], &a1_in) ||
        !read_image(ctx, m.att[2], &a2_in) ||
        !read_image(ctx, m.depth, &d_in))
        return false;
    if (!check_outputs(a0_in, a1_in, a2_in, d_in, "inline multi-subpass"))
        return false;
    write_dump("msp_att0_inline.bin", a0_in);
    write_dump("msp_att1_inline.bin", a1_in);
    write_dump("msp_att2_inline.bin", a2_in);
    write_dump("msp_depth_inline.bin", d_in);

    // ---- per-subpass secondary command buffers (null fb for subpass 0) --
    VkCommandBuffer sec0 =
        ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer sec1 =
        ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    if (!sec0 || !sec1) return false;
    VkCommandBufferInheritanceInfo ih0{};
    ih0.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih0.renderPass = m.rp;
    ih0.subpass = 0;
    ih0.framebuffer = VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ih0;
    VK_CHECK(vkBeginCommandBuffer(sec0, &bi));
    vkCmdBindPipeline(sec0, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
    vkCmdBindVertexBuffers(sec0, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(sec0, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(sec0);
    vkCmdNextSubpass(sec0, VK_SUBPASS_CONTENTS_INLINE);
    // Secondary command buffers cannot transition subpasses.
    VK_CHECK(vkEndCommandBuffer(sec0));

    VkCommandBufferInheritanceInfo ih1{};
    ih1.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih1.renderPass = m.rp;
    ih1.subpass = 1;
    ih1.framebuffer = m.fb;
    bi.pInheritanceInfo = &ih1;
    VK_CHECK(vkBeginCommandBuffer(sec1, &bi));
    // Wrong-subpass pipeline in a secondary is rejected at record time.
    vkCmdBindPipeline(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
    vkCmdBindVertexBuffers(sec1, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(sec1, kQuadVerts, 1, 0, 0);
    vkCmdBindPipeline(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe1);
    vkCmdBindDescriptorSets(sec1, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m.layout1, 0, 1, &m.dset, 0, nullptr);
    vkCmdBindVertexBuffers(sec1, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(sec1, kQuadVerts, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec1));

    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, m.rp, m.fb,
               VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    // Executing a subpass-1 secondary while subpass 0 is active is rejected
    // atomically (both the mismatch and the valid entry produce no draw).
    VkCommandBuffer bad_list[2] = {sec1, sec0};
    vkCmdExecuteCommands(ctx.cb, 2, bad_list);
    vkCmdExecuteCommands(ctx.cb, 1, &sec0);
    vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    // Inline draw under SECONDARY_COMMAND_BUFFERS is rejected and records
    // nothing; executing the subpass-1 secondary produces the output.
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe1);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdExecuteCommands(ctx.cb, 1, &sec1);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> a0_sec, a1_sec, a2_sec, d_sec;
    if (!read_image(ctx, m.att[0], &a0_sec) ||
        !read_image(ctx, m.att[1], &a1_sec) ||
        !read_image(ctx, m.att[2], &a2_sec) ||
        !read_image(ctx, m.depth, &d_sec))
        return false;
    EXPECT(a0_in == a0_sec, "multi-subpass att0 inline == secondary");
    EXPECT(a1_in == a1_sec, "multi-subpass att1 inline == secondary");
    EXPECT(a2_in == a2_sec, "multi-subpass att2 inline == secondary");
    EXPECT(d_in == d_sec, "multi-subpass depth inline == secondary");
    if (!check_outputs(a0_sec, a1_sec, a2_sec, d_sec,
                       "secondary multi-subpass"))
        return false;
    write_dump("msp_att0_secondary.bin", a0_sec);
    write_dump("msp_att1_secondary.bin", a1_sec);
    write_dump("msp_att2_secondary.bin", a2_sec);
    write_dump("msp_depth_secondary.bin", d_sec);
    std::printf("multi_subpass: 3x colour (%zu B each) + depth (%zu B) "
                "inline == secondary, input/preserve verified\n",
                a0_sec.size(), d_sec.size());
    return true;
}

bool expect_rp_fail(GfxContext& ctx, const VkRenderPassCreateInfo& rpi,
                    const char* label) {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkResult r = vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp);
    const bool rejected = r != VK_SUCCESS && rp == VK_NULL_HANDLE;
    EXPECT(rejected, label);
    return rejected;
}

bool expect_rp_ok(GfxContext& ctx, const VkRenderPassCreateInfo& rpi,
                  const char* label) {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkResult r = vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp);
    const bool ok = r == VK_SUCCESS && rp != VK_NULL_HANDLE;
    EXPECT(ok, label);
    if (rp != VK_NULL_HANDLE) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

// G6.9g.4 dependency/attachment-breadth scene: three subpasses over four
// 1x RGBA8_UNORM colour attachments (no depth/resolve, so every colour dump
// is bit-exact between RefBackend and RTL).
//   subpass 0: colours {0,2} with masked MRT writer (right half only):
//              att0 loadOp LOAD keeps seeded left pixels; att2 loadOp CLEAR
//              shows the clear value in the left half and constant in right;
//   subpass 1: colour {1}, input att0 (swap R/B), preserve [2];
//   subpass 2: colour {3}, input att1 (swap R/B back), preserve [0,2].
// Dependencies exercise an external source, chain edges 0->1, 1->2, a skip
// edge 0->2, a valid self-dependency on subpass 1, and external destination.
struct ChainPass {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    Image att[4];
    VkPipeline pipe0 = VK_NULL_HANDLE;
    VkPipeline pipe1 = VK_NULL_HANDLE;
    VkPipeline pipe2 = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_input = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset0 = VK_NULL_HANDLE;
    VkDescriptorSet dset1 = VK_NULL_HANDLE;
    VkPipelineLayout layout0 = VK_NULL_HANDLE;
    VkPipelineLayout layout1 = VK_NULL_HANDLE;
    VertexBuffer vb;
};

void chain_seed_pixels(std::vector<uint8_t>* bytes) {
    bytes->assign(kColorBytes, 0);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t off = (static_cast<size_t>(y) * kW + x) * 4;
            (*bytes)[off + 0] = static_cast<uint8_t>(20 + 10 * x);
            (*bytes)[off + 1] = static_cast<uint8_t>(60 + 20 * y);
            (*bytes)[off + 2] = static_cast<uint8_t>(180 + x);
            (*bytes)[off + 3] = 255;
        }
    }
}

bool create_chain_pass(GfxContext& ctx, ChainPass* m) {
    for (int i = 0; i < 4; ++i)
        if (!create_image(ctx, &m->att[i], VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              (i < 2 ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
                                     : 0)))
            return false;

    // Exercise vkCreateRenderPass2 + VkSubpassDependency2 validation for the
    // multi-dependency chain (external source -> 0 -> 1 -> 2 -> external plus
    // a direct 0->2 edge and an intra-subpass self dependency).
    VkAttachmentDescription2 atts2[4]{};
    for (int i = 0; i < 4; ++i) {
        atts2[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        atts2[i].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts2[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts2[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts2[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts2[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts2[i].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    atts2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts2[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts2[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts2[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts2[2].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts2[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts2[3].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts2[3].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkAttachmentReference2 ref0{};
    ref0.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    ref0.attachment = 0;
    ref0.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 ref1{};
    ref1.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    ref1.attachment = 1;
    ref1.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 ref2{};
    ref2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    ref2.attachment = 2;
    ref2.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 ref3{};
    ref3.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    ref3.attachment = 3;
    ref3.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 in0{};
    in0.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    in0.attachment = 0;
    in0.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkAttachmentReference2 in1{};
    in1.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    in1.attachment = 1;
    in1.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkAttachmentReference2 sp0_colors[2] = {ref0, ref2};
    uint32_t sp1_preserve[1] = {2};
    uint32_t sp2_preserve[2] = {0, 2};

    VkSubpassDescription2 subs2[3]{};
    for (int s = 0; s < 3; ++s) {
        subs2[s].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        subs2[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    }
    subs2[0].colorAttachmentCount = 2;
    subs2[0].pColorAttachments = sp0_colors;
    subs2[1].colorAttachmentCount = 1;
    subs2[1].pColorAttachments = &ref1;
    subs2[1].inputAttachmentCount = 1;
    subs2[1].pInputAttachments = &in0;
    subs2[1].preserveAttachmentCount = 1;
    subs2[1].pPreserveAttachments = sp1_preserve;
    subs2[2].colorAttachmentCount = 1;
    subs2[2].pColorAttachments = &ref3;
    subs2[2].inputAttachmentCount = 1;
    subs2[2].pInputAttachments = &in1;
    subs2[2].preserveAttachmentCount = 2;
    subs2[2].pPreserveAttachments = sp2_preserve;

    VkSubpassDependency2 deps2[6]{};
    for (auto& d : deps2)
        d.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
    // external -> subpass 0 (TOP_OF_PIPE / NONE flags).
    deps2[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps2[0].dstSubpass = 0;
    deps2[0].srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    deps2[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // 0 -> 1 input dependency with BY_REGION.
    deps2[1].srcSubpass = 0;
    deps2[1].dstSubpass = 1;
    deps2[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps2[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps2[1].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    deps2[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    // 1 -> 2 input dependency without BY_REGION.
    deps2[2].srcSubpass = 1;
    deps2[2].dstSubpass = 2;
    deps2[2].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[2].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps2[2].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps2[2].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    // Direct 0 -> 2 skip edge with multi-stage/destination access.
    deps2[3].srcSubpass = 0;
    deps2[3].dstSubpass = 2;
    deps2[3].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[3].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[3].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps2[3].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps2[3].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    // Valid framebuffer-space self-dependency on subpass 1.
    deps2[4].srcSubpass = 1;
    deps2[4].dstSubpass = 1;
    deps2[4].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[4].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps2[4].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps2[4].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    deps2[4].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
    // subpass 2 -> external destination (BOTTOM_OF_PIPE / no accesses).
    deps2[5].srcSubpass = 2;
    deps2[5].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps2[5].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps2[5].dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    deps2[5].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo2 rpi2{};
    rpi2.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
    rpi2.attachmentCount = 4;
    rpi2.pAttachments = atts2;
    rpi2.subpassCount = 3;
    rpi2.pSubpasses = subs2;
    rpi2.dependencyCount = 6;
    rpi2.pDependencies = deps2;
    VkResult rr = vkCreateRenderPass2(ctx.device, &rpi2, nullptr, &m->rp);
    EXPECT(rr == VK_SUCCESS, "multi-dependency chain render pass created");
    if (rr != VK_SUCCESS) return false;

    VkImageView views[4] = {m->att[0].view, m->att[1].view, m->att[2].view,
                            m->att[3].view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = m->rp;
    fbi.attachmentCount = 4;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &m->fb));

    m->layout0 = create_pipeline_layout(ctx, VK_NULL_HANDLE);
    m->dsl_input =
        create_input_layout(ctx, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
    m->layout1 = create_pipeline_layout(ctx, m->dsl_input);
    VK_CHECK(create_graphics_pipeline(ctx, m->rp, 0, "subpass_masked.frag.spv",
                                      m->layout0, 2, false, &m->pipe0));
    VK_CHECK(create_graphics_pipeline(ctx, m->rp, 1, "subpass_input.frag.spv",
                                      m->layout1, 1, false, &m->pipe1));
    VK_CHECK(create_graphics_pipeline(ctx, m->rp, 2, "subpass_input.frag.spv",
                                      m->layout1, 1, false, &m->pipe2));

    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    ps.descriptorCount = 2;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr,
                                    &m->dpool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = m->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &m->dsl_input;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &m->dset0));
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &m->dset1));
    for (int i = 0; i < 2; ++i) {
        VkDescriptorImageInfo ii{};
        ii.imageView = m->att[i].view;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = i == 0 ? m->dset0 : m->dset1;
        w.dstBinding = 1;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }
    return create_vertex_buffer(ctx, &m->vb);
}

bool check_chain_outputs(const std::vector<uint8_t>& a0,
                         const std::vector<uint8_t>& a1,
                         const std::vector<uint8_t>& a2,
                         const std::vector<uint8_t>& a3,
                         const char* label) {
    if (a0.size() != kColorBytes || a1.size() != kColorBytes ||
        a2.size() != kColorBytes || a3.size() != kColorBytes) {
        std::fprintf(stderr, "FAIL: %s image sizes wrong\n", label);
        ++g_failures;
        return false;
    }
    std::vector<uint8_t> seed;
    chain_seed_pixels(&seed);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t off = (static_cast<size_t>(y) * kW + x) * 4;
            const uint8_t r =
                static_cast<uint8_t>(std::lround((x + 0.5) / 8.0 * 255.0));
            const uint8_t g =
                static_cast<uint8_t>(std::lround((y + 0.5) / 4.0 * 255.0));
            uint8_t want0[4], want1[4], want2[4], want3[4];
            if (x < 4) {
                for (int c = 0; c < 4; ++c) want0[c] = seed[off + c];
                want1[0] = seed[off + 2];
                want1[1] = seed[off + 1];
                want1[2] = seed[off + 0];
                want1[3] = 255;
                want2[0] = 32;
                want2[1] = 64;
                want2[2] = 96;
                want2[3] = 255;
                for (int c = 0; c < 4; ++c) want3[c] = seed[off + c];
            } else {
                want0[0] = r;
                want0[1] = g;
                want0[2] = 64;
                want0[3] = 255;
                want1[0] = 64;
                want1[1] = g;
                want1[2] = r;
                want1[3] = 255;
                want2[0] = 191;
                want2[1] = 128;
                want2[2] = 64;
                want2[3] = 255;
                want3[0] = r;
                want3[1] = g;
                want3[2] = 64;
                want3[3] = 255;
            }
            const std::vector<uint8_t>* got[4] = {&a0, &a1, &a2, &a3};
            const uint8_t* want[4] = {want0, want1, want2, want3};
            for (int t = 0; t < 4; ++t) {
                for (int c = 0; c < 4; ++c) {
                    if ((*got[t])[off + c] != want[t][c]) {
                        std::fprintf(stderr,
                                     "FAIL: %s att%u pixel (%u,%u) channel %d "
                                     "got %u want %u\n",
                                     label, t, x, y, c,
                                     (*got[t])[off + c], want[t][c]);
                        ++g_failures;
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool record_chain_secondary(GfxContext& ctx, ChainPass& m,
                            VkCommandBuffer sec, uint32_t subpass,
                            VkFramebuffer fb, VkPipeline pipe,
                            VkDescriptorSet dset, VkDeviceSize off) {
    VkCommandBufferInheritanceInfo ih{};
    ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    ih.renderPass = m.rp;
    ih.subpass = subpass;
    ih.framebuffer = fb;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &ih;
    VK_CHECK(vkBeginCommandBuffer(sec, &bi));
    vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    if (dset) {
        vkCmdBindDescriptorSets(sec, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m.layout1, 0, 1, &dset, 0, nullptr);
    }
    vkCmdBindVertexBuffers(sec, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(sec, kQuadVerts, 1, 0, 0);
    VK_CHECK(vkEndCommandBuffer(sec));
    return true;
}

bool test_dependency_attachment_breadth(GfxContext& ctx) {
    ChainPass m;
    if (!create_chain_pass(ctx, &m)) return false;
    std::vector<uint8_t> seed;
    chain_seed_pixels(&seed);
    VkDeviceSize off = 0;

    // ---- inline three-subpass chain ----
    if (!write_image_bytes(ctx, m.att[0], seed)) return false;
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, m.rp, m.fb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe1);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m.layout1, 0, 1, &m.dset0, 0, nullptr);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe2);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m.layout1, 0, 1, &m.dset1, 0, nullptr);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> in0, in1, in2, in3;
    if (!read_image(ctx, m.att[0], &in0) ||
        !read_image(ctx, m.att[1], &in1) ||
        !read_image(ctx, m.att[2], &in2) ||
        !read_image(ctx, m.att[3], &in3))
        return false;
    if (!check_chain_outputs(in0, in1, in2, in3, "inline chain"))
        return false;
    write_dump("msp_chain_att0_inline.bin", in0);
    write_dump("msp_chain_att1_inline.bin", in1);
    write_dump("msp_chain_att2_inline.bin", in2);
    write_dump("msp_chain_att3_inline.bin", in3);

    // ---- per-subpass secondary chain (null fb for 0/2, matching fb for 1) ----
    VkCommandBuffer sec0 =
        ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer sec1 =
        ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer sec2 =
        ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    if (!sec0 || !sec1 || !sec2) return false;
    if (!record_chain_secondary(ctx, m, sec0, 0, VK_NULL_HANDLE, m.pipe0,
                                VK_NULL_HANDLE, off) ||
        !record_chain_secondary(ctx, m, sec1, 1, m.fb, m.pipe1, m.dset0,
                                off) ||
        !record_chain_secondary(ctx, m, sec2, 2, VK_NULL_HANDLE, m.pipe2,
                                m.dset1, off))
        return false;
    if (!write_image_bytes(ctx, m.att[0], seed)) return false;
    if (!begin_primary(ctx)) return false;
    begin_pass(ctx, m.rp, m.fb,
               VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(ctx.cb, 1, &sec0);
    vkCmdNextSubpass(ctx.cb,
                     VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(ctx.cb, 1, &sec1);
    vkCmdNextSubpass(ctx.cb,
                     VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
    vkCmdExecuteCommands(ctx.cb, 1, &sec2);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;
    std::vector<uint8_t> s0, s1, s2, s3;
    if (!read_image(ctx, m.att[0], &s0) ||
        !read_image(ctx, m.att[1], &s1) ||
        !read_image(ctx, m.att[2], &s2) ||
        !read_image(ctx, m.att[3], &s3))
        return false;
    EXPECT(in0 == s0, "chain att0 inline == secondary");
    EXPECT(in1 == s1, "chain att1 inline == secondary");
    EXPECT(in2 == s2, "chain att2 inline == secondary");
    EXPECT(in3 == s3, "chain att3 inline == secondary");
    if (!check_chain_outputs(s0, s1, s2, s3, "secondary chain"))
        return false;
    write_dump("msp_chain_att0_secondary.bin", s0);
    write_dump("msp_chain_att1_secondary.bin", s1);
    write_dump("msp_chain_att2_secondary.bin", s2);
    write_dump("msp_chain_att3_secondary.bin", s3);
    std::printf("multi_subpass_chain: 3 subpasses/4 colour attachments, "
                "external+internal dependency chain and preserve/load/store "
                "combinations inline == secondary, byte-exact\n");
    return true;
}

// Arbitrary attachment ordering + per-subpass resolve readable as input:
// subpass 0 renders 4x MSAA into attachment 0 and resolves into attachment 1;
// subpass 1 samples attachment 1 as an input attachment and writes attachment
// 2; attachment 3 is declared but unused and must retain its seeded bytes.
bool test_resolve_input_unused(GfxContext& ctx) {
    Image att[4];
    const VkImageUsageFlags usages[4] = {
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    const uint32_t samples[4] = {4, 1, 1, 1};
    for (int i = 0; i < 4; ++i)
        if (!create_image(ctx, &att[i], VK_FORMAT_R8G8B8A8_UNORM,
                          samples[i], usages[i]))
            return false;
    std::vector<uint8_t> seed(kColorBytes, 0xAB);
    if (!write_image_bytes(ctx, att[3], seed)) return false;

    VkAttachmentDescription ad[4];
    for (int i = 0; i < 4; ++i)
        ad[i] = color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                                 i == 0 ? VK_SAMPLE_COUNT_4_BIT
                                        : VK_SAMPLE_COUNT_1_BIT);
    VkAttachmentReference c0{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference res0{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference in1{
        1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkAttachmentReference c2{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subs[2]{};
    subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[0].colorAttachmentCount = 1;
    subs[0].pColorAttachments = &c0;
    subs[0].pResolveAttachments = &res0;
    subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[1].colorAttachmentCount = 1;
    subs[1].pColorAttachments = &c2;
    subs[1].inputAttachmentCount = 1;
    subs[1].pInputAttachments = &in1;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 4;
    rpi.pAttachments = ad;
    rpi.subpassCount = 2;
    rpi.pSubpasses = subs;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
    VkImageView views[4] = {att[0].view, att[1].view, att[2].view,
                            att[3].view};
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 4;
    fbi.pAttachments = views;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));

    VkPipelineLayout layout0 = create_pipeline_layout(ctx, VK_NULL_HANDLE);
    VkDescriptorSetLayout dsl =
        create_input_layout(ctx, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
    VkPipelineLayout layout1 = create_pipeline_layout(ctx, dsl);
    VkPipeline pipe0 = VK_NULL_HANDLE, pipe1 = VK_NULL_HANDLE;
    VK_CHECK(create_graphics_pipeline(ctx, rp, 0, "depth_tri.frag.spv",
                                      layout0, 1, false, &pipe0,
                                      VK_SAMPLE_COUNT_4_BIT));
    VK_CHECK(create_graphics_pipeline(ctx, rp, 1, "subpass_input.frag.spv",
                                      layout1, 1, false, &pipe1));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &dset));
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, att[1].view,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = dset;
    wds.dstBinding = 1;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    wds.pImageInfo = &dii;
    vkUpdateDescriptorSets(ctx.device, 1, &wds, 0, nullptr);

    VertexBuffer vb;
    if (!create_vertex_buffer(ctx, &vb)) return false;
    {
        Vertex3 verts[kQuadVerts];
        static const float pos[kQuadVerts][3] = {
            {-1, -1, 0.5f}, {1, -1, 0.5f}, {1, 1, 0.5f},
            {-1, -1, 0.5f}, {1, 1, 0.5f},  {-1, 1, 0.5f}};
        for (int i = 0; i < kQuadVerts; ++i) {
            for (int j = 0; j < 3; ++j) verts[i].pos[j] = pos[i][j];
            verts[i].color[0] = 0.25f;
            verts[i].color[1] = 0.50f;
            verts[i].color[2] = 0.75f;
        }
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb.memory, 0, sizeof verts, 0,
                             &mapped));
        std::memcpy(mapped, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb.memory);
    }
    if (!begin_primary(ctx)) return false;
    VkClearValue clears[4]{};
    for (int i = 0; i < 4; ++i)
        clears[i].color.float32[3] = 1.0f;
    clears[0].color.float32[0] = 0.1f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 4;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkDeviceSize off = 0;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe0);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe1);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout1,
                            0, 1, &dset, 0, nullptr);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_primary(ctx)) return false;

    std::vector<uint8_t> resolved, out, unused;
    if (!read_image(ctx, att[1], &resolved) ||
        !read_image(ctx, att[2], &out) || !read_image(ctx, att[3], &unused))
        return false;
    // 4x MSAA resolves the full-quad colour, then subpass 1 swaps R/B.
    auto check_px = [&](const std::vector<uint8_t>& buf, const char* what,
                        int r, int g, int b, int a) {
        for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x) {
                const uint8_t* p = buf.data() + (y * kW + x) * 4;
                EXPECT(std::abs(int(p[0]) - r) <= 2 &&
                           std::abs(int(p[1]) - g) <= 2 &&
                           std::abs(int(p[2]) - b) <= 2 &&
                           std::abs(int(p[3]) - a) <= 2,
                       what);
            }
    };
    check_px(resolved, "per-subpass resolve output", 64, 128, 191, 255);
    check_px(out, "input-from-resolve subpass output", 191, 128, 64, 255);
    for (uint8_t v : unused) EXPECT(v == 0xAB, "unused attachment preserved");
    write_dump("rpc_resolve.bin", resolved);
    write_dump("rpc_input_from_resolve.bin", out);
    write_dump("rpc_unused.bin", unused);
    vkDestroyPipeline(ctx.device, pipe0, nullptr);
    vkDestroyPipeline(ctx.device, pipe1, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout0, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout1, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
    vkFreeMemory(ctx.device, vb.memory, nullptr);
    for (int i = 0; i < 4; ++i) {
        vkDestroyImageView(ctx.device, att[i].view, nullptr);
        vkDestroyImage(ctx.device, att[i].image, nullptr);
        vkFreeMemory(ctx.device, att[i].memory, nullptr);
    }
    return true;
}

bool test_validation(GfxContext& ctx) {
    MultiPass m;
    if (!create_multipass(ctx, &m)) return false;

    // Base descriptions reused by malformed cases.
    VkAttachmentDescription atts[4] = {
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        color_attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
        depth_attachment(VK_SAMPLE_COUNT_1_BIT),
    };
    VkAttachmentReference c0{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference c1{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference c2{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference in0{0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkAttachmentReference good_c0c2[2] = {c0, c2};
    VkSubpassDescription good_subs[2]{};
    for (auto& s : good_subs) s.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    good_subs[0].colorAttachmentCount = 2;
    good_subs[0].pColorAttachments = good_c0c2;
    good_subs[0].pDepthStencilAttachment = &dref;
    good_subs[1].colorAttachmentCount = 1;
    good_subs[1].pColorAttachments = &c1;
    good_subs[1].inputAttachmentCount = 1;
    good_subs[1].pInputAttachments = &in0;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pAttachments = atts;
    rpi.pSubpasses = good_subs;

    // More than sixty-four subpasses rejected; a 29-subpass chain (as used
    // by CTS input/output attachment allocation tests) is accepted.
    {
        VkSubpassDescription subs[65]{};
        for (auto& s : subs) {
            s.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            s.colorAttachmentCount = 1;
            s.pColorAttachments = &c0;
        }
        rpi.attachmentCount = 4;
        rpi.subpassCount = 65;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "65 subpasses rejected");
        rpi.subpassCount = 29;
        expect_rp_ok(ctx, rpi, "29 subpasses accepted");
    }
    // Zero colour attachments are valid for a depth-only subpass; an
    // attachment whose first use is input-only still rejects loadOp CLEAR
    // (VUID-VkSubpassDescription-loadOp-00846).
    {
        VkSubpassDescription depth_only{};
        depth_only.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        depth_only.pDepthStencilAttachment = &dref;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &depth_only;
        expect_rp_ok(ctx, rpi, "zero-colour depth-only subpass accepted");
    }
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        subs[0].colorAttachmentCount = 0;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi,
                       "input-only first use with loadOp CLEAR rejected");
    }
    // Duplicate colour attachment in a subpass rejected.
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        VkAttachmentReference dup[3] = {c0, c0, c2};
        subs[0].colorAttachmentCount = 3;
        subs[0].pColorAttachments = dup;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "duplicate subpass colour attachment rejected");
    }
    // Input attachment wrong layout rejected.
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        VkAttachmentReference bad_in{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        subs[1].pInputAttachments = &bad_in;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "input attachment wrong layout rejected");
    }
    // Input attachment sharing the same subpass colour attachment index is
    // legal (Vulkan's one-attachment-index input+colour exception) when both
    // references use the same layout (VUID-VkSubpassDescription-layout-02519).
    {
        VkAttachmentReference shared_c0{
            0, VK_IMAGE_LAYOUT_GENERAL};
        VkAttachmentReference shared_in0{
            0, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        subs[1].pColorAttachments = &shared_c0;
        subs[1].pInputAttachments = &shared_in0;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi,
                     "input attachment sharing colour index accepted");
    }
    // Conflicting layouts for the same attachment in one subpass rejected.
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        subs[1].pColorAttachments = &c0;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi,
                       "input attachment colour-slot layout conflict rejected");
    }
    // Input attachments do not need an earlier subpass writer: with loadOp
    // LOAD an input-only attachment can be consumed in subpass 0 or a later
    // subpass (with loadOp CLEAR the same layout is covered above).
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        VkAttachmentReference bad_c2 = c2;
        VkAttachmentReference bad_in{
            1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        subs[0].colorAttachmentCount = 1;
        subs[0].pColorAttachments = &c0;
        subs[1].pColorAttachments = &bad_c2;
        subs[1].pInputAttachments = &bad_in;
        VkAttachmentDescription preinit_atts[4] = {atts[0], atts[1], atts[2],
                                                   atts[3]};
        preinit_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        rpi.attachmentCount = 4;
        rpi.pAttachments = preinit_atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi,
                     "input attachment not written earlier accepted");
        rpi.pAttachments = atts;
    }
    {
        VkAttachmentDescription load_atts[4] = {atts[0], atts[1], atts[2],
                                                atts[3]};
        load_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        load_atts[0].initialLayout =
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &c2;
        sub.inputAttachmentCount = 1;
        sub.pInputAttachments = &in0;
        rpi.attachmentCount = 4;
        rpi.pAttachments = load_atts;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        expect_rp_ok(ctx, rpi, "loadOp LOAD input attachment on subpass 0 accepted");
        rpi.pAttachments = atts;
    }
    // Input attachment on subpass 0 (no earlier subpass) is a legal external
    // input read when loadOp preserves the pre-initialised contents.  Attach 0
    // is also a colour reference of subpass 0, so both references use GENERAL.
    {
        VkAttachmentReference sub0_c0{0, VK_IMAGE_LAYOUT_GENERAL};
        VkAttachmentReference sub0_c2{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference sub0_colors[2] = {sub0_c0, sub0_c2};
        VkAttachmentReference sub0_in{0, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription subs[1] = {good_subs[0]};
        subs[0].pColorAttachments = sub0_colors;
        subs[0].inputAttachmentCount = 1;
        subs[0].pInputAttachments = &sub0_in;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 1;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi, "input attachment on subpass 0 accepted");
    }
    // MSAA input attachment rejected.
    {
        VkAttachmentDescription ms[4] = {atts[0], atts[1], atts[2], atts[3]};
        for (auto& a : ms) a.samples = VK_SAMPLE_COUNT_4_BIT;
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        rpi.attachmentCount = 4;
        rpi.pAttachments = ms;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "MSAA input attachment rejected");
        rpi.pAttachments = atts;
    }
    // Non-RGBA8 input attachment is valid at render-pass creation; the
    // bounded TEX descriptor path reads implemented colour formats.
    {
        VkAttachmentDescription nonrgba[4] = {atts[0], atts[1], atts[2],
                                              atts[3]};
        nonrgba[0].format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        rpi.attachmentCount = 4;
        rpi.pAttachments = nonrgba;
        rpi.subpassCount = 2;
        rpi.pSubpasses = good_subs;
        expect_rp_ok(ctx, rpi, "non-RGBA8 input attachment accepted");
        rpi.pAttachments = atts;
    }
    // Depth/stencil input attachments accept SHADER_READ_ONLY_OPTIMAL and the
    // read-only depth/stencil layouts, but reject attachment-optimal layouts
    // (VUID-VkSubpassDescription-attachment-06912/06918).
    {
        VkAttachmentDescription depth_atts[4] = {atts[0], atts[1], atts[2],
                                                 atts[3]};
        depth_atts[3].format = VK_FORMAT_D24_UNORM_S8_UINT;
        depth_atts[3].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_atts[3].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        VkAttachmentReference ds_in{
            3, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        subs[1].pInputAttachments = &ds_in;
        rpi.attachmentCount = 4;
        rpi.pAttachments = depth_atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi,
                     "depth/stencil input attachment SHADER_READ_ONLY layout "
                     "accepted");
        ds_in.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        expect_rp_fail(ctx, rpi,
                       "depth/stencil input attachment attachment layout "
                       "rejected");
        ds_in.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        depth_atts[3].samples = VK_SAMPLE_COUNT_4_BIT;
        expect_rp_fail(ctx, rpi,
                       "MSAA depth/stencil input attachment rejected");
        rpi.pAttachments = atts;
    }
    // Preserve attachment invalid index / duplicate / overlapping colour.
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        uint32_t pidx[1] = {99};
        subs[1].preserveAttachmentCount = 1;
        subs[1].pPreserveAttachments = pidx;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "out-of-range preserve attachment rejected");
    }
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        uint32_t pidx[2] = {2, 2};
        subs[1].preserveAttachmentCount = 2;
        subs[1].pPreserveAttachments = pidx;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi, "duplicate preserve attachment rejected");
    }
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        uint32_t pidx[1] = {1};
        subs[1].preserveAttachmentCount = 1;
        subs[1].pPreserveAttachments = pidx;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_fail(ctx, rpi,
                       "preserve attachment overlapping subpass colour "
                       "rejected");
    }
    // Dependencies: missing subpass, backwards edge, unsupported flags.
    {
        VkSubpassDependency bad{};
        bad.srcSubpass = 2;
        bad.dstSubpass = 0;
        rpi.attachmentCount = 4;
        rpi.subpassCount = 2;
        rpi.pSubpasses = good_subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &bad;
        expect_rp_fail(ctx, rpi, "dependency missing subpass rejected");
        bad.srcSubpass = 1;
        bad.dstSubpass = 0;
        expect_rp_fail(ctx, rpi, "backwards subpass dependency rejected");
        bad.srcSubpass = 0;
        bad.dstSubpass = 1;
        bad.dependencyFlags = 0x10;
        expect_rp_fail(ctx, rpi,
                       "unsupported dependency flags rejected");
        rpi.dependencyCount = 0;
        rpi.pDependencies = nullptr;
    }
    // G6.9g.4 dependency breadth: external source/destination semantics,
    // stage/access subset, self-dependencies and multi-dependency forms.
    {
        VkSubpassDependency d{};
        rpi.attachmentCount = 4;
        rpi.pAttachments = atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = good_subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &d;
        // Both sides VK_SUBPASS_EXTERNAL rejected loudly.
        d.srcSubpass = VK_SUBPASS_EXTERNAL;
        d.dstSubpass = VK_SUBPASS_EXTERNAL;
        d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        expect_rp_fail(ctx, rpi, "external-to-external dependency rejected");
        // External source into a non-zero subpass is valid.
        d.srcSubpass = VK_SUBPASS_EXTERNAL;
        d.dstSubpass = 1;
        d.srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        d.srcAccessMask = 0;
        d.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        d.dependencyFlags = 0;
        expect_rp_ok(ctx, rpi, "external source dependency to subpass 1");
        // External destination from an earlier subpass (with BY_REGION) is
        // valid.
        d.srcSubpass = 0;
        d.dstSubpass = VK_SUBPASS_EXTERNAL;
        d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        d.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        d.dstAccessMask = 0;
        d.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        expect_rp_ok(ctx, rpi, "external destination dependency from subpass 0");
        // Zero stage masks rejected.
        d.srcSubpass = 0;
        d.dstSubpass = 1;
        d.srcStageMask = 0;
        d.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dependencyFlags = 0;
        expect_rp_fail(ctx, rpi, "zero source stage mask dependency rejected");
        d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dstStageMask = 0;
        expect_rp_fail(ctx, rpi, "zero destination stage mask dependency rejected");
        // Unsupported dependency flags.
        d.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        d.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
        expect_rp_ok(ctx, rpi,
                     "legacy VIEW_LOCAL dependency without multiview info "
                     "accepted");
        d.dependencyFlags = VK_DEPENDENCY_DEVICE_GROUP_BIT;
        expect_rp_fail(ctx, rpi, "DEVICE_GROUP dependency flag rejected");
        d.dependencyFlags = 0;
        // Unsupported graphics/compute stages (transfer dependencies are
        // accepted for copy/resolve interop).
        const VkPipelineStageFlags bad_stages[] = {
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        };
        for (size_t i = 0; i < sizeof(bad_stages) / sizeof(bad_stages[0]);
             ++i) {
            d.srcStageMask = bad_stages[i];
            d.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            expect_rp_fail(ctx, rpi, "unsupported source dependency stage rejected");
            d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            d.dstStageMask = bad_stages[i];
            expect_rp_fail(ctx, rpi, "unsupported destination dependency stage rejected");
        }
        // Unsupported access bits.
        d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        d.dstAccessMask = 0;
        expect_rp_fail(ctx, rpi, "unsupported source dependency access rejected");
        d.srcAccessMask = 0;
        d.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        expect_rp_fail(ctx, rpi, "unsupported destination dependency access rejected");
        // Transfer stage/access in a subpass dependency (used by copy/resolve
        // setups) is accepted.
        d.srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        d.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        expect_rp_ok(ctx, rpi, "transfer dependency stage/access accepted");
        d.srcAccessMask = 0;
        d.dstAccessMask = 0;
        // Self dependency: valid with framebuffer-space stages + BY_REGION.
        d.srcSubpass = 1;
        d.dstSubpass = 1;
        d.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        d.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        d.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        d.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        expect_rp_ok(ctx, rpi, "framebuffer-space self-dependency with BY_REGION");
        d.dependencyFlags = 0;
        expect_rp_fail(ctx, rpi, "self-dependency without BY_REGION rejected");
        d.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        d.dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        expect_rp_fail(ctx, rpi, "self-dependency non-framebuffer destination rejected");
        // Multi-edge chain on two subpasses: external->0, 0->1, 1->external.
        VkSubpassDependency chain[3]{};
        chain[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        chain[0].dstSubpass = 0;
        chain[0].srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        chain[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        chain[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        chain[1].srcSubpass = 0;
        chain[1].dstSubpass = 1;
        chain[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        chain[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        chain[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        chain[1].dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        chain[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        chain[2].srcSubpass = 1;
        chain[2].dstSubpass = VK_SUBPASS_EXTERNAL;
        chain[2].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        chain[2].dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        chain[2].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        rpi.dependencyCount = 3;
        rpi.pDependencies = chain;
        expect_rp_ok(ctx, rpi, "external/internal/external dependency chain");
        rpi.dependencyCount = 0;
        rpi.pDependencies = nullptr;
    }
    // G6.9g.4 attachment breadth: preserve of an unused depth attachment is
    // valid, preserve overlapping the same subpass input is rejected, and
    // invalid resolve load/store ops are rejected.
    {
        VkSubpassDescription subs[2] = {good_subs[0], good_subs[1]};
        uint32_t pidx[1] = {3};
        subs[1].preserveAttachmentCount = 1;
        subs[1].pPreserveAttachments = pidx;
        rpi.attachmentCount = 4;
        rpi.pAttachments = atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi, "preserve unused depth attachment accepted");
        uint32_t pin[1] = {0};
        subs[1].pPreserveAttachments = pin;
        expect_rp_fail(ctx, rpi, "preserve input attachment same subpass rejected");
    }
    {
        VkAttachmentDescription res_atts[2] = {
            color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_4_BIT),
            color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_1_BIT),
        };
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference rref{
            1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pResolveAttachments = &rref;
        VkRenderPassCreateInfo rrpi{};
        rrpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rrpi.attachmentCount = 2;
        rrpi.pAttachments = res_atts;
        rrpi.subpassCount = 1;
        rrpi.pSubpasses = &sub;
        expect_rp_ok(ctx, rrpi, "resolve attachment baseline");
        res_atts[1].loadOp = static_cast<VkAttachmentLoadOp>(99);
        expect_rp_fail(ctx, rrpi, "invalid resolve loadOp rejected");
        res_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        res_atts[1].storeOp = static_cast<VkAttachmentStoreOp>(99);
        expect_rp_fail(ctx, rrpi, "invalid resolve storeOp rejected");
        res_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        res_atts[0].loadOp = static_cast<VkAttachmentLoadOp>(99);
        expect_rp_fail(ctx, rrpi, "invalid colour loadOp rejected");
        res_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        res_atts[0].storeOp = static_cast<VkAttachmentStoreOp>(99);
        expect_rp_fail(ctx, rrpi, "invalid colour storeOp rejected");
    }
    // G6.9g.4 vkCreateRenderPass2 dependency/attachment validation.
    {
        VkAttachmentDescription2 a2{};
        a2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        a2.format = VK_FORMAT_R8G8B8A8_UNORM;
        a2.samples = VK_SAMPLE_COUNT_1_BIT;
        a2.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a2.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a2.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a2.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a2.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a2.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 c2{};
        c2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        c2.attachment = 0;
        c2.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkSubpassDescription2 sp2{};
        sp2.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sp2.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp2.colorAttachmentCount = 1;
        sp2.pColorAttachments = &c2;
        VkSubpassDependency2 dep2{};
        dep2.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
        dep2.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep2.dstSubpass = 0;
        dep2.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep2.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep2.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo2 rpi2{};
        rpi2.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi2.attachmentCount = 1;
        rpi2.pAttachments = &a2;
        rpi2.subpassCount = 1;
        rpi2.pSubpasses = &sp2;
        rpi2.dependencyCount = 1;
        rpi2.pDependencies = &dep2;
        auto rp2_fail = [&](const char* label) {
            VkRenderPass rp = VK_NULL_HANDLE;
            VkResult r = vkCreateRenderPass2(ctx.device, &rpi2, nullptr, &rp);
            EXPECT(r != VK_SUCCESS && rp == VK_NULL_HANDLE, label);
        };
        auto rp2_ok = [&](const char* label) {
            VkRenderPass rp = VK_NULL_HANDLE;
            VkResult r = vkCreateRenderPass2(ctx.device, &rpi2, nullptr, &rp);
            EXPECT(r == VK_SUCCESS && rp != VK_NULL_HANDLE, label);
            if (rp != VK_NULL_HANDLE)
                vkDestroyRenderPass(ctx.device, rp, nullptr);
        };
        rp2_ok("render pass2 baseline with dependency");
        rpi2.pDependencies = nullptr;
        rp2_fail("render pass2 null pDependencies rejected");
        rpi2.pDependencies = &dep2;
        VkBaseInStructure bogus{};
        bogus.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        dep2.pNext = &bogus;
        rp2_fail("render pass2 dependency pNext rejected");
        dep2.pNext = nullptr;
        dep2.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
        rp2_fail("render pass2 dependency VIEW_LOCAL rejected");
        dep2.dependencyFlags = 0;
        dep2.srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        rp2_fail("render pass2 dependency compute stage rejected");
        dep2.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep2.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rp2_fail("render pass2 dependency shader access rejected");
        dep2.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        rp2_ok("render pass2 dependency transfer access accepted");
        dep2.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep2.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep2.dstSubpass = VK_SUBPASS_EXTERNAL;
        rp2_fail("render pass2 external-to-external dependency rejected");
        dep2.dstSubpass = 0;
        a2.pNext = &bogus;
        rp2_fail("render pass2 attachment pNext rejected");
        a2.pNext = nullptr;
        sp2.flags = static_cast<VkSubpassDescriptionFlags>(1);
        rp2_fail("render pass2 subpass flags rejected");
        sp2.flags = 0;
        rpi2.pNext = &bogus;
        rp2_fail("render pass2 render-pass pNext rejected");
        rpi2.pNext = nullptr;
    }
    // Resolve attachments are valid on any subpass (including a non-last
    // subpass); the resolve pair still has to match formats/sample counts.
    {
        VkAttachmentDescription rp_atts[4] = {atts[0], atts[1], atts[2],
                                              atts[3]};
        rp_atts[0].samples = VK_SAMPLE_COUNT_4_BIT;
        VkAttachmentReference res[1] = {
            2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference c0r{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subs[2]{};
        subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[0].colorAttachmentCount = 1;
        subs[0].pColorAttachments = &c0r;
        subs[0].pResolveAttachments = res;
        subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[1].colorAttachmentCount = 1;
        subs[1].pColorAttachments = &c1;
        rpi.attachmentCount = 4;
        rpi.pAttachments = rp_atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        expect_rp_ok(ctx, rpi, "resolve on non-last subpass accepted");
        rp_atts[2].format = VK_FORMAT_R8G8_UNORM;
        expect_rp_fail(ctx, rpi, "resolve format mismatch rejected");
        rp_atts[2].format = VK_FORMAT_R8G8B8A8_UNORM;
        rp_atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        expect_rp_fail(ctx, rpi, "1x colour resolve rejected");
        rpi.pAttachments = atts;
    }

    // Pipeline creation: subpass out of range, input index out of range and
    // descriptor-type mismatch are rejected loudly with no handle.
    {
        VkPipeline bad_pipe = VK_NULL_HANDLE;
        VkResult r = create_graphics_pipeline(
            ctx, m.rp, 2, "subpass_mrt.frag.spv", m.layout0, 1, false,
            &bad_pipe);
        EXPECT(r != VK_SUCCESS && bad_pipe == VK_NULL_HANDLE,
               "pipeline subpass out of range rejected");
        r = create_graphics_pipeline(ctx, m.rp, 0, "subpass_input.frag.spv",
                                     m.layout1, 1, false, &bad_pipe);
        EXPECT(r != VK_SUCCESS && bad_pipe == VK_NULL_HANDLE,
               "pipeline input attachment index outside subpass rejected");
        VkDescriptorSetLayout bad_dsl =
            create_input_layout(ctx,
                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        VkPipelineLayout bad_layout = create_pipeline_layout(ctx, bad_dsl);
        r = create_graphics_pipeline(ctx, m.rp, 1, "subpass_input.frag.spv",
                                     bad_layout, 1, false, &bad_pipe);
        EXPECT(r != VK_SUCCESS && bad_pipe == VK_NULL_HANDLE,
               "pipeline input attachment layout type mismatch rejected");
        vkDestroyPipelineLayout(ctx.device, bad_layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, bad_dsl, nullptr);
    }

    // Secondary inheritance: subpass out of range rejected; recording subpass
    // transitions, execute outside a pass and mismatched-list validation all
    // fail without creating an executable command buffer or mutating output.
    {
        VkCommandBuffer sec =
            ctx.allocate(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
        if (!sec) return false;
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = m.rp;
        ih.subpass = 2;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        bi.pInheritanceInfo = &ih;
        EXPECT(vkBeginCommandBuffer(sec, &bi) != VK_SUCCESS,
               "secondary inheritance subpass out of range rejected");
        EXPECT(vkEndCommandBuffer(sec) != VK_SUCCESS,
               "rejected secondary begin leaves buffer not recording");
    }
    // Record-time rejections on a throwaway primary (not submitted).
    {
        VkCommandBuffer cb2 = ctx.allocate(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        if (!cb2) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb2, &bi));
        // NextSubpass outside a render pass.
        vkCmdNextSubpass(cb2, VK_SUBPASS_CONTENTS_INLINE);
        VkSubpassBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO;
        sbi.contents = VK_SUBPASS_CONTENTS_INLINE;
        VkSubpassEndInfo sei{};
        sei.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO;
        VkBaseInStructure bad_next{};
        bad_next.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        sbi.pNext = &bad_next;
        vkCmdNextSubpass2(cb2, &sbi, &sei);
        sbi.pNext = nullptr;
        // NextSubpass2 outside a render pass.
        vkCmdNextSubpass2(cb2, &sbi, &sei);
        begin_pass(ctx, m.rp, m.fb, VK_SUBPASS_CONTENTS_INLINE);
        // Execute secondary in the wrong subpass context is covered by the
        // positive path; ending early and transitioning twice are rejected.
        vkCmdEndRenderPass(cb2);
        vkCmdNextSubpass(cb2, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdNextSubpass(cb2, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(cb2);
        VK_CHECK(vkEndCommandBuffer(cb2));
        vkResetCommandBuffer(cb2, 0);
    }

    // G6.9g.4 attachment aliasing is rejected loudly at framebuffer creation,
    // both for the same view reused in two slots and for distinct views of
    // the same image, with no framebuffer handle returned.
    {
        VkImageView alias_views[4] = {
            m.att[0].view, m.att[0].view, m.att[2].view, m.depth.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = m.rp;
        fbi.attachmentCount = 4;
        fbi.pAttachments = alias_views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer bad_fb = VK_NULL_HANDLE;
        VkResult r = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &bad_fb);
        EXPECT(r != VK_SUCCESS && bad_fb == VK_NULL_HANDLE,
               "aliased colour attachment view rejected");
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = m.att[0].image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView alias_view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &alias_view));
        VkImageView alias_views2[4] = {
            m.att[0].view, alias_view, m.att[2].view, m.depth.view};
        fbi.pAttachments = alias_views2;
        r = vkCreateFramebuffer(ctx.device, &fbi, nullptr, &bad_fb);
        EXPECT(r != VK_SUCCESS && bad_fb == VK_NULL_HANDLE,
               "aliased colour image through distinct views rejected");
        vkDestroyImageView(ctx.device, alias_view, nullptr);
    }
    // Positive bounded load/store combination: CLEAR load and DONT_CARE store
    // (contents are undefined after the pass and intentionally not asserted)
    // plus depth DONT_CARE load/store submits cleanly without spurious faults.
    {
        VkAttachmentDescription a{};
        a.format = VK_FORMAT_R8G8B8A8_UNORM;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo rrpi{};
        rrpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rrpi.attachmentCount = 1;
        rrpi.pAttachments = &a;
        rrpi.subpassCount = 1;
        rrpi.pSubpasses = &sub;
        rrpi.dependencyCount = 1;
        rrpi.pDependencies = &dep;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rrpi, nullptr, &rp));
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &m.att[0].view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, rp, fb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    // Descriptor update with the wrong layout is rejected; submitting a draw
    // that consumes it fails loudly instead of silently sampling stale data.
    {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        ps.descriptorCount = 1;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &pool));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &m.dsl_input;
        VkDescriptorSet bad_set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &bad_set));
        VkDescriptorImageInfo ii{};
        ii.imageView = m.att[0].view;
        ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = bad_set;
        w.dstBinding = 1;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        if (!begin_primary(ctx)) return false;
        begin_pass(ctx, m.rp, m.fb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe0);
        vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, m.pipe1);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m.layout1, 0, 1, &bad_set, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &m.vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VkResult sr =
            vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sr != VK_SUCCESS,
               "wrong-layout input attachment descriptor draw rejected");
        if (sr == VK_SUCCESS) vkQueueWaitIdle(ctx.queue);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    }
    // The selected input-attachment aspect must match the render pass's
    // allowed aspect set; a stencil view bound where the pass selects only
    // depth fails the draw loudly (both backends) with no host fallback.
    {
        Image color{}, ds{};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
        if (!create_image(ctx, &ds, VK_FORMAT_D24_UNORM_S8_UINT, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
            return false;
        VkAttachmentDescription att[2]{};
        att[0] = color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_SAMPLE_COUNT_1_BIT);
        att[1].format = VK_FORMAT_D24_UNORM_S8_UINT;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkAttachmentReference inref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription subs[2]{};
        subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[0].pDepthStencilAttachment = &dref;
        subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[1].colorAttachmentCount = 1;
        subs[1].pColorAttachments = &cref;
        subs[1].inputAttachmentCount = 1;
        subs[1].pInputAttachments = &inref;
        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = 1;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        VkInputAttachmentAspectReference aspect_ref{
            1, 0, VK_IMAGE_ASPECT_DEPTH_BIT};
        VkRenderPassInputAttachmentAspectCreateInfo ia{};
        ia.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO;
        ia.aspectReferenceCount = 1;
        ia.pAspectReferences = &aspect_ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        rpi.pNext = &ia;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
        VkImageView views[2] = {color.view, ds.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 2;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
        VkDescriptorSetLayoutBinding bind{};
        bind.binding = 1;
        bind.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        bind.descriptorCount = 1;
        bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = 1;
        dli.pBindings = &bind;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr,
                                             &dsl));
        VkPipelineLayout pl = create_pipeline_layout(ctx, dsl);
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(create_graphics_pipeline(ctx, rp, 1, "depth_input.frag.spv",
                                          pl, 1, false, &pipe));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr,
                                        &dpool));
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &dsl;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &dset));
        VkImageView stencil_view = VK_NULL_HANDLE;
        if (!create_aspect_view(ctx, ds, VK_IMAGE_ASPECT_STENCIL_BIT,
                                &stencil_view))
            return false;
        VkDescriptorImageInfo dii{VK_NULL_HANDLE, stencil_view,
                                  VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wds{};
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = dset;
        wds.dstBinding = 1;
        wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        wds.pImageInfo = &dii;
        vkUpdateDescriptorSets(ctx.device, 1, &wds, 0, nullptr);
        VertexBuffer vb;
        if (!create_vertex_buffer(ctx, &vb)) return false;
        if (!begin_primary(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 0.25f;
        clears[1].depthStencil.stencil = 0x7E;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                                0, 1, &dset, 0, nullptr);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sr != VK_SUCCESS,
               "depth/stencil input aspect mismatch draw rejected loudly");
        if (sr == VK_SUCCESS) vkQueueWaitIdle(ctx.queue);
        vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
        vkFreeMemory(ctx.device, vb.memory, nullptr);
        vkDestroyImageView(ctx.device, stencil_view, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, ds.view, nullptr);
        vkDestroyImage(ctx.device, ds.image, nullptr);
        vkFreeMemory(ctx.device, ds.memory, nullptr);
    }
    // G6.9g.4: aliased framebuffer attachments (same image in two slots)
    // are rejected loudly at framebuffer creation.
    {
        VkAttachmentDescription alias_atts[2] = {
            color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_1_BIT),
            color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_1_BIT),
        };
        VkAttachmentReference ac0{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference ac1{
            1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference acs[2] = {ac0, ac1};
        VkSubpassDescription asub{};
        asub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        asub.colorAttachmentCount = 2;
        asub.pColorAttachments = acs;
        VkRenderPassCreateInfo arpi{};
        arpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        arpi.attachmentCount = 2;
        arpi.pAttachments = alias_atts;
        arpi.subpassCount = 1;
        arpi.pSubpasses = &asub;
        VkRenderPass alias_rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(ctx.device, &arpi, nullptr, &alias_rp));
        VkImageView alias_views[2] = {m.att[0].view, m.att[0].view};
        VkFramebufferCreateInfo afbi{};
        afbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        afbi.renderPass = alias_rp;
        afbi.attachmentCount = 2;
        afbi.pAttachments = alias_views;
        afbi.width = kW;
        afbi.height = kH;
        afbi.layers = 1;
        VkFramebuffer alias_fb = VK_NULL_HANDLE;
        EXPECT(vkCreateFramebuffer(ctx.device, &afbi, nullptr, &alias_fb) !=
                   VK_SUCCESS && alias_fb == VK_NULL_HANDLE,
               "aliased framebuffer attachment image rejected loudly");
        vkDestroyRenderPass(ctx.device, alias_rp, nullptr);
    }
    return true;
}


// Bounded depth/stencil input-attachment reads through subpassInput /
// usubpassInput OpImageRead on RefBackend and the RTL SimBackend:
// D16_UNORM, D32_SFLOAT, X8_D24_UNORM_PACK32, D24_UNORM_S8_UINT,
// D32_SFLOAT_S8_UINT and S8_UINT.  Combined formats bind separate per-aspect
// views of the same attachment.
bool test_depth_stencil_input(GfxContext& ctx) {
    struct Case {
        VkFormat format;
        const char* frag;
        bool combined;
        int want_r;
        int want_g;
        const char* dump;
    };
    const Case cases[] = {
        {VK_FORMAT_D16_UNORM, "depth_input.frag.spv", false, 64, 0,
         "msp_ds_d16.bin"},
        {VK_FORMAT_D32_SFLOAT, "depth_input.frag.spv", false, 64, 0,
         "msp_ds_d32.bin"},
        {VK_FORMAT_X8_D24_UNORM_PACK32, "depth_input.frag.spv", false, 64,
         0, "msp_ds_x8d24.bin"},
        {VK_FORMAT_D24_UNORM_S8_UINT, "depth_stencil_input.frag.spv", true,
         64, 126, "msp_ds_d24s8.bin"},
        {VK_FORMAT_D32_SFLOAT_S8_UINT, "depth_stencil_input.frag.spv", true,
         64, 126, "msp_ds_d32s8.bin"},
        {VK_FORMAT_S8_UINT, "stencil_input.frag.spv", false, 126, 0,
         "msp_ds_s8.bin"},
    };
    for (const Case& tc : cases) {
        Image color{}, ds{};
        if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
        if (!create_image(ctx, &ds, tc.format, 1,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
            return false;

        VkAttachmentDescription att[2]{};
        att[0] = color_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_SAMPLE_COUNT_1_BIT);
        att[1].format = tc.format;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkAttachmentReference inref{1, VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription subs[2]{};
        subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[0].pDepthStencilAttachment = &dref;
        subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[1].colorAttachmentCount = 1;
        subs[1].pColorAttachments = &cref;
        subs[1].inputAttachmentCount = 1;
        subs[1].pInputAttachments = &inref;
        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = 1;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));

        VkImageView views[2] = {color.view, ds.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 2;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));

        VkDescriptorSetLayoutBinding binds[2]{};
        binds[0].binding = 1;
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        binds[1] = binds[0];
        binds[1].binding = 2;
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = tc.combined ? 2u : 1u;
        dli.pBindings = binds;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr,
                                             &dsl));
        VkPipelineLayout pl = create_pipeline_layout(ctx, dsl);
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(create_graphics_pipeline(ctx, rp, 1, tc.frag, pl, 1, false,
                                          &pipe));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr,
                                        &dpool));
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &dsl;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &dset));

        VkImageView depth_view = ds.view;
        VkImageView stencil_view = ds.view;
        if (tc.combined) {
            if (!create_aspect_view(ctx, ds, VK_IMAGE_ASPECT_DEPTH_BIT,
                                    &depth_view) ||
                !create_aspect_view(ctx, ds, VK_IMAGE_ASPECT_STENCIL_BIT,
                                    &stencil_view))
                return false;
        }
        VkDescriptorImageInfo dii[2]{};
        dii[0] = {VK_NULL_HANDLE, depth_view, VK_IMAGE_LAYOUT_GENERAL};
        dii[1] = {VK_NULL_HANDLE, stencil_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wds[2]{};
        for (int i = 0; i < (tc.combined ? 2 : 1); ++i) {
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = dset;
            wds[i].dstBinding = 1 + i;
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            wds[i].pImageInfo = &dii[i];
        }
        vkUpdateDescriptorSets(ctx.device, tc.combined ? 2 : 1, wds, 0,
                               nullptr);

        VertexBuffer vb;
        if (!create_vertex_buffer(ctx, &vb)) return false;
        if (!begin_primary(ctx)) return false;
        VkClearValue clears[2]{};
        clears[0].color.float32[3] = 1.0f;
        clears[1].depthStencil.depth = 0.25f;
        clears[1].depthStencil.stencil = 0x7E;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 2;
        rbi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdNextSubpass(ctx.cb, VK_SUBPASS_CONTENTS_INLINE);
        VkDeviceSize off = 0;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                                0, 1, &dset, 0, nullptr);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        if (!submit_primary(ctx)) return false;
        std::vector<uint8_t> out;
        if (!read_image(ctx, color, &out)) return false;
        write_dump(tc.dump, out);
        for (uint32_t i = 0; i < out.size(); i += 4) {
            const int r = out[i], g = out[i + 1];
            const int b = out[i + 2], a = out[i + 3];
            EXPECT(std::abs(r - tc.want_r) <= 2 &&
                       std::abs(g - tc.want_g) <= 2 && b == 0 && a == 255,
                   (std::string("depth/stencil input read ") +
                    std::to_string(static_cast<int>(tc.format)))
                       .c_str());
        }

        vkDestroyBuffer(ctx.device, vb.buffer, nullptr);
        vkFreeMemory(ctx.device, vb.memory, nullptr);
        if (tc.combined) {
            vkDestroyImageView(ctx.device, depth_view, nullptr);
            vkDestroyImageView(ctx.device, stencil_view, nullptr);
        }
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
        vkDestroyImageView(ctx.device, color.view, nullptr);
        vkDestroyImage(ctx.device, color.image, nullptr);
        vkFreeMemory(ctx.device, color.memory, nullptr);
        vkDestroyImageView(ctx.device, ds.view, nullptr);
        vkDestroyImage(ctx.device, ds.image, nullptr);
        vkFreeMemory(ctx.device, ds.memory, nullptr);
    }
    std::printf("depth/stencil input attachments: 6 formats read via "
                "subpassLoad (D16/D32/X8_D24/D24S8/D32S8/S8) PASS\n");
    return true;
}
}  // namespace

int main() {
    const char* out = std::getenv("AURORA_VK_MULTI_SUBPASS_OUT");
    if (out && out[0]) g_outdir = out;
    GfxContext ctx;
    if (!ctx.init()) return 1;
    if (!test_positive_and_dumps(ctx)) return 1;
    if (!test_dependency_attachment_breadth(ctx)) return 1;
    if (!test_resolve_input_unused(ctx)) return 1;
    if (!test_depth_stencil_input(ctx)) return 1;
    if (!test_validation(ctx)) return 1;
    if (g_failures != 0) {
        std::fprintf(stderr, "test_multi_subpass: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_multi_subpass: PASS\n");
    return 0;
}
