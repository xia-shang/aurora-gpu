// G6.7 compute-based geometry staging test for the Aurora ICD.
//
// Links directly against libvulkan_aurora.so and runs on both the host
// RefBackend and the RTL SimBackend (AURORA_VK_BACKEND=sim):
//
//   1. checks that geometryShader/tessellationShader are NOT advertised and
//      that geometry/tessellation-stage/state pipelines fail loudly (plain adjacency is valid without a geometry stage);
//   2. dispatches geometry_stage.comp on the GPU to bilinearly subdivide a
//      4-point control quad into 16 cells (64 vertices, 96 UINT32 indices)
//      written into device vertex/index buffers;
//   3. records a real vkCmdPipelineBarrier (compute -> vertex input, shader
//      write -> vertex attribute/index read) and vkCmdDrawIndexed consuming
//      those staged device buffers into a 32x32 RGBA8 image;
//   4. verifies the staged vertex and index bytes against the CPU model and
//      checks the rendered image;
//   5. renders the equivalent geometry from host-filled buffers with no
//      compute dispatch and requires a byte-identical image (and also prints
//      boundaries so the RTL driver can measure cycles/bytes).
//
// AURORA_VK_GEOM_OUT optionally writes [image | vertices | indices] for the
// RefBackend-vs-RTL byte comparison in run_geometry_staging_rtl.py.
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

constexpr uint32_t kW = 32;
constexpr uint32_t kH = 32;
constexpr uint32_t kGrid = 4;
constexpr uint32_t kCells = kGrid * kGrid;
constexpr uint32_t kVertices = kCells * 4;
constexpr uint32_t kIndices = kCells * 6;
constexpr uint32_t kVertexFloats = 8;
constexpr uint32_t kVertexStride = kVertexFloats * 4;
constexpr size_t kControlBytes = 8 * sizeof(float);
constexpr size_t kVertexBytes = static_cast<size_t>(kVertices) * kVertexStride;
constexpr size_t kIndexBytes = static_cast<size_t>(kIndices) * sizeof(uint32_t);
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;
constexpr size_t kDumpBytes = kImageBytes + kVertexBytes + kIndexBytes;
constexpr size_t kStageBytes = kControlBytes + kVertexBytes + kIndexBytes;
constexpr size_t kDrawReadBytes = kVertexBytes + kIndexBytes;

// p00.xy, p10.xy, p01.xy, p11.xy of the control quad.  Every coordinate is a
// multiple of 1/8, and the 4x4 grid interpolates at multiples of 1/4, so the
// bilinear products are exact binary fractions in both the host and RTL FPUs.
const float kControl[8] = {
    -0.75f, -0.75f,   // p00
    0.75f,  -0.875f,  // p10
    -0.625f, 0.75f,   // p01
    0.875f,  0.625f,  // p11
};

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
    bool sim = false;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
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

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        std::printf("test_geometry_staging: physical device: %s\n",
                    props.deviceName);
        VkPhysicalDeviceFeatures features{};
        vkGetPhysicalDeviceFeatures(phys, &features);
        EXPECT(features.geometryShader == VK_FALSE,
               "geometryShader must be unadvertised");
        EXPECT(features.tessellationShader == VK_FALSE,
               "tessellationShader must be unadvertised");

        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        vkGetPhysicalDeviceFeatures2(phys, &features2);
        EXPECT(features2.features.geometryShader == VK_FALSE,
               "features2 geometryShader must be false");
        EXPECT(features2.features.tessellationShader == VK_FALSE,
               "features2 tessellationShader must be false");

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

struct GraphicsState {
    VkVertexInputBindingDescription binding{};
    VkVertexInputAttributeDescription attrs[2]{};
    VkPipelineVertexInputStateCreateInfo vis{};
    VkPipelineInputAssemblyStateCreateInfo ias{};
    VkViewport vp{};
    VkRect2D sc{};
    VkPipelineViewportStateCreateInfo vps{};
    VkPipelineRasterizationStateCreateInfo rs{};
    VkPipelineMultisampleStateCreateInfo ms{};
    VkPipelineColorBlendAttachmentState cba{};
    VkPipelineColorBlendStateCreateInfo cbs{};
};

void fill_graphics_state(GraphicsState* g) {
    g->binding = {0, kVertexStride, VK_VERTEX_INPUT_RATE_VERTEX};
    // Attribute offsets in the staged 32-byte record: xy at 0, rgb at 8.
    g->attrs[0].location = 0;
    g->attrs[0].binding = 0;
    g->attrs[0].format = VK_FORMAT_R32G32_SFLOAT;
    g->attrs[0].offset = 0;
    g->attrs[1].location = 1;
    g->attrs[1].binding = 0;
    g->attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    g->attrs[1].offset = 8;
    g->vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    g->vis.vertexBindingDescriptionCount = 1;
    g->vis.pVertexBindingDescriptions = &g->binding;
    g->vis.vertexAttributeDescriptionCount = 2;
    g->vis.pVertexAttributeDescriptions = g->attrs;
    g->ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    g->ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    g->vp = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH),
             0.0f, 1.0f};
    g->sc = {{0, 0}, {kW, kH}};
    g->vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    g->vps.viewportCount = 1;
    g->vps.pViewports = &g->vp;
    g->vps.scissorCount = 1;
    g->vps.pScissors = &g->sc;
    g->rs.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    g->rs.polygonMode = VK_POLYGON_MODE_FILL;
    g->rs.cullMode = VK_CULL_MODE_NONE;
    g->rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    g->rs.lineWidth = 1.0f;
    g->ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    g->ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    g->cba.blendEnable = VK_FALSE;
    g->cba.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    g->cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    g->cbs.attachmentCount = 1;
    g->cbs.pAttachments = &g->cba;
}

VkResult create_pipeline_raw(Ctx& ctx, VkRenderPass rp, VkPipelineLayout layout,
                             const VkPipelineShaderStageCreateInfo* stages,
                             uint32_t stage_count, GraphicsState& g,
                             VkPipelineTessellationStateCreateInfo* tess,
                             VkPipeline* out) {
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = stage_count;
    ci.pStages = stages;
    ci.pVertexInputState = &g.vis;
    ci.pInputAssemblyState = &g.ias;
    ci.pViewportState = &g.vps;
    ci.pRasterizationState = &g.rs;
    ci.pMultisampleState = &g.ms;
    ci.pColorBlendState = &g.cbs;
    ci.pTessellationState = tess;
    ci.layout = layout;
    ci.renderPass = rp;
    return vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                     nullptr, out);
}

bool test_negative_features(Ctx& ctx, VkRenderPass rp) {
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/geometry_stage.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/geometry_stage.frag.spv");
    if (!vs || !fs) return false;

    GraphicsState g;
    fill_graphics_state(&g);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].module = fs;
    stages[1].pName = "main";

    // A geometry stage in a graphics pipeline must fail loudly.
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[1].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "geometry stage pipeline must return FEATURE_NOT_PRESENT");
    EXPECT(p == VK_NULL_HANDLE, "geometry pipeline must not be created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    // A tessellation control stage must fail loudly.
    p = VK_NULL_HANDLE;
    stages[1].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "tessellation control stage pipeline must return FEATURE_NOT_PRESENT");
    EXPECT(p == VK_NULL_HANDLE, "tessellation pipeline must not be created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    // A tessellation evaluation stage must fail loudly.
    p = VK_NULL_HANDLE;
    stages[1].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "tessellation evaluation stage pipeline must return "
           "FEATURE_NOT_PRESENT");
    EXPECT(p == VK_NULL_HANDLE, "TES pipeline must not be created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    // pTessellationState on an otherwise valid VS/FS pipeline is ignored:
    // no tessellation stages are present, so Vulkan accepts it.
    p = VK_NULL_HANDLE;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkPipelineTessellationStateCreateInfo tess{};
    tess.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
    tess.patchControlPoints = 3;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, &tess, &p);
    EXPECT(r == VK_SUCCESS,
           "pTessellationState without tessellation stages is ignored");
    EXPECT(p != VK_NULL_HANDLE,
           "pTessellationState VS/FS pipeline is created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    // pRasterizationState pNext with the extended line state requires the
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization extension (not
    // enabled on this device); default/non-default/stippled forms all reject.
    VkPipelineRasterizationLineStateCreateInfoEXT line_state{};
    line_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT;
    line_state.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT;
    g.rs.pNext = &line_state;
    p = VK_NULL_HANDLE;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "line rasterization pNext requires the line extension");
    EXPECT(p == VK_NULL_HANDLE, "line pipeline without extension not created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    line_state.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT;
    p = VK_NULL_HANDLE;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "non-default line rasterization state rejects loudly");
    EXPECT(p == VK_NULL_HANDLE, "non-default line pipeline is not created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    line_state.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT;
    line_state.stippledLineEnable = VK_TRUE;
    p = VK_NULL_HANDLE;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "stippled line rasterization state rejects loudly");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    g.rs.pNext = nullptr;

    // Adjacency topologies without geometry/tessellation stages are valid
    // Vulkan (the main primitive rasterizes and adjacency vertices are only
    // validated/fetched); G6.1f covers them, so pipeline creation succeeds.
    p = VK_NULL_HANDLE;
    g.ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_SUCCESS,
           "adjacency topology without GS/TS is valid and creates a pipeline");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    g.ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    // A valid VS/FS pipeline still works.
    p = VK_NULL_HANDLE;
    r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, &p);
    EXPECT(r == VK_SUCCESS, "valid VS/FS pipeline was created");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    if (r != VK_SUCCESS) return false;

    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return g_failures == 0;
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
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c->set_layout;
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
        read_file(std::string(AURORA_SPV_DIR) + "/geometry_stage.spv");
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
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateComputePipelines -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

void write_compute_buffers(Ctx& ctx, Compute& c, VkBuffer control,
                           VkBuffer vertex, VkBuffer index) {
    VkDescriptorBufferInfo info[3] = {
        {control, 0, VK_WHOLE_SIZE},
        {vertex, 0, VK_WHOLE_SIZE},
        {index, 0, VK_WHOLE_SIZE},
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
}

void destroy_compute(Ctx& ctx, Compute* c) {
    if (c->pipeline) vkDestroyPipeline(ctx.device, c->pipeline, nullptr);
    if (c->pool) vkDestroyDescriptorPool(ctx.device, c->pool, nullptr);
    if (c->layout) vkDestroyPipelineLayout(ctx.device, c->layout, nullptr);
    if (c->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, c->set_layout, nullptr);
    *c = Compute{};
}

bool create_graphics_pipeline(Ctx& ctx, VkRenderPass rp, VkPipeline* out) {
    VkShaderModule vs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/geometry_stage.vert.spv");
    VkShaderModule fs =
        make_module(ctx, std::string(AURORA_SPV_DIR) + "/geometry_stage.frag.spv");
    if (!vs || !fs) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    GraphicsState g;
    fill_graphics_state(&g);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkResult r = create_pipeline_raw(ctx, rp, layout, stages, 2, g, nullptr, out);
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

void cpu_patch(float u, float v, float* x, float* y) {
    const float omu = 1.0f - u;
    const float omv = 1.0f - v;
    const float w00 = omu * omv;
    const float w10 = u * omv;
    const float w01 = omu * v;
    const float w11 = u * v;
    *x = w00 * kControl[0] + w10 * kControl[2] + w01 * kControl[4] +
         w11 * kControl[6];
    *y = w00 * kControl[1] + w10 * kControl[3] + w01 * kControl[5] +
         w11 * kControl[7];
}

void build_expected(float* verts, uint32_t* indices) {
    for (uint32_t cell = 0; cell < kCells; ++cell) {
        const uint32_t cx = cell & 3u;
        const uint32_t cy = cell >> 2;
        const float u0 = static_cast<float>(cx) * 0.25f;
        const float v0 = static_cast<float>(cy) * 0.25f;
        const float u1 = u0 + 0.25f;
        const float v1 = v0 + 0.25f;
        const float r = static_cast<float>(cell & 1u) * 0.5f + 0.25f;
        const float g = static_cast<float>((cell >> 1) & 1u) * 0.5f + 0.25f;
        const float b = static_cast<float>((cell >> 2) & 1u) * 0.5f + 0.25f;
        const float us[4] = {u0, u1, u0, u1};
        const float vs[4] = {v0, v0, v1, v1};
        for (uint32_t k = 0; k < 4; ++k) {
            float x = 0.0f, y = 0.0f;
            cpu_patch(us[k], vs[k], &x, &y);
            float* dst = verts + (cell * 4 + k) * kVertexFloats;
            dst[0] = x;
            dst[1] = y;
            dst[2] = r;
            dst[3] = g;
            dst[4] = b;
            dst[5] = 1.0f;
            dst[6] = 0.0f;
            dst[7] = 0.0f;
        }
        uint32_t* ib = indices + cell * 6;
        const uint32_t base = cell * 4;
        ib[0] = base + 0;
        ib[1] = base + 1;
        ib[2] = base + 2;
        ib[3] = base + 2;
        ib[4] = base + 1;
        ib[5] = base + 3;
    }
}

bool check_geometry(const void* vbytes, const void* ibytes) {
    std::vector<float> exp_v(kVertices * kVertexFloats);
    std::vector<uint32_t> exp_i(kIndices);
    build_expected(exp_v.data(), exp_i.data());
    const float* got_v = static_cast<const float*>(vbytes);
    const uint32_t* got_i = static_cast<const uint32_t*>(ibytes);
    size_t bad_v = 0, bad_i = 0;
    for (size_t i = 0; i < exp_v.size(); ++i) {
        const float tol = (i % kVertexFloats) < 2 ? 1.0e-6f : 0.0f;
        if (!(std::fabs(got_v[i] - exp_v[i]) <= tol)) {
            if (bad_v < 4)
                std::fprintf(stderr,
                             "FAIL: staged vertex float %zu got %.9f want "
                             "%.9f\n",
                             i, got_v[i], exp_v[i]);
            ++bad_v;
        }
    }
    for (size_t i = 0; i < exp_i.size(); ++i) {
        if (got_i[i] != exp_i[i]) {
            if (bad_i < 4)
                std::fprintf(stderr,
                             "FAIL: staged index %zu got %u want %u\n", i,
                             got_i[i], exp_i[i]);
            ++bad_i;
        }
    }
    EXPECT(bad_v == 0, "staged vertex buffer matches the CPU expansion");
    EXPECT(bad_i == 0, "staged index buffer matches the CPU expansion");
    EXPECT(kIndices == 96 && kVertices == 64,
           "staged geometry is 32 triangles (96 indices, 64 vertices)");
    return bad_v == 0 && bad_i == 0;
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkQueueSubmit -> %d\n", static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool record_render(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                   VkPipeline pipeline, VkBuffer vb, VkBuffer ib, Image& img,
                   Buffer& readback, bool staged, Compute* compute) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    if (staged) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          compute->pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                compute->layout, 0, 1, &compute->set, 0,
                                nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VkBufferMemoryBarrier bars[2]{};
        bars[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bars[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bars[0].dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        bars[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[0].buffer = vb;
        bars[0].offset = 0;
        bars[0].size = kVertexBytes;
        bars[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bars[1].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bars[1].dstAccessMask = VK_ACCESS_INDEX_READ_BIT;
        bars[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bars[1].buffer = ib;
        bars[1].offset = 0;
        bars[1].size = kIndexBytes;
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0,
                             nullptr, 2, bars, 0, nullptr);
    }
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
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &zero);
    vkCmdBindIndexBuffer(ctx.cb, ib, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(ctx.cb, kIndices, 1, 0, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &region);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    return true;
}

bool check_image(const std::vector<uint8_t>& pixels, size_t* covered_out,
                 int* colors_out) {
    size_t covered = 0;
    bool seen[2][2][2] = {};
    int bad_pixels = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
            const uint8_t r = pixels[i], g = pixels[i + 1],
                          b = pixels[i + 2], a = pixels[i + 3];
            if (a != 255) ++bad_pixels;
            if (r == 0 && g == 0 && b == 0) continue;
            ++covered;
            auto bit = [](uint8_t c) -> int {
                if (c == 64) return 0;   // unorm8(0.25)
                if (c == 191) return 1;  // unorm8(0.75)
                return -1;
            };
            const int rb = bit(r), gb = bit(g), bb = bit(b);
            if (rb < 0 || gb < 0 || bb < 0) {
                if (bad_pixels < 4)
                    std::fprintf(stderr,
                                 "FAIL: pixel (%u,%u) colour %u,%u,%u is not "
                                 "a staged cell colour\n",
                                 x, y, r, g, b);
                ++bad_pixels;
                continue;
            }
            seen[rb][gb][bb] = true;
        }
    }
    int colors = 0;
    for (int r = 0; r < 2; ++r)
        for (int g = 0; g < 2; ++g)
            for (int b = 0; b < 2; ++b)
                if (seen[r][g][b]) ++colors;
    EXPECT(covered > 200, "staged draw covers the expected area");
    EXPECT(bad_pixels == 0, "all pixels carry a staged cell colour and alpha 1");
    EXPECT(colors >= 4, "multiple subdivided cells are visible");
    std::printf("test_geometry_staging: image covered=%zu cell_colors=%d\n",
                covered, colors);
    if (covered_out) *covered_out = covered;
    if (colors_out) *colors_out = colors;
    return covered > 200 && bad_pixels == 0 && colors >= 4;
}

bool write_dump(const std::vector<uint8_t>& pixels, const void* verts,
                const void* indices) {
    const char* path = std::getenv("AURORA_VK_GEOM_OUT");
    if (!path || !path[0]) return true;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    f.write(reinterpret_cast<const char*>(pixels.data()),
            static_cast<std::streamsize>(pixels.size()));
    f.write(static_cast<const char*>(verts),
            static_cast<std::streamsize>(kVertexBytes));
    f.write(static_cast<const char*>(indices),
            static_cast<std::streamsize>(kIndexBytes));
    return static_cast<bool>(f);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    Ctx ctx;
    if (!ctx.init()) {
        ctx.destroy();
        return 1;
    }

    VkRenderPass rp = VK_NULL_HANDLE;
    VkPipeline graphics = VK_NULL_HANDLE;
    Image img{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    Buffer control{}, vb{}, ib{}, direct_vb{}, direct_ib{}, readback{};
    Compute compute{};
    bool ok = create_render_pass(ctx, &rp) &&
              test_negative_features(ctx, rp) &&
              create_image(ctx, &img) &&
              create_framebuffer(ctx, rp, img, &fb) &&
              create_graphics_pipeline(ctx, rp, &graphics) &&
              create_compute(ctx, &compute) &&
              make_buffer(ctx, kControlBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &control) &&
              make_buffer(ctx, kVertexBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          &vb) &&
              make_buffer(ctx, kIndexBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                          &ib) &&
              make_buffer(ctx, kVertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          &direct_vb) &&
              make_buffer(ctx, kIndexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                          &direct_ib) &&
              make_buffer(ctx, kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          &readback);

    if (ok) {
        std::memcpy(control.mapped, kControl, sizeof kControl);
        std::memset(vb.mapped, 0, kVertexBytes);
        std::memset(ib.mapped, 0, kIndexBytes);
        write_compute_buffers(ctx, compute, control.buffer, vb.buffer,
                              ib.buffer);

        // ---- staged path: compute dispatch -> barrier -> indexed draw ----
        ok = record_render(ctx, rp, fb, graphics, vb.buffer, ib.buffer, img,
                           readback, true, &compute);
        std::printf("test_geometry_staging: staged-begin\n");
        if (ok) ok = submit(ctx);
        std::printf("test_geometry_staging: staged-end\n");
        std::vector<uint8_t> staged_pixels;
        if (ok) {
            staged_pixels.assign(
                static_cast<const uint8_t*>(readback.mapped),
                static_cast<const uint8_t*>(readback.mapped) + kImageBytes);
            if (!check_geometry(vb.mapped, ib.mapped)) ok = false;
            if (!check_image(staged_pixels, nullptr, nullptr)) ok = false;
            if (!write_dump(staged_pixels, vb.mapped, ib.mapped)) ok = false;
        }

        // ---- equivalent direct draw: host-filled buffers, no dispatch ----
        if (ok) {
            std::vector<float> exp_v(kVertices * kVertexFloats);
            std::vector<uint32_t> exp_i(kIndices);
            build_expected(exp_v.data(), exp_i.data());
            std::memcpy(direct_vb.mapped, exp_v.data(), kVertexBytes);
            std::memcpy(direct_ib.mapped, exp_i.data(), kIndexBytes);
            std::memset(readback.mapped, 0, kImageBytes);
            ok = record_render(ctx, rp, fb, graphics, direct_vb.buffer,
                               direct_ib.buffer, img, readback, false,
                               &compute);
            std::printf("test_geometry_staging: direct-begin\n");
            if (ok) ok = submit(ctx);
            std::printf("test_geometry_staging: direct-end\n");
            if (ok) {
                std::vector<uint8_t> direct_pixels(
                    static_cast<const uint8_t*>(readback.mapped),
                    static_cast<const uint8_t*>(readback.mapped) +
                        kImageBytes);
                size_t diff = 0;
                for (size_t i = 0; i < kImageBytes; ++i)
                    if (staged_pixels[i] != direct_pixels[i]) ++diff;
                std::printf("test_geometry_staging: staged-vs-direct "
                            "pixel-bytes=%zu diffs=%zu\n",
                            kImageBytes, diff);
                EXPECT(diff == 0,
                       "staged image is byte-identical to the direct draw");
                if (diff != 0) ok = false;
            }
        }
        std::printf("test_geometry_staging: bytes control_read=%zu "
                    "vertex_write=%zu index_write=%zu barrier_device=0 "
                    "draw_read=%zu direct_draw_read=%zu "
                    "staged-stage-total=%zu\n",
                    kControlBytes, kVertexBytes, kIndexBytes, kDrawReadBytes,
                    kDrawReadBytes, kStageBytes);
    }

    destroy_compute(ctx, &compute);
    destroy_buffer(ctx, readback);
    destroy_buffer(ctx, direct_ib);
    destroy_buffer(ctx, direct_vb);
    destroy_buffer(ctx, ib);
    destroy_buffer(ctx, vb);
    destroy_buffer(ctx, control);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &img);
    if (graphics) vkDestroyPipeline(ctx.device, graphics, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");

    if (g_failures != 0 || !ok) {
        std::printf("test_geometry_staging: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_geometry_staging: PASS (G6.7 compute staging%s)\n",
                ctx.sim ? " on RTL SimBackend" : " on RefBackend");
    return 0;
}
