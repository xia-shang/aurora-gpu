// Indirect command tests for the Aurora ICD, linked directly against
// libvulkan_aurora.so.
//
// Covers the core indirect subset added on feature/indirect:
//   * vkCmdDrawIndirect and vkCmdDrawIndexedIndirect against the equivalent
//     direct draw, byte-identical images on RefBackend and SimBackend;
//   * multi-draw with a non-zero argument offset and a padded stride;
//   * zero drawCount and zero vertexCount as no-ops;
//   * the bounded VK_KHR_draw_indirect_count path (count read from a device
//     buffer, clamped to maxDrawCount/maxDrawIndirectCount);
//   * vkCmdDispatchIndirect against vkCmdDispatch, word-for-word output;
//   * record-time validation failures (offset, range, usage, stride, limit)
//     and the submit-time instance-count-limit rejection.
//
// Modes (argv[1]):
//   graphics         positive image differential, writes AURORA_VK_INDIRECT_OUT
//   compute          direct vs indirect dispatch differential
//   negative         graphics validation matrix, ends with a failed submit
//   compute-negative dispatch validation matrix, ends with a failed submit
#include <vulkan/vulkan.h>

#include <algorithm>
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
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;
constexpr uint32_t kComputeElements = 256;
constexpr uint32_t kComputeGroups = kComputeElements / 64;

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
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.multiDrawIndirect = VK_TRUE;
        feat.drawIndirectFirstInstance = VK_TRUE;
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

const Vertex kVertices[6] = {
    {{-0.8f, -0.8f}, {1.0f, 0.0f, 0.0f}},
    {{0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.8f}, {0.0f, 0.0f, 1.0f}},
    {{-0.9f, 0.1f}, {1.0f, 1.0f, 0.0f}},
    {{-0.1f, 0.1f}, {0.0f, 1.0f, 1.0f}},
    {{-0.5f, 0.9f}, {1.0f, 0.0f, 1.0f}},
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

enum class RenderMode { Triangle, Indexed, Multi, Zero, Count };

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

// Records one case, renders into `img`, and copies the image back into
// `pixels`.  `direct` selects the equivalent vkCmdDraw path.
bool render_case(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                 VkPipeline pipeline, VkBuffer vb, VkBuffer ib,
                 VkBuffer indirect, VkBuffer count_buffer, bool direct,
                 RenderMode mode, uint32_t count_value, VkDeviceSize ind_offset,
                 uint32_t stride, Image& img, Buffer& readback,
                 std::vector<uint8_t>* pixels) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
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
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &zero);
    if (mode == RenderMode::Indexed)
        vkCmdBindIndexBuffer(ctx.cb, ib, 0, VK_INDEX_TYPE_UINT16);

    if (direct) {
        switch (mode) {
            case RenderMode::Triangle:
                vkCmdDraw(ctx.cb, 3, 1, 0, 0);
                break;
            case RenderMode::Indexed:
                vkCmdDrawIndexed(ctx.cb, 3, 1, 0, 0, 0);
                break;
            case RenderMode::Multi:
                vkCmdDraw(ctx.cb, 3, 1, 0, 0);
                vkCmdDraw(ctx.cb, 3, 1, 3, 0);
                break;
            case RenderMode::Zero:
                break;
            case RenderMode::Count: {
                const uint32_t n = std::min<uint32_t>(count_value, 2);
                for (uint32_t i = 0; i < n; ++i)
                    vkCmdDraw(ctx.cb, 3, 1, 3 * i, 0);
                break;
            }
        }
    } else {
        switch (mode) {
            case RenderMode::Triangle:
                vkCmdDrawIndirect(ctx.cb, indirect, 0, 1, 0);
                break;
            case RenderMode::Indexed:
                vkCmdDrawIndexedIndirect(ctx.cb, indirect, 0, 1, 0);
                break;
            case RenderMode::Multi:
                vkCmdDrawIndirect(ctx.cb, indirect, ind_offset, 2, stride);
                break;
            case RenderMode::Zero:
                vkCmdDrawIndirect(ctx.cb, indirect, 0, 0, 0);
                vkCmdDrawIndirect(ctx.cb, indirect, 0, 1, 0);
                break;
            case RenderMode::Count:
                vkCmdDrawIndirectCount(ctx.cb, indirect, ind_offset,
                                       count_buffer, 0, 2, stride);
                break;
        }
    }
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &region);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    if (!submit(ctx)) return false;
    pixels->assign(static_cast<const uint8_t*>(readback.mapped),
                   static_cast<const uint8_t*>(readback.mapped) + kImageBytes);
    return true;
}

size_t count_differences(const std::vector<uint8_t>& a,
                         const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++diff;
    return diff;
}

bool write_output(const std::vector<uint8_t>& bytes) {
    const char* path = std::getenv("AURORA_VK_INDIRECT_OUT");
    if (!path || !path[0]) return true;
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

bool test_graphics(Ctx& ctx) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxDrawIndirectCount > 0,
           "maxDrawIndirectCount is reported non-zero");
    EXPECT(props.limits.maxDrawIndirectCount >= 2,
           "maxDrawIndirectCount covers multi-draw");
    EXPECT(props.limits.maxDrawIndexedIndexValue >= 0xFFFFu,
           "maxDrawIndexedIndexValue covers UINT16 indices");
    std::printf("test_indirect: limits maxDrawIndirectCount=%u "
                "maxDrawIndexedIndexValue=0x%x\n",
                props.limits.maxDrawIndirectCount,
                props.limits.maxDrawIndexedIndexValue);

    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipeline)) return false;
    Image direct_img{}, indirect_img{};
    if (!create_image(ctx, &direct_img) || !create_image(ctx, &indirect_img))
        return false;
    VkFramebuffer direct_fb = VK_NULL_HANDLE, indirect_fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, direct_img, &direct_fb) ||
        !create_framebuffer(ctx, rp, indirect_img, &indirect_fb))
        return false;
    Buffer vb{}, ib{}, indirect{}, count{}, readback{};
    if (!make_buffer(ctx, sizeof kVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     &vb) ||
        !make_buffer(ctx, 6 * sizeof(uint16_t),
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &ib) ||
        !make_buffer(ctx, 256, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                     &indirect) ||
        !make_buffer(ctx, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &count) ||
        !make_buffer(ctx, kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &readback))
        return false;
    std::memcpy(vb.mapped, kVertices, sizeof kVertices);
    const uint16_t indices[3] = {0, 1, 2};
    std::memcpy(ib.mapped, indices, sizeof indices);

    const VkDeviceSize ind_offset = 16;
    const uint32_t stride = 48;
    auto write_multi = [&]() {
        auto* base = static_cast<uint8_t*>(indirect.mapped);
        VkDrawIndirectCommand a{3, 1, 0, 0};
        VkDrawIndirectCommand b{3, 1, 3, 0};
        std::memcpy(base + ind_offset, &a, sizeof a);
        std::memcpy(base + ind_offset + stride, &b, sizeof b);
    };
    auto write_one = [&](uint32_t vertex_count) {
        VkDrawIndirectCommand a{vertex_count, 1, 0, 0};
        std::memcpy(indirect.mapped, &a, sizeof a);
    };
    auto write_indexed = [&]() {
        VkDrawIndexedIndirectCommand a{3, 1, 0, 0, 0};
        std::memcpy(indirect.mapped, &a, sizeof a);
    };

    bool ok = true;
    auto run = [&](RenderMode mode, uint32_t count_value, const char* name) {
        if (mode == RenderMode::Triangle) write_one(3);
        if (mode == RenderMode::Indexed) write_indexed();
        if (mode == RenderMode::Multi || mode == RenderMode::Count) write_multi();
        if (mode == RenderMode::Zero) write_one(0);
        uint32_t cb_value = count_value;
        std::memcpy(count.mapped, &cb_value, sizeof cb_value);
        std::vector<uint8_t> direct_px, indirect_px;
        bool a = render_case(ctx, rp, direct_fb, pipeline, vb.buffer, ib.buffer,
                             indirect.buffer, count.buffer, true, mode,
                             count_value, ind_offset, stride, direct_img,
                             readback, &direct_px);
        bool b = render_case(ctx, rp, indirect_fb, pipeline, vb.buffer,
                             ib.buffer, indirect.buffer, count.buffer, false,
                             mode, count_value, ind_offset, stride,
                             indirect_img, readback, &indirect_px);
        if (!a || !b) {
            ok = false;
            return;
        }
        const size_t diff = count_differences(direct_px, indirect_px);
        size_t covered = 0;
        for (size_t i = 0; i < direct_px.size(); i += 4)
            if (direct_px[i] || direct_px[i + 1] || direct_px[i + 2]) ++covered;
        std::printf("test_indirect: %s covered=%zu byte-diffs=%zu\n", name,
                    covered, diff);
        EXPECT(diff == 0, (std::string(name) + " direct/indirect differ").c_str());
        if (mode != RenderMode::Zero) EXPECT(covered > 0, "case rendered pixels");
        if (mode == RenderMode::Zero) EXPECT(covered == 0, "zero count draws nothing");
        ok = ok && write_output(direct_px) && write_output(indirect_px);
    };

    run(RenderMode::Triangle, 1, "draw-indirect");
    run(RenderMode::Indexed, 1, "draw-indexed-indirect");
    run(RenderMode::Multi, 2, "draw-indirect-multi");
    run(RenderMode::Zero, 0, "draw-indirect-zero");
    run(RenderMode::Count, 4, "draw-indirect-count-clamped");
    run(RenderMode::Count, 1, "draw-indirect-count-one");

    destroy_buffer(ctx, readback);
    destroy_buffer(ctx, count);
    destroy_buffer(ctx, indirect);
    destroy_buffer(ctx, ib);
    destroy_buffer(ctx, vb);
    vkDestroyFramebuffer(ctx.device, direct_fb, nullptr);
    vkDestroyFramebuffer(ctx.device, indirect_fb, nullptr);
    destroy_image(ctx, &direct_img);
    destroy_image(ctx, &indirect_img);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

struct Compute {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSet set_a = VK_NULL_HANDLE;
    VkDescriptorSet set_b = VK_NULL_HANDLE;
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
    ps.descriptorCount = 6;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &c->pool));
    VkDescriptorSetLayout layouts[2] = {c->set_layout, c->set_layout};
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = c->pool;
    ai.descriptorSetCount = 2;
    ai.pSetLayouts = layouts;
    VkDescriptorSet sets[2]{};
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, sets));
    c->set_a = sets[0];
    c->set_b = sets[1];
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

void write_compute_buffers(Ctx& ctx, Compute& c, VkBuffer a, VkBuffer b,
                           VkBuffer out_a, VkBuffer out_b) {
    VkDescriptorBufferInfo info[3] = {
        {a, 0, VK_WHOLE_SIZE},
        {b, 0, VK_WHOLE_SIZE},
        {out_a, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = c.set_a;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
    info[2].buffer = out_b;
    for (uint32_t i = 0; i < 3; ++i) w[i].dstSet = c.set_b;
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

bool test_compute(Ctx& ctx) {
    Compute c{};
    if (!create_compute(ctx, &c)) {
        destroy_compute(ctx, &c);
        return false;
    }
    Buffer a{}, b{}, out_a{}, out_b{}, indirect{};
    const size_t bytes = kComputeElements * sizeof(float);
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &a) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out_a) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out_b) ||
        !make_buffer(ctx, sizeof(VkDispatchIndirectCommand),
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &indirect)) {
        destroy_compute(ctx, &c);
        return false;
    }
    auto* fa = static_cast<float*>(a.mapped);
    auto* fb = static_cast<float*>(b.mapped);
    for (uint32_t i = 0; i < kComputeElements; ++i) {
        fa[i] = static_cast<float>(i);
        fb[i] = 1.0f;
    }
    std::memset(out_a.mapped, 0, bytes);
    std::memset(out_b.mapped, 0, bytes);
    VkDispatchIndirectCommand cmd{kComputeGroups, 1, 1};
    std::memcpy(indirect.mapped, &cmd, sizeof cmd);
    write_compute_buffers(ctx, c, a.buffer, b.buffer, out_a.buffer, out_b.buffer);

    const uint32_t pc[2] = {kComputeElements, 0x40000000u};  // 2.0f
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0,
                            1, &c.set_a, 0, nullptr);
    vkCmdPushConstants(ctx.cb, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatch(ctx.cb, kComputeGroups, 1, 1);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0,
                            1, &c.set_b, 0, nullptr);
    vkCmdPushConstants(ctx.cb, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatchIndirect(ctx.cb, indirect.buffer, 0);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    if (!submit(ctx)) {
        destroy_compute(ctx, &c);
        return false;
    }
    const size_t diff = count_differences(
        std::vector<uint8_t>(static_cast<uint8_t*>(out_a.mapped),
                             static_cast<uint8_t*>(out_a.mapped) + bytes),
        std::vector<uint8_t>(static_cast<uint8_t*>(out_b.mapped),
                             static_cast<uint8_t*>(out_b.mapped) + bytes));
    size_t wrong = 0;
    const float* result = static_cast<const float*>(out_a.mapped);
    for (uint32_t i = 0; i < kComputeElements; ++i) {
        const float want = 2.0f * static_cast<float>(i) + 1.0f;
        if (result[i] != want) ++wrong;
    }
    std::printf("test_indirect: dispatch-indirect byte-diffs=%zu wrong=%zu\n",
                diff, wrong);
    EXPECT(diff == 0, "direct/indirect dispatch outputs differ");
    EXPECT(wrong == 0, "dispatch output matches C=2*A+B");
    bool ok = diff == 0 && wrong == 0;
    std::vector<uint8_t> direct(static_cast<uint8_t*>(out_a.mapped),
                                static_cast<uint8_t*>(out_a.mapped) + bytes);
    std::vector<uint8_t> indirect_out(static_cast<uint8_t*>(out_b.mapped),
                                      static_cast<uint8_t*>(out_b.mapped) +
                                          bytes);
    ok = ok && write_output(direct) && write_output(indirect_out);
    destroy_buffer(ctx, indirect);
    destroy_buffer(ctx, out_b);
    destroy_buffer(ctx, out_a);
    destroy_buffer(ctx, b);
    destroy_buffer(ctx, a);
    destroy_compute(ctx, &c);
    return ok;
}

// Records a graphics command buffer with only rejected indirect draws.  A
// successful submit with a clear image proves every call was dropped.
bool record_rejected_graphics(Ctx& ctx, VkRenderPass rp, VkFramebuffer fb,
                              VkPipeline pipeline, VkBuffer vb, VkBuffer ib,
                              Buffer& indirect, Buffer& no_usage,
                              Buffer& short_buf, VkBuffer count_buffer,
                              const Image& img, VkBuffer readback_buffer) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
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
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &zero);
    // Bad offset.
    vkCmdDrawIndirect(ctx.cb, indirect.buffer, 2, 1, 0);
    // Bad usage (no INDIRECT usage bit).
    vkCmdDrawIndirect(ctx.cb, no_usage.buffer, 0, 1, 0);
    // Bad stride for drawCount > 1.
    vkCmdDrawIndirect(ctx.cb, indirect.buffer, 0, 2, 12);
    // Bad range: two structs do not fit in the 8-byte buffer.
    vkCmdDrawIndirect(ctx.cb, short_buf.buffer, 0, 2, 16);
    // drawCount above the advertised maxDrawIndirectCount (65535).
    vkCmdDrawIndirect(ctx.cb, indirect.buffer, 0, 65536, 16);
    // Indexed indirect without an index buffer.
    vkCmdDrawIndexedIndirect(ctx.cb, indirect.buffer, 0, 1, 0);
    // Count-buffer forms: bad count-buffer usage and maxDrawCount.
    vkCmdDrawIndirectCount(ctx.cb, indirect.buffer, 0, no_usage.buffer, 0, 1, 0);
    vkCmdDrawIndirectCount(ctx.cb, indirect.buffer, 0, count_buffer, 0, 65536, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback_buffer, 1, &region);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    return submit(ctx);
}

bool test_negative_graphics(Ctx& ctx) {
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp)) return false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, &pipeline)) return false;
    Image img{};
    if (!create_image(ctx, &img)) return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, img, &fb)) return false;
    Buffer vb{}, ib{}, indirect{}, no_usage{}, short_buf{}, count{}, readback{};
    if (!make_buffer(ctx, sizeof kVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     &vb) ||
        !make_buffer(ctx, 6 * sizeof(uint16_t),
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &ib) ||
        !make_buffer(ctx, 128, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                     &indirect) ||
        !make_buffer(ctx, 64, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &no_usage) ||
        !make_buffer(ctx, 8, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                     &short_buf) ||
        !make_buffer(ctx, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &count) ||
        !make_buffer(ctx, kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &readback))
        return false;
    std::memcpy(vb.mapped, kVertices, sizeof kVertices);
    const uint16_t indices[3] = {0, 1, 2};
    std::memcpy(ib.mapped, indices, sizeof indices);
    VkDrawIndirectCommand good{3, 1, 0, 0};
    std::memcpy(indirect.mapped, &good, sizeof good);

    bool ok = record_rejected_graphics(ctx, rp, fb, pipeline, vb.buffer,
                                       ib.buffer, indirect, no_usage, short_buf,
                                       count.buffer, img, readback.buffer);
    std::vector<uint8_t> px(static_cast<uint8_t*>(readback.mapped),
                            static_cast<uint8_t*>(readback.mapped) +
                                kImageBytes);
    size_t covered = 0;
    for (size_t i = 0; i < px.size(); i += 4)
        if (px[i] || px[i + 1] || px[i + 2]) ++covered;
    std::printf("test_indirect: negative-graphics covered=%zu\n", covered);
    EXPECT(covered == 0, "invalid indirect draws draw nothing");

    // Submit-time instance rejection: read at execution time, so this is the
    // only way to observe it.  instanceCount 1..64 is supported; 65 exceeds
    // the backend limit and fails the submit.
    VkDrawIndirectCommand inst{3, 65, 0, 0};
    std::memcpy(indirect.mapped, &inst, sizeof inst);
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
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
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &zero);
    vkCmdDrawIndirect(ctx.cb, indirect.buffer, 0, 1, 0);
    vkCmdEndRenderPass(ctx.cb);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    std::printf("test_indirect: instanceCount=65 submit -> %d\n",
                static_cast<int>(r));
    EXPECT(r != VK_SUCCESS,
           "instanceCount above the backend limit is rejected at execution");
    ok = ok && r != VK_SUCCESS && covered == 0;

    destroy_buffer(ctx, readback);
    destroy_buffer(ctx, count);
    destroy_buffer(ctx, short_buf);
    destroy_buffer(ctx, no_usage);
    destroy_buffer(ctx, indirect);
    destroy_buffer(ctx, ib);
    destroy_buffer(ctx, vb);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &img);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

bool test_negative_compute(Ctx& ctx) {
    Compute c{};
    if (!create_compute(ctx, &c)) {
        destroy_compute(ctx, &c);
        return false;
    }
    Buffer a{}, b{}, out{}, indirect{}, no_usage{}, short_buf{};
    const size_t bytes = kComputeElements * sizeof(float);
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &a) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) ||
        !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &indirect) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &no_usage) ||
        !make_buffer(ctx, 8, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &short_buf)) {
        destroy_compute(ctx, &c);
        return false;
    }
    std::memset(a.mapped, 0, bytes);
    std::memset(b.mapped, 0, bytes);
    std::memset(out.mapped, 0, bytes);
    write_compute_buffers(ctx, c, a.buffer, b.buffer, out.buffer, out.buffer);
    const uint32_t pc[2] = {kComputeElements, 0x40000000u};
    auto rejected = [&](VkBuffer buffer, VkDeviceSize offset) {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                c.layout, 0, 1, &c.set_a, 0, nullptr);
        vkCmdPushConstants(ctx.cb, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8,
                           pc);
        vkCmdDispatchIndirect(ctx.cb, buffer, offset);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        return submit(ctx);
    };
    bool ok = true;
    // Bad offset, bad usage, and a range that does not hold 12 bytes.
    ok = ok && rejected(indirect.buffer, 2);
    ok = ok && rejected(no_usage.buffer, 0);
    ok = ok && rejected(short_buf.buffer, 0);
    // Zero group counts are a legal no-op.
    VkDispatchIndirectCommand zero{0, 1, 1};
    std::memcpy(indirect.mapped, &zero, sizeof zero);
    ok = ok && rejected(indirect.buffer, 0);
    const float* out_data = static_cast<const float*>(out.mapped);
    size_t nonzero = 0;
    for (uint32_t i = 0; i < kComputeElements; ++i)
        if (out_data[i] != 0.0f) ++nonzero;
    std::printf("test_indirect: negative-compute nonzero=%zu\n", nonzero);
    EXPECT(nonzero == 0, "rejected/zero dispatches do nothing");
    ok = ok && nonzero == 0;

    // Above maxComputeWorkGroupCount: read at execution time, so this fails
    // the submit and marks the device lost.
    VkDispatchIndirectCommand huge{70000, 1, 1};
    std::memcpy(indirect.mapped, &huge, sizeof huge);
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout,
                            0, 1, &c.set_a, 0, nullptr);
    vkCmdPushConstants(ctx.cb, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatchIndirect(ctx.cb, indirect.buffer, 0);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    std::printf("test_indirect: groupCount=70000 submit -> %d\n",
                static_cast<int>(r));
    EXPECT(r != VK_SUCCESS, "groupCount above the limit is rejected");
    ok = ok && r != VK_SUCCESS;

    destroy_buffer(ctx, short_buf);
    destroy_buffer(ctx, no_usage);
    destroy_buffer(ctx, indirect);
    destroy_buffer(ctx, out);
    destroy_buffer(ctx, b);
    destroy_buffer(ctx, a);
    destroy_compute(ctx, &c);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "graphics";
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_indirect: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("physical device: %s\n", props.deviceName);
    if (std::strcmp(mode, "graphics") == 0 ||
        std::strcmp(mode, "compute") == 0) {
        const char* path = std::getenv("AURORA_VK_INDIRECT_OUT");
        if (path && path[0]) std::ofstream(path, std::ios::binary | std::ios::trunc);
    }
    bool ok = true;
    if (std::strcmp(mode, "graphics") == 0) {
        ok = test_graphics(ctx);
    } else if (std::strcmp(mode, "compute") == 0) {
        ok = test_compute(ctx);
    } else if (std::strcmp(mode, "negative") == 0) {
        ok = test_negative_graphics(ctx);
    } else if (std::strcmp(mode, "compute-negative") == 0) {
        ok = test_negative_compute(ctx);
    } else {
        std::fprintf(stderr, "unknown mode '%s'\n", mode);
        ok = false;
    }
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_indirect %s: %d failure(s)\n", mode,
                     g_failures);
        return 1;
    }
    if (std::strcmp(mode, "graphics") == 0 ||
        std::strcmp(mode, "compute") == 0)
        std::printf("test_indirect %s: PASS\n", mode);
    else
        std::printf("test_indirect %s: PASS\n", mode);
    return 0;
}
