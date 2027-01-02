// Vulkan 1.1 core API and promoted-extension slice tests for the Aurora ICD.
//
// Covers single-device-group semantics (vkEnumeratePhysicalDeviceGroups/KHR,
// VkDeviceGroupDeviceCreateInfo, vkGetDeviceGroupPeerMemoryFeatures,
// VkDeviceGroupCommandBufferBeginInfo, VkDeviceGroupSubmitInfo,
// VkDeviceGroupRenderPassBeginInfo, VkDeviceGroupBindSparseInfo,
// device-group bind-memory pNext, vkGetDeviceQueue2 flags,
// vkCmdSetDeviceMask/vkCmdDispatchBase), maintenance1 negative viewport
// height (host + RTL), maintenance2 point clipping/input-attachment aspects/
// image-view usage rules, maintenance3 maxPerSetDescriptors/
// maxMemoryAllocationSize/vkGetDescriptorSetLayoutSupport, bind_memory2,
// get_memory_requirements2 and storage_buffer_storage_class.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,      \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != (want)) {                                                  \
            std::fprintf(stderr,                                             \
                         "FAIL: %s: %s -> %d (expected %d) (%s:%d)\n", msg,  \
                         #expr, static_cast<int>(_r),                        \
                         static_cast<int>(want), __FILE__, __LINE__);        \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "VK_CHECK failed: %s -> %d (%s:%d)\n",      \
                         #expr, static_cast<int>(_r), __FILE__, __LINE__);   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mem{};
std::string g_outdir;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

void write_dump(const char* name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

VkShaderModule make_module(VkDevice device, const char* name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::vector<uint8_t> code = read_file(path.c_str());
    if (code.empty() || (code.size() % 4) != 0) {
        std::fprintf(stderr, "cannot read shader %s\n", path.c_str());
        std::exit(1);
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(device, &ci, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule(%s) -> %d\n", name,
                     static_cast<int>(r));
        std::exit(1);
    }
    return m;
}

uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (g_mem.memoryTypes[i].propertyFlags & props) == props)
            return i;
    }
    std::fprintf(stderr, "no suitable memory type\n");
    std::exit(1);
}

bool pixel_is(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
              uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    if (px.size() != kImageBytes) return false;
    const uint8_t* p = px.data() + (static_cast<size_t>(y) * kW + x) * 4;
    return p[0] == r && p[1] == g && p[2] == b && p[3] == a;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize byte_size = 0;
};

struct Target {
    Image color;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    Buffer readback;
};

struct Vertex {
    float pos[4];
    float color[4];
};

struct PointVertex {
    float pos[4];
    float size;
};

Vertex V(float x, float y, float r, float g, float b) {
    Vertex v{};
    v.pos[0] = x;
    v.pos[1] = y;
    v.pos[2] = 0.0f;
    v.pos[3] = 1.0f;
    v.color[0] = r;
    v.color[1] = g;
    v.color[2] = b;
    v.color[3] = 1.0f;
    return v;
}

VkRenderPass make_render_pass(VkDevice device, bool load_clear = true) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = load_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                            : VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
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
    VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &rp));
    return rp;
}

struct Ctx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    void attach(VkDevice dev) {
        device = dev;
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
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &layout));
    }

    void destroy_objects() {
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        layout = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit_and_wait() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
        Buffer b;
        b.size = size;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &b.buffer));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex =
            find_mem(req.memoryTypeBits,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0,
                             &b.mapped));
        return b;
    }

    Buffer upload_buffer(VkBufferUsageFlags usage, const void* data,
                         VkDeviceSize bytes) {
        Buffer b = make_buffer(bytes, usage);
        std::memcpy(b.mapped, data, static_cast<size_t>(bytes));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }

    Image make_image(VkFormat format, uint32_t width, uint32_t height,
                     VkImageUsageFlags usage, bool seed_blue = false) {
        Image img;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = format;
        ii.extent = {width, height, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(device, &ii, nullptr, &img.image));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, img.image, &req);
        img.byte_size = req.size;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_mem(req.memoryTypeBits, 0);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &img.memory));
        if (seed_blue) {
            void* map = nullptr;
            VK_CHECK(vkMapMemory(device, img.memory, 0, VK_WHOLE_SIZE, 0,
                                 &map));
            auto* bytes = static_cast<uint8_t*>(map);
            for (VkDeviceSize i = 0; i + 4 <= req.size; i += 4) {
                bytes[i + 0] = 0;
                bytes[i + 1] = 0;
                bytes[i + 2] = 255;
                bytes[i + 3] = 255;
            }
            vkUnmapMemory(device, img.memory);
        }
        VK_CHECK(vkBindImageMemory(device, img.image, img.memory, 0));
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(device, &vi, nullptr, &img.view));
        return img;
    }

    void destroy_image(Image& img) {
        if (img.view) vkDestroyImageView(device, img.view, nullptr);
        if (img.image) vkDestroyImage(device, img.image, nullptr);
        if (img.memory) vkFreeMemory(device, img.memory, nullptr);
        img = Image{};
    }

    Target make_target(bool seed_blue = false, bool load_clear = true) {
        Target t;
        t.color = make_image(VK_FORMAT_R8G8B8A8_UNORM, kW, kH,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             seed_blue);
        t.rp = make_render_pass(device, load_clear);
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = t.rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &t.color.view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(device, &fbi, nullptr, &t.fb));
        t.readback =
            make_buffer(kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        return t;
    }

    void destroy_target(Target& t) {
        destroy_buffer(t.readback);
        if (t.fb) vkDestroyFramebuffer(device, t.fb, nullptr);
        if (t.rp) vkDestroyRenderPass(device, t.rp, nullptr);
        destroy_image(t.color);
        t = Target{};
    }

    void begin_pass(Target& t, const VkClearValue& cv,
                    const VkDeviceGroupRenderPassBeginInfo* group = nullptr) {
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = t.rp;
        bi.framebuffer = t.fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = &cv;
        bi.pNext = group;
        vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    }

    void readback(Target& t) {
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(cb, t.color.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               t.readback.buffer, 1, &region);
    }

    std::vector<uint8_t> run_and_read(Target& t) {
        submit_and_wait();
        std::vector<uint8_t> px(kImageBytes);
        std::memcpy(px.data(), t.readback.mapped, kImageBytes);
        return px;
    }
};

struct PipeSpec {
    const char* vs = "provoking.vert.spv";
    const char* fs = "provoking.frag.spv";
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    VkFrontFace front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    uint32_t stride = sizeof(Vertex);
    std::vector<VkVertexInputAttributeDescription> attrs;
    bool dynamic_viewport = false;
    VkPipelineCreateFlags flags = 0;
    bool use_color_attrs = true;
};

VkResult make_graphics_pipeline_raw(VkDevice device, VkPipelineLayout layout,
                                    VkRenderPass rp, const PipeSpec& spec,
                                    VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(device, spec.vs);
    VkShaderModule fs = make_module(device, spec.fs);
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{
        0, spec.stride, VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs = spec.attrs;
    if (attrs.empty() && spec.use_color_attrs) {
        attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
        attrs.push_back({1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16});
    }
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attrs.size());
    vis.pVertexAttributeDescriptions = attrs.empty() ? nullptr : attrs.data();
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = spec.topology;
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.scissorCount = 1;
    VkViewport vp = spec.vp;
    VkRect2D sc = spec.sc;
    if (!spec.dynamic_viewport) {
        vps.pViewports = &vp;
    }
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = spec.cull;
    rs.frontFace = spec.front;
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
    VkDynamicState dyn_state = VK_DYNAMIC_STATE_VIEWPORT;
    VkPipelineDynamicStateCreateInfo pds{};
    pds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    pds.dynamicStateCount = spec.dynamic_viewport ? 1u : 0u;
    pds.pDynamicStates = spec.dynamic_viewport ? &dyn_state : nullptr;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.flags = spec.flags;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = spec.dynamic_viewport ? &pds : nullptr;
    ci.layout = layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci,
                                            nullptr, out);
    vkDestroyShaderModule(device, vs, nullptr);
    vkDestroyShaderModule(device, fs, nullptr);
    return r;
}

VkPipeline make_pipeline(VkDevice device, VkPipelineLayout layout,
                         VkRenderPass rp, const PipeSpec& spec) {
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHECK(make_graphics_pipeline_raw(device, layout, rp, spec, &p));
    return p;
}

// ---------------------------------------------------------------------------
// API / extension / property contract
// ---------------------------------------------------------------------------

bool has_extension(const std::vector<VkExtensionProperties>& exts,
                   const char* name, uint32_t* version = nullptr) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            if (version) *version = e.specVersion;
            return true;
        }
    }
    return false;
}

bool test_api_contract() {
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &n,
                                                        exts.data()));
        uint32_t ver = 0;
        EXPECT(has_extension(exts, "VK_KHR_get_physical_device_properties2",
                             &ver) &&
                   ver == 2,
               "instance advertises KHR_get_physical_device_properties2 v2");
        EXPECT(has_extension(exts, "VK_KHR_device_group_creation", &ver) &&
                   ver == 1,
               "instance advertises KHR_device_group_creation v1");
        EXPECT(!has_extension(exts, "VK_KHR_variable_pointers"),
               "variable pointers extension is not advertised");
        EXPECT(!has_extension(exts, "VK_KHR_shader_draw_parameters"),
               "shader draw parameters extension is not advertised");
    }
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                      exts.data()));
        struct ExtReq {
            const char* name;
            uint32_t version;
        };
        const ExtReq required[] = {
            {"VK_KHR_multiview", 1},
            {"VK_KHR_dedicated_allocation", 3},
            {"VK_KHR_device_group", 4},
            {"VK_KHR_maintenance1", 2},
            {"VK_KHR_maintenance2", 1},
            {"VK_KHR_maintenance3", 1},
            {"VK_KHR_bind_memory2", 1},
            {"VK_KHR_get_memory_requirements2", 1},
            {"VK_KHR_storage_buffer_storage_class", 1},
        };
        for (const ExtReq& e : required) {
            uint32_t ver = 0;
            EXPECT(has_extension(exts, e.name, &ver),
                   (std::string("device extension advertised: ") + e.name)
                       .c_str());
            EXPECT(ver == e.version,
                   (std::string("spec version for ") + e.name).c_str());
        }
    }
    // Device group enumeration (core and KHR alias), including incomplete
    // result handling and struct contents.
    {
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDeviceGroups(g_instance, &count, nullptr));
        EXPECT(count == 1, "exactly one physical device group");
        VkPhysicalDeviceGroupProperties group{};
        count = 1;
        VK_CHECK(vkEnumeratePhysicalDeviceGroups(g_instance, &count, &group));
        EXPECT(group.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES,
               "group properties sType populated");
        EXPECT(group.physicalDeviceCount == 1 &&
                   group.physicalDevices[0] == g_phys,
               "single-device group contains the physical device");
        EXPECT(group.subsetAllocation == VK_FALSE,
               "single-device group does not claim subset allocation");
        count = 0;
        VkPhysicalDeviceGroupProperties small{};
        small.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        EXPECT(vkEnumeratePhysicalDeviceGroups(g_instance, &count, &small) ==
                   VK_INCOMPLETE &&
                   count == 0 &&
                   small.sType == VK_STRUCTURE_TYPE_APPLICATION_INFO,
               "group enumeration reports VK_INCOMPLETE for count 0 without "
               "writing output");
        count = 1;
        VkPhysicalDeviceGroupProperties khr{};
        VK_CHECK(vkEnumeratePhysicalDeviceGroupsKHR(g_instance, &count, &khr));
        EXPECT(khr.physicalDeviceCount == 1 &&
                   khr.physicalDevices[0] == g_phys,
               "KHR group enumeration matches core");
        EXPECT(vkEnumeratePhysicalDeviceGroups(VK_NULL_HANDLE, &count,
                                               nullptr) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "null instance group enumeration rejected");
    }
    // Promoted core enumeration functions follow the same incomplete-count
    // contract: a zero capacity writes nothing and leaves the count 0.
    {
        uint32_t dev_count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &dev_count, nullptr));
        EXPECT(dev_count == 1, "one physical device enumerated");
        dev_count = 0;
        VkPhysicalDevice sentinel_phys =
            reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(1));
        EXPECT(vkEnumeratePhysicalDevices(g_instance, &dev_count,
                                           &sentinel_phys) == VK_INCOMPLETE &&
                   dev_count == 0 && sentinel_phys ==
                       reinterpret_cast<VkPhysicalDevice>(
                           static_cast<uintptr_t>(1)),
               "physical device enumeration count 0 writes nothing");

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qf_count, nullptr);
        EXPECT(qf_count == 1, "one queue family enumerated");
        qf_count = 0;
        VkQueueFamilyProperties qf{};
        qf.queueFlags = VK_QUEUE_GRAPHICS_BIT;
        vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qf_count, &qf);
        EXPECT(qf_count == 0 && qf.queueFlags == VK_QUEUE_GRAPHICS_BIT,
               "queue family enumeration count 0 writes nothing");
        qf_count = 0;
        VkQueueFamilyProperties2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        vkGetPhysicalDeviceQueueFamilyProperties2(g_phys, &qf_count, &qf2);
        EXPECT(qf_count == 0 &&
                   qf2.queueFamilyProperties.queueCount == 0,
               "queue family enumeration 2 count 0 writes nothing");
    }
    // vkGetPhysicalDeviceSparseImageFormatProperties2 (core + KHR alias):
    // non-sparse images report zero sparse format properties.
    {
        VkPhysicalDeviceSparseImageFormatInfo2 fi{};
        fi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2;
        fi.format = VK_FORMAT_R8G8B8A8_UNORM;
        fi.type = VK_IMAGE_TYPE_2D;
        fi.samples = VK_SAMPLE_COUNT_1_BIT;
        fi.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        fi.tiling = VK_IMAGE_TILING_OPTIMAL;
        uint32_t n = 4;
        vkGetPhysicalDeviceSparseImageFormatProperties2(g_phys, &fi, &n,
                                                        nullptr);
        EXPECT(n == 0, "sparse image format properties count is zero");
        n = 4;
        vkGetPhysicalDeviceSparseImageFormatProperties2KHR(g_phys, &fi, &n,
                                                           nullptr);
        EXPECT(n == 0, "KHR sparse image format properties count is zero");
    }
    // Core 1.1 aggregate properties and standalone maintenance3/point
    // clipping properties are truthful and consistent.
    {
        VkPhysicalDeviceVulkan11Properties v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        VkPhysicalDevicePointClippingProperties pc{};
        pc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES;
        VkPhysicalDeviceMaintenance3Properties m3{};
        m3.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        pc.pNext = &m3;
        v11.pNext = &pc;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &v11;
        vkGetPhysicalDeviceProperties2(g_phys, &p2);
        EXPECT(v11.maxPerSetDescriptors >= 1024 &&
                   v11.maxPerSetDescriptors == 1024,
               "Vulkan11 maxPerSetDescriptors is the maintenance3 minimum");
        EXPECT(v11.maxMemoryAllocationSize >= (1ull << 30),
               "Vulkan11 maxMemoryAllocationSize covers 1 GiB");
        EXPECT(m3.maxPerSetDescriptors == v11.maxPerSetDescriptors &&
                   m3.maxMemoryAllocationSize == v11.maxMemoryAllocationSize,
               "maintenance3 properties mirror Vulkan11 aggregate");
        EXPECT(v11.pointClippingBehavior ==
                   VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES &&
                   pc.pointClippingBehavior ==
                       VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
               "point clipping behavior is ALL_CLIP_PLANES and mirrors");
        EXPECT(v11.subgroupSize == 32 && v11.maxMultiviewViewCount == 8 &&
                   v11.protectedNoFault == VK_FALSE,
               "Vulkan11 aggregate fields remain truthful");
    }
    // vkGetDeviceQueue2 null device validation (queue checks below use the
    // live device).
    {
        VkDeviceQueueInfo2 qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue2(VK_NULL_HANDLE, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE, "null device yields null queue");
    }
    std::printf("core11 api contract PASS\n");
    return true;
}

VkResult create_probe_device(const VkDeviceGroupDeviceCreateInfo* group,
                             const char* const* exts, uint32_t ext_count,
                             VkDevice* out, bool with_features = false,
                             VkPhysicalDevice phys = VK_NULL_HANDLE) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures f{};
    f.largePoints = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ext_count;
    dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
    if (with_features) dci.pEnabledFeatures = &f;
    dci.pNext = group;
    return vkCreateDevice(phys ? phys : g_phys, &dci, nullptr, out);
}

bool test_device_group_contract(Ctx& c) {
    // VkDeviceGroupDeviceCreateInfo positive/negative variants.
    {
        VkDevice d = VK_NULL_HANDLE;
        VkPhysicalDevice list[1] = {g_phys};
        VkDeviceGroupDeviceCreateInfo g{};
        g.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO;
        g.physicalDeviceCount = 0;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d), VK_SUCCESS,
                      "group create info with zero devices accepted");
        if (d) vkDestroyDevice(d, nullptr);

        d = VK_NULL_HANDLE;
        g.physicalDeviceCount = 1;
        g.pPhysicalDevices = list;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d), VK_SUCCESS,
                      "group create info with the sole physical device");
        if (d) vkDestroyDevice(d, nullptr);

        d = VK_NULL_HANDLE;
        g.physicalDeviceCount = 1;
        g.pPhysicalDevices = nullptr;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "group create null device list rejected");
        EXPECT(d == VK_NULL_HANDLE, "rejected group create leaves no device");

        d = VK_NULL_HANDLE;
        VkPhysicalDevice two[2] = {g_phys, g_phys};
        g.physicalDeviceCount = 2;
        g.pPhysicalDevices = two;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "multi-device group create rejected loudly");
        EXPECT(d == VK_NULL_HANDLE,
               "multi-device group create leaves no device");

        d = VK_NULL_HANDLE;
        g.physicalDeviceCount = 2;
        g.pPhysicalDevices = nullptr;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "multi-device group create with null list rejected");
        EXPECT(d == VK_NULL_HANDLE,
               "rejected null multi-device group leaves no device");

        d = VK_NULL_HANDLE;
        VkPhysicalDevice wrong[1] = {VK_NULL_HANDLE};
        g.physicalDeviceCount = 1;
        g.pPhysicalDevices = wrong;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "foreign physical device in group rejected");
        EXPECT(d == VK_NULL_HANDLE, "foreign group leaves no device");
    }
    // vkGetDeviceQueue2 valid flags and all loud negatives.
    {
        VkDeviceQueueInfo2 qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == c.queue, "vkGetDeviceQueue2 returns the device queue");

        q = reinterpret_cast<VkQueue>(1);
        qi.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE,
               "vkGetDeviceQueue2 rejects protected flags");

        q = reinterpret_cast<VkQueue>(1);
        qi.flags = 0;
        qi.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE, "vkGetDeviceQueue2 rejects bad sType");

        q = reinterpret_cast<VkQueue>(1);
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
        qi.queueIndex = 1;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE,
               "vkGetDeviceQueue2 rejects out-of-range queue index");

        q = reinterpret_cast<VkQueue>(1);
        qi.queueIndex = 0;
        qi.queueFamilyIndex = 1;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE,
               "vkGetDeviceQueue2 rejects unknown queue family");

        q = reinterpret_cast<VkQueue>(1);
        qi.queueFamilyIndex = 0;
        VkMemoryAllocateFlagsInfo bad_next{};
        bad_next.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        qi.pNext = &bad_next;
        vkGetDeviceQueue2(c.device, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE,
               "vkGetDeviceQueue2 rejects unsupported pNext");
        qi.pNext = nullptr;
    }
    // Protected queue creation itself is rejected loudly.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(g_phys, &dci, nullptr, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "protected queue device create rejected");
        EXPECT(d == VK_NULL_HANDLE, "rejected protected queue leaves no device");
    }
    // Peer memory features on a one-device group: no peer exists; invalid
    // heap/device indices return zero.
    {
        VkPeerMemoryFeatureFlags flags = 0xFFFFFFFFu;
        vkGetDeviceGroupPeerMemoryFeatures(c.device, 0, 0, 0, &flags);
        EXPECT(flags == 0,
               "single-device group peer memory features are zero");
        flags = 0xFFFFFFFFu;
        vkGetDeviceGroupPeerMemoryFeaturesKHR(c.device, 0, 0, 1, &flags);
        EXPECT(flags == 0,
               "KHR peer memory features reject out-of-range remote index");
        flags = 0xFFFFFFFFu;
        vkGetDeviceGroupPeerMemoryFeatures(c.device, 1, 0, 0, &flags);
        EXPECT(flags == 0,
               "peer memory features reject out-of-range heap index");
    }
    // Command buffer begin device-group mask: valid 1 accepted, 0/2 and
    // unknown pNext rejected without beginning the command buffer.
    {
        VkDeviceGroupCommandBufferBeginInfo g{};
        g.sType =
            VK_STRUCTURE_TYPE_DEVICE_GROUP_COMMAND_BUFFER_BEGIN_INFO;
        g.deviceMask = 1;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.pNext = &g;
        VK_CHECK(vkResetCommandBuffer(c.cb, 0));
        EXPECT_RESULT(vkBeginCommandBuffer(c.cb, &bi), VK_SUCCESS,
                      "command buffer begin with device mask 1");
        VK_CHECK(vkEndCommandBuffer(c.cb));

        g.deviceMask = 0;
        EXPECT_RESULT(vkBeginCommandBuffer(c.cb, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "zero device mask rejected at begin");
        g.deviceMask = 2;
        EXPECT_RESULT(vkBeginCommandBuffer(c.cb, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "multi-device mask rejected at begin");
        g.deviceMask = 1;
        VkMemoryAllocateFlagsInfo bad_next{};
        bad_next.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        g.pNext = &bad_next;
        EXPECT_RESULT(vkBeginCommandBuffer(c.cb, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown begin pNext rejected");
        g.pNext = nullptr;
    }
    // vkCmdSetDeviceMask: 1 stores, 0/2 ignored.
    {
        c.begin();
        vkCmdSetDeviceMask(c.cb, 1);
        vkCmdSetDeviceMask(c.cb, 0);
        vkCmdSetDeviceMask(c.cb, 2);
        vkCmdSetDeviceMaskKHR(c.cb, 1);
        VK_CHECK(vkEndCommandBuffer(c.cb));
    }
    // vkTrimCommandPool and its KHR alias are accepted on a maintenance1+
    // device and reject non-zero trim flags loudly.
    vkTrimCommandPool(c.device, c.pool, 0);
    vkTrimCommandPoolKHR(c.device, c.pool, 0);
    vkTrimCommandPool(c.device, c.pool, 1);
    // VkDeviceGroupBindSparseInfo is validated before sparse binding is
    // rejected as unsupported.
    {
        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        VkDeviceGroupBindSparseInfo dg{};
        dg.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO;
        dg.resourceDeviceIndex = 0;
        dg.memoryDeviceIndex = 0;
        bsi.pNext = &dg;
        EXPECT_RESULT(vkQueueBindSparse(c.queue, 1, &bsi, VK_NULL_HANDLE),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "valid device group bind sparse reaches unsupported "
                      "rejection");
        dg.resourceDeviceIndex = 1;
        EXPECT_RESULT(vkQueueBindSparse(c.queue, 1, &bsi, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bind sparse resource device index 1 rejected");
        dg.resourceDeviceIndex = 0;
        dg.memoryDeviceIndex = 1;
        EXPECT_RESULT(vkQueueBindSparse(c.queue, 1, &bsi, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bind sparse memory device index 1 rejected");
        dg.memoryDeviceIndex = 0;
        VkMemoryAllocateFlagsInfo wrong{};
        wrong.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        bsi.pNext = &wrong;
        EXPECT_RESULT(vkQueueBindSparse(c.queue, 1, &bsi, VK_NULL_HANDLE),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported bind sparse pNext rejected");
        bsi.pNext = &dg;
        dg.pNext = &dg;
        EXPECT_RESULT(vkQueueBindSparse(c.queue, 1, &bsi, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "cyclic bind sparse pNext rejected");
        dg.pNext = nullptr;
    }
    // Core Vulkan 1.1 VK_IMAGE_CREATE_ALIAS_BIT is accepted for aliased
    // image bindings (the flat UMA address space aliases naturally).  The
    // sole supported logical device group has physicalDeviceCount == 1, so
    // VUID-VkImageCreateInfo-physicalDeviceCount-01421 forbids the
    // split-instance flag on create and the format-property query does not
    // advertise it.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = VK_IMAGE_CREATE_ALIAS_BIT;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {4, 4, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(c.device, &ii, nullptr, &img),
                      VK_SUCCESS, "ALIAS_BIT image accepted");
        if (img) vkDestroyImage(c.device, img, nullptr);

        ii.flags = VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
        VkImageFormatProperties ifp{};
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                g_phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, ii.flags, &ifp),
            VK_ERROR_FORMAT_NOT_SUPPORTED,
            "SPLIT_INSTANCE_BIND_REGIONS format property query not "
            "advertised");
        img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(c.device, &ii, nullptr, &img),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "SPLIT_INSTANCE_BIND_REGIONS_BIT image rejected for "
                      "single-device logical group (VUID-01421)");
        EXPECT(img == VK_NULL_HANDLE,
               "rejected split-region image leaves null");
    }
    std::printf("core11 device group contract/negative PASS\n");
    return true;
}

bool test_submit_and_bind_contract(Ctx& c) {
    // VkDeviceGroupSubmitInfo validated and executed through a real submit.
    Target t = c.make_target();
    VkPipelineLayout layout = c.layout;
    PipeSpec spec;
    VkPipeline pipe = make_pipeline(c.device, layout, t.rp, spec);
    Buffer vb = c.upload_buffer(
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        std::vector<Vertex>{V(-0.75f, -0.75f, 1, 0, 0),
                            V(0.25f, -0.75f, 1, 0, 0),
                            V(-0.75f, 0.3125f, 1, 0, 0)}.data(),
        3 * sizeof(Vertex));

    auto submit_group = [&](const VkDeviceGroupSubmitInfo& dg,
                            VkFence fence) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        si.pWaitDstStageMask = nullptr;
        si.pNext = &dg;
        return vkQueueSubmit(c.queue, 1, &si, fence);
    };

    c.begin();
    VkClearValue cv{};
    cv.color.float32[0] = 0.0f;
    cv.color.float32[1] = 0.0f;
    cv.color.float32[2] = 0.0f;
    cv.color.float32[3] = 1.0f;
    c.begin_pass(t, cv);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.readback(t);
    VK_CHECK(vkEndCommandBuffer(c.cb));

    uint32_t mask = 1;
    VkDeviceGroupSubmitInfo dg{};
    dg.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO;
    dg.commandBufferCount = 1;
    dg.pCommandBufferDeviceMasks = &mask;
    VK_CHECK(vkResetFences(c.device, 1, &c.fence));
    EXPECT_RESULT(submit_group(dg, c.fence), VK_SUCCESS,
                  "device-group submit with mask 1 succeeds");
    VK_CHECK(vkWaitForFences(c.device, 1, &c.fence, VK_TRUE, UINT64_MAX));
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    EXPECT(pixel_is(px, 1, 1, 255, 0, 0, 255) &&
               pixel_is(px, 1, 6, 0, 0, 0, 255),
           "device-group submit executed the draw");

    // Negatives: method is void-return rejection at record/submit; a fresh
    // empty command buffer avoids mutating the already-consumed one.
    {
        c.begin();
        VK_CHECK(vkEndCommandBuffer(c.cb));
        uint32_t bad_mask = 2;
        VkDeviceGroupSubmitInfo bad = dg;
        bad.pCommandBufferDeviceMasks = &bad_mask;
        EXPECT_RESULT(submit_group(bad, VK_NULL_HANDLE), 
                      VK_ERROR_INITIALIZATION_FAILED,
                      "submit mask 2 rejected");
        bad_mask = 0;
        EXPECT_RESULT(submit_group(bad, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "submit mask 0 rejected");
        bad_mask = 1;
        bad.commandBufferCount = 2;
        EXPECT_RESULT(submit_group(bad, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "submit group count mismatch rejected");
        bad.commandBufferCount = 1;
        bad.pCommandBufferDeviceMasks = nullptr;
        EXPECT_RESULT(submit_group(bad, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "submit null mask array rejected");
        uint32_t bad_index = 1;
        bad.pCommandBufferDeviceMasks = &mask;
        bad.signalSemaphoreCount = 1;
        bad.pSignalSemaphoreDeviceIndices = &bad_index;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        si.signalSemaphoreCount = 1;
        VkSemaphore sem = VK_NULL_HANDLE;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHECK(vkCreateSemaphore(c.device, &sci, nullptr, &sem));
        si.pSignalSemaphores = &sem;
        si.pNext = &bad;
        EXPECT_RESULT(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "signal semaphore device index 1 rejected");
        vkDestroySemaphore(c.device, sem, nullptr);

        VkMemoryAllocateFlagsInfo unknown{};
        unknown.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        dg.commandBufferCount = 1;
        dg.pCommandBufferDeviceMasks = &mask;
        dg.signalSemaphoreCount = 0;
        dg.pSignalSemaphoreDeviceIndices = nullptr;
        VkSubmitInfo si2{};
        si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si2.commandBufferCount = 1;
        si2.pCommandBuffers = &c.cb;
        si2.pNext = &unknown;
        EXPECT_RESULT(vkQueueSubmit(c.queue, 1, &si2, VK_NULL_HANDLE),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown submit pNext rejected");
    }

    // Memory allocation flags and dedicated allocation validation.
    {
        VkMemoryRequirements breq{};
        vkGetBufferMemoryRequirements(c.device, vb.buffer, &breq);
        VkMemoryAllocateFlagsInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT;
        fi.deviceMask = 1;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = breq.size;
        ai.memoryTypeIndex =
            find_mem(breq.memoryTypeBits, 0);
        ai.pNext = &fi;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_SUCCESS,
                      "memory allocate device mask 1 accepted");
        if (mem) vkFreeMemory(c.device, mem, nullptr);
        mem = VK_NULL_HANDLE;
        fi.deviceMask = 2;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "memory allocate device mask 2 rejected");
        EXPECT(mem == VK_NULL_HANDLE, "rejected memory allocate leaves null");
        fi.deviceMask = 0;
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "memory allocate device mask 0 rejected");
        EXPECT(mem == VK_NULL_HANDLE, "rejected zero mask leaves null");
        fi.deviceMask = 2;
        fi.flags = 0;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_SUCCESS,
                      "deviceMask is ignored when DEVICE_MASK_BIT is clear");
        if (mem) vkFreeMemory(c.device, mem, nullptr);
        mem = VK_NULL_HANDLE;
        fi.deviceMask = 1;
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported memory allocate flag rejected");

        // Allocation sizes above the reported 1 GiB maxMemoryAllocationSize
        // reject as OOM without touching memory; the flat UMA heap is 256 MiB
        // so an in-limit but above-heap request also fails OOM.
        ai.pNext = nullptr;
        ai.allocationSize = (1ull << 30) + 4096;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "allocation above maxMemoryAllocationSize rejected");
        EXPECT(mem == VK_NULL_HANDLE,
               "rejected oversized allocation leaves null");
        ai.allocationSize = (1ull << 29);
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "allocation above the 256 MiB heap rejected as OOM");
        EXPECT(mem == VK_NULL_HANDLE,
               "rejected heap-exhausting allocation leaves null");
    }

    // Bind memory 2 / get memory requirements 2 / KHR aliases and device
    // group pNext.
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 64;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(c.device, &bci, nullptr, &buf));
        VkMemoryDedicatedRequirements ded{};
        ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkBufferMemoryRequirementsInfo2 bri{};
        bri.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
        bri.buffer = buf;
        VkMemoryRequirements2 req2{};
        req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        req2.pNext = &ded;
        vkGetBufferMemoryRequirements2(c.device, &bri, &req2);
        EXPECT(ded.prefersDedicatedAllocation == VK_FALSE &&
                   ded.requiresDedicatedAllocation == VK_FALSE,
               "dedicated requirements reported false for UMA buffer");
        VkMemoryRequirements2 req2k{};
        req2k.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        vkGetBufferMemoryRequirements2KHR(c.device, &bri, &req2k);
        EXPECT(req2k.memoryRequirements.size == req2.memoryRequirements.size,
               "KHR buffer memory requirements matches core");

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req2.memoryRequirements.size;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &mem));
        uint32_t idx = 0;
        VkBindBufferMemoryDeviceGroupInfo bg{};
        bg.sType =
            VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO;
        bg.deviceIndexCount = 1;
        bg.pDeviceIndices = &idx;
        VkBindBufferMemoryInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi.pNext = &bg;
        bi.buffer = buf;
        bi.memory = mem;
        bi.memoryOffset = 0;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi), VK_SUCCESS,
                      "vkBindBufferMemory2 with device group index 0");

        // Dedicated allocation matching buffer size accepted; mismatched
        // size rejected.
        VkMemoryDedicatedAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.buffer = buf;
        ai.pNext = &dai;
        VkDeviceMemory dmem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &dmem),
                      VK_SUCCESS, "matching dedicated allocation accepted");
        if (dmem) vkFreeMemory(c.device, dmem, nullptr);
        dmem = VK_NULL_HANDLE;
        ai.allocationSize = 32;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &dmem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "mismatched dedicated allocation rejected");
        EXPECT(dmem == VK_NULL_HANDLE, "rejected dedicated alloc leaves null");
        ai.pNext = nullptr;
        ai.allocationSize = req2.memoryRequirements.size;

        // Negative bind buffer variations on fresh unbound buffers.
        auto fresh_buffer = [&](VkBuffer* out_buf) {
            VK_CHECK(vkCreateBuffer(c.device, &bci, nullptr, out_buf));
        };
        VkBuffer b2 = VK_NULL_HANDLE;
        fresh_buffer(&b2);
        uint32_t idx1 = 1;
        bg.pDeviceIndices = &idx1;
        bi.buffer = b2;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bind buffer device index 1 rejected");
        idx = 0;
        bg.pDeviceIndices = &idx;
        uint32_t idx_two[2] = {0, 0};
        bg.deviceIndexCount = 2;
        bg.pDeviceIndices = idx_two;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "multi-device bind buffer index count rejected");
        bg.deviceIndexCount = 1;
        bg.pDeviceIndices = nullptr;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null bind buffer device indices rejected");
        bg.deviceIndexCount = 0;
        bg.pDeviceIndices = nullptr;
        VkBuffer b4 = VK_NULL_HANDLE;
        fresh_buffer(&b4);
        bi.buffer = b4;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi), VK_SUCCESS,
                      "bind buffer deviceIndexCount 0 defaults to device 0");
        vkDestroyBuffer(c.device, b4, nullptr);
        VkMemoryAllocateFlagsInfo wrong_pnext{};
        wrong_pnext.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        bi.pNext = &wrong_pnext;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported bind buffer pNext rejected");
        bi.pNext = nullptr;
        VkBindBufferMemoryInfo dup[2] = {bi, bi};
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 2, dup),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate buffer in bind buffer 2 rejected");
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 0, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "zero bind buffer info count rejected");
        VkBuffer b3 = VK_NULL_HANDLE;
        fresh_buffer(&b3);
        VkMemoryAllocateInfo ai3 = ai;
        ai3.allocationSize = req2.memoryRequirements.size;
        VkDeviceMemory m3 = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(c.device, &ai3, nullptr, &m3));
        VkBindBufferMemoryInfo bi3{};
        bi3.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi3.buffer = b3;
        bi3.memory = m3;
        EXPECT_RESULT(vkBindBufferMemory2KHR(c.device, 1, &bi3), VK_SUCCESS,
                      "KHR bind buffer memory 2 alias");
        // VK_KHR_maintenance6 per-bind status on the shared bind path.
        VkBuffer bstat = VK_NULL_HANDLE;
        fresh_buffer(&bstat);
        VkMemoryAllocateInfo sai = ai;
        sai.allocationSize = req2.memoryRequirements.size;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(c.device, &sai, nullptr, &smem));
        VkResult sres = VK_ERROR_UNKNOWN;
        VkBindMemoryStatusKHR bst{};
        bst.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        bst.pResult = &sres;
        VkBindBufferMemoryInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        sbi.pNext = &bst;
        sbi.buffer = bstat;
        sbi.memory = smem;
        sbi.memoryOffset = 0;
        EXPECT_RESULT(vkBindBufferMemory2(c.device, 1, &sbi), VK_SUCCESS,
                      "maintenance6 bind buffer memory status succeeds");
        EXPECT(sres == VK_SUCCESS,
               "maintenance6 bind buffer memory pResult reports success");
        vkDestroyBuffer(c.device, bstat, nullptr);
        vkFreeMemory(c.device, smem, nullptr);
        vkDestroyBuffer(c.device, b3, nullptr);
        vkFreeMemory(c.device, m3, nullptr);
        vkDestroyBuffer(c.device, b2, nullptr);
        vkDestroyBuffer(c.device, buf, nullptr);
        vkFreeMemory(c.device, mem, nullptr);
    }

    // Image memory requirements 2 + bind image memory 2 device-group pNext.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {4, 4, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &img));
        VkImageMemoryRequirementsInfo2 iri{};
        iri.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
        iri.image = img;
        VkMemoryDedicatedRequirements ded{};
        ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkMemoryRequirements2 req2{};
        req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        req2.pNext = &ded;
        vkGetImageMemoryRequirements2(c.device, &iri, &req2);
        EXPECT(ded.prefersDedicatedAllocation == VK_FALSE &&
                   ded.requiresDedicatedAllocation == VK_FALSE,
               "dedicated requirements reported false for UMA image");
        VkMemoryRequirements2 req2k{};
        req2k.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        vkGetImageMemoryRequirements2KHR(c.device, &iri, &req2k);
        EXPECT(req2k.memoryRequirements.size == req2.memoryRequirements.size,
               "KHR image memory requirements matches core");
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req2.memoryRequirements.size;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &mem));
        uint32_t idx = 0;
        VkBindImageMemoryDeviceGroupInfo ig{};
        ig.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO;
        ig.deviceIndexCount = 1;
        ig.pDeviceIndices = &idx;
        VkBindImageMemoryInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO;
        bi.pNext = &ig;
        bi.image = img;
        bi.memory = mem;
        bi.memoryOffset = 0;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi), VK_SUCCESS,
                      "vkBindImageMemory2 with device group index 0");
        VkImage img2 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &img2));
        VkBindImageMemoryInfo bi2 = bi;
        bi2.image = img2;
        VkImage img3 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &img3));
        VkBindImageMemoryInfo bi3 = bi;
        bi3.image = img3;
        VkMemoryAllocateInfo ai3 = ai;
        VkDeviceMemory m3 = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(c.device, &ai3, nullptr, &m3));
        VkBindImageMemoryInfo bi3k = bi3;
        bi3k.memory = m3;
        bi3k.pNext = nullptr;
        EXPECT_RESULT(vkBindImageMemory2KHR(c.device, 1, &bi3k), VK_SUCCESS,
                      "KHR bind image memory 2 alias");
        VkImageSparseMemoryRequirementsInfo2 smri{};
        smri.sType = VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2;
        smri.image = img;
        uint32_t sparse_count = 3;
        vkGetImageSparseMemoryRequirements2(c.device, &smri, &sparse_count,
                                            nullptr);
        EXPECT(sparse_count == 0,
               "core image sparse memory requirements count is zero");
        sparse_count = 3;
        vkGetImageSparseMemoryRequirements2KHR(c.device, &smri,
                                               &sparse_count, nullptr);
        EXPECT(sparse_count == 0,
               "KHR image sparse memory requirements count is zero");

        uint32_t idx1 = 1;
        bi.pNext = &ig;
        ig.deviceIndexCount = 1;
        ig.pDeviceIndices = &idx1;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi2),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bind image device index 1 rejected");
        ig.pDeviceIndices = &idx;
        ig.deviceIndexCount = 2;
        uint32_t idx_two[2] = {0, 0};
        ig.pDeviceIndices = idx_two;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi2),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "multi-device bind image index count rejected");

        // Split-instance bind regions cannot be exercised validly on the
        // single-physical-device group because VUID-01421 forbids the image
        // create flag; any non-zero split region rejects loudly.
        VkRect2D region{{0, 0}, {4, 4}};
        ig.deviceIndexCount = 0;
        ig.splitInstanceBindRegionCount = 1;
        ig.pSplitInstanceBindRegions = &region;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi2),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "split instance bind region rejected for the "
                      "single-device group");
        VkRect2D regions[2] = {region, region};
        ig.splitInstanceBindRegionCount = 2;
        ig.pSplitInstanceBindRegions = regions;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi2),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "multi-device split bind regions rejected for the "
                      "single-device group");
        ig.splitInstanceBindRegionCount = 0;
        ig.pSplitInstanceBindRegions = nullptr;
        VkBindImageMemoryInfo dup[2] = {bi2, bi2};
        EXPECT_RESULT(vkBindImageMemory2(c.device, 2, dup),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate image in bind image 2 rejected");

        // Before distribution: VkBindImageMemorySwapchainInfoKHR and
        // VkImageSwapchainCreateInfoKHR reject loudly without WSI.
        VkImage img_unbound = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &img_unbound));
        VkBindImageMemorySwapchainInfoKHR sw_bind{};
        sw_bind.sType =
            VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR;
        sw_bind.swapchain = VK_NULL_HANDLE;
        sw_bind.imageIndex = 0;
        VkBindImageMemoryInfo bi_sw{};
        bi_sw.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO;
        bi_sw.pNext = &sw_bind;
        bi_sw.image = img_unbound;
        bi_sw.memory = VK_NULL_HANDLE;
        EXPECT_RESULT(vkBindImageMemory2(c.device, 1, &bi_sw),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "VkBindImageMemorySwapchainInfoKHR rejected loudly "
                      "without WSI");
        VkImageSwapchainCreateInfoKHR sw_create{};
        sw_create.sType = VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR;
        sw_create.swapchain = VK_NULL_HANDLE;
        VkImageCreateInfo sw_ii = ii;
        sw_ii.pNext = &sw_create;
        VkImage img_sw = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(c.device, &sw_ii, nullptr, &img_sw),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "VkImageSwapchainCreateInfoKHR rejected loudly without "
                      "WSI");
        EXPECT(img_sw == VK_NULL_HANDLE,
               "rejected swapchain image leaves null");

        vkDestroyImage(c.device, img_unbound, nullptr);
        ig.splitInstanceBindRegionCount = 0;
        ig.pSplitInstanceBindRegions = nullptr;
        ig.deviceIndexCount = 0;
        vkDestroyImage(c.device, img3, nullptr);
        vkFreeMemory(c.device, m3, nullptr);
        vkDestroyImage(c.device, img2, nullptr);
        vkDestroyImage(c.device, img, nullptr);
        vkFreeMemory(c.device, mem, nullptr);
    }

    c.destroy_buffer(vb);
    vkDestroyPipeline(c.device, pipe, nullptr);
    c.destroy_target(t);
    std::printf("core11 bind/memory/submit contract PASS\n");
    return true;
}

bool test_descriptor_support_contract(Ctx& c) {
    // Maintenance3 maxPerSetDescriptors is enforced and reported by
    // vkGetDescriptorSetLayoutSupport (core + KHR alias).
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings(32);
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 32;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<uint32_t>(bindings.size());
        ci.pBindings = bindings.data();
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE,
               "1024-descriptor layout is supported");
        VkDescriptorSetLayoutSupport supk{};
        supk.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupportKHR(c.device, &ci, &supk);
        EXPECT(supk.supported == VK_TRUE,
               "KHR descriptor support query agrees");
        VkDescriptorSetLayout sl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(c.device, &ci, nullptr, &sl));
        vkDestroyDescriptorSetLayout(c.device, sl, nullptr);

        bindings.push_back(bindings.back());
        bindings.back().binding = 32;
        ci.bindingCount = static_cast<uint32_t>(bindings.size());
        ci.pBindings = bindings.data();
        sup.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "more than maxPerSetDescriptors reported unsupported");
        sl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(c.device, &ci, nullptr,
                                                  &sl),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "layout over maxPerSetDescriptors rejected");

        // Variable descriptor count output and bad support query shapes.
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = 0;
        vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vb.descriptorCount = 4;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorBindingFlags flags =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf{};
        bf.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bf.bindingCount = 1;
        bf.pBindingFlags = &flags;
        VkDescriptorSetLayoutCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        vci.pNext = &bf;
        vci.bindingCount = 1;
        vci.pBindings = &vb;
        VkDescriptorSetVariableDescriptorCountLayoutSupport vsup{};
        vsup.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
        vsup.maxVariableDescriptorCount = 999;
        VkDescriptorSetLayoutSupport vsup_wrap{};
        vsup_wrap.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vsup_wrap.pNext = &vsup;
        vkGetDescriptorSetLayoutSupport(c.device, &vci, &vsup_wrap);
        EXPECT(vsup_wrap.supported == VK_TRUE &&
                   vsup.maxVariableDescriptorCount == 4,
               "variable count support reports 4");

        VkDescriptorSetLayoutSupport bad = sup;
        bad.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        bad.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &bad);
        EXPECT(bad.supported == VK_FALSE, "bad support sType rejected");
        VkDescriptorSetLayoutSupport bad_chain{};
        bad_chain.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bad_pnext{};
        bad_pnext.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bad_chain.pNext = &bad_pnext;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &bad_chain);
        EXPECT(bad_chain.supported == VK_FALSE,
               "unsupported support pNext rejected");
    }
    std::printf("core11 descriptor support contract PASS\n");
    return true;
}

bool test_viewport_and_render(Ctx& c) {
    // Seed a target and build a full pipeline layout/render pass.
    Target t = c.make_target();
    Target t_face = c.make_target();
    Target t_point = c.make_target();
    Target t_group = c.make_target(true, true);

    const float x0 = -1.0f;
    const float x1 = 0.875f;
    const float y0 = -1.0f;
    const float y1 = 0.875f;
    std::vector<Vertex> tri = {
        V(x0, y0, 1, 0, 0), V(x1, y0, 1, 0, 0), V(x0, y1, 1, 0, 0)};
    Buffer vb = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                tri.data(), tri.size() * sizeof(Vertex));

    PipeSpec dyn;
    dyn.dynamic_viewport = true;
    VkPipeline p_dyn = make_pipeline(c.device, c.layout, t.rp, dyn);
    PipeSpec face = dyn;
    face.fs = "frontfacing.frag.spv";
    VkPipeline p_face = make_pipeline(c.device, c.layout, t_face.rp, face);

    auto draw_dyn_tri = [&](Target& target, VkPipeline pipe,
                            const VkViewport& vp, const char* dump,
                            uint8_t clear_r = 0, uint8_t clear_g = 0,
                            uint8_t clear_b = 0,
                            const VkDeviceGroupRenderPassBeginInfo* group =
                                nullptr) {
        c.begin();
        VkClearValue cv{};
        cv.color.float32[0] = clear_r / 255.0f;
        cv.color.float32[1] = clear_g / 255.0f;
        cv.color.float32[2] = clear_b / 255.0f;
        cv.color.float32[3] = 1.0f;
        c.begin_pass(target, cv, group);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdSetViewport(c.cb, 0, 1, &vp);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.readback(target);
        std::vector<uint8_t> px = c.run_and_read(target);
        if (dump) write_dump(dump, px);
        return px;
    };

    // Static negative viewport height pipeline creation is accepted (host +
    // runtime path), and writing a negative viewport via the dynamic setter
    // works.
    PipeSpec static_neg = dyn;
    static_neg.dynamic_viewport = false;
    static_neg.vp = {0.0f, static_cast<float>(kH),
                     static_cast<float>(kW), -static_cast<float>(kH), 0.0f,
                     1.0f};
    VkPipeline p_static_neg =
        make_pipeline(c.device, c.layout, t.rp, static_neg);
    vkDestroyPipeline(c.device, p_static_neg, nullptr);

    VkViewport vp_pos{0.0f, 0.0f, static_cast<float>(kW),
                      static_cast<float>(kH), 0.0f, 1.0f};
    VkViewport vp_neg{0.0f, static_cast<float>(kH),
                      static_cast<float>(kW), -static_cast<float>(kH),
                      0.0f, 1.0f};
    VkViewport vp_zero{0.0f, 0.0f, static_cast<float>(kW), 0.0f, 0.0f,
                       1.0f};
    auto px_pos = draw_dyn_tri(t, p_dyn, vp_pos, "neg_pos.bin");
    auto px_neg = draw_dyn_tri(t, p_dyn, vp_neg, "neg_neg.bin");
    auto px_zero = draw_dyn_tri(t, p_dyn, vp_zero, "neg_zero.bin");
    EXPECT(pixel_is(px_pos, 1, 1, 255, 0, 0, 255) &&
               pixel_is(px_pos, 1, 6, 0, 0, 0, 255),
           "positive viewport draws upper triangle");
    EXPECT(pixel_is(px_neg, 1, 1, 0, 0, 0, 255) &&
               pixel_is(px_neg, 1, 6, 255, 0, 0, 255),
           "negative viewport height flips Y");
    for (size_t i = 0; i < px_zero.size(); ++i) {
        if ((i % 4) == 0 || (i % 4) == 1 || (i % 4) == 2) {
            EXPECT(px_zero[i] == 0, "zero-height viewport produces no pixels");
        }
    }

    // Winding flips with negative viewport height (gl_FrontFacing changes).
    VkViewport vp_pos0{0, 0, static_cast<float>(kW),
                       static_cast<float>(kH), 0, 1};
    auto face_pos = draw_dyn_tri(t_face, p_face, vp_pos0,
                                 "facing_pos.bin");
    auto face_neg = draw_dyn_tri(t_face, p_face, vp_neg,
                                 "facing_neg.bin");
    auto is_lit = [](const std::vector<uint8_t>& px, uint32_t x, uint32_t y) {
        if (px.size() != kImageBytes) return false;
        const uint8_t* p =
            px.data() + (static_cast<size_t>(y) * kW + x) * 4;
        return p[0] != 0 || p[1] != 0 || p[2] != 0;
    };
    auto pixel_rgb = [](const std::vector<uint8_t>& px, uint32_t x,
                        uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        return pixel_is(px, x, y, r, g, b, 255);
    };
    EXPECT(is_lit(face_pos, 1, 1) && !is_lit(face_neg, 1, 1) &&
               !is_lit(face_pos, 1, 6) && is_lit(face_neg, 1, 6),
           "negative viewport height flips triangle coverage");
    const bool pos_red = pixel_rgb(face_pos, 1, 1, 255, 0, 0);
    const bool pos_blue = pixel_rgb(face_pos, 1, 1, 0, 0, 255);
    const bool neg_red = pixel_rgb(face_neg, 1, 6, 255, 0, 0);
    const bool neg_blue = pixel_rgb(face_neg, 1, 6, 0, 0, 255);
    EXPECT((pos_red || pos_blue) && (neg_red || neg_blue) &&
               pos_red != neg_red,
           "negative viewport height reverses front-facing classification");

    // maintenance2 point clipping ALL_CLIP_PLANES: inside point renders,
    // outside-x and outside-y points are clipped despite a large point size.
    {
        PipeSpec ps;
        ps.vs = "core_pointsize.vert.spv";
        ps.fs = "core_rast.frag.spv";
        ps.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        ps.stride = sizeof(PointVertex);
        ps.attrs = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32_SFLOAT, 16},
        };
        VkPipeline p_point = make_pipeline(c.device, c.layout, t_point.rp, ps);
        PointVertex pts[3] = {
            {{0.0f, 0.0f, 0.5f, 1.0f}, 4.0f},
            {{1.25f, 0.0f, 0.5f, 1.0f}, 4.0f},
            {{0.0f, 1.25f, 0.5f, 1.0f}, 4.0f},
        };
        Buffer vp = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, pts,
                                    sizeof pts);
        c.begin();
        VkClearValue cv{};
        cv.color.float32[0] = 0.0f;
        cv.color.float32[1] = 0.0f;
        cv.color.float32[2] = 0.0f;
        cv.color.float32[3] = 1.0f;
        c.begin_pass(t_point, cv);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_point);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vp.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.readback(t_point);
        auto px = c.run_and_read(t_point);
        write_dump("point_clip.bin", px);
        EXPECT(pixel_is(px, 3, 3, 255, 0, 0, 255) &&
                   pixel_is(px, 4, 4, 255, 0, 0, 255),
               "in-clip point renders");
        EXPECT(pixel_is(px, 7, 4, 0, 0, 0, 255) &&
                   pixel_is(px, 4, 7, 0, 0, 0, 255),
               "outside-x and outside-y points are clipped by all planes");
        c.destroy_buffer(vp);
        vkDestroyPipeline(c.device, p_point, nullptr);
    }

    // Device-group render pass begin with a single-device device render area
    // clips clear and draw to 4x4 while preserving outside bytes.
    {
        VkDeviceGroupRenderPassBeginInfo g{};
        g.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO;
        g.deviceMask = 1;
        g.deviceRenderAreaCount = 1;
        VkRect2D area{{0, 0}, {4, 4}};
        g.pDeviceRenderAreas = &area;
        PipeSpec gs;
        VkPipeline p_group = make_pipeline(c.device, c.layout, t_group.rp, gs);
        c.begin();
        VkClearValue cv{};
        cv.color.float32[0] = 1.0f;
        cv.color.float32[1] = 0.0f;
        cv.color.float32[2] = 0.0f;
        cv.color.float32[3] = 1.0f;
        c.begin_pass(t_group, cv, &g);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_group);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.readback(t_group);
        auto px = c.run_and_read(t_group);
        write_dump("group_area.bin", px);
        EXPECT(pixel_is(px, 1, 1, 255, 0, 0, 255) &&
                   pixel_is(px, 5, 1, 0, 0, 255, 255) &&
                   pixel_is(px, 1, 5, 0, 0, 255, 255) &&
                   pixel_is(px, 6, 6, 0, 0, 255, 255),
               "device render area clips rendering and preserves outside");
        // When deviceRenderAreaCount is non-zero the outer renderArea is
        // ignored, even if it is zero-sized and outside the framebuffer.
        c.begin();
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = t_group.rp;
        bi.framebuffer = t_group.fb;
        bi.renderArea = {{100, 100}, {0, 0}};
        bi.clearValueCount = 1;
        bi.pClearValues = &cv;
        bi.pNext = &g;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_group);
        off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.readback(t_group);
        auto px_outer = c.run_and_read(t_group);
        write_dump("group_area_ignore_outer.bin", px_outer);
        EXPECT(px_outer == px,
               "device render area supersedes the outer renderArea");
        // Negative device group render pass info shapes (record-time reject).
        VkDeviceGroupRenderPassBeginInfo bad = g;
        bad.deviceMask = 2;
        c.begin();
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        // If begin was rejected, end would also reject; end the empty buffer.
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        bad = g;
        bad.deviceMask = 1;
        bad.deviceRenderAreaCount = 2;
        c.begin();
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        bad = g;
        bad.deviceMask = 1;
        bad.deviceRenderAreaCount = 1;
        bad.pDeviceRenderAreas = nullptr;
        c.begin();
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkRect2D zero_area{{0, 0}, {0, 4}};
        bad = g;
        bad.pDeviceRenderAreas = &zero_area;
        c.begin();
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkRect2D oob_area{{6, 0}, {4, 4}};
        bad = g;
        bad.pDeviceRenderAreas = &oob_area;
        c.begin();
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        // With deviceRenderAreaCount == 0 the outer renderArea is validated.
        bad = g;
        bad.deviceRenderAreaCount = 0;
        bad.pDeviceRenderAreas = nullptr;
        c.begin();
        bi.renderArea = {{-1, 0}, {kW, kH}};
        bi.pNext = &bad;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        vkDestroyPipeline(c.device, p_group, nullptr);
    }

    // vkCmdDispatchBase: base 0 and non-zero base offsets execute both host
    // and RTL paths; non-zero base requires VK_PIPELINE_CREATE_DISPATCH_BASE.
    {
        const uint32_t words = 64;
        const uint32_t builtin_words = 6400;
        Buffer out = c.make_buffer(words * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        Buffer out_builtins =
            c.make_buffer(builtin_words * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 1;
        sli.pBindings = &b;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(c.device, &sli, nullptr, &dsl));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &pl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 2;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(c.device, &dpi, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
        VkDescriptorBufferInfo dbi{out.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(c.device, 1, &w, 0, nullptr);
        VkDescriptorSet set_builtins = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set_builtins));
        VkDescriptorBufferInfo dbi_builtins{out_builtins.buffer, 0,
                                            VK_WHOLE_SIZE};
        VkWriteDescriptorSet w_builtins = w;
        w_builtins.dstSet = set_builtins;
        w_builtins.pBufferInfo = &dbi_builtins;
        vkUpdateDescriptorSets(c.device, 1, &w_builtins, 0, nullptr);

        auto make_compute_pipeline = [&](const char* shader,
                                         VkPipelineCreateFlags flags,
                                         VkPipeline* out_pipe) {
            VkShaderModule cs = make_module(c.device, shader);
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.flags = flags;
            cpi.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = cs;
            cpi.stage.pName = "main";
            cpi.layout = pl;
            VkResult r = vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1,
                                                  &cpi, nullptr, out_pipe);
            vkDestroyShaderModule(c.device, cs, nullptr);
            return r;
        };

        VkPipeline cp = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute_pipeline(
                          "dispatch3d.spv",
                          VK_PIPELINE_CREATE_DISPATCH_BASE_BIT, &cp),
                      VK_SUCCESS,
                      "compute pipeline accepts DISPATCH_BASE flag");
        VkPipeline cp_base = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute_pipeline(
                          "core_dispatch_base.spv",
                          VK_PIPELINE_CREATE_DISPATCH_BASE_BIT, &cp_base),
                      VK_SUCCESS,
                      "dispatch-base shader compiled with DISPATCH_BASE");
        VkPipeline cp_plain = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute_pipeline("core_dispatch_base.spv", 0,
                                            &cp_plain),
                      VK_SUCCESS,
                      "dispatch-base shader compiled without DISPATCH_BASE");
        VkPipeline cp_devidx = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute_pipeline("core_device_index.spv", 0,
                                            &cp_devidx),
                      VK_SUCCESS,
                      "gl_DeviceIndex compute pipeline created");
        VkPipeline cp_builtins = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute_pipeline(
                          "core_dispatch_base_builtins.spv",
                          VK_PIPELINE_CREATE_DISPATCH_BASE_BIT, &cp_builtins),
                      VK_SUCCESS,
                      "dispatch-base multi-builtin compute pipeline created");

        auto fill = [&](uint32_t v) {
            for (uint32_t i = 0; i < words; ++i)
                static_cast<uint32_t*>(out.mapped)[i] = v;
        };
        auto record_dispatch_base =
            [&](VkPipeline pipe, uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t gx, uint32_t gy, uint32_t gz, bool khr_alias) {
                c.begin();
                vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pl, 0, 1, &set, 0, nullptr);
                if (khr_alias)
                    vkCmdDispatchBaseKHR(c.cb, bx, by, bz, gx, gy, gz);
                else
                    vkCmdDispatchBase(c.cb, bx, by, bz, gx, gy, gz);
                VK_CHECK(vkEndCommandBuffer(c.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &c.cb;
                VK_CHECK(vkResetFences(c.device, 1, &c.fence));
                VK_CHECK(vkQueueSubmit(c.queue, 1, &si, c.fence));
                VK_CHECK(vkWaitForFences(c.device, 1, &c.fence, VK_TRUE,
                                         UINT64_MAX));
            };
        auto word_at = [&](uint32_t i) {
            return static_cast<const uint32_t*>(out.mapped)[i];
        };

        uint32_t sentinel = 0xDEADBEEFu;
        fill(sentinel);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdSetDeviceMask(c.cb, 2);  // ignored (invalid), remains 1
        vkCmdSetDeviceMask(c.cb, 1);
        vkCmdDispatchBase(c.cb, 0, 0, 0, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VK_CHECK(vkResetFences(c.device, 1, &c.fence));
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, c.fence));
        VK_CHECK(vkWaitForFences(c.device, 1, &c.fence, VK_TRUE, UINT64_MAX));
        std::vector<uint8_t> dump(words * sizeof(uint32_t));
        std::memcpy(dump.data(), out.mapped, dump.size());
        write_dump("dispatch_base.bin", dump);
        EXPECT(word_at(0) == 0x01000000u && word_at(4) == 0u &&
                   word_at(5) == 0u && word_at(7) == 421u,
               "vkCmdDispatchBase base 0 executes the compute grid");

        // Non-zero base offsets add to gl_WorkGroupID and
        // gl_GlobalInvocationID while gl_NumWorkGroups stays the dispatch
        // groupCount.
        fill(0);
        record_dispatch_base(cp_base, 1, 2, 3, 1, 1, 1, false);
        std::memcpy(dump.data(), out.mapped, dump.size());
        write_dump("dispatch_base_offset.bin", dump);
        EXPECT(word_at(0) == 0x00030201u && word_at(1) == 0x00030201u &&
                   word_at(2) == 0x00010101u && word_at(3) == 0u,
               "vkCmdDispatchBase non-zero base offsets workgroup/global id");
        fill(sentinel);
        record_dispatch_base(cp_base, 4, 0, 0, 1, 1, 1, true);
        EXPECT(word_at(0) == 4u && word_at(1) == 4u &&
                   word_at(2) == 0x00010101u,
               "vkCmdDispatchBaseKHR alias applies base offset");
        // Base zero is valid even without VK_PIPELINE_CREATE_DISPATCH_BASE.
        fill(sentinel);
        record_dispatch_base(cp_plain, 0, 0, 0, 1, 1, 1, false);
        EXPECT(word_at(0) == 0u && word_at(1) == 0u &&
                   word_at(2) == 0x00010101u,
               "vkCmdDispatchBase base 0 on plain pipeline executes");

        // Non-zero base without DISPATCH_BASE is rejected without execution.
        fill(sentinel);
        record_dispatch_base(cp_plain, 1, 0, 0, 1, 1, 1, false);
        EXPECT(word_at(0) == sentinel && word_at(1) == sentinel,
               "non-zero dispatch base requires DISPATCH_BASE pipeline");

        // Base/count limit and zero-count negatives leave output untouched.
        VkPhysicalDeviceProperties pprops{};
        vkGetPhysicalDeviceProperties(g_phys, &pprops);
        const uint32_t max_x = pprops.limits.maxComputeWorkGroupCount[0];
        const uint32_t max_y = pprops.limits.maxComputeWorkGroupCount[1];
        fill(sentinel);
        record_dispatch_base(cp_base, max_x, 0, 0, 1, 1, 1, false);
        EXPECT(word_at(0) == sentinel,
               "dispatch base >= maxComputeWorkGroupCount rejected");
        fill(sentinel);
        record_dispatch_base(cp_base, 0, max_y, 0, 1, 1, 1, false);
        EXPECT(word_at(0) == sentinel,
               "dispatch base Y >= maxComputeWorkGroupCount rejected");
        fill(sentinel);
        record_dispatch_base(cp_base, 1, 0, 0, max_x, 1, 1, false);
        EXPECT(word_at(0) == sentinel,
               "dispatch base + groupCount above limit rejected");
        fill(sentinel);
        record_dispatch_base(cp_base, 1, 0, 0, 0, 1, 1, false);
        EXPECT(word_at(0) == sentinel, "dispatch base zero count rejected");

        // gl_DeviceIndex: single-device group returns 0 with a masked dispatch
        // submitted through VkDeviceGroupSubmitInfo.
        fill(0);
        VkDeviceGroupCommandBufferBeginInfo gbi{};
        gbi.sType =
            VK_STRUCTURE_TYPE_DEVICE_GROUP_COMMAND_BUFFER_BEGIN_INFO;
        gbi.deviceMask = 1;
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.pNext = &gbi;
        VK_CHECK(vkResetCommandBuffer(c.cb, 0));
        VK_CHECK(vkBeginCommandBuffer(c.cb, &cbi));
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp_devidx);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdSetDeviceMask(c.cb, 1);
        vkCmdDispatch(c.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        uint32_t submit_mask = 1;
        VkDeviceGroupSubmitInfo dgsi{};
        dgsi.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO;
        dgsi.commandBufferCount = 1;
        dgsi.pCommandBufferDeviceMasks = &submit_mask;
        si.pNext = &dgsi;
        VK_CHECK(vkResetFences(c.device, 1, &c.fence));
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, c.fence));
        VK_CHECK(vkWaitForFences(c.device, 1, &c.fence, VK_TRUE, UINT64_MAX));
        std::memcpy(dump.data(), out.mapped, dump.size());
        write_dump("device_index.bin", dump);
        EXPECT(static_cast<const int32_t*>(out.mapped)[0] == 0 &&
                   static_cast<const int32_t*>(out.mapped)[1] == 17,
               "gl_DeviceIndex is 0 for the single-device group");

        // Full workgroup/local/subgroup builtin matrix under non-zero
        // vkCmdDispatchBase: local 4x2x1, grid 2x2x1, base (1,2,1).
        // gl_NumWorkGroups must stay the dispatch groupCount (not base+count),
        // gl_WorkGroupID includes the base, gl_GlobalInvocationID includes
        // base*localSize, and local/subgroup ids are unaffected by the base.
        {
            uint32_t sentinel32 = 0x5A5A5A5Au;
            std::vector<uint32_t> init(builtin_words, sentinel32);
            std::memcpy(out_builtins.mapped, init.data(),
                        init.size() * sizeof(uint32_t));
            const struct {
                uint32_t x, y, z;
            } base = {1, 2, 1}, grid = {2, 2, 1}, lsize = {4, 2, 1};
            c.begin();
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              cp_builtins);
            vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                    0, 1, &set_builtins, 0, nullptr);
            vkCmdDispatchBase(c.cb, base.x, base.y, base.z, grid.x, grid.y,
                              grid.z);
            c.submit_and_wait();
            const uint32_t* got =
                static_cast<const uint32_t*>(out_builtins.mapped);
            bool builtin_ok = true;
            uint32_t seen = 0;
            for (uint32_t gy = 0; gy < grid.y; ++gy) {
                for (uint32_t gx = 0; gx < grid.x; ++gx) {
                    const uint32_t wx = base.x + gx;
                    const uint32_t wy = base.y + gy;
                    const uint32_t wz = base.z;
                    for (uint32_t ly = 0; ly < lsize.y; ++ly) {
                        for (uint32_t lx = 0; lx < lsize.x; ++lx) {
                            const uint32_t li = ly * lsize.x + lx;
                            const uint32_t slot =
                                ((wy * 32u + wx) * 8u + li) * 8u;
                            const uint32_t gidx = wx * lsize.x + lx;
                            const uint32_t gidy = wy * lsize.y + ly;
                            const uint32_t gidz = wz * lsize.z;
                            const uint32_t expect[8] = {
                                wx | (wy << 8) | (wz << 16) |
                                    (grid.x << 24),
                                grid.y | (grid.z << 8) | (gidx << 16) |
                                    (gidy << 24),
                                gidz | (lx << 8) | (ly << 16) | (0u << 24),
                                li | (lsize.x << 8) | (lsize.y << 16) |
                                    (lsize.z << 24),
                                (0u << 0) | (1u << 8) | (32u << 16) |
                                    (li << 24),
                                li,
                                lsize.x * 100u + lsize.y * 10u + lsize.z,
                                lsize.x,
                            };
                            for (uint32_t k = 0; k < 8; ++k) {
                                if (got[slot + k] != expect[k]) {
                                    std::fprintf(stderr,
                                                 "FAIL: dispatch base builtin "
                                                 "wg(%u,%u,%u) li=%u word %u: "
                                                 "%u != %u\n",
                                                 wx, wy, wz, li, k,
                                                 got[slot + k], expect[k]);
                                    builtin_ok = false;
                                }
                            }
                            ++seen;
                        }
                    }
                }
            }
            EXPECT(builtin_ok && seen == 4 * 8,
                   "vkCmdDispatchBase non-zero base workgroup/local/subgroup "
                   "builtins and NumWorkgroups=groupCount");
            std::vector<uint8_t> builtin_dump(builtin_words *
                                              sizeof(uint32_t));
            std::memcpy(builtin_dump.data(), out_builtins.mapped,
                        builtin_dump.size());
            write_dump("dispatch_base_builtins.bin", builtin_dump);
        }

        vkDestroyPipeline(c.device, cp, nullptr);
        vkDestroyPipeline(c.device, cp_base, nullptr);
        vkDestroyPipeline(c.device, cp_plain, nullptr);
        vkDestroyPipeline(c.device, cp_devidx, nullptr);
        vkDestroyPipeline(c.device, cp_builtins, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        c.destroy_buffer(out);
        c.destroy_buffer(out_builtins);
    }

    vkDestroyPipeline(c.device, p_dyn, nullptr);
    vkDestroyPipeline(c.device, p_face, nullptr);
    c.destroy_buffer(vb);
    c.destroy_target(t);
    c.destroy_target(t_face);
    c.destroy_target(t_point);
    c.destroy_target(t_group);
    std::printf("core11 viewport/render PASS\n");
    return true;
}

bool test_maintenance2_contract(Ctx& c) {
    // VkImageViewUsageCreateInfo: subset accepted, superset/empty rejected,
    // and framebuffer creation honors the view usage rather than image usage.
    {
        Image img = c.make_image(VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        VkImageViewUsageCreateInfo ui{};
        ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        ui.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vi.pNext = &ui;
        VkImageView view_subset = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &view_subset),
                      VK_SUCCESS, "image view usage subset accepted");

        VkRenderPass rp = make_render_pass(c.device);
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view_subset;
        fbi.width = 8;
        fbi.height = 8;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb),
                      VK_SUCCESS,
                      "framebuffer accepts view with matching view usage");
        if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);

        // A view narrowed to TRANSFER_SRC cannot be a colour attachment even
        // though the image itself has COLOR_ATTACHMENT usage.
        ui.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImageView transfer_view = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr,
                                        &transfer_view),
                      VK_SUCCESS,
                      "transfer-only view usage subset accepted");
        fbi.pAttachments = &transfer_view;
        fb = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "framebuffer rejects view usage missing attachment");
        if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);

        ui.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageView bad_view = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &bad_view),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "view usage superset of image usage rejected");
        EXPECT(bad_view == VK_NULL_HANDLE,
               "rejected view usage leaves no image view");
        ui.usage = 0;
        EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &bad_view),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "empty view usage rejected");

        vkDestroyImageView(c.device, view_subset, nullptr);
        vkDestroyImageView(c.device, transfer_view, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        c.destroy_image(img);
    }

    // VK_EXT_separate_stencil_usage / Vulkan 1.2 view usage: depth, stencil
    // and combined aspect implicit usage, plus per-aspect override subset
    // rules (VUIDs 02663/02664).
    {
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = &su;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_D24_UNORM_S8_UINT;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage si = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(c.device, &ii, nullptr, &si), VK_SUCCESS,
                      "separate stencil usage image created on core 1.2");
        if (si) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = si;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
            VkImageView sv = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &sv),
                          VK_SUCCESS,
                          "stencil-only view implicit stencilUsage accepted");
            if (sv) vkDestroyImageView(c.device, sv, nullptr);
            VkImageViewUsageCreateInfo vu{};
            vu.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            vu.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            vi.pNext = &vu;
            sv = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &sv),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "stencil view override outside stencilUsage "
                          "rejected");
            if (sv) vkDestroyImageView(c.device, sv, nullptr);
            vi.pNext = nullptr;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            vi.pNext = &vu;
            sv = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(c.device, &vi, nullptr, &sv),
                          VK_SUCCESS,
                          "depth view override subset of image usage "
                          "accepted");
            if (sv) vkDestroyImageView(c.device, sv, nullptr);
            vkDestroyImage(c.device, si, nullptr);
        }
    }

    // VkRenderPassInputAttachmentAspectCreateInfo: valid color aspect accepted;
    // invalid subpass/index/aspect combinations rejected loudly.
    {
        VkAttachmentDescription atts[2]{};
        for (auto& a : atts) {
            a.format = VK_FORMAT_R8G8B8A8_UNORM;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference c0{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference c1{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference in0{
            0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkSubpassDescription subs[2]{};
        subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[0].colorAttachmentCount = 1;
        subs[0].pColorAttachments = &c0;
        subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subs[1].colorAttachmentCount = 1;
        subs[1].pColorAttachments = &c1;
        subs[1].inputAttachmentCount = 1;
        subs[1].pInputAttachments = &in0;
        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = 1;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        VkInputAttachmentAspectReference refs[1] = {
            {1, 0, VK_IMAGE_ASPECT_COLOR_BIT}};
        VkRenderPassInputAttachmentAspectCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO;
        ia.aspectReferenceCount = 1;
        ia.pAspectReferences = refs;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        rpi.pNext = &ia;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_SUCCESS,
                      "input attachment color aspect accepted");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);

        refs[0].subpass = 2;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input attachment aspect bad subpass rejected");
        refs[0].subpass = 1;
        refs[0].inputAttachmentIndex = 1;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input attachment aspect bad index rejected");
        refs[0].inputAttachmentIndex = 0;
        refs[0].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input attachment aspect depth bit rejected for color");
        refs[0].aspectMask = 0;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input attachment zero aspect rejected");
        ia.pAspectReferences = nullptr;
        refs[0].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "input attachment null aspect reference array rejected");
    }
    std::printf("core11 maintenance2 contract PASS\n");
    return true;
}

bool test_legacy_maintenance1_gating(Ctx& c) {
    (void)c;
    // A Vulkan 1.0 instance without VK_KHR_maintenance1 must reject negative
    // viewport height; enabling the promoted device extension restores it.
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    VkPhysicalDevice phys10 = VK_NULL_HANDLE;
    {
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, &phys10));
        EXPECT(count == 1 && phys10 != VK_NULL_HANDLE,
               "1.0 instance enumerates its physical device");
    }

    const char* ext_name = "VK_KHR_maintenance1";
    {
        uint32_t groups = 0;
        EXPECT_RESULT(vkEnumeratePhysicalDeviceGroups(inst, &groups, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 instance group enumeration rejected without "
                      "extension");
        EXPECT_RESULT(vkEnumeratePhysicalDeviceGroupsKHR(inst, &groups,
                                                         nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 instance KHR group enumeration rejected without "
                      "extension");
    }
    VkDevice d_plain = VK_NULL_HANDLE;
    EXPECT_RESULT(create_probe_device(nullptr, nullptr, 0, &d_plain, false,
                                      phys10),
                  VK_SUCCESS, "1.0 plain device created");
    // Promoted 1.1 maintenance structures are unavailable on a Vulkan 1.0
    // device that does not enable their extension.
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 1;
        sli.pBindings = &b;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        sup.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(d_plain, &sli, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "1.0 plain descriptor layout support query rejects");

        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {4, 4, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(d_plain, &ii, nullptr, &img));
        VkImageViewUsageCreateInfo ui{};
        ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        ui.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = &ui;
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImageView(d_plain, &vi, nullptr, &view),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 plain image view usage override rejects");
        EXPECT(view == VK_NULL_HANDLE,
               "rejected image view override leaves null");
        vkDestroyImage(d_plain, img, nullptr);

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 64;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(d_plain, &bci, nullptr, &buf));
        VkMemoryRequirements br{};
        vkGetBufferMemoryRequirements(d_plain, buf, &br);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = br.size;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(d_plain, &ai, nullptr, &mem));
        VkBindBufferMemoryInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi.buffer = buf;
        bi.memory = mem;
        EXPECT_RESULT(vkBindBufferMemory2(d_plain, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 plain bind buffer memory 2 rejects");
        vkFreeMemory(d_plain, mem, nullptr);
        mem = VK_NULL_HANDLE;
        VkMemoryAllocateFlagsInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        ai.pNext = &fi;
        mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(d_plain, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 plain memory allocate flags rejects");
        EXPECT(mem == VK_NULL_HANDLE,
               "rejected memory allocate flags leaves null");
        VkMemoryDedicatedAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.buffer = buf;
        ai.pNext = &dai;
        EXPECT_RESULT(vkAllocateMemory(d_plain, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 plain dedicated allocation rejects");
        EXPECT(mem == VK_NULL_HANDLE,
               "rejected dedicated allocation leaves null");
        VkDeviceQueueInfo2 qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
        VkQueue q = reinterpret_cast<VkQueue>(1);
        vkGetDeviceQueue2(d_plain, &qi, &q);
        EXPECT(q == VK_NULL_HANDLE,
               "1.0 plain vkGetDeviceQueue2 rejects");
        VkDeviceMemory plain_mem = VK_NULL_HANDLE;
        ai.pNext = nullptr;
        VK_CHECK(vkAllocateMemory(d_plain, &ai, nullptr, &plain_mem));
        vkFreeMemory(d_plain, plain_mem, nullptr);
        vkDestroyBuffer(d_plain, buf, nullptr);
    }
    // Group device create info is unavailable without 1.1 or the instance
    // extension.
    {
        VkPhysicalDevice list[1] = {phys10};
        VkDeviceGroupDeviceCreateInfo g{};
        g.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO;
        g.physicalDeviceCount = 1;
        g.pPhysicalDevices = list;
        VkDevice d_group = VK_NULL_HANDLE;
        EXPECT_RESULT(create_probe_device(&g, nullptr, 0, &d_group, false,
                                          phys10),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 device group create rejected without extension");
        VkDevice d_dg_ext = VK_NULL_HANDLE;
        const char* dg_ext_name = "VK_KHR_device_group";
        EXPECT_RESULT(create_probe_device(nullptr, &dg_ext_name, 1,
                                          &d_dg_ext, false, phys10),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "1.0 VK_KHR_device_group requires "
                      "VK_KHR_device_group_creation on the instance");
        EXPECT(d_dg_ext == VK_NULL_HANDLE,
               "rejected device group extension leaves no device");
    }
    VkDevice d_ext = VK_NULL_HANDLE;
    EXPECT_RESULT(create_probe_device(nullptr, &ext_name, 1, &d_ext, false,
                                      phys10),
                  VK_SUCCESS, "1.0 device with maintenance1 created");

    auto probe_negative = [&](VkDevice dev) {
        VkRenderPass rp = make_render_pass(dev);
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));
        PipeSpec spec;
        // Vulkan 1.0 devices only accept SPIR-V <= 1.0 shader modules.
        spec.vs = "legacy10.vert.spv";
        spec.fs = "legacy10.frag.spv";
        spec.dynamic_viewport = false;
        spec.vp = {0.0f, static_cast<float>(kH),
                   static_cast<float>(kW), -static_cast<float>(kH), 0.0f,
                   1.0f};
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_graphics_pipeline_raw(dev, layout, rp, spec, &p);
        if (p) vkDestroyPipeline(dev, p, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyRenderPass(dev, rp, nullptr);
        return r;
    };
    EXPECT(probe_negative(d_plain) != VK_SUCCESS,
           "negative viewport height rejected on 1.0 without extension");
    EXPECT(probe_negative(d_ext) == VK_SUCCESS,
           "negative viewport height accepted with VK_KHR_maintenance1");

    // A Vulkan 1.0 instance that explicitly enables
    // VK_KHR_device_group_creation regains the promoted group enumeration.
    {
        VkInstance group_inst = VK_NULL_HANDLE;
        const char* group_ext = "VK_KHR_device_group_creation";
        VkInstanceCreateInfo gici = ici;
        gici.enabledExtensionCount = 1;
        gici.ppEnabledExtensionNames = &group_ext;
        EXPECT_RESULT(vkCreateInstance(&gici, nullptr, &group_inst),
                      VK_SUCCESS,
                      "1.0 instance with device_group_creation created");
        if (group_inst) {
            VkPhysicalDevice gphys = VK_NULL_HANDLE;
            uint32_t pd_count = 1;
            VK_CHECK(vkEnumeratePhysicalDevices(group_inst, &pd_count,
                                                &gphys));
            uint32_t groups = 0;
            EXPECT_RESULT(vkEnumeratePhysicalDeviceGroups(
                              group_inst, &groups, nullptr),
                          VK_SUCCESS,
                          "1.0 + device_group_creation enumerates groups");
            EXPECT(groups == 1, "promoted 1.0 enumeration reports one group");
            groups = 0;
            EXPECT_RESULT(vkEnumeratePhysicalDeviceGroupsKHR(
                              group_inst, &groups, nullptr),
                          VK_SUCCESS,
                          "KHR alias enumerates groups on 1.0 + extension");
            EXPECT(groups == 1, "KHR alias reports one group");
            // The dependent device extension is accepted when the instance
            // extension is enabled.
            const char* dev_dg_ext = "VK_KHR_device_group";
            VkDevice d_group = VK_NULL_HANDLE;
            EXPECT_RESULT(create_probe_device(nullptr, &dev_dg_ext, 1,
                                              &d_group, false, gphys),
                          VK_SUCCESS,
                          "1.0 device enables VK_KHR_device_group with "
                          "VK_KHR_device_group_creation present");
            if (d_group) vkDestroyDevice(d_group, nullptr);
            vkDestroyInstance(group_inst, nullptr);
        }
    }

    if (d_plain) vkDestroyDevice(d_plain, nullptr);
    if (d_ext) vkDestroyDevice(d_ext, nullptr);
    vkDestroyInstance(inst, nullptr);
    std::printf("core11 maintenance1 legacy gating PASS\n");
    return true;
}


// ---------------------------------------------------------------------------
// Vulkan 1.1 API validation edge cases: per-instance physical-device state,
// invalid-version instance creation, allocation callbacks, descriptor-indexing
// limit minima, pipeline/render-pass lifetime and ignored fixed-function
// pointers under static rasterizer discard.
// ---------------------------------------------------------------------------

struct TrackingAllocator {
    int alloc_calls = 0;
    int free_calls = 0;
    int live = 0;
    int fail_at = -1;  // >= 0: allocation attempt index that returns NULL

    VkAllocationCallbacks callbacks() {
        VkAllocationCallbacks cb{};
        cb.pUserData = this;
        cb.pfnAllocation = [](void* ud, size_t size, size_t alignment,
                              VkSystemAllocationScope) -> void* {
            auto* self = static_cast<TrackingAllocator*>(ud);
            const int n = self->alloc_calls++;
            if (self->fail_at >= 0 && n >= self->fail_at) return nullptr;
            void* p = nullptr;
            if (posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*)
                                                              : alignment,
                               size ? size : 1) != 0)
                return nullptr;
            ++self->live;
            return p;
        };
        cb.pfnReallocation = [](void* ud, void* original, size_t size,
                                size_t alignment,
                                VkSystemAllocationScope) -> void* {
            auto* self = static_cast<TrackingAllocator*>(ud);
            free(original);
            --self->live;
            void* p = nullptr;
            if (posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*)
                                                              : alignment,
                               size ? size : 1) != 0)
                return nullptr;
            ++self->live;
            return p;
        };
        cb.pfnFree = [](void* ud, void* mem) {
            if (!mem) return;
            auto* self = static_cast<TrackingAllocator*>(ud);
            ++self->free_calls;
            --self->live;
            free(mem);
        };
        return cb;
    }
};

VkInstance make_instance_with_version(uint32_t api_version,
                                      VkResult* out_result = nullptr) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-core11-test";
    app.apiVersion = api_version;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    if (out_result) *out_result = r;
    return inst;
}

bool test_instance_scoping_and_limits() {
    // Vulkan 1.1+ must not return VK_ERROR_INCOMPATIBLE_DRIVER for an
    // unsupported/malformed requested apiVersion.
    {
        VkResult r = VK_ERROR_UNKNOWN;
        VkInstance bogus = make_instance_with_version(
            VK_MAKE_VERSION(127, 4, 0), &r);
        EXPECT(r == VK_SUCCESS && bogus != VK_NULL_HANDLE,
               "invalid/unsupported apiVersion accepted on Vulkan 1.1+");
        if (bogus) vkDestroyInstance(bogus, nullptr);
    }

    // Two live instances with different API versions must each expose
    // instance-scoped features through their own physical-device handle.
    VkInstance inst11 = make_instance_with_version(VK_API_VERSION_1_1);
    VkInstance inst10 = make_instance_with_version(VK_API_VERSION_1_0);
    EXPECT(inst11 != VK_NULL_HANDLE && inst10 != VK_NULL_HANDLE,
           "1.1 and 1.0 instances created");
    if (inst11 && inst10) {
        VkPhysicalDevice pd11 = VK_NULL_HANDLE;
        VkPhysicalDevice pd10 = VK_NULL_HANDLE;
        uint32_t n = 1;
        EXPECT(vkEnumeratePhysicalDevices(inst11, &n, &pd11) == VK_SUCCESS &&
                   pd11 != VK_NULL_HANDLE,
               "enumerate physical device for 1.1 instance");
        n = 1;
        EXPECT(vkEnumeratePhysicalDevices(inst10, &n, &pd10) == VK_SUCCESS &&
                   pd10 != VK_NULL_HANDLE,
               "enumerate physical device for 1.0 instance");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceProtectedMemoryFeatures pm{};
        pm.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
        pm.protectedMemory = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &pm;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkDevice dev11 = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(pd11, &dci, nullptr, &dev11), VK_SUCCESS,
                      "1.1 physical device exposes protectedMemory");
        if (dev11) vkDestroyDevice(dev11, nullptr);
        VkDevice dev10 = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(pd10, &dci, nullptr, &dev10),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 physical device rejects protectedMemory");
        if (dev10) vkDestroyDevice(dev10, nullptr);
    }
    if (inst11) vkDestroyInstance(inst11, nullptr);
    if (inst10) vkDestroyInstance(inst10, nullptr);

    // Descriptor-indexing properties must satisfy the Vulkan 1.2 spec
    // minimums and agree between the promoted and standalone queries.
    {
        VkPhysicalDeviceDescriptorIndexingProperties di{};
        di.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
        VkPhysicalDeviceVulkan12Properties v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        v12.pNext = &di;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &v12;
        vkGetPhysicalDeviceProperties2(g_phys, &p2);
        EXPECT(di.maxUpdateAfterBindDescriptorsInAllPools >= 500000 &&
                   di.maxPerStageDescriptorUpdateAfterBindStorageBuffers >=
                       500000 &&
                   di.maxPerStageDescriptorUpdateAfterBindSampledImages >=
                       500000 &&
                   di.maxPerStageUpdateAfterBindResources >= 500000 &&
                   di.maxDescriptorSetUpdateAfterBindSamplers >= 500000 &&
                   di.maxDescriptorSetUpdateAfterBindStorageBuffers >=
                       500000 &&
                   di.maxDescriptorSetUpdateAfterBindSampledImages >= 500000 &&
                   di.maxDescriptorSetUpdateAfterBindStorageImages >=
                       500000,
               "descriptor indexing update-after-bind minima satisfied");
        EXPECT(v12.maxUpdateAfterBindDescriptorsInAllPools ==
                   di.maxUpdateAfterBindDescriptorsInAllPools &&
                   v12.maxPerStageDescriptorUpdateAfterBindStorageBuffers ==
                       di.maxPerStageDescriptorUpdateAfterBindStorageBuffers &&
                   v12.maxDescriptorSetUpdateAfterBindSampledImages ==
                       di.maxDescriptorSetUpdateAfterBindSampledImages,
               "Vulkan12 properties mirror descriptor indexing properties");
    }
    return true;
}

bool test_allocation_callbacks(VkDevice device) {
    TrackingAllocator ta;
    VkAllocationCallbacks cb = ta.callbacks();

    // Out-of-host-memory must reject create and leave no callback allocation
    // live (buffer and pipeline-layout objects).
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ta.fail_at = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(device, &bci, &cb, &buf),
                  VK_ERROR_OUT_OF_HOST_MEMORY,
                  "buffer create returns OOM on callback failure");
    EXPECT(buf == VK_NULL_HANDLE && ta.live == 0,
           "failed buffer create leaks no callback allocation");
    ta.fail_at = ta.alloc_calls + 1;
    VK_CHECK(vkCreateBuffer(device, &bci, &cb, &buf));
    EXPECT(ta.live == 1 && ta.alloc_calls == 2,
           "buffer create routes object allocation through callbacks");
    vkDestroyBuffer(device, buf, &cb);
    EXPECT(ta.live == 0 && ta.free_calls == 1,
           "buffer destroy releases callback allocation");

    TrackingAllocator tl;
    VkAllocationCallbacks lcb = tl.callbacks();
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    tl.fail_at = 0;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePipelineLayout(device, &pli, &lcb, &pl),
                  VK_ERROR_OUT_OF_HOST_MEMORY,
                  "pipeline layout create returns OOM on callback failure");
    EXPECT(pl == VK_NULL_HANDLE && tl.live == 0,
           "failed pipeline layout leaks nothing");

    // Pipeline layout and descriptor set layout both use callbacks; the
    // layout's internal keep-alive reference must be released and the
    // pipeline layout storage freed immediately on destroy.
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &binding;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    tl.fail_at = -1;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &sli, &lcb, &dsl));
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VK_CHECK(vkCreatePipelineLayout(device, &pli, &lcb, &pl));
    EXPECT(tl.live == 2, "descriptor layout and pipeline layout allocated");
    vkDestroyPipelineLayout(device, pl, &lcb);
    EXPECT(tl.live == 1,
           "pipeline layout freed immediately while descriptor layout live");
    vkDestroyDescriptorSetLayout(device, dsl, &lcb);
    EXPECT(tl.live == 0 && tl.free_calls == 2,
           "all callback allocations released after layout destroys");

    // Descriptor sets inherit the descriptor pool's allocation callbacks.
    TrackingAllocator tp;
    VkAllocationCallbacks pcb = tp.callbacks();
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(device, &dpi, &pcb, &pool));
    VkDescriptorSetLayout dsl2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &sli, nullptr, &dsl2));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl2;
    tp.fail_at = tp.alloc_calls;  // next allocation (descriptor set) fails
    VkDescriptorSet ds = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateDescriptorSets(device, &dsai, &ds),
                  VK_ERROR_OUT_OF_HOST_MEMORY,
                  "descriptor set allocation returns OOM on pool callbacks");
    EXPECT(ds == VK_NULL_HANDLE && tp.live == 1,
           "failed descriptor set allocation balances callback state");
    tp.fail_at = -1;
    VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &ds));
    EXPECT(ds != VK_NULL_HANDLE && tp.live == 2,
           "descriptor set allocated through pool callbacks");
    vkDestroyDescriptorPool(device, pool, &pcb);
    vkDestroyDescriptorSetLayout(device, dsl2, nullptr);
    EXPECT(tp.live == 0, "descriptor pool destroy frees pool and set storage");
    return true;
}

bool test_secondary_clear_attachments(Ctx& c) {
    Target t = c.make_target();
    const uint8_t colors[2][4] = {
        {2, 47, 131, 211}, {17, 59, 163, 251}};
    VkCommandBuffer secondaries[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = c.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandBufferCount = 2;
    VK_CHECK(vkAllocateCommandBuffers(c.device, &ai, secondaries));
    for (int run = 0; run < 2; ++run) {
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = t.rp;
        ih.subpass = 0;
        ih.framebuffer = run == 0 ? t.fb : VK_NULL_HANDLE;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        sbi.pInheritanceInfo = &ih;
        VK_CHECK(vkBeginCommandBuffer(secondaries[run], &sbi));
        VkClearAttachment att{};
        att.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        att.colorAttachment = 0;
        att.clearValue.color.float32[0] = colors[run][0] / 255.0f;
        att.clearValue.color.float32[1] = colors[run][1] / 255.0f;
        att.clearValue.color.float32[2] = colors[run][2] / 255.0f;
        att.clearValue.color.float32[3] = colors[run][3] / 255.0f;
        VkClearRect rect{};
        rect.rect = {{0, 0}, {kW, kH}};
        rect.layerCount = 1;
        vkCmdClearAttachments(secondaries[run], 1, &att, 1, &rect);
        VK_CHECK(vkEndCommandBuffer(secondaries[run]));

        c.begin();
        VkClearValue cv{};
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = t.rp;
        bi.framebuffer = t.fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = &cv;
        vkCmdBeginRenderPass(c.cb, &bi,
                             VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        vkCmdExecuteCommands(c.cb, 1, &secondaries[run]);
        vkCmdEndRenderPass(c.cb);
        c.readback(t);
        std::vector<uint8_t> px = c.run_and_read(t);
        const uint8_t* p = px.data() + (static_cast<size_t>(2) * kW + 3) * 4;
        EXPECT(p[0] == colors[run][0] && p[1] == colors[run][1] &&
                   p[2] == colors[run][2] && p[3] == colors[run][3],
               run == 0 ? "secondary command buffer clear attachments "
                          "with inherited framebuffer"
                        : "secondary command buffer clear attachments "
                          "without inherited framebuffer");
    }
    vkFreeCommandBuffers(c.device, c.pool, 2, secondaries);
    c.destroy_target(t);
    return true;
}

bool test_pipeline_lifetime_and_unused_pointers(Ctx& c, VkDevice device) {
    // Render pass used to build a pipeline may be destroyed; a compatible
    // render pass and the pipeline remain usable.
    Target t = c.make_target();
    VkRenderPass rp_compat = make_render_pass(device, true);
    PipeSpec spec;
    VkPipeline pipe = make_pipeline(device, c.layout, t.rp, spec);
    vkDestroyRenderPass(device, t.rp, nullptr);
    t.rp = VK_NULL_HANDLE;
    std::vector<Vertex> tri = {V(0.0f, 0.0f, 1, 0, 0),
                               V(0.0f, 0.5f, 1, 0, 0),
                               V(0.5f, 0.0f, 1, 0, 0)};
    Buffer vb = c.upload_buffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                tri.data(), tri.size() * sizeof(Vertex));
    c.begin();
    VkClearValue cv{};
    cv.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = rp_compat;
    bi.framebuffer = t.fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = 1;
    bi.pClearValues = &cv;
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    VK_CHECK(vkEndCommandBuffer(c.cb));
    vkDestroyPipeline(device, pipe, nullptr);
    vkDestroyRenderPass(device, rp_compat, nullptr);
    c.destroy_buffer(vb);
    c.destroy_target(t);

    // Static rasterizer discard ignores viewport/multisample/depth-stencil/
    // colour-blend state even when those pointers are invalid.
    VkRenderPass zero_rp = VK_NULL_HANDLE;
    {
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VK_CHECK(vkCreateRenderPass(device, &rpi, nullptr, &zero_rp));
    }
    VkShaderModule vs = make_module(device, "provoking.vert.spv");
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stage.module = vs;
    stage.pName = "main";
    void* invalid = reinterpret_cast<void*>(~uintptr_t(0));
    VkVertexInputBindingDescription vbind{0, sizeof(Vertex),
                                          VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vbind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.rasterizerDiscardEnable = VK_TRUE;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 1;
    gp.pStages = &stage;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState =
        reinterpret_cast<const VkPipelineViewportStateCreateInfo*>(invalid);
    gp.pRasterizationState = &rs;
    gp.pMultisampleState =
        reinterpret_cast<const VkPipelineMultisampleStateCreateInfo*>(invalid);
    gp.pDepthStencilState =
        reinterpret_cast<const VkPipelineDepthStencilStateCreateInfo*>(invalid);
    gp.pColorBlendState =
        reinterpret_cast<const VkPipelineColorBlendStateCreateInfo*>(invalid);
    gp.layout = c.layout;
    gp.renderPass = zero_rp;
    VkPipeline recycled = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp,
                                            nullptr, &recycled),
                  VK_SUCCESS,
                  "static rasterizer discard ignores invalid fixed-function "
                  "state pointers");
    if (recycled) vkDestroyPipeline(device, recycled, nullptr);
    vkDestroyShaderModule(device, vs, nullptr);
    vkDestroyRenderPass(device, zero_rp, nullptr);
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    if (const char* out = std::getenv("AURORA_VK_CORE11_OUT")) g_outdir = out;

    const char* inst_exts[] = {
        "VK_KHR_get_physical_device_properties2",
        "VK_KHR_device_group_creation",
    };
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = inst_exts;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &g_instance));

    uint32_t count = 1;
    VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    EXPECT(count == 1, "exactly one physical device");
    vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem);

    const char* dev_exts[] = {
        "VK_KHR_multiview",
        "VK_KHR_dedicated_allocation",
        "VK_KHR_device_group",
        "VK_KHR_maintenance1",
        "VK_KHR_maintenance2",
        "VK_KHR_maintenance3",
        "VK_KHR_bind_memory2",
        "VK_KHR_get_memory_requirements2",
        "VK_KHR_storage_buffer_storage_class",
        "VK_EXT_descriptor_indexing",
        "VK_KHR_maintenance6",
    };
    VkPhysicalDeviceFeatures features{};
    features.largePoints = VK_TRUE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDevice group_device = g_phys;
    VkPhysicalDeviceDescriptorIndexingFeatures di{};
    di.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    di.descriptorBindingVariableDescriptorCount = VK_TRUE;
    VkPhysicalDeviceMaintenance6FeaturesKHR m6f{};
    m6f.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
    m6f.maintenance6 = VK_TRUE;
    di.pNext = &m6f;
    VkDeviceGroupDeviceCreateInfo group_ci{};
    group_ci.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO;
    group_ci.physicalDeviceCount = 1;
    group_ci.pPhysicalDevices = &group_device;
    group_ci.pNext = &di;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &group_ci;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount =
        static_cast<uint32_t>(sizeof(dev_exts) / sizeof(dev_exts[0]));
    dci.ppEnabledExtensionNames = dev_exts;
    dci.pEnabledFeatures = &features;
    VkDevice device = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(g_phys, &dci, nullptr, &device));
    Ctx c;
    c.attach(device);

    bool ok = test_api_contract();
    ok = test_device_group_contract(c) && ok;
    ok = test_submit_and_bind_contract(c) && ok;
    ok = test_descriptor_support_contract(c) && ok;
    ok = test_viewport_and_render(c) && ok;
    ok = test_maintenance2_contract(c) && ok;
    ok = test_instance_scoping_and_limits() && ok;
    ok = test_allocation_callbacks(device) && ok;
    ok = test_pipeline_lifetime_and_unused_pointers(c, device) && ok;
    ok = test_secondary_clear_attachments(c) && ok;
    c.destroy_objects();
    vkDestroyDevice(device, nullptr);

    // Legacy instance/device gating changes the global physical device's
    // recorded instance API version; run it after main-device work.
    ok = test_legacy_maintenance1_gating(c) && ok;
    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_core11_api: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_core11_api: PASS\n");
    return 0;
}
