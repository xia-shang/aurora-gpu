// Primitive-restart / indexed index-semantics test.
//
// Covers:
//  * format reset values (0xFF/0xFFFF/0xFFFFFFFF) as ordinary indexed
//    vertices when primitiveRestartEnable is false across list/strip/fan/
//    point/line topologies, including range/bounds rejection;
//  * primitiveRestartEnable=true reset segmentation for UINT8/UINT16/UINT32 on
//    strips/fans/line strips (start/middle/end/consecutive resets), all-reset
//    no-degenerate-primitive draws, and loud rejection on list topologies
//    while primitiveTopologyListRestart is disabled;
//  * VK_EXT_primitive_topology_list_restart metadata/feature query, device
//    creation/feature gating, point/line/triangle list and adjacency-list
//    restart with the feature enabled, incomplete-segment truncation, indirect
//    list restart, patch-list rejection and malformed list index cases;
//  * firstIndex/vertexOffset/vertexBaseIndex and indexed-indirect paths with
//    restart enabled and disabled;
//  * alignment/range/overflow negatives and vertex-format feature queries;
//  * non-indexed draws ignore pipeline primitiveRestartEnable.
//
// Default mode runs the full matrix on the selected backend.  When
// AURORA_VK_PRIMITIVE_RESTART_RTL=1 (used by run_primitive_restart_rtl.py) it
// runs the same negative matrix and a compact positive subset whose colour
// targets are dumped for RefBackend-vs-RTL byte comparison.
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
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,      \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d: %s\n",        \
                         static_cast<int>(r_), __FILE__, __LINE__, #expr);   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mem{};

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule make_module(VkDevice dev, const char* path) {
    std::vector<uint8_t> code = read_file(path);
    if (code.empty() || (code.size() % 4) != 0) {
        std::fprintf(stderr, "cannot read shader %s\n", path);
        std::exit(1);
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &ci, nullptr, &m));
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
};

struct Target {
    Image color;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    Buffer readback;
};

struct V4PC {
    float p[4];
    float c[4];
};

struct Ctx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;

    bool attach(VkDevice dev) {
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
        return true;
    }

    void destroy() {
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        layout = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit() {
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
            find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        return b;
    }

    Buffer upload_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                         const void* data, VkDeviceSize data_size) {
        Buffer b = make_buffer(size, usage);
        std::memset(b.mapped, 0, static_cast<size_t>(size));
        if (data && data_size)
            std::memcpy(b.mapped, data, static_cast<size_t>(data_size));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(device, b.memory);
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }
};

VkResult create_device_with_uint8(VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR feat{};
    feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    feat.indexTypeUint8 = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pNext = &feat;
    const char* exts[] = {"VK_EXT_index_type_uint8",
                          "VK_KHR_index_type_uint8"};
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = exts;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

struct ListDeviceOpts {
    bool list_extension = true;
    bool list_feature = true;
    bool patch_list_feature = false;
    bool uint8_feature = true;
    bool nested_features2 = false;
};

VkResult create_device_with_list_restart(const ListDeviceOpts& o,
                                         VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR u8{};
    u8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    u8.indexTypeUint8 = o.uint8_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
    plr.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
    plr.primitiveTopologyListRestart =
        o.list_feature ? VK_TRUE : VK_FALSE;
    plr.primitiveTopologyPatchListRestart =
        o.patch_list_feature ? VK_TRUE : VK_FALSE;
    std::vector<const char*> exts = {"VK_EXT_index_type_uint8",
                                     "VK_KHR_index_type_uint8"};
    if (o.list_extension)
        exts.push_back("VK_EXT_primitive_topology_list_restart");
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    if (o.nested_features2) {
        f2.pNext = &plr;
        dci.pNext = &f2;
    } else {
        u8.pNext = &plr;
        dci.pNext = &u8;
    }
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

VkResult make_pipeline(Ctx& c, VkRenderPass rp, VkPrimitiveTopology topology,
                       bool primitive_restart, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs =
        make_module(c.device, AURORA_SPV_DIR "/core_rast.vert.spv");
    VkShaderModule fs =
        make_module(c.device, AURORA_SPV_DIR "/core_rast.frag.spv");
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{0, sizeof(V4PC),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(V4PC, p))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
                static_cast<uint32_t>(offsetof(V4PC, c))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = topology;
    ias.primitiveRestartEnable = primitive_restart ? VK_TRUE : VK_FALSE;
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
    ci.pStages = st;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = c.layout;
    ci.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                            nullptr, out);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    return r;
}

bool make_target(Ctx& c, Target* out) {
    *out = Target{};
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
    VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &out->color.image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(c.device, out->color.image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem(req.memoryTypeBits, 0);
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &out->color.memory));
    VK_CHECK(vkBindImageMemory(c.device, out->color.image,
                               out->color.memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->color.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &out->color.view));

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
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
    VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &out->rp));

    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = out->rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &out->color.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &out->fb));
    out->readback = c.make_buffer(kImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    return true;
}

void destroy_target(Ctx& c, Target& t) {
    c.destroy_buffer(t.readback);
    if (t.fb) vkDestroyFramebuffer(c.device, t.fb, nullptr);
    if (t.rp) vkDestroyRenderPass(c.device, t.rp, nullptr);
    if (t.color.view)
        vkDestroyImageView(c.device, t.color.view, nullptr);
    if (t.color.image)
        vkDestroyImage(c.device, t.color.image, nullptr);
    if (t.color.memory)
        vkFreeMemory(c.device, t.color.memory, nullptr);
    t = Target{};
}

void begin_pass(Ctx& c, const Target& t) {
    VkClearValue cv{};
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.renderPass = t.rp;
    bi.framebuffer = t.fb;
    bi.renderArea = {{0, 0}, {kW, kH}};
    bi.clearValueCount = 1;
    bi.pClearValues = &cv;
    vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
}

void record_readback(Ctx& c, const Target& t) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(c.cb, t.color.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           t.readback.buffer, 1, &region);
}

std::vector<uint8_t> finish_readback(Ctx& c, Target& t) {
    std::vector<uint8_t> px(kImageBytes);
    std::memcpy(px.data(), t.readback.mapped, kImageBytes);
    return px;
}

void write_dump(const std::string& dir, const char* name,
                const std::vector<uint8_t>& bytes) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

struct Stats {
    uint32_t red = 0;
    uint32_t green = 0;
    uint32_t blue = 0;
    uint32_t zero = 0;
    uint32_t other = 0;
};

Stats analyze(const std::vector<uint8_t>& px) {
    Stats s;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = &px[(static_cast<size_t>(y) * kW + x) * 4];
            if (p[0] == 255 && p[1] == 0 && p[2] == 0 && p[3] == 255)
                ++s.red;
            else if (p[0] == 0 && p[1] == 255 && p[2] == 0 && p[3] == 255)
                ++s.green;
            else if (p[0] == 0 && p[1] == 0 && p[2] == 255 && p[3] == 255)
                ++s.blue;
            else if (p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0)
                ++s.zero;
            else
                ++s.other;
        }
    }
    return s;
}

bool split_image_ok(const std::vector<uint8_t>& px) {
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = &px[(static_cast<size_t>(y) * kW + x) * 4];
            const bool is_red = p[0] == 255 && p[1] == 0 && p[2] == 0 &&
                                p[3] == 255;
            const bool is_green = p[0] == 0 && p[1] == 255 && p[2] == 0 &&
                                  p[3] == 255;
            if (x < kW / 2) {
                if (!is_red) return false;
            } else if (!is_green) {
                return false;
            }
        }
    }
    return true;
}

V4PC vertex(float x, float y, float r, float g, float b) {
    V4PC v{};
    v.p[0] = x;
    v.p[1] = y;
    v.p[2] = 0.0f;
    v.p[3] = 1.0f;
    v.c[0] = r;
    v.c[1] = g;
    v.c[2] = b;
    v.c[3] = 1.0f;
    return v;
}

struct DrawOpts {
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    bool restart = false;
    VkIndexType index_type = VK_INDEX_TYPE_UINT8_EXT;
    uint32_t first_index = 0;
    int32_t vertex_offset = 0;
    bool indexed = true;
    bool indirect = false;
    bool indirect_count = false;
    uint32_t indirect_first_index = 0;
    int32_t indirect_vertex_offset = 0;
    uint32_t index_count = 0;  // 0 = whole index buffer
};

struct DrawResult {
    VkResult submit = VK_SUCCESS;
    std::vector<uint8_t> pixels;
};

VkResult run_draw(Ctx& c, Target& t, VkPipeline pipe,
                  const std::vector<V4PC>& verts,
                  const std::vector<uint8_t>& index_bytes,
                  const DrawOpts& o, std::vector<uint8_t>* pixels = nullptr) {
    Buffer vb = c.upload_buffer(sizeof(V4PC) * verts.size(),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                verts.data(), sizeof(V4PC) * verts.size());
    Buffer ib;
    if (o.indexed) {
        ib = c.upload_buffer(index_bytes.empty() ? 1 : index_bytes.size(),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                             index_bytes.empty() ? nullptr : index_bytes.data(),
                             index_bytes.size());
    }
    Buffer indirect_buf;
    Buffer count_buf;
    if (o.indirect) {
        VkDrawIndexedIndirectCommand cmd{};
        uint32_t element = 1;
        if (o.index_type == VK_INDEX_TYPE_UINT16) element = 2;
        if (o.index_type == VK_INDEX_TYPE_UINT32) element = 4;
        cmd.indexCount = o.index_count
                             ? o.index_count
                             : static_cast<uint32_t>(index_bytes.size() /
                                                     element);
        cmd.instanceCount = 1;
        cmd.firstIndex = o.indirect_first_index;
        cmd.vertexOffset = o.indirect_vertex_offset;
        cmd.firstInstance = 0;
        indirect_buf = c.upload_buffer(
            sizeof cmd, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &cmd,
            sizeof cmd);
        uint32_t count = 1;
        count_buf = c.upload_buffer(sizeof count,
                                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                    &count, sizeof count);
    }
    c.begin();
    begin_pass(c, t);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &voff);
    if (o.indexed)
        vkCmdBindIndexBuffer(c.cb, ib.buffer, 0, o.index_type);
    if (o.indirect_count) {
        vkCmdDrawIndexedIndirectCount(c.cb, indirect_buf.buffer, 0,
                                      count_buf.buffer, 0, 1,
                                      sizeof(VkDrawIndexedIndirectCommand));
    } else if (o.indirect) {
        vkCmdDrawIndexedIndirect(c.cb, indirect_buf.buffer, 0, 1,
                                 sizeof(VkDrawIndexedIndirectCommand));
    } else if (o.indexed) {
        const uint32_t element =
            o.index_type == VK_INDEX_TYPE_UINT8_EXT
                ? 1u
                : (o.index_type == VK_INDEX_TYPE_UINT16 ? 2u : 4u);
        vkCmdDrawIndexed(c.cb,
                         o.index_count
                             ? o.index_count
                             : static_cast<uint32_t>(index_bytes.size() /
                                                     element),
                         1, o.first_index, o.vertex_offset, 0);
    } else {
        vkCmdDraw(c.cb, static_cast<uint32_t>(verts.size()), 1, 0, 0);
    }
    vkCmdEndRenderPass(c.cb);
    record_readback(c, t);
    VK_CHECK(vkEndCommandBuffer(c.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c.cb;
    VkResult r = vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        VK_CHECK(vkQueueWaitIdle(c.queue));
        if (pixels) *pixels = finish_readback(c, t);
    }
    if (o.indirect) {
        c.destroy_buffer(count_buf);
        c.destroy_buffer(indirect_buf);
    }
    if (o.indexed) c.destroy_buffer(ib);
    c.destroy_buffer(vb);
    return r;
}

template <typename T>
std::vector<uint8_t> index_bytes_of(const std::vector<T>& values) {
    std::vector<uint8_t> out(values.size() * sizeof(T));
    if (!values.empty())
        std::memcpy(out.data(), values.data(), out.size());
    return out;
}

std::vector<uint8_t> index_bytes_for(VkIndexType type,
                                     const std::vector<uint64_t>& values) {
    if (type == VK_INDEX_TYPE_UINT8_EXT) {
        std::vector<uint8_t> v(values.begin(), values.end());
        return index_bytes_of(v);
    }
    if (type == VK_INDEX_TYPE_UINT16) {
        std::vector<uint16_t> v(values.begin(), values.end());
        return index_bytes_of(v);
    }
    std::vector<uint32_t> v(values.begin(), values.end());
    return index_bytes_of(v);
}

void fill_quad(std::vector<V4PC>* verts, float r, float g, float b) {
    verts->clear();
    *verts = {vertex(-1, -1, r, g, b), vertex(1, -1, r, g, b),
              vertex(-1, 1, r, g, b), vertex(1, 1, r, g, b)};
}

void fill_split_quads(std::vector<V4PC>* verts) {
    *verts = {
        vertex(-1, -1, 1, 0, 0), vertex(0, -1, 1, 0, 0),
        vertex(-1, 1, 1, 0, 0), vertex(0, 1, 1, 0, 0),
        vertex(0, -1, 0, 1, 0), vertex(1, -1, 0, 1, 0),
        vertex(0, 1, 0, 1, 0), vertex(1, 1, 0, 1, 0)};
}

void fill_fan_split_quads(std::vector<V4PC>* verts) {
    *verts = {
        vertex(-1, -1, 1, 0, 0), vertex(0, -1, 1, 0, 0),
        vertex(0, 1, 1, 0, 0), vertex(-1, 1, 1, 0, 0),
        vertex(0, -1, 0, 1, 0), vertex(1, -1, 0, 1, 0),
        vertex(1, 1, 0, 1, 0), vertex(0, 1, 0, 1, 0)};
}

// A fresh device for one submit-failure test: a failed submit may leave the
// device lost, so these must not share the main test context.
VkResult one_shot_submit(const DrawOpts& o, const std::vector<V4PC>& verts,
                         const std::vector<uint8_t>& index_bytes,
                         VkPrimitiveTopology topo, bool restart) {
    VkDevice dev = VK_NULL_HANDLE;
    if (create_device_with_uint8(&dev) != VK_SUCCESS || !dev)
        return VK_ERROR_INITIALIZATION_FAILED;
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, t.rp, topo, restart, &pipe));
    DrawOpts opts = o;
    opts.topology = topo;
    opts.restart = restart;
    VkResult r = run_draw(c, t, pipe, verts, index_bytes, opts);
    vkDestroyPipeline(c.device, pipe, nullptr);
    destroy_target(c, t);
    c.destroy();
    return r;
}

VkResult one_shot_list_submit(const DrawOpts& o,
                              const std::vector<V4PC>& verts,
                              const std::vector<uint8_t>& index_bytes,
                              VkPrimitiveTopology topo, bool restart,
                              const ListDeviceOpts& opts = ListDeviceOpts{}) {
    VkDevice dev = VK_NULL_HANDLE;
    if (create_device_with_list_restart(opts, &dev) != VK_SUCCESS || !dev)
        return VK_ERROR_INITIALIZATION_FAILED;
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, t.rp, topo, restart, &pipe));
    DrawOpts draw = o;
    draw.topology = topo;
    draw.restart = restart;
    VkResult r = run_draw(c, t, pipe, verts, index_bytes, draw);
    vkDestroyPipeline(c.device, pipe, nullptr);
    destroy_target(c, t);
    c.destroy();
    return r;
}

bool test_format_properties() {
    const VkFormat vertex_formats[] = {
        VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT,
        VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT,
        VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32_SFLOAT,
        VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT,
        VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT,
        VK_FORMAT_R32G32B32A32_SINT};
    for (VkFormat f : vertex_formats) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g_phys, f, &fp);
        EXPECT((fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0,
               "supported vertex format advertises VERTEX_BUFFER_BIT");
    }
    for (VkFormat f : {VK_FORMAT_R8_SRGB, VK_FORMAT_R8_USCALED}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g_phys, f, &fp);
        EXPECT((fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) == 0,
               "unimplemented vertex format does not advertise vertex buffer");
    }
    return true;
}

// Restart disabled: reset value is an ordinary index on every topology/format.
bool test_disabled_positive(Ctx& c, Target& t, const std::string& outdir,
                            bool rtl_subset) {
    bool ok = true;
    const struct {
        VkIndexType type;
        uint64_t base;
        int32_t offset;
        uint32_t vbase;
        uint64_t reset;
    } formats[] = {
        {VK_INDEX_TYPE_UINT8_EXT, 0xFC, -0xFC, 0, 0xFF},
        {VK_INDEX_TYPE_UINT16, 0xFFFC, -0xFFFC, 0, 0xFFFF},
    };
    for (const auto& f : formats) {
        const bool is_u8 = f.type == VK_INDEX_TYPE_UINT8_EXT;
        // Strip: [base, base+1, base+2, reset] -> four ordinary indices
        // forming the full-screen red quad. A skipped reset loses half the
        // screen; an unstaged reset fails the draw.
        if (!rtl_subset || is_u8 || f.type == VK_INDEX_TYPE_UINT16) {
            std::vector<V4PC> verts;
            fill_quad(&verts, 1, 0, 0);
            std::vector<uint64_t> raw = {f.base, f.base + 1, f.base + 2,
                                         f.reset};
            std::vector<uint8_t> ib;
            if (is_u8) {
                std::vector<uint8_t> v(raw.begin(), raw.end());
                ib = index_bytes_of(v);
            } else {
                std::vector<uint16_t> v(raw.begin(), raw.end());
                ib = index_bytes_of(v);
            }
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            o.restart = false;
            o.index_type = f.type;
            o.vertex_offset = f.offset;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, false, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
            Stats s = analyze(px);
            EXPECT(r == VK_SUCCESS && s.red == 64 && s.other == 0 &&
                       s.green == 0 && s.blue == 0 && s.zero == 0,
                   "restart-disabled reset value renders as ordinary strip "
                   "index");
            if (rtl_subset) {
                write_dump(outdir, is_u8 ? "disabled_strip_u8.bin"
                                         : "disabled_strip_u16.bin",
                           px);
            }
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        if (rtl_subset) continue;
        const VkPrimitiveTopology topos[] = {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
            VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
        };
        for (VkPrimitiveTopology topo : topos) {
            std::vector<V4PC> verts;
            std::vector<uint64_t> raw;
            switch (topo) {
                case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
                    verts = {vertex(-0.875f, -0.875f, 1, 0, 0),
                             vertex(-0.625f, -0.875f, 1, 0, 0),
                             vertex(-0.375f, -0.875f, 1, 0, 0),
                             vertex(-0.125f, -0.875f, 1, 0, 0)};
                    raw = {f.base, f.base + 1, f.reset};
                    break;
                case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
                    verts = {vertex(3, 3, 1, 0, 0), vertex(3.5f, 3, 1, 0, 0),
                             vertex(-0.625f, -0.375f, 1, 0, 0),
                             vertex(0.625f, -0.375f, 1, 0, 0)};
                    raw = {f.base, f.base + 1, f.base + 2, f.reset};
                    break;
                case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
                    verts = {vertex(-0.625f, -0.375f, 1, 0, 0),
                             vertex(-0.625f, -0.375f, 1, 0, 0),
                             vertex(0.375f, -0.375f, 1, 0, 0),
                             vertex(0.375f, 0.375f, 1, 0, 0)};
                    raw = {f.base, f.base + 1, f.base + 2, f.reset};
                    break;
                case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
                    verts = {vertex(-1, -1, 1, 0, 0), vertex(1, -1, 1, 0, 0),
                             vertex(1, 1, 1, 0, 0), vertex(-1, 1, 1, 0, 0)};
                    raw = {f.base, f.base + 1, f.base + 2,
                           f.base, f.base + 2, f.reset};
                    break;
                default:  // TRIANGLE_FAN
                    verts = {vertex(-1, -1, 1, 0, 0), vertex(1, -1, 1, 0, 0),
                             vertex(1, 1, 1, 0, 0), vertex(-1, 1, 1, 0, 0)};
                    raw = {f.base, f.base + 1, f.base + 2, f.reset};
                    break;
            }
            std::vector<uint8_t> ib;
            if (is_u8) {
                std::vector<uint8_t> v(raw.begin(), raw.end());
                ib = index_bytes_of(v);
            } else {
                std::vector<uint16_t> v(raw.begin(), raw.end());
                ib = index_bytes_of(v);
            }
            DrawOpts o;
            o.topology = topo;
            o.restart = false;
            o.index_type = f.type;
            o.vertex_offset = f.offset;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, topo, false, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
            Stats s = analyze(px);
            if (topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
                topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) {
                EXPECT(r == VK_SUCCESS && s.red == 64 && s.other == 0,
                       "restart-disabled reset value renders as ordinary "
                       "fan/list index");
            } else if (topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) {
                EXPECT(r == VK_SUCCESS && s.red > 0 && s.zero > 0 &&
                           s.other == 0 && s.green == 0 && s.blue == 0,
                       "restart-disabled reset value renders as ordinary "
                       "line-strip index");
            } else {
                EXPECT(r == VK_SUCCESS && s.red > 0 && s.other == 0 &&
                           s.green == 0 && s.blue == 0,
                       "restart-disabled reset value renders as ordinary "
                       "point/line index");
            }
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
    }
    if (!rtl_subset) {
        // UINT32 reset value 0xFFFFFFFF is an ordinary index too; because it
        // would require a 4G-vertex staging range, the bounded backend must
        // reject loudly rather than silently treat it as a restart marker.
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint32_t> raw = {0, 1, 2, 0xFFFFFFFFu};
        DrawOpts o;
        o.index_type = VK_INDEX_TYPE_UINT32;
        o.restart = false;
        VkResult r = one_shot_submit(
            o, verts, index_bytes_of(raw),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS,
               "UINT32 0xFFFFFFFF restart-disabled is range/bounds rejected");
    }
    return ok;
}

// Restart enabled: reset markers split segments and never become vertices.
bool test_enabled_positive(Ctx& c, Target& t, const std::string& outdir,
                           bool rtl_subset) {
    const struct {
        VkIndexType type;
        std::vector<uint64_t> values;
    } formats[] = {
        {VK_INDEX_TYPE_UINT8_EXT, {0xFF, 0, 1, 2, 3, 0xFF, 0xFF, 4, 5, 6,
                                   7, 0xFF}},
        {VK_INDEX_TYPE_UINT16, {0xFFFF, 0, 1, 2, 3, 0xFFFF, 0xFFFF, 4, 5, 6,
                                7, 0xFFFF}},
        {VK_INDEX_TYPE_UINT32, {0xFFFFFFFFu, 0, 1, 2, 3, 0xFFFFFFFFu,
                                0xFFFFFFFFu, 4, 5, 6, 7, 0xFFFFFFFFu}},
    };
    for (const auto& f : formats) {
        auto bytes_for = [&](const std::vector<uint64_t>& vals) {
            std::vector<uint8_t> out;
            if (f.type == VK_INDEX_TYPE_UINT8_EXT) {
                std::vector<uint8_t> v(vals.begin(), vals.end());
                out = index_bytes_of(v);
            } else if (f.type == VK_INDEX_TYPE_UINT16) {
                std::vector<uint16_t> v(vals.begin(), vals.end());
                out = index_bytes_of(v);
            } else {
                std::vector<uint32_t> v(vals.begin(), vals.end());
                out = index_bytes_of(v);
            }
            return out;
        };
        std::vector<uint8_t> ib = bytes_for(f.values);
        // Strip restart with start/middle/consecutive/end resets: exact left
        // red / right green split.
        if (!rtl_subset || f.type == VK_INDEX_TYPE_UINT32) {
            std::vector<V4PC> verts;
            fill_split_quads(&verts);
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            o.restart = true;
            o.index_type = f.type;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
            EXPECT(r == VK_SUCCESS && split_image_ok(px),
                   "restart strip splits start/middle/consecutive/end "
                   "segments");
            if (rtl_subset && f.type == VK_INDEX_TYPE_UINT32)
                write_dump(outdir, "enabled_strip_u32.bin", px);
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        if (rtl_subset) continue;
        // Fan restart with the same boundary pattern.
        {
            std::vector<V4PC> verts;
            fill_fan_split_quads(&verts);
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
            o.restart = true;
            o.index_type = f.type;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
            EXPECT(r == VK_SUCCESS && split_image_ok(px),
                   "restart fan splits start/middle/consecutive/end "
                   "segments");
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        // Line-strip restart: reset splits a red row and a green row; if the
        // reset were consumed as an ordinary index the bridging segment would
        // interpolate red/green intermediate ("other") pixels.
        {
            std::vector<V4PC> verts = {
                vertex(-0.875f, -0.375f, 1, 0, 0),
                vertex(-0.125f, -0.375f, 1, 0, 0),
                vertex(0.125f, 0.375f, 0, 1, 0),
                vertex(0.875f, 0.375f, 0, 1, 0)};
            // Format-specific reset markers with start/consecutive/end
            // resets around two clean length-2 line segments.
            const uint64_t reset = f.type == VK_INDEX_TYPE_UINT8_EXT
                                       ? 0xFFu
                                       : (f.type == VK_INDEX_TYPE_UINT16
                                              ? 0xFFFFu
                                              : 0xFFFFFFFFu);
            std::vector<uint64_t> clean = {reset, 0, 1, reset, reset, 2, 3,
                                           reset};
            std::vector<uint8_t> lib = bytes_for(clean);
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
            o.restart = true;
            o.index_type = f.type;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, lib, o, &px);
            Stats s = analyze(px);
            EXPECT(r == VK_SUCCESS && s.red > 0 && s.green > 0 &&
                       s.other == 0,
                   "restart line strip keeps segment colours unmixed");
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        // All-reset strip: zero primitives, zero fragments, no fault.
        {
            std::vector<V4PC> verts;
            fill_quad(&verts, 1, 0, 0);
            std::vector<uint64_t> all_reset = {f.values[0], f.values[0],
                                               f.values[0]};
            std::vector<uint8_t> allb = bytes_for(all_reset);
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            o.restart = true;
            o.index_type = f.type;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, allb, o, &px);
            Stats s = analyze(px);
            EXPECT(r == VK_SUCCESS && s.zero == 64 && s.red == 0,
                   "all-reset strip generates no degenerate primitives");
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        // firstIndex + vertexOffset + restart: UINT8/UINT16 near-reset values
        // map to staged slots 0..2 across a reset marker.
        if (f.type != VK_INDEX_TYPE_UINT32) {
            std::vector<V4PC> verts;
            fill_split_quads(&verts);
            const bool u8 = f.type == VK_INDEX_TYPE_UINT8_EXT;
            const uint64_t base = u8 ? 0xFC : 0xFFFC;
            const uint64_t reset = u8 ? 0xFF : 0xFFFF;
            const int32_t voff = u8 ? -0xFC : -0xFFFC;
            std::vector<uint64_t> vals = {0xEE, 0xEE,
                                          base, base + 1, base + 2, reset,
                                          base, base + 1, base + 2};
            std::vector<uint8_t> fib = bytes_for(vals);
            DrawOpts o;
            o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
            o.restart = true;
            o.index_type = f.type;
            o.first_index = 2;
            o.index_count = 7;
            o.vertex_offset = voff;
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
            std::vector<uint8_t> px;
            VkResult r = run_draw(c, t, pipe, verts, fib, o, &px);
            Stats s = analyze(px);
            // Each 3-index segment is one triangle of the left quad; reset is
            // not fetched and firstIndex skips the two 0xEE entries.
            EXPECT(r == VK_SUCCESS && s.red > 0 && s.other == 0 &&
                       s.green == 0 && s.blue == 0,
                   "restart firstIndex/vertexOffset segment mapping");
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
    }
    return true;
}

bool test_indirect_positive(Ctx& c, Target& t, const std::string& outdir,
                            bool rtl_subset) {
    bool ok = true;
    // Indirect indexed, restart disabled, UINT8 0xFF as ordinary vertex.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint8_t> ib = index_bytes_of(
            std::vector<uint8_t>{0xFC, 0xFD, 0xFE, 0xFF});
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.restart = false;
        o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        o.indirect = true;
        o.indirect_first_index = 0;
        o.indirect_vertex_offset = -0xFC;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, o.topology, false, &pipe));
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red == 64 && s.other == 0,
               "indirect restart-disabled 0xFF ordinary index exact pixels");
        if (rtl_subset) write_dump(outdir, "indirect_disabled_u8.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    // Indirect indexed, restart enabled, UINT16 0xFFFF split with firstIndex.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint16_t> vals = {0xEEEE, 0xFFFF, 0, 1, 2, 3, 0xFFFF};
        std::vector<uint8_t> ib = index_bytes_of(vals);
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        o.indirect = true;
        o.indirect_first_index = 1;
        o.indirect_vertex_offset = 0;
        o.index_count = 6;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red == 64 && s.other == 0,
               "indirect UINT16 strip restart firstIndex exact pixels");
        if (rtl_subset) write_dump(outdir, "indirect_enabled_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    if (rtl_subset) return ok;
    // Indirect-count variant also reuses the same restart/index path.
    {
        std::vector<V4PC> verts;
        fill_split_quads(&verts);
        std::vector<uint8_t> ib = index_bytes_of(
            std::vector<uint8_t>{0xFF, 0, 1, 2, 3, 0xFF, 0xFF, 4, 5, 6, 7,
                                 0xFF});
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        o.indirect = true;
        o.indirect_count = true;
        o.indirect_first_index = 0;
        o.indirect_vertex_offset = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, o.topology, true, &pipe));
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        EXPECT(r == VK_SUCCESS && split_image_ok(px),
               "indirect-count restart strip splits segments exactly");
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    // Non-indexed draws ignore primitiveRestartEnable entirely.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        VkPipeline pipe_restart = VK_NULL_HANDLE;
        VkPipeline pipe_normal = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp,
                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true,
                               &pipe_restart));
        VK_CHECK(make_pipeline(c, t.rp,
                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false,
                               &pipe_normal));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.indexed = false;
        std::vector<uint8_t> none;
        std::vector<uint8_t> px_r, px_n;
        VkResult r1 = run_draw(c, t, pipe_restart, verts, none, o, &px_r);
        VkResult r2 = run_draw(c, t, pipe_normal, verts, none, o, &px_n);
        Stats s = analyze(px_r);
        EXPECT(r1 == VK_SUCCESS && r2 == VK_SUCCESS && px_r == px_n &&
                   s.red == 64,
               "non-indexed draw ignores primitiveRestartEnable");
        vkDestroyPipeline(c.device, pipe_restart, nullptr);
        vkDestroyPipeline(c.device, pipe_normal, nullptr);
    }
    // Indirect restart-disabled UINT32 0xFFFFFFFF must fail loudly.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint32_t> vals = {0, 1, 2, 0xFFFFFFFFu};
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.index_type = VK_INDEX_TYPE_UINT32;
        o.indirect = true;
        VkResult r = one_shot_submit(o, verts, index_bytes_of(vals),
                                     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                                     false);
        EXPECT(r != VK_SUCCESS,
               "indirect UINT32 restart-disabled 0xFFFFFFFF rejected");
    }
    return ok;
}

bool test_negative_matrix(Ctx& c, Target& t) {
    bool ok = true;
    // Restart on unsupported list topologies rejects at pipeline creation.
    const VkPrimitiveTopology list_topos[] = {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
    };
    for (VkPrimitiveTopology topo : list_topos) {
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, topo, true, &p);
        EXPECT(r != VK_SUCCESS && p == VK_NULL_HANDLE,
               "primitive restart on list topology rejected loudly");
    }
    // Supported strip topologies accept restart.
    for (VkPrimitiveTopology topo :
         {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
          VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
          VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
          VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY,
          VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY}) {
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = make_pipeline(c, t.rp, topo, true, &p);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
               "primitive restart on strip topology accepted");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
    }
    // Misaligned UINT16/UINT32 binds and missing/invalid binds are dropped at
    // record time, preserving the prior valid binding.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint8_t> ib16 = index_bytes_of(
            std::vector<uint16_t>{0, 1, 2, 2, 1, 3});
        std::vector<uint8_t> ib8 =
            index_bytes_of(std::vector<uint8_t>{0, 1, 2, 2, 1, 3});
        Buffer vb = c.upload_buffer(sizeof(V4PC) * verts.size(),
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    verts.data(), sizeof(V4PC) * verts.size());
        Buffer b16 = c.upload_buffer(ib16.size(),
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                     ib16.data(), ib16.size());
        Buffer b8 = c.upload_buffer(ib8.size(),
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                    ib8.data(), ib8.size());
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               false, &pipe));
        c.begin();
        begin_pass(c, t);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdBindIndexBuffer(c.cb, b16.buffer, 0, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer(c.cb, b8.buffer, 1, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer(c.cb, b8.buffer, 1, VK_INDEX_TYPE_UINT32);
        vkCmdBindIndexBuffer(c.cb, VK_NULL_HANDLE, 0,
                             VK_INDEX_TYPE_UINT8_EXT);
        vkCmdBindIndexBuffer(c.cb, b8.buffer, ib8.size() + 1,
                             VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(c.cb, 6, 1, 0, 0, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, t);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(c.queue));
        std::vector<uint8_t> px = finish_readback(c, t);
        Stats s = analyze(px);
        EXPECT(s.red == 64,
               "rejected UINT16/UINT32/UINT8 binds preserve valid binding");
        c.destroy_buffer(vb);
        c.destroy_buffer(b16);
        c.destroy_buffer(b8);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    // UINT8 odd offset bind is valid and draws.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint8_t> raw = {0xAA, 0xAA, 0xAA,
                                    0xFC, 0xFD, 0xFE, 0xFF};
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        o.restart = false;
        o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        o.vertex_offset = -0xFC;
        // Bind offset 3 by crafting the buffer with 3 leading bytes and using
        // direct bind in a small custom sequence.
        Buffer vb = c.upload_buffer(sizeof(V4PC) * verts.size(),
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    verts.data(), sizeof(V4PC) * verts.size());
        Buffer ib = c.upload_buffer(raw.size(),
                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                    raw.data(), raw.size());
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, o.topology, false, &pipe));
        c.begin();
        begin_pass(c, t);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdBindIndexBuffer(c.cb, ib.buffer, 3, VK_INDEX_TYPE_UINT8_EXT);
        vkCmdDrawIndexed(c.cb, 4, 1, 0, o.vertex_offset, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, t);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(c.queue));
        Stats s = analyze(finish_readback(c, t));
        EXPECT(s.red == 64, "UINT8 odd-byte index offset draws correctly");
        c.destroy_buffer(vb);
        c.destroy_buffer(ib);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    // Restart-disabled reset values are bounds/range checked, not exempt.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        DrawOpts o;
        o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        std::vector<uint8_t> i8 = index_bytes_of(
            std::vector<uint8_t>{0, 1, 2, 0xFF});
        VkResult r = one_shot_submit(
            o, verts, i8, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS,
               "UINT8 0xFF restart-disabled vertex bounds rejected");
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> i16 = index_bytes_of(
            std::vector<uint16_t>{0, 1, 2, 0xFFFF});
        r = one_shot_submit(o, verts, i16,
                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS,
               "UINT16 0xFFFF restart-disabled vertex bounds rejected");
        // Same index buffer succeeds when restart is enabled (reset skipped).
        r = one_shot_submit(o, verts, i16,
                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true);
        EXPECT(r == VK_SUCCESS,
               "UINT16 0xFFFF restart-enabled skips reset without fetch");
    }
    // Index range/overflow negatives for all three index types.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        for (VkIndexType type :
             {VK_INDEX_TYPE_UINT8_EXT, VK_INDEX_TYPE_UINT16,
              VK_INDEX_TYPE_UINT32}) {
            DrawOpts o;
            o.index_type = type;
            // Declared buffer holds only 3 indices; draw firstIndex/count
            // extends outside it.
            std::vector<uint8_t> ib;
            if (type == VK_INDEX_TYPE_UINT8_EXT)
                ib = index_bytes_of(std::vector<uint8_t>{0, 1, 2});
            else if (type == VK_INDEX_TYPE_UINT16)
                ib = index_bytes_of(std::vector<uint16_t>{0, 1, 2});
            else
                ib = index_bytes_of(std::vector<uint32_t>{0, 1, 2});
            VkDevice dev = VK_NULL_HANDLE;
            VK_CHECK(create_device_with_uint8(&dev));
            Ctx nc;
            nc.attach(dev);
            Target nt;
            make_target(nc, &nt);
            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(make_pipeline(nc, nt.rp,
                                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
                                   false, &pipe));
            Buffer vb = nc.upload_buffer(sizeof(V4PC) * verts.size(),
                                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                         verts.data(),
                                         sizeof(V4PC) * verts.size());
            Buffer idx = nc.upload_buffer(ib.size(),
                                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                          ib.data(), ib.size());
            nc.begin();
            begin_pass(nc, nt);
            vkCmdBindPipeline(nc.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(nc.cb, 0, 1, &vb.buffer, &off);
            vkCmdBindIndexBuffer(nc.cb, idx.buffer, 0, type);
            vkCmdDrawIndexed(nc.cb, 4, 1, 0, 0, 0);
            vkCmdEndRenderPass(nc.cb);
            VK_CHECK(vkEndCommandBuffer(nc.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &nc.cb;
            VkResult r = vkQueueSubmit(nc.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(r != VK_SUCCESS,
                   "index range past bound buffer fails submit loudly");
            nc.destroy_buffer(vb);
            nc.destroy_buffer(idx);
            vkDestroyPipeline(nc.device, pipe, nullptr);
            destroy_target(nc, nt);
            nc.destroy();
        }
        // firstIndex overflow for a small valid buffer.
        DrawOpts first_o;
        first_o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        first_o.first_index = 0xFFFFFFFFu;
        VkResult r = one_shot_submit(
            first_o, verts,
            index_bytes_of(std::vector<uint8_t>{0, 1, 2}),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS,
               "firstIndex + indexCount overflow fails submit loudly");
    }
    // Negative vertexOffset and 32-bit effective-index overflow.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        DrawOpts o;
        o.index_type = VK_INDEX_TYPE_UINT8_EXT;
        o.vertex_offset = -1;
        std::vector<uint8_t> i8 =
            index_bytes_of(std::vector<uint8_t>{0, 1, 2, 3});
        VkResult r = one_shot_submit(
            o, verts, i8, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS, "negative effective vertex index rejected");
        o.index_type = VK_INDEX_TYPE_UINT32;
        o.vertex_offset = 1;
        std::vector<uint8_t> i32 =
            index_bytes_of(std::vector<uint32_t>{0, 1, 2, 0xFFFFFFFFu});
        r = one_shot_submit(o, verts, i32,
                            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
        EXPECT(r != VK_SUCCESS,
               "effective vertex index > 0xFFFFFFFF rejected");
    }
    // Out-of-range index buffer bind preserves prior binding (already tested)
    // and missing index buffer draw leaves target clear.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               false, &pipe));
        Buffer vb = c.upload_buffer(sizeof(V4PC) * verts.size(),
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    verts.data(), sizeof(V4PC) * verts.size());
        c.begin();
        begin_pass(c, t);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDrawIndexed(c.cb, 3, 1, 0, 0, 0);
        vkCmdEndRenderPass(c.cb);
        record_readback(c, t);
        VK_CHECK(vkEndCommandBuffer(c.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cb;
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(c.queue));
        Stats s = analyze(finish_readback(c, t));
        EXPECT(s.zero == 64, "missing index buffer draw leaves target clear");
        c.destroy_buffer(vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }
    return ok;
}

bool test_extension_and_device_gating() {
    // Extension metadata and feature query consistency.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    uint32_t spec_version = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_primitive_topology_list_restart") == 0) {
            found = true;
            spec_version = e.specVersion;
        }
    }
    EXPECT(found && spec_version == 1,
           "VK_EXT_primitive_topology_list_restart advertised at spec 1");

    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
    plr.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &plr;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2);
    EXPECT(plr.primitiveTopologyListRestart == VK_TRUE,
           "primitiveTopologyListRestart advertised true");
    EXPECT(plr.primitiveTopologyPatchListRestart == VK_FALSE,
           "primitiveTopologyPatchListRestart advertised false");

    // Requesting the feature without enabling its extension fails loudly.
    {
        ListDeviceOpts o;
        o.list_extension = false;
        o.list_feature = true;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_device_with_list_restart(o, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT && d == VK_NULL_HANDLE,
               "primitiveTopologyListRestart requires the extension");
        if (d) vkDestroyDevice(d, nullptr);
    }
    // Patch-list restart feature is outside the supported topology set.
    {
        ListDeviceOpts o;
        o.list_extension = true;
        o.list_feature = false;
        o.patch_list_feature = true;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_device_with_list_restart(o, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT && d == VK_NULL_HANDLE,
               "primitiveTopologyPatchListRestart rejected at device create");
        if (d) vkDestroyDevice(d, nullptr);
    }
    // Extension enabled but feature disabled: list restart stays rejected
    // while core strip restart remains available.
    {
        ListDeviceOpts o;
        o.list_extension = true;
        o.list_feature = false;
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device_with_list_restart(o, &d));
        Ctx c;
        c.attach(d);
        Target t;
        make_target(c, &t);
        const VkPrimitiveTopology list_topos[] = {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        };
        for (VkPrimitiveTopology topo : list_topos) {
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(make_pipeline(c, t.rp, topo, true, &p) != VK_SUCCESS &&
                       p == VK_NULL_HANDLE,
                   "list restart rejected while feature disabled");
            if (p) vkDestroyPipeline(c.device, p, nullptr);
        }
        VkPipeline strip = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp,
                             VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true,
                             &strip) == VK_SUCCESS && strip != VK_NULL_HANDLE,
               "strip restart accepted while list feature disabled");
        if (strip) vkDestroyPipeline(c.device, strip, nullptr);
        destroy_target(c, t);
        c.destroy();
    }
    // Feature chain nested under VkPhysicalDeviceFeatures2 and direct pNext
    // both enable list restart; patch-list topology creation still rejects.
    {
        ListDeviceOpts o;
        o.list_extension = true;
        o.list_feature = true;
        o.uint8_feature = false;
        o.nested_features2 = true;
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device_with_list_restart(o, &d));
        Ctx c;
        c.attach(d);
        Target t;
        make_target(c, &t);
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                             true, &p) == VK_SUCCESS && p != VK_NULL_HANDLE,
               "list restart accepted via Features2 pNext chain");
        if (p) vkDestroyPipeline(c.device, p, nullptr);
        p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, true,
                             &p) != VK_SUCCESS && p == VK_NULL_HANDLE,
               "patch-list topology with restart rejected loudly");
        p = VK_NULL_HANDLE;
        EXPECT(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, false,
                             &p) != VK_SUCCESS && p == VK_NULL_HANDLE,
               "patch-list topology rejected loudly");
        destroy_target(c, t);
        c.destroy();
    }
    return true;
}

bool test_list_restart_positive(const std::string& outdir, bool rtl_subset) {
    ListDeviceOpts dopts;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_with_list_restart(dopts, &dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);

    // Triangle list restart across index formats: complete primitives in
    // each segment render the red/green split; resets at start/middle/
    // consecutive/end positions are never fetched.
    const VkIndexType triangle_types[] = {VK_INDEX_TYPE_UINT8_EXT,
                                          VK_INDEX_TYPE_UINT16,
                                          VK_INDEX_TYPE_UINT32};
    for (VkIndexType type : triangle_types) {
        if (rtl_subset && type != VK_INDEX_TYPE_UINT16) continue;
        const uint64_t reset =
            type == VK_INDEX_TYPE_UINT8_EXT
                ? 0xFFu
                : (type == VK_INDEX_TYPE_UINT16 ? 0xFFFFu : 0xFFFFFFFFu);
        std::vector<V4PC> verts;
        fill_split_quads(&verts);
        // Include an incomplete middle segment referencing vertex 8 (outside
        // the staged 0..7 range) between the complete red/green segments: its
        // two indices must be discarded without fetching a vertex or faulting.
        std::vector<uint64_t> vals = {
            reset, 0, 1, 2, 1, 3, 2, reset, 8, 8, reset, reset,
            4,     5, 6, 5, 7, 6, reset};
        std::vector<uint8_t> ib = index_bytes_for(type, vals);
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               true, &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        o.restart = true;
        o.index_type = type;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        EXPECT(r == VK_SUCCESS && split_image_ok(px),
               "triangle list restart splits list segments exactly");
        if (rtl_subset) write_dump(outdir, "list_triangle_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Incomplete trailing list segment is discarded, and an all-reset list
    // produces no primitives.
    {
        std::vector<V4PC> verts;
        fill_split_quads(&verts);
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0, 1, 2, 0xFFFF, 4, 5});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               true, &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red > 0 && s.green == 0 &&
                   s.blue == 0 && s.other == 0,
               "incomplete list segment after reset is discarded");
        vkDestroyPipeline(c.device, pipe, nullptr);

        std::vector<uint8_t> all_reset = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0xFFFF, 0xFFFF, 0xFFFF});
        pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               true, &pipe));
        r = run_draw(c, t, pipe, verts, all_reset, o, &px);
        s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.zero == 64 && s.red == 0,
               "all-reset list generates no primitives");
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Line list restart: reset separates red and green horizontal segments.
    {
        std::vector<V4PC> verts = {
            vertex(-0.875f, -0.375f, 1, 0, 0),
            vertex(-0.125f, -0.375f, 1, 0, 0),
            vertex(0.125f, 0.375f, 0, 1, 0),
            vertex(0.875f, 0.375f, 0, 1, 0)};
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0xFFFF, 0, 1, 0xFFFF, 0xFFFF, 2, 3,
                                   0xFFFF});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, true,
                               &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red > 0 && s.green > 0 &&
                   s.blue == 0 && s.other == 0,
               "line list restart keeps segment colours unmixed");
        if (rtl_subset) write_dump(outdir, "list_line_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Line list with adjacency restart: four-vertex [adj,v0,v1,adj]
    // primitives split at resets; main slots 1,2 rasterize and adjacency
    // slot colours never leak into the target.
    {
        std::vector<V4PC> verts = {
            vertex(-0.875f, -0.375f, 0, 0, 1),
            vertex(-0.875f, -0.375f, 1, 0, 0),
            vertex(-0.125f, -0.375f, 1, 0, 0),
            vertex(-0.125f, -0.375f, 0, 0, 1),
            vertex(0.125f, 0.375f, 0, 0, 1),
            vertex(0.125f, 0.375f, 0, 1, 0),
            vertex(0.875f, 0.375f, 0, 1, 0),
            vertex(0.875f, 0.375f, 0, 0, 1)};
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16,
            {0xFFFF, 0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7, 0xFFFF});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(
            c, t.rp, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY, true,
            &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red > 0 && s.green > 0 &&
                   s.blue == 0 && s.other == 0,
               "line-list adjacency restart rasterizes only main segments");
        if (rtl_subset) write_dump(outdir, "list_line_adj_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Triangle list with adjacency restart: six-vertex windows split at
    // resets; main slots 0,2,4 render the red/green split and the on-screen
    // blue adjacency vertex never rasterizes.
    {
        std::vector<V4PC> verts;
        fill_split_quads(&verts);
        verts.push_back(vertex(0.0f, 0.0f, 0, 0, 1));
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16,
            {0xFFFF, 0, 8, 1, 8, 2, 8, 1, 8, 3, 8, 2, 8, 0xFFFF,
             4,      8, 5, 8, 6, 8, 5, 8, 7, 8, 6, 8, 0xFFFF});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(
            c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
            true, &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && split_image_ok(px) && s.red > 0 &&
                   s.green > 0 && s.blue == 0 && s.other == 0,
               "triangle-list adjacency restart rasterizes main triangles");
        if (rtl_subset)
            write_dump(outdir, "list_triangle_adj_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Point list restart: one red and one green pixel with reset markers
    // between and around them.
    {
        std::vector<V4PC> verts = {
            vertex(-0.375f, -0.375f, 1, 0, 0),
            vertex(0.375f, 0.375f, 0, 1, 0)};
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0xFFFF, 0, 0xFFFF, 0xFFFF, 1, 0xFFFF});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
                               true, &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        Stats s = analyze(px);
        EXPECT(r == VK_SUCCESS && s.red == 1 && s.green == 1 &&
                   s.blue == 0 && s.other == 0,
               "point list restart renders only non-reset points");
        if (rtl_subset) write_dump(outdir, "list_point_u16.bin", px);
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    // Indexed-indirect list restart uses the same prepare_draw_inputs path.
    if (!rtl_subset) {
        std::vector<V4PC> verts;
        fill_split_quads(&verts);
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16,
            {0xFFFF, 0, 1, 2, 1, 3, 2, 0xFFFF, 0xFFFF,
             4,      5, 6, 5, 7, 6, 0xFFFF});
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, t.rp, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               true, &pipe));
        DrawOpts o;
        o.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        o.restart = true;
        o.index_type = VK_INDEX_TYPE_UINT16;
        o.indirect = true;
        o.indirect_first_index = 0;
        o.indirect_vertex_offset = 0;
        std::vector<uint8_t> px;
        VkResult r = run_draw(c, t, pipe, verts, ib, o, &px);
        EXPECT(r == VK_SUCCESS && split_image_ok(px),
               "indirect triangle-list restart splits segments exactly");
        vkDestroyPipeline(c.device, pipe, nullptr);
    }

    destroy_target(c, t);
    c.destroy();
    return true;
}

bool test_list_restart_negative() {
    // Out-of-range non-reset index inside a complete list segment rejects
    // loudly even with restart enabled.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0, 1, 2, 0xFFFF, 999, 999, 999});
        DrawOpts o;
        o.index_type = VK_INDEX_TYPE_UINT16;
        VkResult r = one_shot_list_submit(
            o, verts, ib, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
        EXPECT(r != VK_SUCCESS,
               "list restart out-of-range vertex index rejected");
    }
    // Draw index range extending past the bound list index buffer rejects.
    {
        std::vector<V4PC> verts;
        fill_quad(&verts, 1, 0, 0);
        std::vector<uint8_t> ib = index_bytes_for(
            VK_INDEX_TYPE_UINT16, {0, 1, 2, 0xFFFF, 0, 1, 2});
        DrawOpts o;
        o.index_type = VK_INDEX_TYPE_UINT16;
        o.index_count = 8;
        VkResult r = one_shot_list_submit(
            o, verts, ib, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
        EXPECT(r != VK_SUCCESS,
               "list restart truncated index range rejected");
    }
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &g_instance));
    uint32_t count = 1;
    VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    EXPECT(count == 1, "exactly one physical device");
    vkGetPhysicalDeviceMemoryProperties(g_phys, &g_mem);

    const bool rtl_subset =
        std::getenv("AURORA_VK_PRIMITIVE_RESTART_RTL") != nullptr;
    const char* out_env = std::getenv("AURORA_VK_PRIMITIVE_RESTART_OUT");
    const std::string outdir = out_env ? std::string(out_env) : std::string();

    bool ok = test_format_properties();
    ok = test_extension_and_device_gating() && ok;

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device_with_uint8(&dev));
    Ctx c;
    c.attach(dev);
    Target t;
    make_target(c, &t);
    ok = test_disabled_positive(c, t, outdir, rtl_subset) && ok;
    ok = test_enabled_positive(c, t, outdir, rtl_subset) && ok;
    ok = test_indirect_positive(c, t, outdir, rtl_subset) && ok;
    ok = test_negative_matrix(c, t) && ok;
    destroy_target(c, t);
    c.destroy();
    ok = test_list_restart_positive(outdir, rtl_subset) && ok;
    ok = test_list_restart_negative() && ok;
    vkDestroyInstance(g_instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_primitive_restart: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_primitive_restart: PASS%s\n",
                rtl_subset ? " (RTL subset)" : "");
    return 0;
}
