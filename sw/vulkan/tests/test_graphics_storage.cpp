// Vulkan core graphics-stage storage and early-fragment-test semantics.
//
// Verifies:
//   * fragmentStoresAndAtomics / vertexPipelineStoresAndAtomics are advertised
//     and accepted at device creation;
//   * vertex-stage and fragment-stage SSBO stores, SSBO atomics and storage-
//     image atomics/stores execute for exactly the live invocations (padded
//     workgroup lanes must not produce side effects);
//   * SPIR-V EarlyFragmentTests performs depth/stencil tests, depth/stencil
//     writes and occlusion sample counting before fragment shading, ignores
//     FragDepth writes, and suppresses shader side effects for failing
//     fragments, while late-Z semantics execute the shader for all rasterized
//     fragments;
//   * vkCmdClearAttachments clears a bounded attachment rectangle;
//   * an explicit dump supports a byte-exact RefBackend vs RTL differential.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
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

constexpr uint32_t kW = 7;
constexpr uint32_t kH = 3;
constexpr uint32_t kPixels = kW * kH;

std::vector<uint8_t> g_dump;

void dump_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    g_dump.insert(g_dump.end(), b, b + n);
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t read_u32(const std::vector<uint8_t>& b, size_t off = 0) {
    uint32_t w = 0;
    std::memcpy(&w, b.data() + off, 4);
    return w;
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
        VkPhysicalDeviceFeatures feats{};
        vkGetPhysicalDeviceFeatures(phys, &feats);
        EXPECT(feats.fragmentStoresAndAtomics == VK_TRUE &&
                   feats.vertexPipelineStoresAndAtomics == VK_TRUE,
               "graphics-stage storage/atomic features advertised");
        EXPECT(feats.shaderStorageImageExtendedFormats == VK_TRUE,
               "shaderStorageImageExtendedFormats advertised");
        VkPhysicalDeviceFeatures enabled{};
        enabled.fragmentStoresAndAtomics = VK_TRUE;
        enabled.vertexPipelineStoresAndAtomics = VK_TRUE;
        enabled.shaderStorageImageExtendedFormats = VK_TRUE;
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
        dci.pEnabledFeatures = &enabled;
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
    VkDeviceSize size = 0;
};

bool create_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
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
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memset(mapped, 0, static_cast<size_t>(size));
    vkUnmapMemory(ctx.device, out->memory);
    out->size = size;
    return true;
}

std::vector<uint8_t> read_buffer(Ctx& ctx, const Buffer& b) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(static_cast<size_t>(b.size), 0);
    if (vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, static_cast<size_t>(b.size));
        vkUnmapMemory(ctx.device, b.memory);
    } else {
        ++g_failures;
    }
    return out;
}

void write_buffer(Ctx& ctx, const Buffer& b, const void* src, size_t bytes) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(ctx.device, b.memory);
    } else {
        ++g_failures;
    }
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t bpp = 4;
};

bool create_image(Ctx& ctx, Image* out, uint32_t w, uint32_t h,
                  VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect, VkImageLayout layout) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = layout;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memset(mapped, 0, req.size);
    vkUnmapMemory(ctx.device, out->memory);
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->bpp = (format == VK_FORMAT_D24_UNORM_S8_UINT) ? 4 : 4;
    return true;
}

std::vector<uint8_t> read_image(Ctx& ctx, const Image& img, size_t bytes) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(bytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, bytes);
        vkUnmapMemory(ctx.device, img.memory);
    } else {
        ++g_failures;
    }
    return out;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkShaderModule load_module(Ctx& ctx, const std::string& name) {
    std::vector<uint8_t> blob =
        read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    VkShaderModule m = VK_NULL_HANDLE;
    if (blob.empty()) {
        ++g_failures;
        return m;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

void bind_storage_descriptors(Ctx& ctx, VkDescriptorSet set,
                              const Buffer& vcount, const Buffer& fcount,
                              const Image& fimage, const Image& color_image,
                              const Image& vimage, const Buffer& vout,
                              const Buffer& fout) {
    VkDescriptorBufferInfo bufs[4] = {
        {vout.buffer, 0, vout.size},
        {vcount.buffer, 0, 16},
        {fout.buffer, 0, fout.size},
        {fcount.buffer, 0, 16},
    };
    const uint32_t buf_bindings[4] = {0, 1, 2, 3};
    VkDescriptorImageInfo imgs[3] = {
        {nullptr, fimage.view, VK_IMAGE_LAYOUT_GENERAL},
        {nullptr, color_image.view, VK_IMAGE_LAYOUT_GENERAL},
        {nullptr, vimage.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const uint32_t img_bindings[3] = {4, 5, 6};
    VkWriteDescriptorSet w[7]{};
    for (int i = 0; i < 4; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = buf_bindings[i];
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bufs[i];
    }
    for (int i = 0; i < 3; ++i) {
        w[4 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[4 + i].dstSet = set;
        w[4 + i].dstBinding = img_bindings[i];
        w[4 + i].descriptorCount = 1;
        w[4 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[4 + i].pImageInfo = &imgs[i];
    }
    vkUpdateDescriptorSets(ctx.device, 7, w, 0, nullptr);
}

bool make_pipeline_layout(Ctx& ctx, VkDescriptorSetLayout* layout,
                          VkPipelineLayout* pl, VkDescriptorPool* pool,
                          VkDescriptorSet* set) {
    VkDescriptorSetLayoutBinding bindings[7]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                   nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                   VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 7;
    sli.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, pl));
    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
    };
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = *pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, set));
    return true;
}

struct PipelineOptions {
    bool depth_test = false;
    bool depth_write = false;
    VkCompareOp compare = VK_COMPARE_OP_LESS;
    bool stencil_test = false;
    uint8_t stencil_ref = 0;
    bool with_depth = true;
};

bool create_graphics_pipeline(Ctx& ctx, VkPipelineLayout layout,
                              const char* vs_name, const char* fs_name,
                              const PipelineOptions& o, VkPipeline* out) {
    VkShaderModule vs = load_module(ctx, vs_name);
    VkShaderModule fs = load_module(ctx, fs_name);
    if (!vs || !fs) return false;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription bind{0, 16,
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr{
        0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 1;
    vis.pVertexAttributeDescriptions = &attr;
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
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = o.compare;
    ds.stencilTestEnable = o.stencil_test ? VK_TRUE : VK_FALSE;
    ds.front.compareOp = VK_COMPARE_OP_EQUAL;
    ds.front.reference = o.stencil_ref;
    ds.front.compareMask = 0xFF;
    ds.front.writeMask = 0;
    ds.front.failOp = VK_STENCIL_OP_KEEP;
    ds.front.depthFailOp = VK_STENCIL_OP_KEEP;
    ds.front.passOp = VK_STENCIL_OP_KEEP;
    ds.back = ds.front;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &cf;
    if (o.with_depth) {
        pri.depthAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        pri.stencilAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT;
    }
    VkGraphicsPipelineCreateInfo gpi{};
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.pNext = &pri;
    gpi.stageCount = 2;
    gpi.pStages = stages;
    gpi.pVertexInputState = &vis;
    gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps;
    gpi.pRasterizationState = &rs;
    gpi.pMultisampleState = &ms;
    gpi.pDepthStencilState = &ds;
    gpi.pColorBlendState = &cbs;
    gpi.layout = layout;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &gpi, nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "pipeline %s/%s failed: %d\n", vs_name,
                     fs_name, static_cast<int>(r));
        ++g_failures;
        return false;
    }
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

void begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(ctx.cb, &bi);
}

std::vector<uint8_t> make_quad_vertices() {
    const float quad[6][4] = {
        {-1, -1, 0.25f, 1}, {1, -1, 0.25f, 1}, {1, 1, 0.25f, 1},
        {-1, -1, 0.25f, 1}, {1, 1, 0.25f, 1},  {-1, 1, 0.25f, 1},
    };
    std::vector<uint8_t> bytes(sizeof(quad));
    std::memcpy(bytes.data(), quad, sizeof(quad));
    return bytes;
}

std::vector<uint8_t> make_split_depth_vertices() {
    // Left 3 pixels (x in [-1, -1/7]) at z=0.25; right 4 pixels at z=0.75.
    const float l = -1.0f / 7.0f;
    const float v[12][4] = {
        {-1, -1, 0.25f, 1}, {l, -1, 0.25f, 1}, {l, 1, 0.25f, 1},
        {-1, -1, 0.25f, 1}, {l, 1, 0.25f, 1},  {-1, 1, 0.25f, 1},
        {l, -1, 0.75f, 1},  {1, -1, 0.75f, 1},  {1, 1, 0.75f, 1},
        {l, -1, 0.75f, 1},  {1, 1, 0.75f, 1},   {l, 1, 0.75f, 1},
    };
    std::vector<uint8_t> bytes(sizeof(v));
    std::memcpy(bytes.data(), v, sizeof(v));
    return bytes;
}

bool test_storage(Ctx& ctx, VkDescriptorSetLayout dsl,
                  VkPipelineLayout layout, VkDescriptorSet set,
                  Buffer* vb) {
    Buffer vout, vcount, fout, fcount;
    Image fimage, color_image, vimage, attachment;
    if (!create_buffer(ctx, 6 * 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &vout) ||
        !create_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       &vcount) ||
        !create_buffer(ctx, kPixels * 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &fout) ||
        !create_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       &fcount) ||
        !create_image(ctx, &fimage, kW, kH, VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_image(ctx, &vimage, kW, kH, VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_image(ctx, &color_image, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_image(ctx, &attachment, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED))
        return false;
    bind_storage_descriptors(ctx, set, vcount, fcount, fimage, color_image,
                             vimage, vout, fout);
    PipelineOptions po;
    po.with_depth = false;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, layout, "gfx_storage.vert.spv",
                                  "gfx_storage.frag.spv", po, &pipe))
        return false;
    begin_cb(ctx);
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = attachment.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                            0, 1, &set, 0, nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb->buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> vdata = read_buffer(ctx, vout);
    std::vector<uint8_t> vc = read_buffer(ctx, vcount);
    std::vector<uint8_t> fdata = read_buffer(ctx, fout);
    std::vector<uint8_t> fc = read_buffer(ctx, fcount);
    std::vector<uint8_t> fimg = read_image(ctx, fimage, kPixels * 4);
    std::vector<uint8_t> vimg = read_image(ctx, vimage, kPixels * 4);
    std::vector<uint8_t> cimg = read_image(ctx, color_image, kPixels * 4);
    std::vector<uint8_t> outimg = read_image(ctx, attachment, kPixels * 4);
    EXPECT(read_u32(vc) == 6,
           "vertex SSBO atomic executes for exactly the 6 live vertices");
    EXPECT(read_u32(fc) == kPixels,
           "fragment SSBO atomic executes for exactly the 21 live pixels");
    bool vout_ok = true;
    for (uint32_t i = 0; i < 6; ++i) {
        const size_t o = i * 16;
        vout_ok = vout_ok && read_u32(vdata, o) == i &&
                   read_u32(vdata, o + 4) == i + 1 &&
                   read_u32(vdata, o + 8) == i + 2 &&
                   read_u32(vdata, o + 12) == 0x600DF00Du;
    }
    EXPECT(vout_ok, "vertex SSBO stores exact per-vertex records");
    bool fout_ok = true, fimg_ok = true, vimg_ok = true, cimg_ok = true;
    bool out_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t idx = y * kW + x;
            const size_t o = idx * 16;
            fout_ok = fout_ok && read_u32(fdata, o) == 7 &&
                       read_u32(fdata, o + 4) == 0 &&
                       read_u32(fdata, o + 8) == idx &&
                       read_u32(fdata, o + 12) == 0x12345678u;
            fimg_ok = fimg_ok && read_u32(fimg, idx * 4) == 1;
            vimg_ok = vimg_ok && read_u32(vimg, idx * 4) ==
                                      ((y == 0 && x < 6) ? 1u : 0u);
            const uint8_t* cp = cimg.data() + idx * 4;
            cimg_ok = cimg_ok && cp[0] >= 63 && cp[0] <= 64 &&
                       cp[1] == 0 && cp[2] >= 127 && cp[2] <= 128 &&
                       cp[3] == 255;
            const uint8_t* op = outimg.data() + idx * 4;
            out_ok = out_ok && op[0] >= 63 && op[0] <= 64 &&
                     op[1] >= 127 && op[1] <= 128 &&
                     op[2] >= 191 && op[2] <= 192 && op[3] == 255;
        }
    }
    EXPECT(fout_ok, "fragment SSBO stores exact records");
    EXPECT(fimg_ok, "fragment R32 storage-image atomics exact");
    EXPECT(vimg_ok, "vertex R32 storage-image atomics exact (no padded lanes)");
    EXPECT(cimg_ok, "fragment RGBA8 storage-image stores exact");
    EXPECT(out_ok, "storage shader colour output exact");
    dump_bytes(vdata.data(), 96);
    dump_bytes(vc.data(), 4);
    dump_bytes(fdata.data(), fout.size);
    dump_bytes(fc.data(), 4);
    dump_bytes(vimg.data(), vimg.size());
    dump_bytes(fimg.data(), fimg.size());
    dump_bytes(cimg.data(), cimg.size());
    dump_bytes(outimg.data(), outimg.size());

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &attachment);
    destroy_image(ctx, &color_image);
    destroy_image(ctx, &vimage);
    destroy_image(ctx, &fimage);
    destroy_buffer(ctx, &fcount);
    destroy_buffer(ctx, &fout);
    destroy_buffer(ctx, &vcount);
    destroy_buffer(ctx, &vout);
    return true;
}

bool test_early_depth(Ctx& ctx, VkDescriptorSetLayout dsl,
                      VkPipelineLayout layout, VkDescriptorSet set,
                      Buffer* vb) {
    Buffer count;
    Image color, depth;
    if (!create_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       &count) ||
        !create_image(ctx, &color, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED) ||
        !create_image(ctx, &depth, kW, kH, VK_FORMAT_D24_UNORM_S8_UINT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED))
        return false;
    VkDescriptorBufferInfo bi{count.buffer, 0, 16};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    PipelineOptions po;
    po.depth_test = true;
    po.depth_write = true;
    po.compare = VK_COMPARE_OP_LESS;
    VkPipeline early_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, layout, "gfx_early.vert.spv",
                                  "gfx_early.frag.spv", po, &early_pipe))
        return false;
    std::vector<uint8_t> split = make_split_depth_vertices();
    write_buffer(ctx, *vb, split.data(), split.size());

    auto record_draw = [&](VkPipeline pipe, uint32_t vcount, float clear_depth,
                           uint8_t clear_stencil,
                           VkQueryPool qp = VK_NULL_HANDLE) {
        begin_cb(ctx);
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {clear_depth, clear_stencil};
        VkRenderingAttachmentInfo sa = da;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        ri.pStencilAttachment = &sa;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                layout, 0, 1, &set, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb->buffer, &off);
        if (qp) vkCmdBeginQuery(ctx.cb, qp, 0, 0);
        vkCmdDraw(ctx.cb, vcount, 1, 0, 0);
        if (qp) vkCmdEndQuery(ctx.cb, qp, 0);
        vkCmdEndRendering(ctx.cb);
    };

    record_draw(early_pipe, 12, 0.5f, 0);
    if (!submit(ctx)) return false;
    std::vector<uint8_t> cnt = read_buffer(ctx, count);
    std::vector<uint8_t> cimg = read_image(ctx, color, kPixels * 4);
    std::vector<uint8_t> dimg = read_image(ctx, depth, kPixels * 4);
    EXPECT(read_u32(cnt) == 9,
           "early depth test shades exactly the 9 passing fragments");
    bool color_ok = true, depth_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t idx = y * kW + x;
            const uint8_t* cp = cimg.data() + idx * 4;
            bool yellow = cp[0] == 255 && cp[1] == 255 && cp[2] == 0 &&
                          cp[3] == 255;
            bool clear = cp[0] == 0 && cp[1] == 0 && cp[2] == 0 &&
                         cp[3] == 255;
            color_ok = color_ok && (x < 3 ? yellow : clear);
            const uint32_t word = read_u32(dimg, idx * 4);
            const uint32_t d = word & 0xFFFFFFu;
            depth_ok = depth_ok && (x < 3 ? d < 0x800000u
                                          : d > 0x7FFFF0u);
        }
    }
    EXPECT(color_ok, "early depth test colour only for passing fragments");
    EXPECT(depth_ok, "early depth test writes passing depth values");
    dump_bytes(cnt.data(), 4);
    dump_bytes(cimg.data(), cimg.size());
    dump_bytes(dimg.data(), dimg.size());

    // Late-Z semantics: the shader (with SSBO atomic) runs for all fragments
    // even though only the left 9 pass the depth test.
    VkPipeline late_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, layout, "gfx_early.vert.spv",
                                  "gfx_late.frag.spv", po, &late_pipe))
        return false;
    uint32_t zero = 0;
    write_buffer(ctx, count, &zero, 4);
    record_draw(late_pipe, 12, 0.5f, 0);
    if (!submit(ctx)) return false;
    cnt = read_buffer(ctx, count);
    cimg = read_image(ctx, color, kPixels * 4);
    dimg = read_image(ctx, depth, kPixels * 4);
    EXPECT(read_u32(cnt) == kPixels,
           "late-Z shader executes all 21 fragments including depth failures");
    color_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* cp = cimg.data() + (y * kW + x) * 4;
            bool green = cp[0] == 0 && cp[1] == 255 && cp[2] == 0 &&
                         cp[3] == 255;
            bool clear = cp[0] == 0 && cp[1] == 0 && cp[2] == 0 &&
                         cp[3] == 255;
            color_ok = color_ok && (x < 3 ? green : clear);
        }
    }
    EXPECT(color_ok, "late-Z colour still masked by post-shader depth test");
    dump_bytes(cnt.data(), 4);
    dump_bytes(cimg.data(), cimg.size());
    dump_bytes(dimg.data(), dimg.size());

    // EarlyFragmentTests + FragDepth write + discard: depth test/write uses
    // interpolated depth (FragDepth ignored), the shader discards colour, and
    // the atomic executes for the passing fragments.
    VkPipeline discard_pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, layout, "gfx_early.vert.spv",
                                  "gfx_early_discard.frag.spv", po,
                                  &discard_pipe))
        return false;
    std::vector<uint8_t> quad = make_quad_vertices();
    write_buffer(ctx, *vb, quad.data(), quad.size());
    write_buffer(ctx, count, &zero, 4);
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qci.queryCount = 1;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &qpool));
    record_draw(discard_pipe, 6, 0.5f, 0, qpool);
    if (!submit(ctx)) return false;
    uint64_t qresult = 0;
    VK_CHECK(vkGetQueryPoolResults(
        ctx.device, qpool, 0, 1, sizeof(qresult), &qresult,
        sizeof(qresult),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    EXPECT(qresult == kPixels,
           "EarlyFragmentTests occlusion sample counting occurs before "
           "discard/shading");
    cnt = read_buffer(ctx, count);
    cimg = read_image(ctx, color, kPixels * 4);
    dimg = read_image(ctx, depth, kPixels * 4);
    EXPECT(read_u32(cnt) == kPixels,
           "early discard/FragDepth shader runs for all early-passing pixels");
    color_ok = true;
    depth_ok = true;
    for (uint32_t i = 0; i < kPixels; ++i) {
        const uint8_t* cp = cimg.data() + i * 4;
        color_ok = color_ok && cp[0] == 0 && cp[1] == 0 && cp[2] == 0 &&
                   cp[3] == 255;
        const uint32_t d = read_u32(dimg, i * 4) & 0xFFFFFFu;
        // Interpolated depth 0.25, not the discarded FragDepth 0.75.
        depth_ok = depth_ok && d > 0x3FFFF0u && d < 0x400010u;
    }
    EXPECT(color_ok, "early discard suppresses colour writes");
    EXPECT(depth_ok,
           "EarlyFragmentTests ignores FragDepth and writes interpolated depth");
    dump_bytes(cnt.data(), 4);
    dump_bytes(cimg.data(), cimg.size());
    dump_bytes(dimg.data(), dimg.size());
    dump_bytes(&qresult, 8);

    vkDestroyQueryPool(ctx.device, qpool, nullptr);
    vkDestroyPipeline(ctx.device, discard_pipe, nullptr);
    vkDestroyPipeline(ctx.device, late_pipe, nullptr);
    vkDestroyPipeline(ctx.device, early_pipe, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    destroy_buffer(ctx, &count);
    return true;
}

bool test_early_stencil(Ctx& ctx, VkDescriptorSetLayout dsl,
                        VkPipelineLayout layout, VkDescriptorSet set,
                        Buffer* vb) {
    Buffer count;
    Image color, depth;
    if (!create_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       &count) ||
        !create_image(ctx, &color, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED) ||
        !create_image(ctx, &depth, kW, kH, VK_FORMAT_D24_UNORM_S8_UINT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED))
        return false;
    VkDescriptorBufferInfo bi{count.buffer, 0, 16};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    PipelineOptions po;
    po.stencil_test = true;
    po.stencil_ref = 1;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, layout, "gfx_early.vert.spv",
                                  "gfx_early.frag.spv", po, &pipe))
        return false;
    std::vector<uint8_t> quad = make_quad_vertices();
    write_buffer(ctx, *vb, quad.data(), quad.size());
    begin_cb(ctx);
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo da{};
    da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    da.imageView = depth.view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo sa = da;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kW, kH}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    ri.pStencilAttachment = &sa;
    vkCmdBeginRendering(ctx.cb, &ri);
    // Clear a 3x3 stencil rectangle to reference value 1.
    VkClearAttachment clr{};
    clr.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    clr.clearValue.depthStencil.stencil = 1;
    VkClearRect cr{};
    cr.rect = {{0, 0}, {3, kH}};
    cr.layerCount = 1;
    vkCmdClearAttachments(ctx.cb, 1, &clr, 1, &cr);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                            0, 1, &set, 0, nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb->buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit(ctx)) return false;
    std::vector<uint8_t> cnt = read_buffer(ctx, count);
    std::vector<uint8_t> cimg = read_image(ctx, color, kPixels * 4);
    std::vector<uint8_t> dimg = read_image(ctx, depth, kPixels * 4);
    EXPECT(read_u32(cnt) == 9,
           "early stencil test shades exactly the 9 passing fragments");
    bool color_ok = true, stencil_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint32_t idx = y * kW + x;
            const uint8_t* cp = cimg.data() + idx * 4;
            bool yellow = cp[0] == 255 && cp[1] == 255 && cp[2] == 0 &&
                          cp[3] == 255;
            bool clear = cp[0] == 0 && cp[1] == 0 && cp[2] == 0 &&
                         cp[3] == 255;
            color_ok = color_ok && (x < 3 ? yellow : clear);
            const uint32_t st = read_u32(dimg, idx * 4) >> 24;
            stencil_ok = stencil_ok && st == (x < 3 ? 1u : 0u);
        }
    }
    EXPECT(color_ok, "early stencil test colour only for passing fragments");
    EXPECT(stencil_ok, "vkCmdClearAttachments cleared only the requested rect");
    dump_bytes(cnt.data(), 4);
    dump_bytes(cimg.data(), cimg.size());
    dump_bytes(dimg.data(), dimg.size());

    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_image(ctx, &depth);
    destroy_image(ctx, &color);
    destroy_buffer(ctx, &count);
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) return 1;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("test_graphics_storage: physical device: %s\n",
                props.deviceName);
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!make_pipeline_layout(ctx, &dsl, &layout, &pool, &set)) return 1;
    Buffer vb;
    const std::vector<uint8_t> quad = make_quad_vertices();
    if (!create_buffer(ctx, 12 * 16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                       &vb))
        return 1;
    write_buffer(ctx, vb, quad.data(), quad.size());
    bool ok = test_storage(ctx, dsl, layout, set, &vb);
    ok = test_early_depth(ctx, dsl, layout, set, &vb) && ok;
    ok = test_early_stencil(ctx, dsl, layout, set, &vb) && ok;
    if (const char* path = std::getenv("AURORA_GFX_STORAGE_DUMP")) {
        if (path[0]) {
            std::ofstream f(path, std::ios::binary);
            if (f) {
                const char magic[4] = {'G', 'F', 'X', 'S'};
                f.write(magic, 4);
                f.write(reinterpret_cast<const char*>(g_dump.data()),
                        static_cast<std::streamsize>(g_dump.size()));
            }
        }
    }
    destroy_buffer(ctx, &vb);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD leaves no live objects after destroy");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_graphics_storage: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_graphics_storage: PASS\n");
    return 0;
}
