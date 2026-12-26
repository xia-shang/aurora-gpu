// VK_KHR_imageless_framebuffer / core Vulkan 1.2 imagelessFramebuffer
// host + RefBackend/RTL shared test.
//
// Exercises extension/feature queries and device-create gating, imageless
// VkFramebufferCreateInfo validation (flags, pNext, attachment image info
// counts/usage/extent/layer/view-format rules), VkRenderPassAttachmentBeginInfo
// validation at vkCmdBeginRenderPass/2 (missing/null/mismatched views and
// begin-failure state preservation), and positive rendering through the
// existing RefBackend/RTL attachment/view/ROP path: clear/load/store/copy,
// same framebuffer reused with two view sets (including two passes in one
// command buffer), render-pass secondaries, 4-target MRT, depth/stencil,
// 4x/8x MSAA with 1x resolve, partial render area and dynamic rendering.
// Every positive image is dumped when AURORA_VK_IMAGELESS_OUT is set for the
// RefBackend-vs-RTL byte-exact differential.
#include <vulkan/vulkan.h>

#include <algorithm>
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
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,     \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d: %s\n",       \
                         static_cast<int>(r_), __FILE__, __LINE__, #expr);  \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kBytes1x = static_cast<size_t>(kW) * kH * 4;

VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
std::string g_outdir;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

void write_dump(const char* name, const std::vector<uint8_t>& px) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(px.data()),
            static_cast<std::streamsize>(px.size()));
}

VkShaderModule make_module(VkDevice dev, const char* name) {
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
    VkResult r = vkCreateShaderModule(dev, &ci, nullptr, &m);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule(%s) -> %d\n", name,
                     static_cast<int>(r));
        std::exit(1);
    }
    return m;
}

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    if (samples == 8) return VK_SAMPLE_COUNT_8_BIT;
    if (samples == 4) return VK_SAMPLE_COUNT_4_BIT;
    return VK_SAMPLE_COUNT_1_BIT;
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
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t samples = 1;
    uint32_t layers = 1;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkDeviceSize bytes = 0;
};

struct Ctx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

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
    }

    void destroy_objects() {
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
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

    VkCommandBuffer allocate_secondary() {
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &ai, &sec) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return sec;
    }
};

Buffer make_buffer(Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(c.device, &bi, nullptr, &b.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.device, b.buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &b.memory));
    VK_CHECK(vkBindBufferMemory(c.device, b.buffer, b.memory, 0));
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0,
                         &b.mapped));
    return b;
}

void destroy_buffer(Ctx& c, Buffer& b) {
    if (b.mapped) vkUnmapMemory(c.device, b.memory);
    if (b.buffer) vkDestroyBuffer(c.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(c.device, b.memory, nullptr);
    b = Buffer{};
}

Buffer upload_buffer(Ctx& c, VkBufferUsageFlags usage, const void* data,
                     VkDeviceSize bytes) {
    Buffer b = make_buffer(c, bytes, usage);
    std::memset(b.mapped, 0, static_cast<size_t>(bytes));
    if (data && bytes) std::memcpy(b.mapped, data, static_cast<size_t>(bytes));
    return b;
}

VkImageAspectFlags default_aspect(VkFormat format) {
    if (format == VK_FORMAT_D32_SFLOAT) return VK_IMAGE_ASPECT_DEPTH_BIT;
    if (format == VK_FORMAT_S8_UINT) return VK_IMAGE_ASPECT_STENCIL_BIT;
    if (format == VK_FORMAT_D24_UNORM_S8_UINT ||
        format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
        format == VK_FORMAT_X8_D24_UNORM_PACK32)
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

void create_image(Ctx& c, Image* out, VkFormat format, uint32_t w,
                  uint32_t h, uint32_t samples, VkImageUsageFlags usage,
                  uint32_t layers = 1, bool array_view = false) {
    *out = Image{};
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = layers;
    ii.samples = sample_bits(samples);
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(c.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(c.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(c.device, out->image, out->memory, 0));

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = array_view ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                             : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {default_aspect(format), 0, 1, 0, layers};
    VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &out->view));
    out->format = format;
    out->width = w;
    out->height = h;
    out->samples = samples;
    out->layers = layers;
    out->aspect = default_aspect(format);
    out->bytes = req.size;
}

void destroy_image(Ctx& c, Image* img) {
    if (img->view) vkDestroyImageView(c.device, img->view, nullptr);
    if (img->image) vkDestroyImage(c.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(c.device, img->memory, nullptr);
    *img = Image{};
}

std::vector<uint8_t> read_image(Ctx& c, const Image& img) {
    void* mapped = nullptr;
    if (vkMapMemory(c.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return {};
    }
    std::vector<uint8_t> out(static_cast<size_t>(img.bytes));
    std::memcpy(out.data(), mapped, out.size());
    vkUnmapMemory(c.device, img.memory);
    return out;
}

void seed_image(Ctx& c, Image& img, uint8_t value) {
    void* mapped = nullptr;
    if (vkMapMemory(c.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return;
    }
    std::memset(mapped, value, static_cast<size_t>(img.bytes));
    vkUnmapMemory(c.device, img.memory);
}

void record_copy(Ctx& c, const Image& img, Buffer& buffer) {
    VkBufferImageCopy region{};
    region.imageSubresource = {img.aspect, 0, 0, 1};
    region.imageExtent = {img.width, img.height, 1};
    vkCmdCopyImageToBuffer(c.cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           buffer.buffer, 1, &region);
}

VkRenderPass make_rp_color(VkDevice dev, VkFormat format = VK_FORMAT_R8G8B8A8_UNORM,
                           uint32_t samples = 1, bool resolve = false,
                           VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_CLEAR) {
    VkAttachmentDescription att[2]{};
    att[0].format = format;
    att[0].samples = sample_bits(samples);
    att[0].loadOp = load;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = load == VK_ATTACHMENT_LOAD_OP_LOAD
                               ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                               : VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = resolve ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                 : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    uint32_t count = 1;
    if (resolve) {
        att[1].format = format;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        count = 2;
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pResolveAttachments = resolve ? &rref : nullptr;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = count;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpi, nullptr, &rp));
    return rp;
}

VkRenderPass make_rp_mrt(VkDevice dev, uint32_t colors) {
    VkAttachmentDescription att[4]{};
    VkAttachmentReference ref[4]{};
    for (uint32_t i = 0; i < colors; ++i) {
        att[i].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[i].samples = VK_SAMPLE_COUNT_1_BIT;
        att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ref[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = colors;
    sub.pColorAttachments = ref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = colors;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpi, nullptr, &rp));
    return rp;
}

VkRenderPass make_rp_color_depth(VkDevice dev, VkFormat depth_format) {
    VkAttachmentDescription att[2]{};
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const bool stencil = depth_format == VK_FORMAT_D24_UNORM_S8_UINT ||
                         depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    att[1].format = depth_format;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                   : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = stencil ? VK_ATTACHMENT_STORE_OP_STORE
                                    : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(dev, &rpi, nullptr, &rp));
    return rp;
}

VkFramebufferAttachmentImageInfo make_info(VkFormat format,
                                           VkImageUsageFlags usage,
                                           uint32_t width, uint32_t height,
                                           uint32_t layers = 1,
                                           const VkFormat* view_formats = nullptr,
                                           uint32_t view_format_count = 0) {
    VkFramebufferAttachmentImageInfo info{};
    info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO;
    info.flags = 0;
    info.usage = usage;
    info.width = width;
    info.height = height;
    info.layerCount = layers;
    if (!view_formats) {
        // Caller usually passes a pointer to a local format; this fallback is
        // never used for valid info construction.
        info.viewFormatCount = view_format_count;
        info.pViewFormats = view_formats;
    } else {
        info.viewFormatCount = view_format_count;
        info.pViewFormats = view_formats;
    }
    return info;
}

VkResult create_imageless_fb_raw(VkDevice dev, VkRenderPass rp, uint32_t width,
                                 uint32_t height,
                                 const VkFramebufferAttachmentImageInfo* infos,
                                 uint32_t info_count, VkFramebuffer* out,
                                 const void* pnext = nullptr,
                                 uint32_t attachment_count = UINT32_MAX) {
    *out = VK_NULL_HANDLE;
    VkFramebufferAttachmentsCreateInfo aci{};
    aci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO;
    aci.attachmentImageInfoCount = info_count;
    aci.pAttachmentImageInfos = infos;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT;
    fbi.pNext = pnext ? pnext : &aci;
    fbi.renderPass = rp;
    fbi.attachmentCount = attachment_count == UINT32_MAX ? info_count
                                                         : attachment_count;
    fbi.width = width;
    fbi.height = height;
    fbi.layers = 1;
    return vkCreateFramebuffer(dev, &fbi, nullptr, out);
}

struct Vertex2 {
    float pos[2];
    float color[3];
};

struct Vertex3 {
    float pos[3];
    float color[3];
};

const Vertex2 kFull2[6] = {
    {{-1.0f, -1.0f}, {0.25f, 0.50f, 0.75f}},
    {{1.0f, -1.0f}, {0.25f, 0.50f, 0.75f}},
    {{1.0f, 1.0f}, {0.25f, 0.50f, 0.75f}},
    {{-1.0f, -1.0f}, {0.25f, 0.50f, 0.75f}},
    {{1.0f, 1.0f}, {0.25f, 0.50f, 0.75f}},
    {{-1.0f, 1.0f}, {0.25f, 0.50f, 0.75f}}};

const Vertex3 kDepthQuad[6] = {
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.625f}, {0.0f, 1.0f, 0.0f}}};

VkResult make_pipeline(Ctx& c, VkRenderPass rp, uint32_t color_count,
                       uint32_t samples, bool depth_test,
                       const char* vs_name, const char* fs_name,
                       VkPipeline* out, bool dynamic = false) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(c.device, vs_name);
    VkShaderModule fs = make_module(c.device, fs_name);
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    const bool is_depth_vertex = std::strcmp(vs_name, "depth_tri.vert.spv") == 0;
    VkVertexInputBindingDescription bind{};
    bind.binding = 0;
    bind.stride = is_depth_vertex ? sizeof(Vertex3) : sizeof(Vertex2);
    bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0,
                is_depth_vertex ? VK_FORMAT_R32G32B32_SFLOAT
                                : VK_FORMAT_R32G32_SFLOAT,
                0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(
                    is_depth_vertex ? offsetof(Vertex3, color)
                                    : offsetof(Vertex2, color))};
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
    ms.rasterizationSamples = sample_bits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState cba[4]{};
    for (uint32_t i = 0; i < color_count; ++i) {
        cba[i].blendEnable = VK_FALSE;
        cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT |
                                VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = color_count;
    cbs.pAttachments = cba;
    VkPipelineRenderingCreateInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    VkFormat dyn_format = VK_FORMAT_R8G8B8A8_UNORM;
    ri.colorAttachmentCount = dynamic ? 1u : 0u;
    ri.pColorAttachmentFormats = dynamic ? &dyn_format : nullptr;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.pNext = dynamic ? &ri : nullptr;
    gp.stageCount = 2;
    gp.pStages = st;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cbs;
    gp.layout = layout;
    gp.renderPass = dynamic ? VK_NULL_HANDLE : rp;
    gp.subpass = 0;
    VkResult r = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, out);
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    return r;
}

void begin_imageless(Ctx& c, VkRenderPass rp, VkFramebuffer fb,
                     const std::vector<VkImageView>& views,
                     const std::vector<VkClearValue>& clears,
                     bool use_begin2 = false, VkRect2D area = {},
                     VkSubpassContents contents = VK_SUBPASS_CONTENTS_INLINE) {
    if (area.extent.width == 0 && area.extent.height == 0)
        area = {{0, 0}, {kW, kH}};
    VkRenderPassAttachmentBeginInfo abi{};
    abi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO;
    abi.attachmentCount = static_cast<uint32_t>(views.size());
    abi.pAttachments = views.empty() ? nullptr : views.data();
    VkRenderPassBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    bi.pNext = &abi;
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = area;
    bi.clearValueCount = static_cast<uint32_t>(clears.size());
    bi.pClearValues = clears.empty() ? nullptr : clears.data();
    if (use_begin2) {
        VkSubpassBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO;
        sbi.contents = contents;
        vkCmdBeginRenderPass2(c.cb, &bi, &sbi);
    } else {
        vkCmdBeginRenderPass(c.cb, &bi, contents);
    }
}

VkClearValue color_clear(float r, float g, float b, float a = 1.0f) {
    VkClearValue v{};
    v.color.float32[0] = r;
    v.color.float32[1] = g;
    v.color.float32[2] = b;
    v.color.float32[3] = a;
    return v;
}

uint8_t u8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

bool pixel_near(const std::vector<uint8_t>& px, uint32_t idx, uint8_t r,
                uint8_t g, uint8_t b, uint8_t a, int tol = 1) {
    if (px.size() < static_cast<size_t>(idx + 1) * 4) return false;
    const uint8_t* p = px.data() + idx * 4;
    return std::abs(int(p[0]) - int(r)) <= tol &&
           std::abs(int(p[1]) - int(g)) <= tol &&
           std::abs(int(p[2]) - int(b)) <= tol &&
           std::abs(int(p[3]) - int(a)) <= tol;
}

bool all_pixels_near(const std::vector<uint8_t>& px, uint8_t r, uint8_t g,
                     uint8_t b, uint8_t a, uint32_t count = kW * kH,
                     int tol = 1) {
    if (px.size() < static_cast<size_t>(count) * 4) return false;
    for (uint32_t i = 0; i < count; ++i)
        if (!pixel_near(px, i, r, g, b, a, tol)) return false;
    return true;
}

VkResult probe_device(bool ext, bool has_imageless_struct,
                      bool imageless_value, bool via_features2, bool via_v12,
                      VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* ext_name = "VK_KHR_imageless_framebuffer";
    VkPhysicalDeviceImagelessFramebufferFeatures ifb{};
    ifb.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
    ifb.imagelessFramebuffer = imageless_value ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.imagelessFramebuffer = imageless_value ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void* pnext = nullptr;
    if (via_v12) {
        pnext = &v12;
    } else if (has_imageless_struct) {
        if (via_features2) {
            f2.pNext = &ifb;
            pnext = &f2;
        } else {
            pnext = &ifb;
        }
    }
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = pnext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ext ? 1u : 0u;
    dci.ppEnabledExtensionNames = ext ? &ext_name : nullptr;
    return vkCreateDevice(g_phys, &dci, nullptr, out);
}

bool test_contract() {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(g_phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_KHR_imageless_framebuffer") == 0) {
            found = true;
            EXPECT(e.specVersion == 1,
                   "VK_KHR_imageless_framebuffer spec version 1");
        }
    EXPECT(found, "VK_KHR_imageless_framebuffer advertised");
    VkPhysicalDeviceImagelessFramebufferFeatures ifb{};
    ifb.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &ifb;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2);
    EXPECT(ifb.imagelessFramebuffer == VK_TRUE,
           "VkPhysicalDeviceImagelessFramebufferFeatures queried true");
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 f2b{};
    f2b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2b.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(g_phys, &f2b);
    EXPECT(v12.imagelessFramebuffer == VK_TRUE,
           "VkPhysicalDeviceVulkan12Features::imagelessFramebuffer true");
    std::printf("imageless framebuffer extension/feature contract PASS\n");
    return true;
}

bool test_device_gating() {
    VkDevice d = VK_NULL_HANDLE;
    // Promoted core Vulkan 1.2 feature works without the extension name on a
    // 1.2+ instance.
    EXPECT(probe_device(false, true, true, false, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "standalone imagelessFramebuffer without extension accepted on 1.2+");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(probe_device(false, true, true, true, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "Features2 imagelessFramebuffer without extension accepted on 1.2+");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(probe_device(false, false, true, false, true, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "Vulkan 1.2 imagelessFramebuffer without extension accepted");

    // Extension-only and feature-false devices are valid but feature-off.
    for (int mode = 0; mode < 4; ++mode) {
        d = VK_NULL_HANDLE;
        bool ext = mode != 0;
        bool has = mode == 2 || mode == 3;
        bool val = false;
        bool via_f2 = mode == 2;
        bool via_v12 = mode == 3;
        VkResult r = probe_device(ext, has, val, via_f2, via_v12, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "feature-off/extension-only probe device created");
        if (r == VK_SUCCESS && d) {
            VkRenderPass rp = make_rp_color(d);
            VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
            VkImageUsageFlags usage =
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            VkFramebufferAttachmentImageInfo info =
                make_info(fmt, usage, kW, kH, 1, &fmt, 1);
            VkFramebuffer fb = VK_NULL_HANDLE;
            EXPECT(create_imageless_fb_raw(d, rp, kW, kH, &info, 1, &fb) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   fb == VK_NULL_HANDLE,
                   "imageless framebuffer rejected with feature off");
            vkDestroyRenderPass(d, rp, nullptr);
            vkDestroyDevice(d, nullptr);
        }
    }

    // Feature enabled through each supported form with the extension.
    d = VK_NULL_HANDLE;
    EXPECT(probe_device(true, true, true, false, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "extension + standalone imagelessFramebuffer accepted");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(probe_device(true, true, true, true, false, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "extension + Features2 imagelessFramebuffer accepted");
    if (d) vkDestroyDevice(d, nullptr);
    d = VK_NULL_HANDLE;
    EXPECT(probe_device(true, false, true, false, true, &d) == VK_SUCCESS &&
               d != VK_NULL_HANDLE,
           "extension + Vulkan12Features imagelessFramebuffer accepted");
    if (d) vkDestroyDevice(d, nullptr);
    std::printf("imageless framebuffer device gating PASS\n");
    return true;
}

bool test_negative_create_and_begin(Ctx& c) {
    VkRenderPass rp = make_rp_color(c.device);
    const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkFramebufferAttachmentImageInfo good =
        make_info(fmt, usage, kW, kH, 1, &fmt, 1);
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkResult r = create_imageless_fb_raw(c.device, rp, kW, kH, &good, 1, &fb);
    EXPECT(r == VK_SUCCESS && fb != VK_NULL_HANDLE,
           "valid imageless framebuffer baseline created");

    auto expect_create_fail = [&](const char* label,
                                  VkFramebufferCreateInfo fbi) {
        VkFramebuffer out = VK_NULL_HANDLE;
        VkResult rr = vkCreateFramebuffer(c.device, &fbi, nullptr, &out);
        EXPECT(rr != VK_SUCCESS && out == VK_NULL_HANDLE, label);
        if (out) vkDestroyFramebuffer(c.device, out, nullptr);
    };
    auto base_fbi = [&]() {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.flags = VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        return fbi;
    };

    // Unsupported create flag.
    {
        VkFramebufferAttachmentsCreateInfo aci{};
        aci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO;
        aci.attachmentImageInfoCount = 1;
        aci.pAttachmentImageInfos = &good;
        VkFramebufferCreateInfo fbi = base_fbi();
        fbi.flags |= 0x2u;
        fbi.pNext = &aci;
        expect_create_fail("unknown framebuffer create flag rejected", fbi);
    }
    // Missing / unknown / duplicate VkFramebufferAttachmentsCreateInfo.
    {
        VkFramebufferCreateInfo fbi = base_fbi();
        expect_create_fail("imageless framebuffer without attachments pNext "
                           "rejected", fbi);
        VkRenderPassAttachmentBeginInfo wrong{};
        wrong.sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO;
        fbi.pNext = &wrong;
        expect_create_fail("imageless framebuffer unknown pNext rejected", fbi);
        VkFramebufferAttachmentsCreateInfo a1{};
        VkFramebufferAttachmentsCreateInfo a2{};
        a1.sType = a2.sType =
            VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO;
        a1.attachmentImageInfoCount = a2.attachmentImageInfoCount = 1;
        a1.pAttachmentImageInfos = a2.pAttachmentImageInfos = &good;
        a1.pNext = &a2;
        fbi.pNext = &a1;
        expect_create_fail("duplicate attachments create info rejected", fbi);
    }
    // Attachment image info count/payload errors.
    {
        VkFramebuffer out = VK_NULL_HANDLE;
        EXPECT(create_imageless_fb_raw(c.device, rp, kW, kH, nullptr, 0,
                                       &out) != VK_SUCCESS &&
                   out == VK_NULL_HANDLE,
               "zero attachment image infos for one-attachment pass rejected");
        VkFramebufferAttachmentsCreateInfo aci{};
        aci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO;
        aci.attachmentImageInfoCount = 1;
        aci.pAttachmentImageInfos = nullptr;
        VkFramebufferCreateInfo fbi = base_fbi();
        fbi.pNext = &aci;
        expect_create_fail("null pAttachmentImageInfos rejected", fbi);
    }
    // Per-info field validation.
    auto expect_bad_info = [&](const char* label,
                               VkFramebufferAttachmentImageInfo info) {
        VkFramebuffer out = VK_NULL_HANDLE;
        VkResult rr = create_imageless_fb_raw(c.device, rp, kW, kH, &info, 1,
                                              &out);
        EXPECT(rr != VK_SUCCESS && out == VK_NULL_HANDLE, label);
        if (out) vkDestroyFramebuffer(c.device, out, nullptr);
    };
    {
        VkFramebufferAttachmentImageInfo bad = good;
        bad.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        expect_bad_info("attachment image info bad sType rejected", bad);
        bad = good;
        VkImageFormatListCreateInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        bad.pNext = &fl;
        expect_bad_info("attachment image info pNext rejected", bad);
        bad = good;
        bad.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        expect_bad_info("attachment image info nonzero flags rejected", bad);
        bad = good;
        bad.usage = 0;
        expect_bad_info("attachment image info zero usage rejected", bad);
        bad = good;
        bad.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        expect_bad_info("colour attachment image info without COLOR usage "
                        "rejected", bad);
        bad = good;
        bad.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (1u << 30);
        expect_bad_info("attachment image info unknown usage bit rejected",
                        bad);
        bad = good;
        bad.width = kW - 1;
        expect_bad_info("attachment image info width mismatch rejected", bad);
        bad = good;
        bad.height = kH - 1;
        expect_bad_info("attachment image info height mismatch rejected",
                        bad);
        bad = good;
        bad.layerCount = 0;
        expect_bad_info("attachment image info zero layerCount rejected",
                        bad);
        bad = good;
        bad.layerCount = 2;
        expect_bad_info("non-multiview image info layerCount != 1 rejected",
                        bad);
        bad = good;
        bad.viewFormatCount = 0;
        expect_bad_info("empty view format list rejected", bad);
        bad = good;
        bad.pViewFormats = nullptr;
        expect_bad_info("null view format list rejected", bad);
        bad = good;
        VkFormat wrong_fmt = VK_FORMAT_R8G8B8A8_SRGB;
        bad.pViewFormats = &wrong_fmt;
        expect_bad_info("view-format list without render-pass format "
                        "rejected", bad);
        bad = good;
        VkFormat undef = VK_FORMAT_UNDEFINED;
        bad.pViewFormats = &undef;
        expect_bad_info("UNDEFINED view format rejected", bad);
    }
    // Depth attachment usage rule against render pass.
    {
        VkRenderPass rp_d = make_rp_color_depth(c.device, VK_FORMAT_D32_SFLOAT);
        VkFormat c_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkFormat d_fmt = VK_FORMAT_D32_SFLOAT;
        VkFramebufferAttachmentImageInfo infos[2] = {
            make_info(c_fmt, usage, kW, kH, 1, &c_fmt, 1),
            make_info(d_fmt,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      kW, kH, 1, &d_fmt, 1)};
        infos[1].usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkFramebuffer out = VK_NULL_HANDLE;
        EXPECT(create_imageless_fb_raw(c.device, rp_d, kW, kH, infos, 2,
                                       &out) != VK_SUCCESS &&
                   out == VK_NULL_HANDLE,
               "depth attachment image info without DEPTH_STENCIL usage "
               "rejected");
        vkDestroyRenderPass(c.device, rp_d, nullptr);
    }

    // Images/views for begin-time negatives.
    Image good_img, srgb_img, extra_usage_img, missing_usage_img, small_img;
    create_image(c, &good_img, fmt, kW, kH, 1, usage);
    create_image(c, &srgb_img, VK_FORMAT_R8G8B8A8_SRGB, kW, kH, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    create_image(c, &extra_usage_img, fmt, kW, kH, 1,
                 usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    create_image(c, &missing_usage_img, fmt, kW, kH, 1,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    create_image(c, &small_img, fmt, kW - 2, kH, 1, usage);
    VkRenderPass rp2 = make_rp_color(c.device);
    VkRenderPass rp_mrt2 = make_rp_mrt(c.device, 2);
    VkFormat ffmt[2] = {fmt, fmt};
    VkFramebufferAttachmentImageInfo infos_mrt2[2] = {
        make_info(fmt, usage, kW, kH, 1, &ffmt[0], 1),
        make_info(fmt, usage, kW, kH, 1, &ffmt[1], 1)};
    VkFramebuffer fb_mrt2 = VK_NULL_HANDLE;
    EXPECT(create_imageless_fb_raw(c.device, rp_mrt2, kW, kH, infos_mrt2, 2,
                                   &fb_mrt2) == VK_SUCCESS &&
               fb_mrt2 != VK_NULL_HANDLE,
           "two-attachment imageless framebuffer baseline created");

    VkClearValue clears[4]{};
    for (int i = 0; i < 4; ++i)
        clears[i] = color_clear(0.2f, 0.3f, 0.4f, 1.0f);
    c.begin();
    auto expect_begin_fail = [&](const char* label,
                                 VkRenderPass use_rp, VkFramebuffer use_fb,
                                 const VkRenderPassAttachmentBeginInfo* abi,
                                 uint32_t extra_pnext_kind = 0) {
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = use_rp;
        bi.framebuffer = use_fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = clears;
        bi.pNext = abi;
        struct DummyPNext {
            VkStructureType sType;
            const void* pNext;
        };
        DummyPNext dummy{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr};
        if (extra_pnext_kind == 1) bi.pNext = &dummy;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        (void)label;
    };
    VkImageView one_view[1] = {good_img.view};
    VkRenderPassAttachmentBeginInfo abi{};
    abi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO;
    abi.attachmentCount = 1;
    abi.pAttachments = one_view;
    expect_begin_fail("missing attachment begin info rejected", rp, fb,
                      nullptr);
    expect_begin_fail("unknown begin pNext rejected", rp, fb, &abi, 1);
    VkRenderPassAttachmentBeginInfo zero_abi = abi;
    zero_abi.attachmentCount = 0;
    zero_abi.pAttachments = nullptr;
    expect_begin_fail("imageless begin with zero attachment views rejected",
                      rp, fb, &zero_abi);
    VkRenderPassAttachmentBeginInfo null_abi = abi;
    null_abi.pAttachments = nullptr;
    expect_begin_fail("imageless begin with null pAttachments rejected", rp,
                      fb, &null_abi);
    VkImageView null_view[1] = {VK_NULL_HANDLE};
    VkRenderPassAttachmentBeginInfo null_view_abi = abi;
    null_view_abi.pAttachments = null_view;
    expect_begin_fail("imageless begin with null view handle rejected", rp,
                      fb, &null_view_abi);
    VkImageView srgb_views[1] = {srgb_img.view};
    VkRenderPassAttachmentBeginInfo srgb_abi = abi;
    srgb_abi.pAttachments = srgb_views;
    expect_begin_fail("begin view format mismatch rejected", rp, fb,
                      &srgb_abi);
    VkImageView missing_usage_views[1] = {missing_usage_img.view};
    VkRenderPassAttachmentBeginInfo missing_abi = abi;
    missing_abi.pAttachments = missing_usage_views;
    expect_begin_fail("begin view missing imageless image-info usage rejected",
                      rp, fb, &missing_abi);
    VkImageView small_views[1] = {small_img.view};
    VkRenderPassAttachmentBeginInfo small_abi = abi;
    small_abi.pAttachments = small_views;
    expect_begin_fail("begin view extent mismatch rejected", rp, fb,
                      &small_abi);
    expect_begin_fail("framebuffer/render-pass mismatch rejected", rp2, fb,
                      &abi);
    VkImageView alias_views[2] = {good_img.view, good_img.view};
    VkRenderPassAttachmentBeginInfo alias_abi = abi;
    alias_abi.attachmentCount = 2;
    alias_abi.pAttachments = alias_views;
    expect_begin_fail("imageless attachment image aliasing rejected", rp_mrt2,
                      fb_mrt2, &alias_abi);
    // Non-imageless framebuffer with a nonzero RenderPassAttachmentBeginInfo.
    {
        VkFramebuffer normal_fb = VK_NULL_HANDLE;
        VkFramebufferCreateInfo nfbi{};
        nfbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        nfbi.renderPass = rp;
        nfbi.attachmentCount = 1;
        nfbi.pAttachments = &good_img.view;
        nfbi.width = kW;
        nfbi.height = kH;
        nfbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(c.device, &nfbi, nullptr, &normal_fb));
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.pNext = &abi;
        bi.renderPass = rp;
        bi.framebuffer = normal_fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = clears;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        vkDestroyFramebuffer(c.device, normal_fb, nullptr);
    }
    // BeginRenderPass2 must also reject missing attachment info cleanly.
    {
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = rp;
        bi.framebuffer = fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = clears;
        VkSubpassBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO;
        sbi.contents = VK_SUBPASS_CONTENTS_INLINE;
        vkCmdBeginRenderPass2(c.cb, &bi, &sbi);
    }
    // Render area out of bounds fails begin without recording.
    {
        VkRenderPassAttachmentBeginInfo ok_abi = abi;
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.pNext = &ok_abi;
        bi.renderPass = rp;
        bi.framebuffer = fb;
        bi.renderArea = {{0, 0}, {kW + 1, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = clears;
        vkCmdBeginRenderPass(c.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    }
    // None of the failed begins may have left a pass active: a valid begin/
    // clear/end now records and submits cleanly and writes the target.
    begin_imageless(c, rp, fb, {good_img.view}, {clears[0]});
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> px = read_image(c, good_img);
    EXPECT(all_pixels_near(px, u8(0.2f), u8(0.3f), u8(0.4f), 255),
           "valid begin after failed begins renders clear (no corrupted "
           "state)");

    // Secondary command-buffer execute compatibility: mismatched non-null
    // inherited framebuffer must be rejected at record time without executing
    // the secondary draw.
    {
        VkFramebuffer fb2 = VK_NULL_HANDLE;
        EXPECT(create_imageless_fb_raw(c.device, rp, kW, kH, &good, 1, &fb2) ==
                   VK_SUCCESS,
               "second imageless framebuffer created");
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, rp, 1, 1, false, "triangle.vert.spv",
                               "triangle.frag.spv", &pipe));
        Buffer vb = upload_buffer(c, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                  kFull2, sizeof kFull2);
        VkCommandBuffer sec = c.allocate_secondary();
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = rp;
        ih.subpass = 0;
        ih.framebuffer = fb;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        VK_CHECK(vkBeginCommandBuffer(sec, &sbi));
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
        vkCmdDraw(sec, 6, 1, 0, 0);
        VK_CHECK(vkEndCommandBuffer(sec));
        Image target;
        create_image(c, &target, fmt, kW, kH, 1, usage);
        seed_image(c, target, 0x44);
        c.begin();
        begin_imageless(c, rp, fb2, {target.view}, {clears[0]}, false, {},
                        VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        vkCmdExecuteCommands(c.cb, 1, &sec);
        // ExecuteCommands above was rejected (different framebuffer); the
        // record-time failure must not append a command or corrupt the pass.
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> tp = read_image(c, target);
        EXPECT(all_pixels_near(tp, u8(0.2f), u8(0.3f), u8(0.4f), 255),
               "mismatched secondary framebuffer rejected without a draw");
        destroy_image(c, &target);
        destroy_buffer(c, vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyFramebuffer(c.device, fb2, nullptr);
    }

    std::printf("imageless framebuffer create/begin negative matrix PASS\n");
    vkDestroyFramebuffer(c.device, fb_mrt2, nullptr);
    destroy_image(c, &small_img);
    destroy_image(c, &missing_usage_img);
    destroy_image(c, &extra_usage_img);
    destroy_image(c, &srgb_img);
    destroy_image(c, &good_img);
    vkDestroyRenderPass(c.device, rp_mrt2, nullptr);
    vkDestroyRenderPass(c.device, rp2, nullptr);
    if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    return true;
}

bool test_positive(Ctx& c) {
    const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    const VkImageUsageFlags color_usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkRenderPass rp = make_rp_color(c.device);

    // ---- clear/store/copy + same framebuffer reused with two view sets in
    // one command buffer (BeginRenderPass and BeginRenderPass2) ----
    VkFormat fview = fmt;
    VkFramebufferAttachmentImageInfo info =
        make_info(fmt, color_usage, kW, kH, 1, &fview, 1);
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(create_imageless_fb_raw(c.device, rp, kW, kH, &info, 1, &fb));
    Image img_a, img_b;
    create_image(c, &img_a, fmt, kW, kH, 1, color_usage);
    create_image(c, &img_b, fmt, kW, kH, 1, color_usage);
    Buffer buf_a = make_buffer(c, kBytes1x, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buffer buf_b = make_buffer(c, kBytes1x, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const VkClearValue ca = color_clear(0.1f, 0.2f, 0.3f, 1.0f);
    const VkClearValue cb = color_clear(0.6f, 0.7f, 0.8f, 1.0f);
    c.begin();
    begin_imageless(c, rp, fb, {img_a.view}, {ca});
    vkCmdEndRenderPass(c.cb);
    begin_imageless(c, rp, fb, {img_b.view}, {cb}, true);
    vkCmdEndRenderPass(c.cb);
    record_copy(c, img_a, buf_a);
    record_copy(c, img_b, buf_b);
    c.submit();
    std::vector<uint8_t> pa(kBytes1x), pb(kBytes1x);
    std::memcpy(pa.data(), buf_a.mapped, kBytes1x);
    std::memcpy(pb.data(), buf_b.mapped, kBytes1x);
    EXPECT(all_pixels_near(pa, u8(0.1f), u8(0.2f), u8(0.3f), 255, kW * kH, 2),
           "imageless clear A + copy output correct");
    EXPECT(all_pixels_near(pb, u8(0.6f), u8(0.7f), u8(0.8f), 255, kW * kH, 2),
           "imageless clear B reusing framebuffer/view set correct");
    write_dump("reuse_clear_a.bin", pa);
    write_dump("reuse_clear_b.bin", pb);

    // ---- draw reuse across two view sets in one submission ----
    Image img_c, img_d;
    create_image(c, &img_c, fmt, kW, kH, 1, color_usage);
    create_image(c, &img_d, fmt, kW, kH, 1, color_usage);
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline(c, rp, 1, 1, false, "triangle.vert.spv",
                           "triangle.frag.spv", &pipe));
    Buffer vb2 = upload_buffer(c, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kFull2,
                               sizeof kFull2);
    c.begin();
    begin_imageless(c, rp, fb, {img_c.view}, {ca});
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.buffer, &off);
    vkCmdDraw(c.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    begin_imageless(c, rp, fb, {img_d.view}, {cb}, true);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.buffer, &off);
    vkCmdDraw(c.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> pc = read_image(c, img_c);
    std::vector<uint8_t> pd = read_image(c, img_d);
    EXPECT(all_pixels_near(pc, u8(0.25f), u8(0.50f), u8(0.75f), 255),
           "first view-set draw output correct on reused imageless fb");
    EXPECT(all_pixels_near(pd, u8(0.25f), u8(0.50f), u8(0.75f), 255),
           "second view-set draw output correct on reused imageless fb");
    write_dump("reuse_draw_c.bin", pc);
    write_dump("reuse_draw_d.bin", pd);

    // ---- loadOp LOAD preserves seeded image bytes ----
    {
        VkRenderPass rp_load = make_rp_color(
            c.device, fmt, 1, false, VK_ATTACHMENT_LOAD_OP_LOAD);
        Image loaded;
        create_image(c, &loaded, fmt, kW, kH, 1, color_usage);
        VkFramebuffer fb_load = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp_load, kW, kH, &info, 1,
                                         &fb_load));
        seed_image(c, loaded, 0x5A);
        c.begin();
        begin_imageless(c, rp_load, fb_load, {loaded.view}, {});
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pl = read_image(c, loaded);
        bool preserved = true;
        for (uint8_t b : pl)
            if (b != 0x5A) preserved = false;
        EXPECT(preserved, "LOAD/STORE imageless pass preserves pre-seeded "
                          "pixels");
        destroy_image(c, &loaded);
        vkDestroyFramebuffer(c.device, fb_load, nullptr);
        vkDestroyRenderPass(c.device, rp_load, nullptr);
    }

    // ---- vkCmdClearAttachments resolves the imageless pass views ----
    {
        Image cleared;
        create_image(c, &cleared, fmt, kW, kH, 1, color_usage);
        seed_image(c, cleared, 0x22);
        const VkClearValue cc = color_clear(0.2f, 0.8f, 0.4f, 1.0f);
        c.begin();
        begin_imageless(c, rp, fb, {cleared.view}, {cc});
        VkClearAttachment att{};
        att.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        att.colorAttachment = 0;
        att.clearValue = cc;
        VkClearRect rect{};
        rect.rect = {{0, 0}, {kW, kH}};
        rect.baseArrayLayer = 0;
        rect.layerCount = 1;
        vkCmdClearAttachments(c.cb, 1, &att, 1, &rect);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pclr = read_image(c, cleared);
        EXPECT(all_pixels_near(pclr, u8(0.2f), u8(0.8f), u8(0.4f), 255),
               "vkCmdClearAttachments uses imageless attachment views");
        write_dump("clear_attach.bin", pclr);
        destroy_image(c, &cleared);
    }

    // ---- secondary command buffers: null and imageless inherited fb ----
    {
        VkCommandBuffer sec_null = c.allocate_secondary();
        VkCommandBuffer sec_fb = c.allocate_secondary();
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        ih.renderPass = rp;
        ih.subpass = 0;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        sbi.pInheritanceInfo = &ih;
        ih.framebuffer = VK_NULL_HANDLE;
        VK_CHECK(vkBeginCommandBuffer(sec_null, &sbi));
        vkCmdBindPipeline(sec_null, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(sec_null, 0, 1, &vb2.buffer, &off);
        vkCmdDraw(sec_null, 6, 1, 0, 0);
        VK_CHECK(vkEndCommandBuffer(sec_null));
        ih.framebuffer = fb;
        VK_CHECK(vkBeginCommandBuffer(sec_fb, &sbi));
        vkCmdBindPipeline(sec_fb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(sec_fb, 0, 1, &vb2.buffer, &off);
        vkCmdDraw(sec_fb, 6, 1, 0, 0);
        VK_CHECK(vkEndCommandBuffer(sec_fb));
        Image img_sec;
        create_image(c, &img_sec, fmt, kW, kH, 1, color_usage);
        c.begin();
        begin_imageless(c, rp, fb, {img_sec.view}, {ca}, false, {},
                        VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        VkCommandBuffer secs[2] = {sec_null, sec_fb};
        vkCmdExecuteCommands(c.cb, 2, secs);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> psec = read_image(c, img_sec);
        EXPECT(all_pixels_near(psec, u8(0.25f), u8(0.50f), u8(0.75f), 255),
               "imageless render-pass secondaries render through active views");
        write_dump("secondary_draw.bin", psec);
        destroy_image(c, &img_sec);
    }

    // ---- 4-target MRT through an imageless framebuffer ----
    {
        VkRenderPass rp_mrt = make_rp_mrt(c.device, 4);
        VkFormat fmts[4] = {fmt, fmt, fmt, fmt};
        VkFramebufferAttachmentImageInfo infos[4];
        for (uint32_t i = 0; i < 4; ++i)
            infos[i] = make_info(fmt, color_usage, kW, kH, 1, &fmts[i], 1);
        VkFramebuffer fb_mrt = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp_mrt, kW, kH, infos, 4,
                                         &fb_mrt));
        Image att[4];
        for (uint32_t i = 0; i < 4; ++i)
            create_image(c, &att[i], fmt, kW, kH, 1, color_usage);
        VkPipeline pipe_mrt = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, rp_mrt, 4, 1, false, "triangle.vert.spv",
                               "mrt.frag.spv", &pipe_mrt));
        VkClearValue cvals[4] = {color_clear(0, 0, 0, 0),
                                 color_clear(0, 0, 0, 0),
                                 color_clear(0, 0, 0, 0),
                                 color_clear(0, 0, 0, 0)};
        c.begin();
        begin_imageless(c, rp_mrt, fb_mrt,
                        {att[0].view, att[1].view, att[2].view, att[3].view},
                        {cvals[0], cvals[1], cvals[2], cvals[3]});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_mrt);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        const char* names[4] = {"mrt_att0.bin", "mrt_att1.bin",
                                "mrt_att2.bin", "mrt_att3.bin"};
        for (uint32_t i = 0; i < 4; ++i) {
            std::vector<uint8_t> p = read_image(c, att[i]);
            write_dump(names[i], p);
        }
        const std::vector<uint8_t> p0 = read_image(c, att[0]);
        const std::vector<uint8_t> p1 = read_image(c, att[1]);
        const std::vector<uint8_t> p2 = read_image(c, att[2]);
        EXPECT(all_pixels_near(p0, 64, 128, 191, 255),
               "imageless MRT attachment 0 output correct");
        EXPECT(all_pixels_near(p1, 128, 64, 255, 128),
               "imageless MRT attachment 1 output correct");
        EXPECT(all_pixels_near(p2, 26, 51, 77, 102),
               "imageless MRT attachment 2 output correct");
        for (uint32_t i = 0; i < 4; ++i) destroy_image(c, &att[i]);
        vkDestroyPipeline(c.device, pipe_mrt, nullptr);
        vkDestroyFramebuffer(c.device, fb_mrt, nullptr);
        vkDestroyRenderPass(c.device, rp_mrt, nullptr);
    }

    // ---- depth attachment (D32 clear/store/draw/depth test) ----
    {
        VkRenderPass rp_d = make_rp_color_depth(c.device, VK_FORMAT_D32_SFLOAT);
        VkFormat dfmt = VK_FORMAT_D32_SFLOAT;
        VkFramebufferAttachmentImageInfo infos[2] = {
            make_info(fmt, color_usage, kW, kH, 1, &fview, 1),
            make_info(dfmt,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      kW, kH, 1, &dfmt, 1)};
        VkFramebuffer fb_d = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp_d, kW, kH, infos, 2,
                                         &fb_d));
        Image color, depth;
        create_image(c, &color, fmt, kW, kH, 1, color_usage);
        create_image(c, &depth, dfmt, kW, kH, 1,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        VkPipeline pipe_d = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, rp_d, 1, 1, true, "depth_tri.vert.spv",
                               "depth_tri.frag.spv", &pipe_d));
        Buffer vb3 = upload_buffer(c, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                   kDepthQuad, sizeof kDepthQuad);
        VkClearValue clears[2]{};
        clears[0] = color_clear(0.0f, 0.0f, 0.0f, 1.0f);
        clears[1].depthStencil.depth = 1.0f;
        clears[1].depthStencil.stencil = 0;
        c.begin();
        begin_imageless(c, rp_d, fb_d, {color.view, depth.view},
                        {clears[0], clears[1]});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_d);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb3.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pc2 = read_image(c, color);
        std::vector<uint8_t> pdepth = read_image(c, depth);
        EXPECT(all_pixels_near(pc2, 0, 255, 0, 255),
               "imageless depth-attachment draw colour correct");
        const float want_depth = 0.625f;
        bool depth_ok = pdepth.size() >= kBytes1x;
        for (uint32_t i = 0; i < kW * kH && depth_ok; ++i) {
            float got = 0.0f;
            std::memcpy(&got, pdepth.data() + i * 4, 4);
            if (std::fabs(got - want_depth) > 2.0f / 16777215.0f)
                depth_ok = false;
        }
        EXPECT(depth_ok, "imageless depth attachment stores tested depth");
        write_dump("depth_color.bin", pc2);
        destroy_image(c, &depth);
        destroy_image(c, &color);
        destroy_buffer(c, vb3);
        vkDestroyPipeline(c.device, pipe_d, nullptr);
        vkDestroyFramebuffer(c.device, fb_d, nullptr);
        vkDestroyRenderPass(c.device, rp_d, nullptr);
    }

    // ---- combined D24S8 depth/stencil clear/store ----
    {
        VkRenderPass rp_ds =
            make_rp_color_depth(c.device, VK_FORMAT_D24_UNORM_S8_UINT);
        VkFormat dfmt = VK_FORMAT_D24_UNORM_S8_UINT;
        VkFramebufferAttachmentImageInfo infos[2] = {
            make_info(fmt, color_usage, kW, kH, 1, &fview, 1),
            make_info(dfmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      kW, kH, 1, &dfmt, 1)};
        VkFramebuffer fb_ds = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp_ds, kW, kH, infos, 2,
                                         &fb_ds));
        Image color, ds;
        create_image(c, &color, fmt, kW, kH, 1, color_usage);
        create_image(c, &ds, dfmt, kW, kH, 1,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        VkClearValue clears[2]{};
        clears[0] = color_clear(0.0f, 0.0f, 0.0f, 1.0f);
        clears[1].depthStencil.depth = 0.5f;
        clears[1].depthStencil.stencil = 0x33;
        c.begin();
        begin_imageless(c, rp_ds, fb_ds, {color.view, ds.view},
                        {clears[0], clears[1]});
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pds = read_image(c, ds);
        const uint32_t want_d24 = static_cast<uint32_t>(
            std::floor(0.5 * 16777215.0 + 0.5));
        bool ds_ok = pds.size() >= kBytes1x;
        for (uint32_t i = 0; i < kW * kH && ds_ok; ++i) {
            uint32_t w = 0;
            std::memcpy(&w, pds.data() + i * 4, 4);
            const uint32_t d24 = w & 0xFFFFFFu;
            const int delta = static_cast<int>(d24) -
                              static_cast<int>(want_d24);
            if (std::abs(delta) > 1 || (w >> 24) != 0x33) ds_ok = false;
        }
        EXPECT(ds_ok, "imageless D24S8 clear stores depth+stencil aspects");
        destroy_image(c, &ds);
        destroy_image(c, &color);
        vkDestroyFramebuffer(c.device, fb_ds, nullptr);
        vkDestroyRenderPass(c.device, rp_ds, nullptr);
    }

    // ---- 4x and 8x MSAA with 1x resolve through imageless attachments ----
    for (uint32_t samples : {4u, 8u}) {
        VkRenderPass rp_ms = make_rp_color(c.device, fmt, samples, true);
        VkFormat ms_fmt = fmt;
        VkFramebufferAttachmentImageInfo infos[2] = {
            make_info(fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, kW, kH, 1,
                      &ms_fmt, 1),
            make_info(fmt, color_usage, kW, kH, 1, &ms_fmt, 1)};
        VkFramebuffer fb_ms = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp_ms, kW, kH, infos, 2,
                                         &fb_ms));
        Image ms_color, ms_resolve;
        create_image(c, &ms_color, fmt, kW, kH, samples,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        create_image(c, &ms_resolve, fmt, kW, kH, 1, color_usage);
        VkPipeline pipe_ms = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, rp_ms, 1, samples, false,
                               "triangle.vert.spv", "triangle.frag.spv",
                               &pipe_ms));
        const VkClearValue cs = color_clear(0.0f, 0.0f, 0.0f, 1.0f);
        c.begin();
        begin_imageless(c, rp_ms, fb_ms, {ms_color.view, ms_resolve.view},
                        {cs});
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_ms);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pr = read_image(c, ms_resolve);
        EXPECT(all_pixels_near(pr, u8(0.25f), u8(0.50f), u8(0.75f), 255),
               samples == 4 ? "imageless 4x MSAA resolve output correct"
                            : "imageless 8x MSAA resolve output correct");
        write_dump(samples == 4 ? "msaa4_resolve.bin" : "msaa8_resolve.bin",
                   pr);
        destroy_image(c, &ms_resolve);
        destroy_image(c, &ms_color);
        vkDestroyPipeline(c.device, pipe_ms, nullptr);
        vkDestroyFramebuffer(c.device, fb_ms, nullptr);
        vkDestroyRenderPass(c.device, rp_ms, nullptr);
    }

    // ---- partial render area clear on imageless framebuffer ----
    {
        Image partial;
        create_image(c, &partial, fmt, kW, kH, 1, color_usage);
        seed_image(c, partial, 0x77);
        const VkClearValue cp = color_clear(0.5f, 0.25f, 0.125f, 1.0f);
        c.begin();
        // Target view is still bound to the imageless fb; use a dedicated fb
        // so the view set matches the seeded image.
        VkFramebuffer fb_p = VK_NULL_HANDLE;
        VK_CHECK(create_imageless_fb_raw(c.device, rp, kW, kH, &info, 1,
                                         &fb_p));
        VkRect2D area{{2, 1}, {4, 4}};
        begin_imageless(c, rp, fb_p, {partial.view}, {cp}, true, area);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> pp = read_image(c, partial);
        bool area_ok = pp.size() >= kBytes1x;
        for (uint32_t y = 0; y < kH && area_ok; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const bool inside = x >= 2 && x < 6 && y >= 1 && y < 5;
                const uint8_t want[4] = {
                    inside ? uint8_t{128} : uint8_t{0x77},
                    inside ? uint8_t{64} : uint8_t{0x77},
                    inside ? uint8_t{32} : uint8_t{0x77},
                    inside ? uint8_t{255} : uint8_t{0x77}};
                const uint8_t* p = pp.data() + (y * kW + x) * 4;
                for (int ch = 0; ch < 4; ++ch)
                    if (std::abs(int(p[ch]) - int(want[ch])) > 2)
                        area_ok = false;
            }
        }
        EXPECT(area_ok, "imageless partial render area clears only renderArea");
        write_dump("render_area.bin", pp);
        vkDestroyFramebuffer(c.device, fb_p, nullptr);
        destroy_image(c, &partial);
    }

    // ---- dynamic rendering remains unaffected on the imageless device ----
    {
        VkPipeline pipe_dyn = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline(c, VK_NULL_HANDLE, 1, 1, false,
                               "triangle.vert.spv", "triangle.frag.spv",
                               &pipe_dyn, true));
        Image dyn;
        create_image(c, &dyn, fmt, kW, kH, 1, color_usage);
        const VkClearValue cd = color_clear(0.0f, 0.0f, 0.0f, 1.0f);
        c.begin();
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = dyn.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue = cd;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_dyn);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRendering(c.cb);
        c.submit();
        std::vector<uint8_t> pdyn = read_image(c, dyn);
        EXPECT(all_pixels_near(pdyn, u8(0.25f), u8(0.50f), u8(0.75f), 255),
               "dynamic rendering still works with imageless feature enabled");
        write_dump("dynamic.bin", pdyn);
        destroy_image(c, &dyn);
        vkDestroyPipeline(c.device, pipe_dyn, nullptr);
    }

    destroy_image(c, &img_d);
    destroy_image(c, &img_c);
    destroy_buffer(c, buf_b);
    destroy_buffer(c, buf_a);
    destroy_image(c, &img_b);
    destroy_image(c, &img_a);
    destroy_buffer(c, vb2);
    vkDestroyPipeline(c.device, pipe, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    std::printf("imageless framebuffer positive matrix PASS\n");
    return true;
}

}  // namespace

int main() {
    const char* out = std::getenv("AURORA_VK_IMAGELESS_OUT");
    if (out) g_outdir = out;
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &g_instance));
    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &count, nullptr));
    EXPECT(count == 1, "exactly one physical device");
    VK_CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));

    test_contract();
    test_device_gating();

    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(probe_device(true, true, true, true, false, &dev));
    Ctx c;
    c.attach(dev);
    test_negative_create_and_begin(c);
    test_positive(c);
    c.destroy_objects();
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(g_instance, nullptr);
    if (g_failures) {
        std::printf("test_imageless_framebuffer: %d failure(s)\n",
                    g_failures);
        return 1;
    }
    std::printf("test_imageless_framebuffer: PASS\n");
    return 0;
}
