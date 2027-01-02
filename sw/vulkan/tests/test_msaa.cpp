// G6.5 4x/8x MSAA tests for the Aurora host RefBackend/ICD.
//
// Links directly against libvulkan_aurora.so so the ICD's own image, render
// pass, pipeline, rasterizer, ROP and resolve paths are exercised:
//   * 4x/8x capability advertisement (limits + image format properties);
//   * fixed sample positions: a vertical edge at screen x = 32.5 leaves a
//     deterministic sample split of pixel 32 at each count;
//   * interior coverage (all samples) and exterior coverage (none);
//   * per-sample depth test with two overlapping triangles: pixel 32 keeps
//     near/far depth per sample ("depth resolve" evidence, read from the
//     linear Nx depth attachment);
//   * resolve correctness: every resolved texel equals
//     round((s0+...+sN-1)/N) of the stored samples, for every channel;
//   * the render-pass resolve attachment and vkCmdResolveImage produce
//     byte-identical 1x images;
//   * the 1x path is unchanged (a hard edge with no intermediate pixels);
//   * loud rejection of 2x/16x, attachment-only restrictions, sample-count
//     mismatches and unsupported multisample pipeline state.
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

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

constexpr uint32_t kW = 64;
constexpr uint32_t kH = 64;
// Screen-space edge at x = 32.5 in a 64-pixel viewport.
constexpr float kEdgeNdc = 0.015625f;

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
        const char* exts[] = {"VK_EXT_astc_decode_mode"};
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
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
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t samples = 1;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
};

VkSampleCountFlagBits sample_bits(uint32_t samples) {
    switch (samples) {
        case 8: return VK_SAMPLE_COUNT_8_BIT;
        case 4: return VK_SAMPLE_COUNT_4_BIT;
        default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

uint32_t test_format_bpp(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
            return 4;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
            return 2;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16;
        case VK_FORMAT_R8_SNORM:
            return 1;
        default:
            return 4;
    }
}

uint32_t test_half_bits(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return bits;
}

uint32_t test_unorm_bits(uint32_t raw, uint32_t maxv) {
    float f = static_cast<float>(static_cast<double>(raw) /
                                 static_cast<double>(maxv));
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    return bits;
}

uint32_t test_snorm_bits(uint32_t raw, uint32_t bits) {
    const int64_t sign = int64_t{1} << (bits - 1);
    const int64_t maxv = sign - 1;
    int64_t s = static_cast<int64_t>(raw & ((1u << bits) - 1u));
    if (s & sign) s -= (int64_t{1} << bits);
    double v = static_cast<double>(s) / static_cast<double>(maxv);
    if (v < -1.0) v = -1.0;
    float f = static_cast<float>(v);
    uint32_t out = 0;
    std::memcpy(&out, &f, 4);
    return out;
}

struct FetchFormat {
    VkFormat format;
    uint32_t bpp;
    bool integer;
    const char* spv;
    void (*decode)(const uint8_t* raw, uint32_t out[4]);
};

void decode_rgba16f(const uint8_t* raw, uint32_t out[4]) {
    for (uint32_t c = 0; c < 4; ++c) {
        uint16_t h = 0;
        std::memcpy(&h, raw + c * 2, 2);
        out[c] = test_half_bits(h);
    }
}
void decode_rgba32f(const uint8_t* raw, uint32_t out[4]) {
    std::memcpy(out, raw, 16);
}
void decode_a2b10g10r10(const uint8_t* raw, uint32_t out[4]) {
    uint32_t w = 0;
    std::memcpy(&w, raw, 4);
    out[0] = test_unorm_bits(w & 0x3ffu, 1023);
    out[1] = test_unorm_bits((w >> 10) & 0x3ffu, 1023);
    out[2] = test_unorm_bits((w >> 20) & 0x3ffu, 1023);
    out[3] = test_unorm_bits((w >> 30) & 3u, 3);
}
void decode_r8g8sint(const uint8_t* raw, uint32_t out[4]) {
    out[0] = static_cast<uint32_t>(static_cast<int32_t>(
        static_cast<int8_t>(raw[0])));
    out[1] = static_cast<uint32_t>(static_cast<int32_t>(
        static_cast<int8_t>(raw[1])));
    out[2] = 0;
    out[3] = 1;
}
void decode_r16g16uint(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v[2] = {0, 0};
    std::memcpy(v, raw, 4);
    out[0] = v[0];
    out[1] = v[1];
    out[2] = 0;
    out[3] = 1;
}
void decode_r5g6b5(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v = 0;
    std::memcpy(&v, raw, 2);
    out[0] = test_unorm_bits((v >> 11) & 0x1fu, 31);
    out[1] = test_unorm_bits((v >> 5) & 0x3fu, 63);
    out[2] = test_unorm_bits(v & 0x1fu, 31);
    out[3] = 0x3f800000u;
}
void decode_r8snorm(const uint8_t* raw, uint32_t out[4]) {
    out[0] = test_snorm_bits(raw[0], 8);
    out[1] = 0;
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r8g8unorm(const uint8_t* raw, uint32_t out[4]) {
    out[0] = test_unorm_bits(raw[0], 255);
    out[1] = test_unorm_bits(raw[1], 255);
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r8g8snorm(const uint8_t* raw, uint32_t out[4]) {
    out[0] = test_snorm_bits(raw[0], 8);
    out[1] = test_snorm_bits(raw[1], 8);
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r8g8b8a8snorm(const uint8_t* raw, uint32_t out[4]) {
    for (int c = 0; c < 4; ++c) out[c] = test_snorm_bits(raw[c], 8);
}
void decode_r16unorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v = 0;
    std::memcpy(&v, raw, 2);
    out[0] = test_unorm_bits(v, 65535);
    out[1] = 0;
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r16snorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v = 0;
    std::memcpy(&v, raw, 2);
    out[0] = test_snorm_bits(v, 16);
    out[1] = 0;
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r16g16unorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v[2] = {0, 0};
    std::memcpy(v, raw, 4);
    out[0] = test_unorm_bits(v[0], 65535);
    out[1] = test_unorm_bits(v[1], 65535);
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r16g16snorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v[2] = {0, 0};
    std::memcpy(v, raw, 4);
    out[0] = test_snorm_bits(v[0], 16);
    out[1] = test_snorm_bits(v[1], 16);
    out[2] = 0;
    out[3] = 0x3f800000u;
}
void decode_r16g16b16a16unorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v[4] = {0, 0, 0, 0};
    std::memcpy(v, raw, 8);
    for (int c = 0; c < 4; ++c) out[c] = test_unorm_bits(v[c], 65535);
}
void decode_r16g16b16a16snorm(const uint8_t* raw, uint32_t out[4]) {
    uint16_t v[4] = {0, 0, 0, 0};
    std::memcpy(v, raw, 8);
    for (int c = 0; c < 4; ++c) out[c] = test_snorm_bits(v[c], 16);
}

bool create_image(GfxContext& ctx, Image* out, VkFormat format,
                  uint32_t samples, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect,
                  VkImageTiling tiling = VK_IMAGE_TILING_LINEAR) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = sample_bits(samples);
    ii.tiling = tiling;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));

    const uint32_t bpp = test_format_bpp(format);
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    EXPECT(req.size == static_cast<VkDeviceSize>(kW) * kH * bpp * samples,
           "MSAA image is tightly packed with N samples per pixel");
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));

    VkSubresourceLayout layout{};
    VkImageSubresource sub{};
    sub.aspectMask = aspect;
    vkGetImageSubresourceLayout(ctx.device, out->image, &sub, &layout);
    EXPECT(layout.rowPitch == static_cast<VkDeviceSize>(kW) * bpp * samples,
           "MSAA row pitch is width * bpp * samples");

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->width = kW;
    out->height = kH;
    out->samples = samples;
    out->aspect = aspect;
    return true;
}

void destroy_image(GfxContext& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool read_image(GfxContext& ctx, const Image& img, std::vector<uint8_t>* out) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    const size_t bytes = static_cast<size_t>(img.width) * img.height *
                         test_format_bpp(img.format) * img.samples;
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) + bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

struct RenderPassOptions {
    uint32_t samples = 4;
    bool depth = false;
    bool resolve = false;
    VkImageLayout color_final = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkImageLayout depth_final = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkImageLayout resolve_final = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
};

bool create_render_pass(GfxContext& ctx, const RenderPassOptions& o,
                        VkRenderPass* out) {
    VkAttachmentDescription att[3]{};
    const VkSampleCountFlagBits samples = sample_bits(o.samples);
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = samples;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = o.color_final;
    uint32_t count = 1;
    if (o.depth) {
        att[count].format = VK_FORMAT_D32_SFLOAT;
        att[count].samples = samples;
        att[count].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[count].finalLayout = o.depth_final;
        ++count;
    }
    uint32_t resolve_index = 0;
    if (o.resolve) {
        resolve_index = count;
        att[count].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[count].samples = VK_SAMPLE_COUNT_1_BIT;
        att[count].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[count].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[count].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[count].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[count].finalLayout = o.resolve_final;
        ++count;
    }
    VkAttachmentReference color_ref{0,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference resolve_ref{
        resolve_index, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    if (o.depth) sub.pDepthStencilAttachment = &depth_ref;
    if (o.resolve) sub.pResolveAttachments = &resolve_ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = count;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool create_framebuffer(GfxContext& ctx, VkRenderPass rp,
                        const std::vector<const Image*>& images,
                        VkFramebuffer* out) {
    std::vector<VkImageView> views;
    for (const Image* img : images) views.push_back(img->view);
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = static_cast<uint32_t>(views.size());
    fbi.pAttachments = views.data();
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, out));
    return true;
}

struct Vertex2 {
    float pos[2];
    float color[3];
};
struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kRectVerts = 6;

// Left rectangle covering screen x in [0, 32.5): its right edge passes
// between samples 0/2 and 1/3 of column 32.
const Vertex2 kLeftRect[kRectVerts] = {
    {{-1.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, -1.0f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
};

const Vertex3 kFarRect[kRectVerts] = {
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};

const Vertex3 kNearRect[kRectVerts] = {
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{kEdgeNdc, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.25f}, {0.0f, 1.0f, 0.0f}},
};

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
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

struct PipelineOptions {
    bool depth_tri = false;  // vec3 position / depth_tri shaders
    bool depth_test = false;
    bool depth_write = false;
    uint32_t samples = 4;
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
};

VkResult create_graphics_pipeline(GfxContext& ctx, VkRenderPass rp,
                                  const PipelineOptions& o,
                                  VkPipeline* out) {
    const std::string vs_name =
        o.depth_tri ? "depth_tri.vert.spv" : "triangle.vert.spv";
    const std::string fs_name =
        o.depth_tri ? "depth_tri.frag.spv" : "triangle.frag.spv";
    VkShaderModule vs = make_module(ctx, std::string(AURORA_SPV_DIR) + "/" +
                                             vs_name);
    VkShaderModule fs = make_module(ctx, std::string(AURORA_SPV_DIR) + "/" +
                                             fs_name);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult result = vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                             &layout);
    if (result != VK_SUCCESS) return result;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    const uint32_t stride =
        o.depth_tri ? sizeof(Vertex3) : sizeof(Vertex2);
    VkVertexInputBindingDescription binding{0, stride,
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0,
                o.depth_tri ? VK_FORMAT_R32G32B32_SFLOAT
                            : VK_FORMAT_R32G32_SFLOAT,
                0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(o.depth_tri ? 3 * sizeof(float)
                                                  : 2 * sizeof(float))};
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
    ms.rasterizationSamples = sample_bits(o.samples);
    ms.sampleShadingEnable = o.sample_shading ? VK_TRUE : VK_FALSE;
    ms.minSampleShading = o.min_sample_shading;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = o.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = o.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    ci.renderPass = rp;
    result = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                       nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return result;
}

VkBuffer create_buffer(GfxContext& ctx, VkDeviceSize size,
                       VkBufferUsageFlags usage, VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, buf, *mem, 0) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return buf;
}

bool upload(GfxContext& ctx, VkDeviceMemory mem, const void* data,
            size_t bytes) {
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, mem);
    return true;
}

bool begin(GfxContext& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit(GfxContext& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

struct ObjectSet {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    Image color;
    Image depth;
    Image resolve;

    void destroy(GfxContext& ctx) {
        if (vb) vkDestroyBuffer(ctx.device, vb, nullptr);
        if (vb_mem) vkFreeMemory(ctx.device, vb_mem, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        destroy_image(ctx, &resolve);
        destroy_image(ctx, &depth);
        destroy_image(ctx, &color);
        *this = ObjectSet{};
    }
};

bool setup_msaa_pass(GfxContext& ctx, const RenderPassOptions& rpo,
                     const PipelineOptions& po, ObjectSet* o) {
    if (!create_image(ctx, &o->color, VK_FORMAT_R8G8B8A8_UNORM, rpo.samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          (rpo.samples > 1
                               ? static_cast<VkImageUsageFlags>(
                                     VK_IMAGE_USAGE_SAMPLED_BIT)
                               : 0u),
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    std::vector<const Image*> views{&o->color};
    if (rpo.depth) {
        if (!create_image(ctx, &o->depth, VK_FORMAT_D32_SFLOAT, rpo.samples,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT))
            return false;
        views.push_back(&o->depth);
    }
    if (rpo.resolve) {
        if (!create_image(ctx, &o->resolve, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        views.push_back(&o->resolve);
    }
    if (!create_render_pass(ctx, rpo, &o->rp)) return false;
    if (!create_framebuffer(ctx, o->rp, views, &o->fb)) return false;
    if (create_graphics_pipeline(ctx, o->rp, po, &o->pipeline) != VK_SUCCESS)
        return false;
    const void* data = po.depth_tri
                           ? static_cast<const void*>(kNearRect)
                           : static_cast<const void*>(kLeftRect);
    const size_t bytes = po.depth_tri ? sizeof(kFarRect) + sizeof(kNearRect)
                                      : sizeof(kLeftRect);
    o->vb = create_buffer(ctx, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          &o->vb_mem);
    if (!o->vb) return false;
    if (po.depth_tri) {
        // Far rectangle first, then the near one at the same buffer offset.
        std::vector<uint8_t> blob(sizeof(kFarRect) + sizeof(kNearRect));
        std::memcpy(blob.data(), kFarRect, sizeof(kFarRect));
        std::memcpy(blob.data() + sizeof(kFarRect), kNearRect,
                    sizeof(kNearRect));
        return upload(ctx, o->vb_mem, blob.data(), blob.size());
    }
    return upload(ctx, o->vb_mem, data, bytes);
}

bool draw_pass(GfxContext& ctx, const ObjectSet& o, uint32_t vertices,
               uint32_t first_vertex = 0) {
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;  // opaque black background
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = o.depth.image ? 2u : 1u;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, vertices, 1, first_vertex, 0);
    vkCmdEndRenderPass(ctx.cb);
    return true;
}

const uint8_t* pixel(const std::vector<uint8_t>& px, uint32_t x, uint32_t y,
                     uint32_t sample, uint32_t samples = 4) {
    return px.data() +
           ((static_cast<size_t>(y) * kW + x) * 4 * samples) + sample * 4;
}

bool test_capabilities(GfxContext& ctx) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT((props.limits.framebufferColorSampleCounts &
            VK_SAMPLE_COUNT_4_BIT) != 0,
           "framebufferColorSampleCounts advertises 4x");
    EXPECT((props.limits.framebufferColorSampleCounts &
            VK_SAMPLE_COUNT_8_BIT) != 0,
           "framebufferColorSampleCounts advertises 8x");
    EXPECT((props.limits.framebufferDepthSampleCounts &
            VK_SAMPLE_COUNT_4_BIT) != 0,
           "framebufferDepthSampleCounts advertises 4x");
    EXPECT((props.limits.framebufferDepthSampleCounts &
            VK_SAMPLE_COUNT_8_BIT) != 0,
           "framebufferDepthSampleCounts advertises 8x");
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &features);
    EXPECT(features.sampleRateShading == VK_TRUE,
           "sampleRateShading advertised (4x/8x, minSampleShading in (0,1])");

    VkImageFormatProperties ifp{};
    VkResult r = vkGetPhysicalDeviceImageFormatProperties(
        ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp);
    EXPECT(r == VK_SUCCESS &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "colour attachment image format properties advertise 4x/8x");
    r = vkGetPhysicalDeviceImageFormatProperties(
        ctx.phys, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
        &ifp);
    EXPECT(r == VK_SUCCESS &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "depth attachment image format properties advertise 4x/8x");
    r = vkGetPhysicalDeviceImageFormatProperties(
        ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp);
    EXPECT(r == VK_SUCCESS &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "linear colour attachment image format properties report 1x");
    r = vkGetPhysicalDeviceImageFormatProperties(
        ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
        &ifp);
    EXPECT(r == VK_SUCCESS &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "colour+sampled image format properties advertise 4x/8x for "
           "sampler2DMS");
    std::printf("msaa: caps: colour/depth 4x+8x advertised, sampleRateShading "
                "true (minSampleShading in (0,1])\n");
    return true;
}

// ---------------------------------------------------------------------------
// sampler2DMS fetch/query probe: dispatches msaa_fetch*.comp (local_size_x=1)
// over 17 invocations that each fetch every sample of one probe pixel with
// OpImageFetch(..., Sample s) and also query OpImageQuerySamples.  The image
// bytes are read from the UMA allocation (rendered MSAA colour for the float
// probes, or host-filled MSAA colour for the integer probes) and compared
// bit-for-bit against the shader output.
// ---------------------------------------------------------------------------
bool run_msaa_fetch_probe(GfxContext& ctx, const Image& img,
                          const char* spv, VkImageLayout old_layout,
                          bool integer, bool is_signed, const char* label,
                          bool expect_reject = false,
                          const FetchFormat* ff = nullptr,
                          uint32_t invocations = 17) {
    std::vector<uint8_t> src;
    if (!read_image(ctx, img, &src)) return false;
    const uint32_t samples = img.samples;
    const uint32_t bpp = ff ? ff->bpp : 4u;
    const bool out_integer = ff ? ff->integer : integer;
    const char* spv_name = ff ? ff->spv : spv;
    const size_t out_bytes = static_cast<size_t>(invocations) * 9 * 4 * 4;

    VkShaderModule mod = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/" + spv_name);
    if (!mod) return false;
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[0].descriptorCount = 1;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    VkComputePipelineCreateInfo cci{};
    cci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cci.stage.module = mod;
    cci.stage.pName = "main";
    cci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult cr = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &cci, nullptr, &pipe);
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    EXPECT(cr == VK_SUCCESS, (std::string("compute pipeline: ") + spv).c_str());
    if (cr != VK_SUCCESS) {
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        return false;
    }
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, &sampler));
    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    VkBuffer out_buf = create_buffer(ctx, out_bytes,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     &out_mem);
    if (!out_buf) return false;
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    std::memset(mapped, 0, out_bytes);
    vkUnmapMemory(ctx.device, out_mem);
    VkDescriptorImageInfo ii{};
    ii.sampler = sampler;
    ii.imageView = img.view;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out_buf;
    bi.offset = 0;
    bi.range = out_bytes;
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ii;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);

    if (!begin(ctx)) return false;
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.srcAccessMask = 0;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.oldLayout = old_layout;
    bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.image = img.image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &bar);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, invocations, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo sub_info{};
    sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    sub_info.commandBufferCount = 1;
    sub_info.pCommandBuffers = &ctx.cb;
    const VkResult sr =
        vkQueueSubmit(ctx.queue, 1, &sub_info, VK_NULL_HANDLE);
    if (expect_reject) {
        if (sr == VK_SUCCESS) vkQueueWaitIdle(ctx.queue);
        EXPECT(sr != VK_SUCCESS, label);
        if (sr != VK_SUCCESS)
            std::printf("ok   %s: rejected loudly (%d)\n", label,
                        static_cast<int>(sr));
        vkDestroyBuffer(ctx.device, out_buf, nullptr);
        vkFreeMemory(ctx.device, out_mem, nullptr);
        vkDestroySampler(ctx.device, sampler, nullptr);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        return sr != VK_SUCCESS;
    }
    VK_CHECK(sr);
    VK_CHECK(vkQueueWaitIdle(ctx.queue));

    VK_CHECK(vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    const uint32_t* words = static_cast<const uint32_t*>(mapped);
    uint32_t mismatches = 0;
    bool count_ok = true;
    for (uint32_t i = 0; i < invocations; ++i) {
        uint32_t px = (i & 3u) * 21u;
        uint32_t py = (i >> 2u) * 21u;
        if (i == 16u) {
            px = 32;
            py = 32;
        }
        for (uint32_t s = 0; s < 8; ++s) {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t got = words[(i * 9 + s) * 4 + c];
                uint32_t want = 0;
                if (s < samples) {
                    const uint8_t* texel =
                        src.data() +
                        ((static_cast<size_t>(py) * img.width + px) *
                             samples +
                         s) * bpp;
                    if (ff) {
                        uint32_t words[4] = {0, 0, 0, 0};
                        ff->decode(texel, words);
                        want = words[c];
                    } else {
                        const uint8_t b = texel[c];
                        if (!integer) {
                            const float f = static_cast<float>(b) / 255.0f;
                            std::memcpy(&want, &f, 4);
                        } else if (is_signed) {
                            want = static_cast<uint32_t>(
                                static_cast<int32_t>(
                                    static_cast<int8_t>(b)));
                        } else {
                            want = b;
                        }
                    }
                }
                if (got != want) {
                    if (mismatches < 6)
                        std::fprintf(stderr,
                                     "FAIL: %s pixel(%u,%u) sample %u c%u "
                                     "got %08x want %08x\n",
                                     label, px, py, s, c, got, want);
                    ++mismatches;
                }
            }
        }
        const uint32_t got_n = words[(i * 9 + 8) * 4];
        const uint32_t want_n = out_integer
                                    ? samples
                                    : [&]() {
                                          const float f =
                                              static_cast<float>(samples);
                                          uint32_t b = 0;
                                          std::memcpy(&b, &f, 4);
                                          return b;
                                      }();
        if (got_n != want_n) count_ok = false;
    }
    vkUnmapMemory(ctx.device, out_mem);
    EXPECT(mismatches == 0,
           (std::string(label) + ": sampler2DMS sample fetch exact").c_str());
    EXPECT(count_ok,
           (std::string(label) + ": OpImageQuerySamples count exact").c_str());
    if (mismatches == 0 && count_ok)
        std::printf("ok   %s: %ux sampler2DMS texelFetch + textureSamples "
                    "exact\n", label, samples);
    vkDestroyBuffer(ctx.device, out_buf, nullptr);
    vkFreeMemory(ctx.device, out_mem, nullptr);
    vkDestroySampler(ctx.device, sampler, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return mismatches == 0 && count_ok;
}

// Verifies the fixed sample pattern, interior/exterior coverage and the
// resolve average in one pass, then does the same draw at 1x to prove the
// non-MSAA path is unchanged.
bool test_edge_and_average(GfxContext& ctx) {
    ObjectSet msaa;
    RenderPassOptions rpo;
    rpo.samples = 4;
    rpo.depth = true;
    rpo.resolve = true;
    PipelineOptions po;
    po.samples = 4;
    if (!setup_msaa_pass(ctx, rpo, po, &msaa)) return false;
    if (!begin(ctx)) return false;
    if (!draw_pass(ctx, msaa, kRectVerts)) return false;
    if (!submit(ctx)) return false;

    std::vector<uint8_t> color, depth, resolved;
    if (!read_image(ctx, msaa.color, &color) ||
        !read_image(ctx, msaa.depth, &depth) ||
        !read_image(ctx, msaa.resolve, &resolved))
        return false;

    const uint8_t green[4] = {0, 255, 0, 255};
    uint32_t interior = 0, exterior = 0, partial = 0, average_bad = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            uint32_t covered = 0;
            for (uint32_t s = 0; s < 4; ++s) {
                const uint8_t* p = pixel(color, x, y, s);
                if (p[0] == green[0] && p[1] == green[1] && p[2] == green[2])
                    ++covered;
            }
            if (covered == 4) ++interior;
            if (covered == 0) ++exterior;
            if (covered > 0 && covered < 4) ++partial;
            const uint8_t* r =
                resolved.data() + (static_cast<size_t>(y) * kW + x) * 4;
            for (int c = 0; c < 4; ++c) {
                uint32_t sum = 0;
                for (uint32_t s = 0; s < 4; ++s)
                    sum += pixel(color, x, y, s)[c];
                const uint8_t want = static_cast<uint8_t>((sum + 2) / 4);
                if (r[c] != want) ++average_bad;
            }
        }
    }
    EXPECT(average_bad == 0,
           "every resolved texel equals round(sum of the 4 samples / 4)");
    EXPECT(interior == 32u * kH,
           "columns 0..31 are fully covered on all four samples");
    EXPECT(exterior == 31u * kH,
           "columns 33..63 have no covered samples");
    EXPECT(partial == kH,
           "exactly column 32 is partially covered (one edge column)");

    // The fixed pattern: the edge at x=32.5 keeps samples 0 and 2.
    bool mask_ok = true;
    bool resolved_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        const uint32_t expect_inside[4] = {1, 0, 1, 0};
        for (uint32_t s = 0; s < 4; ++s) {
            const uint8_t* p = pixel(color, 32, y, s);
            const bool is_green =
                p[0] == green[0] && p[1] == green[1] && p[2] == green[2];
            if (is_green != (expect_inside[s] != 0)) mask_ok = false;
        }
        const uint8_t* r = resolved.data() + (static_cast<size_t>(y) * kW + 32) * 4;
        if (r[0] != 0 || r[1] != 128 || r[2] != 0 || r[3] != 255)
            resolved_ok = false;
    }
    EXPECT(mask_ok,
           "edge pixel keeps exactly samples 0 and 2 (fixed 4x positions)");
    EXPECT(resolved_ok,
           "edge pixel resolves green/black 2:2 to (0,128,0,255)");
    std::printf("msaa: edge: interior=%u exterior=%u partial=%u, "
                "pixel(32,32) samples=G,0,G,0 resolve=(%u,%u,%u,%u)\n",
                interior, exterior, partial,
                resolved[(32 * kW + 32) * 4 + 0],
                resolved[(32 * kW + 32) * 4 + 1],
                resolved[(32 * kW + 32) * 4 + 2],
                resolved[(32 * kW + 32) * 4 + 3]);

    // 1x comparison: the same rectangle has a hard edge at x=32 (pixel 32's
    // centre lies exactly on the edge and is inside), with no intermediate
    // colours anywhere.
    ObjectSet one;
    RenderPassOptions rpo1;
    rpo1.samples = 1;
    rpo1.color_final = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    PipelineOptions po1;
    po1.samples = 1;
    if (!create_image(ctx, &one.color, VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    if (!create_render_pass(ctx, rpo1, &one.rp)) return false;
    if (!create_framebuffer(ctx, one.rp, {&one.color}, &one.fb)) return false;
    if (create_graphics_pipeline(ctx, one.rp, po1, &one.pipeline) != VK_SUCCESS)
        return false;
    one.vb = create_buffer(ctx, sizeof(kLeftRect),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &one.vb_mem);
    if (!one.vb) return false;
    if (!upload(ctx, one.vb_mem, kLeftRect, sizeof(kLeftRect))) return false;
    if (!begin(ctx)) return false;
    if (!draw_pass(ctx, one, kRectVerts)) return false;
    if (!submit(ctx)) return false;
    std::vector<uint8_t> px1;
    if (!read_image(ctx, one.color, &px1)) return false;
    uint32_t intermediate = 0, green1 = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = px1.data() + (static_cast<size_t>(y) * kW + x) * 4;
            const bool is_green = p[0] == 0 && p[1] == 255 && p[2] == 0;
            const bool is_black = p[0] == 0 && p[1] == 0 && p[2] == 0;
            if (is_green) ++green1;
            if (!is_green && !is_black) ++intermediate;
        }
    }
    // 1x comparison: the rectangle's right edge is at x=32.5, so the pixel
    // centre of column 32 lies exactly on a non-top-left (right) edge and is
    // excluded by the Vulkan top-left rule. Columns 0..31 are fully green.
    EXPECT(green1 == 32u * kH,
           "1x path fills columns 0..31 with the flat green colour");
    EXPECT(intermediate == 0, "1x path has no intermediate edge colours");
    std::printf("msaa: 1x comparison: green=%u intermediate=%u\n", green1,
                intermediate);

    EXPECT(run_msaa_fetch_probe(ctx, msaa.color, "msaa_fetch.spv",
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false,
                                false, "4x float MSAA"),
           "4x sampler2DMS fetch/query probe");
    one.destroy(ctx);
    msaa.destroy(ctx);
    return true;
}

// Depth: far red rectangle first, then the near green rectangle.  At the
// shared edge pixel the depth test must accept near only on the covered
// samples, leaving a per-sample near/far depth attachment and a 2:2 resolved
// colour.  This is the depth-resolve evidence for G6.5 (core Vulkan has no
// depth resolve attachment; the 4x depth image is inspected directly).
bool test_depth_resolve(GfxContext& ctx) {
    ObjectSet o;
    RenderPassOptions rpo;
    rpo.samples = 4;
    rpo.depth = true;
    rpo.resolve = true;
    PipelineOptions po;
    po.depth_tri = true;
    po.samples = 4;
    po.depth_test = true;
    po.depth_write = true;
    if (!setup_msaa_pass(ctx, rpo, po, &o)) return false;
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, kRectVerts, 1, 0, 0);            // far red z=0.75
    vkCmdDraw(ctx.cb, kRectVerts, 1, kRectVerts, 0);   // near green z=0.25
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> color, resolved;
    if (!read_image(ctx, o.color, &color) ||
        !read_image(ctx, o.resolve, &resolved))
        return false;
    void* depth_mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, o.depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &depth_mapped));
    const float* dp = static_cast<const float*>(depth_mapped);

    bool depth_ok = true;
    bool resolved_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t s = 0; s < 4; ++s) {
            const float d = dp[(static_cast<size_t>(y) * kW + 31) * 4 + s];
            if (std::fabs(d - 0.25f) > 1e-5f) depth_ok = false;
            const float d2 = dp[(static_cast<size_t>(y) * kW + 33) * 4 + s];
            if (std::fabs(d2 - 0.75f) > 1e-5f) depth_ok = false;
            const float de = dp[(static_cast<size_t>(y) * kW + 32) * 4 + s];
            const float want = (s == 0 || s == 2) ? 0.25f : 0.75f;
            if (std::fabs(de - want) > 1e-5f) depth_ok = false;
        }
        const uint8_t* r31 =
            resolved.data() + (static_cast<size_t>(y) * kW + 31) * 4;
        const uint8_t* r33 =
            resolved.data() + (static_cast<size_t>(y) * kW + 33) * 4;
        const uint8_t* r32 =
            resolved.data() + (static_cast<size_t>(y) * kW + 32) * 4;
        if (r31[0] != 0 || r31[1] != 255 || r31[2] != 0) resolved_ok = false;
        if (r33[0] != 255 || r33[1] != 0 || r33[2] != 0) resolved_ok = false;
        if (r32[0] != 128 || r32[1] != 128 || r32[2] != 0) resolved_ok = false;
        // The resolved texel is still the average of the four samples.
        for (int c = 0; c < 4; ++c) {
            uint32_t sum = 0;
            for (uint32_t s = 0; s < 4; ++s)
                sum += pixel(color, 32, y, s)[c];
            if (r32[c] != static_cast<uint8_t>((sum + 2) / 4))
                resolved_ok = false;
        }
    }
    vkUnmapMemory(ctx.device, o.depth.memory);
    EXPECT(depth_ok,
           "per-sample depth: edge sample 0/2=0.25, 1/3=0.75; interiors "
           "uniform");
    EXPECT(resolved_ok,
           "depth-tested edge resolves green/red 2:2 to (128,128,0,255)");
    std::printf("msaa: depth-resolve: edge depth samples = %.3f,%.3f,%.3f,"
                "%.3f; resolved = 128,128,0; interior near=0.25 far=0.75\n",
                dp[(32 * kW + 32) * 4 + 0], dp[(32 * kW + 32) * 4 + 1],
                dp[(32 * kW + 32) * 4 + 2], dp[(32 * kW + 32) * 4 + 3]);
    o.destroy(ctx);
    return true;
}

// G6.5 8x: the same depth-tested edge at 8x.  The standard 8x pattern keeps
// samples 1,3,4,5 of column 32 inside the near (green) rectangle and samples
// 0,2,6,7 inside the far (red) one, so the edge resolves 4:4 to (128,128,0).
// Every per-sample colour and depth attachment byte is compared against the
// fixed pattern.
bool test_edge_8x(GfxContext& ctx) {
    ObjectSet o;
    RenderPassOptions rpo;
    rpo.samples = 8;
    rpo.depth = true;
    rpo.resolve = true;
    PipelineOptions po;
    po.depth_tri = true;
    po.samples = 8;
    po.depth_test = true;
    po.depth_write = true;
    if (!setup_msaa_pass(ctx, rpo, po, &o)) return false;
    if (!begin(ctx)) return false;
    VkClearValue clears[2]{};
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdDraw(ctx.cb, kRectVerts, 1, 0, 0);           // far red z=0.75
    vkCmdDraw(ctx.cb, kRectVerts, 1, kRectVerts, 0);  // near green z=0.25
    vkCmdEndRenderPass(ctx.cb);
    if (!submit(ctx)) return false;

    std::vector<uint8_t> color, resolved;
    if (!read_image(ctx, o.color, &color) ||
        !read_image(ctx, o.resolve, &resolved))
        return false;
    void* depth_mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, o.depth.memory, 0, VK_WHOLE_SIZE, 0,
                         &depth_mapped));
    const float* dp = static_cast<const float*>(depth_mapped);

    // Samples of column 32 covered by the near rectangle (x < 32.5).
    const bool near_sample[8] = {false, true, false, true,
                                 true,  true, false, false};
    bool colour_ok = true, depth_ok = true, resolve_ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t s = 0; s < 8; ++s) {
            const uint8_t* p = pixel(color, 32, y, s, 8);
            const bool is_green = p[0] == 0 && p[1] == 255 && p[2] == 0;
            const bool is_red = p[0] == 255 && p[1] == 0 && p[2] == 0;
            if (is_green != near_sample[s]) colour_ok = false;
            if (is_red == near_sample[s]) colour_ok = false;
            const float d = dp[(static_cast<size_t>(y) * kW + 32) * 8 + s];
            const float want = near_sample[s] ? 0.25f : 0.75f;
            if (std::fabs(d - want) > 1e-5f) depth_ok = false;
            // Interior column 31 is fully near, column 33 fully far.
            const float d31 = dp[(static_cast<size_t>(y) * kW + 31) * 8 + s];
            const float d33 = dp[(static_cast<size_t>(y) * kW + 33) * 8 + s];
            if (std::fabs(d31 - 0.25f) > 1e-5f ||
                std::fabs(d33 - 0.75f) > 1e-5f)
                depth_ok = false;
            const uint8_t* p31 = pixel(color, 31, y, s, 8);
            const uint8_t* p33 = pixel(color, 33, y, s, 8);
            if (!(p31[1] == 255 && p31[0] == 0 && p31[2] == 0))
                colour_ok = false;
            if (!(p33[0] == 255 && p33[1] == 0 && p33[2] == 0))
                colour_ok = false;
        }
        const uint8_t* r32 =
            resolved.data() + (static_cast<size_t>(y) * kW + 32) * 4;
        if (r32[0] != 128 || r32[1] != 128 || r32[2] != 0 || r32[3] != 255)
            resolve_ok = false;
        for (int c = 0; c < 4; ++c) {
            uint32_t sum = 0;
            for (uint32_t s = 0; s < 8; ++s)
                sum += pixel(color, 32, y, s, 8)[c];
            if (r32[c] != static_cast<uint8_t>((sum + 4) / 8))
                resolve_ok = false;
        }
    }
    vkUnmapMemory(ctx.device, o.depth.memory);
    EXPECT(colour_ok,
           "8x per-sample colour: edge keeps near samples 1,3,4,5 and far "
           "samples 0,2,6,7; interiors uniform");
    EXPECT(depth_ok,
           "8x per-sample depth: near samples 0.25, far 0.75, interiors "
           "uniform");
    EXPECT(resolve_ok,
           "8x depth-tested edge resolves green/red 4:4 to (128,128,0,255) "
           "with round((sum of 8)/8)");
    std::printf("msaa: 8x edge: resolved=(%u,%u,%u,%u), near samples "
                "1,3,4,5; interior 31 green, 33 red\n",
                resolved[(32 * kW + 32) * 4 + 0],
                resolved[(32 * kW + 32) * 4 + 1],
                resolved[(32 * kW + 32) * 4 + 2],
                resolved[(32 * kW + 32) * 4 + 3]);
    EXPECT(run_msaa_fetch_probe(ctx, o.color, "msaa_fetch.spv",
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false,
                                false, "8x float MSAA"),
           "8x sampler2DMS fetch/query probe");
    o.destroy(ctx);
    return true;
}

// Explicit vkCmdResolveImage must produce exactly the same 1x image as the
// render-pass resolve attachment for the same draw.
bool test_explicit_resolve(GfxContext& ctx) {
    // Render-pass resolve reference.
    ObjectSet auto_resolve;
    RenderPassOptions rpo;
    rpo.samples = 4;
    rpo.resolve = true;
    PipelineOptions po;
    po.samples = 4;
    if (!setup_msaa_pass(ctx, rpo, po, &auto_resolve)) return false;
    if (!begin(ctx) || !draw_pass(ctx, auto_resolve, kRectVerts) ||
        !submit(ctx))
        return false;
    std::vector<uint8_t> auto_px;
    if (!read_image(ctx, auto_resolve.resolve, &auto_px)) return false;

    // Same draw without a resolve attachment, followed by vkCmdResolveImage.
    ObjectSet explicit_resolve;
    RenderPassOptions rpo2;
    rpo2.samples = 4;
    PipelineOptions po2;
    po2.samples = 4;
    if (!create_image(ctx, &explicit_resolve.color, VK_FORMAT_R8G8B8A8_UNORM,
                      4, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    if (!create_image(ctx, &explicit_resolve.resolve,
                      VK_FORMAT_R8G8B8A8_UNORM, 1,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    if (!create_render_pass(ctx, rpo2, &explicit_resolve.rp)) return false;
    if (!create_framebuffer(ctx, explicit_resolve.rp,
                            {&explicit_resolve.color},
                            &explicit_resolve.fb))
        return false;
    if (create_graphics_pipeline(ctx, explicit_resolve.rp, po2,
                                 &explicit_resolve.pipeline) != VK_SUCCESS)
        return false;
    explicit_resolve.vb = create_buffer(
        ctx, sizeof(kLeftRect), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        &explicit_resolve.vb_mem);
    if (!explicit_resolve.vb) return false;
    if (!upload(ctx, explicit_resolve.vb_mem, kLeftRect, sizeof(kLeftRect)))
        return false;
    if (!begin(ctx) || !draw_pass(ctx, explicit_resolve, kRectVerts))
        return false;
    VkImageResolve region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {kW, kH, 1};
    vkCmdResolveImage(ctx.cb, explicit_resolve.color.image,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      explicit_resolve.resolve.image,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    if (!submit(ctx)) return false;
    std::vector<uint8_t> explicit_px;
    if (!read_image(ctx, explicit_resolve.resolve, &explicit_px)) return false;
    EXPECT(auto_px.size() == explicit_px.size() &&
               std::memcmp(auto_px.data(), explicit_px.data(),
                           auto_px.size()) == 0,
           "vkCmdResolveImage matches the render-pass resolve byte for byte");
    std::printf("msaa: explicit vkCmdResolveImage matches the resolve "
                "attachment (%zu bytes)\n", auto_px.size());

    auto_resolve.destroy(ctx);
    explicit_resolve.destroy(ctx);
    return true;
}

// Integer sampler2DMS/isampler2DMS probes over host-filled 4x RGBA8_UINT/SINT
// images (linear UMA layout: pixel-interleaved samples, rowPitch = w*4*4).
bool test_integer_msaa_fetch(GfxContext& ctx) {
    bool ok = true;
    Image u{}, i{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!create_image(ctx, &u, VK_FORMAT_R8G8B8A8_UINT, 4, usage,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &i, VK_FORMAT_R8G8B8A8_SINT, 4, usage,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    auto fill = [&](Image& img) -> bool {
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        uint8_t* p = static_cast<uint8_t*>(mapped);
        for (uint32_t y = 0; y < img.height; ++y)
            for (uint32_t x = 0; x < img.width; ++x)
                for (uint32_t s = 0; s < img.samples; ++s)
                    for (uint32_t c = 0; c < 4; ++c) {
                        const size_t off =
                            ((static_cast<size_t>(y) * img.width + x) * 4 *
                             img.samples) +
                            s * 4 + c;
                        p[off] = static_cast<uint8_t>(
                            (x * 37u + y * 53u + s * 97u + c * 11u + 3u) &
                            0xFFu);
                    }
        vkUnmapMemory(ctx.device, img.memory);
        return true;
    };
    if (!fill(u) || !fill(i)) return false;
    ok = ok && run_msaa_fetch_probe(ctx, u, "msaa_fetch_u.spv",
                                    VK_IMAGE_LAYOUT_UNDEFINED, true, false,
                                    "4x usampler2DMS MSAA");
    ok = ok && run_msaa_fetch_probe(ctx, i, "msaa_fetch_i.spv",
                                    VK_IMAGE_LAYOUT_UNDEFINED, true, true,
                                    "4x isampler2DMS MSAA");
    destroy_image(ctx, &u);
    destroy_image(ctx, &i);
    return ok;
}


// Bounded generic-format sampler2DMS fetch probes: the additive descriptor
// IDs 128..163 cover Vulkan 1.1 generic UNORM/SNORM/UINT/SINT/SFLOAT/MSAA
// formats beyond RGBA8.
bool test_generic_msaa_fetch(GfxContext& ctx) {
    bool ok = true;
    // A generic sampled image can be memory-resident without colour-attachment
    // usage; sampler2DMS fetch reads width*bpp*samples rows.
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const FetchFormat fmts[] = {
        {VK_FORMAT_R16G16B16A16_SFLOAT, 8, false, "msaa_fetch.spv",
         decode_rgba16f},
        {VK_FORMAT_R32G32B32A32_SFLOAT, 16, false, "msaa_fetch.spv",
         decode_rgba32f},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false, "msaa_fetch.spv",
         decode_a2b10g10r10},
        {VK_FORMAT_R8G8_SINT, 2, true, "msaa_fetch_i.spv",
         decode_r8g8sint},
        {VK_FORMAT_R16G16_UINT, 4, true, "msaa_fetch_u.spv",
         decode_r16g16uint},
        {VK_FORMAT_R5G6B5_UNORM_PACK16, 2, false, "msaa_fetch.spv",
         decode_r5g6b5},
        {VK_FORMAT_R8_SNORM, 1, false, "msaa_fetch.spv", decode_r8snorm},
        {VK_FORMAT_R8G8_UNORM, 2, false, "msaa_fetch.spv",
         decode_r8g8unorm},
        {VK_FORMAT_R8G8_SNORM, 2, false, "msaa_fetch.spv",
         decode_r8g8snorm},
        {VK_FORMAT_R8G8B8A8_SNORM, 4, false, "msaa_fetch.spv",
         decode_r8g8b8a8snorm},
        {VK_FORMAT_A8B8G8R8_SNORM_PACK32, 4, false, "msaa_fetch.spv",
         decode_r8g8b8a8snorm},
        {VK_FORMAT_R16_UNORM, 2, false, "msaa_fetch.spv", decode_r16unorm},
        {VK_FORMAT_R16_SNORM, 2, false, "msaa_fetch.spv", decode_r16snorm},
        {VK_FORMAT_R16G16_UNORM, 4, false, "msaa_fetch.spv",
         decode_r16g16unorm},
        {VK_FORMAT_R16G16_SNORM, 4, false, "msaa_fetch.spv",
         decode_r16g16snorm},
        {VK_FORMAT_R16G16B16A16_UNORM, 8, false, "msaa_fetch.spv",
         decode_r16g16b16a16unorm},
        {VK_FORMAT_R16G16B16A16_SNORM, 8, false, "msaa_fetch.spv",
         decode_r16g16b16a16snorm},
    };
    auto run_one = [&](const FetchFormat& ff, uint32_t samples) -> bool {
        Image img{};
        const VkImageTiling tiling =
            ff.format == VK_FORMAT_R32G32B32A32_SFLOAT
                ? VK_IMAGE_TILING_OPTIMAL
                : VK_IMAGE_TILING_LINEAR;
        if (!create_image(ctx, &img, ff.format, samples, usage,
                          VK_IMAGE_ASPECT_COLOR_BIT, tiling))
            return false;
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                        &mapped) != VK_SUCCESS)
            return false;
        uint8_t* p = static_cast<uint8_t*>(mapped);
        const size_t bytes = static_cast<size_t>(img.width) * img.height *
                             ff.bpp * img.samples;
        for (size_t i = 0; i < bytes; ++i)
            p[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        vkUnmapMemory(ctx.device, img.memory);
        std::string tag = std::to_string(samples) +
                          "x generic MSAA " +
                          std::to_string(static_cast<int>(ff.format));
        const bool passed = run_msaa_fetch_probe(
            ctx, img, ff.spv, VK_IMAGE_LAYOUT_UNDEFINED, ff.integer, false,
            tag.c_str(), false, &ff, 5);
        destroy_image(ctx, &img);
        return passed;
    };
    for (const FetchFormat& ff : fmts) {
        ok = ok && run_one(ff, 4);
    }
    // 8x sample-index fetch for representative new UNORM/SNORM layouts.
    ok = ok && run_one(
                   FetchFormat{VK_FORMAT_R16G16B16A16_UNORM, 8, false,
                               "msaa_fetch.spv", decode_r16g16b16a16unorm},
                   8);
    ok = ok && run_one(
                   FetchFormat{VK_FORMAT_R8G8_SNORM, 2, false,
                               "msaa_fetch.spv", decode_r8g8snorm},
                   8);
    // Generic sampled-only formats advertise 4x/8x on optimal tiling.
    for (VkFormat f : {VK_FORMAT_R8_SNORM, VK_FORMAT_R16_SNORM,
                       VK_FORMAT_R16G16_UNORM,
                       VK_FORMAT_R16G16B16A16_SNORM}) {
        VkImageFormatProperties ifp{};
        const VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT, 0, &ifp);
        EXPECT(qr == VK_SUCCESS &&
                   (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
                   (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
               "generic sampled format advertises 4x/8x sampler2DMS samples");
    }
    // A generic-format image still rejects a 1x sampler2DMS binding.
    {
        Image one{};
        if (!create_image(ctx, &one, VK_FORMAT_R16G16B16A16_SFLOAT, 1,
                          usage, VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        ok = ok && run_msaa_fetch_probe(
                       ctx, one, "msaa_fetch.spv", VK_IMAGE_LAYOUT_UNDEFINED,
                       false, false,
                       "1x generic image bound to sampler2DMS", true);
        destroy_image(ctx, &one);
    }
    // Generic 2D-array and cube single-sample images/views are accepted for
    // the bounded generic nearest single-mip path, while sampler2DMS rejects
    // those array/cube views loudly (MSAA stays 2D-only).
    {
        auto make_alt = [&](VkFormat fmt, uint32_t layers,
                            VkImageViewType vtype, VkImageCreateFlags flags,
                            Image* out) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.flags = flags;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = fmt;
            ii.extent = {kW, kH, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = layers;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
                VK_SUCCESS)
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
            std::vector<uint8_t> zeros(static_cast<size_t>(req.size), 0);
            upload(ctx, out->memory, zeros.data(), zeros.size());
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = out->image;
            vi.viewType = vtype;
            vi.format = fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                   layers};
            if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) !=
                VK_SUCCESS)
                return false;
            out->format = fmt;
            out->width = kW;
            out->height = kH;
            out->samples = 1;
            out->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            return true;
        };
        Image arr{};
        const bool arr_made =
            make_alt(VK_FORMAT_R16G16B16A16_SFLOAT, 3,
                     VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, &arr);
        EXPECT(arr_made, "generic 2D-array image/view accepted");
        ok = ok && arr_made;
        if (arr_made) {
            ok = ok && run_msaa_fetch_probe(
                           ctx, arr, "msaa_fetch.spv",
                           VK_IMAGE_LAYOUT_UNDEFINED, false, false,
                           "generic 2D_ARRAY view bound to sampler2DMS",
                           true);
        }
        destroy_image(ctx, &arr);
        Image cube{};
        const bool cube_made =
            make_alt(VK_FORMAT_R16G16B16A16_SFLOAT, 6,
                     VK_IMAGE_VIEW_TYPE_CUBE,
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &cube);
        EXPECT(cube_made, "generic cube image/view accepted");
        ok = ok && cube_made;
        if (cube_made) {
            ok = ok && run_msaa_fetch_probe(
                           ctx, cube, "msaa_fetch.spv",
                           VK_IMAGE_LAYOUT_UNDEFINED, false, false,
                           "generic CUBE view bound to sampler2DMS", true);
        }
        destroy_image(ctx, &cube);
    }
    return ok;
}

// Host-filled colour MSAA images exercise the sampler2DMS compute fetch path
// without relying on a rendered attachment (fast host + RTL fetch coverage).
bool test_float_msaa_fetch(GfxContext& ctx) {
    bool ok = true;
    Image f4{}, f8{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!create_image(ctx, &f4, VK_FORMAT_R8G8B8A8_UNORM, 4, usage,
                      VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_image(ctx, &f8, VK_FORMAT_R8G8B8A8_UNORM, 8, usage,
                      VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    auto fill = [&](Image& img) -> bool {
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0,
                             &mapped));
        uint8_t* p = static_cast<uint8_t*>(mapped);
        for (uint32_t y = 0; y < img.height; ++y)
            for (uint32_t x = 0; x < img.width; ++x)
                for (uint32_t s = 0; s < img.samples; ++s)
                    for (uint32_t c = 0; c < 4; ++c) {
                        const size_t off =
                            ((static_cast<size_t>(y) * img.width + x) * 4 *
                             img.samples) +
                            s * 4 + c;
                        p[off] = static_cast<uint8_t>(
                            (x * 37u + y * 53u + s * 97u + c * 11u + 3u) &
                            0xFFu);
                    }
        vkUnmapMemory(ctx.device, img.memory);
        return true;
    };
    if (!fill(f4) || !fill(f8)) return false;
    ok = ok && run_msaa_fetch_probe(ctx, f4, "msaa_fetch.spv",
                                    VK_IMAGE_LAYOUT_UNDEFINED, false, false,
                                    "4x sampler2DMS host-filled MSAA");
    ok = ok && run_msaa_fetch_probe(ctx, f8, "msaa_fetch.spv",
                                    VK_IMAGE_LAYOUT_UNDEFINED, false, false,
                                    "8x sampler2DMS host-filled MSAA");
    destroy_image(ctx, &f4);
    destroy_image(ctx, &f8);
    return ok;
}

// Negative paths must fail loudly at creation time.
bool test_astc_decode_mode_validation(GfxContext& ctx) {
    // VK_EXT_astc_decode_mode extension/feature/view contract shared by the
    // host RefBackend and RTL SimBackend (view creation is host ICD state;
    // actual decode sampling is exercised by the existing ASTC host/RTL
    // texture cases).
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_astc_decode_mode") == 0) {
            ++matches;
            spec1 = e.specVersion == 1;
        }
    EXPECT(matches == 1 && spec1,
           "VK_EXT_astc_decode_mode advertised once at spec version 1");
    VkPhysicalDeviceASTCDecodeFeaturesEXT feat{};
    feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
    feat.decodeModeSharedExponent = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.decodeModeSharedExponent == VK_FALSE,
           "VK_EXT_astc_decode_mode shared-exponent feature false");

    auto make_img = [](VkDevice dev, VkFormat fmt, VkImage* img,
                       VkDeviceMemory* mem) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, img) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, *img, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &ai, nullptr, mem) != VK_SUCCESS)
            return false;
        return vkBindImageMemory(dev, *img, *mem, 0) == VK_SUCCESS;
    };
    auto try_view = [](VkDevice dev, VkImage image, VkFormat fmt,
                       const void* pnext) -> VkResult {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = pnext;
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        VkResult r = vkCreateImageView(dev, &vi, nullptr, &v);
        if (v) vkDestroyImageView(dev, v, nullptr);
        return r;
    };

    VkImage ldr = VK_NULL_HANDLE, srgb = VK_NULL_HANDLE, hdr = VK_NULL_HANDLE,
            rgba = VK_NULL_HANDLE;
    VkDeviceMemory ldr_m = VK_NULL_HANDLE, srgb_m = VK_NULL_HANDLE,
                   hdr_m = VK_NULL_HANDLE, rgba_m = VK_NULL_HANDLE;
    const bool made =
        make_img(ctx.device, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &ldr, &ldr_m) &&
        make_img(ctx.device, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, &srgb, &srgb_m) &&
        make_img(ctx.device, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, &hdr, &hdr_m) &&
        make_img(ctx.device, VK_FORMAT_R8G8B8A8_UNORM, &rgba, &rgba_m);
    EXPECT(made, "ASTC decode-mode validation images created");
    if (made) {
        VkImageViewASTCDecodeModeEXT dm{};
        dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
        dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) == VK_SUCCESS,
               "ASTC LDR decodeMode RGBA16F view accepted");
        dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) == VK_SUCCESS,
               "ASTC LDR decodeMode R8G8B8A8 view accepted");
        EXPECT(try_view(ctx.device, srgb, VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
                        &dm) == VK_SUCCESS,
               "ASTC sRGB decodeMode R8G8B8A8 view accepted (no effect)");
        dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
        EXPECT(try_view(ctx.device, hdr, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                        &dm) == VK_SUCCESS,
               "ASTC HDR decodeMode RGBA16F view accepted");
        dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
        EXPECT(try_view(ctx.device, hdr, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                        &dm) == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "ASTC HDR decodeMode R8G8B8A8 rejected (VUID 02232)");
        dm.decodeMode = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) == VK_ERROR_FEATURE_NOT_PRESENT,
               "ASTC E5B9G9R9 decodeMode rejected (VUID 02231)");
        dm.decodeMode = VK_FORMAT_UNDEFINED;
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "ASTC invalid decodeMode rejected (VUID 02230)");
        dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
        EXPECT(try_view(ctx.device, rgba, VK_FORMAT_R8G8B8A8_UNORM, &dm) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "ASTC decode-mode on non-ASTC view rejected (VUID 04084)");
        VkImageViewASTCDecodeModeEXT dm2 = dm;
        dm.pNext = &dm2;
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) == VK_ERROR_INITIALIZATION_FAILED,
               "ASTC duplicate decode-mode struct rejected");
        dm.pNext = nullptr;
        dm.sType = static_cast<VkStructureType>(0);
        EXPECT(try_view(ctx.device, ldr, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                        &dm) != VK_SUCCESS,
               "ASTC invalid decode-mode sType rejected");
    }
    if (ldr) vkDestroyImage(ctx.device, ldr, nullptr);
    if (srgb) vkDestroyImage(ctx.device, srgb, nullptr);
    if (hdr) vkDestroyImage(ctx.device, hdr, nullptr);
    if (rgba) vkDestroyImage(ctx.device, rgba, nullptr);
    if (ldr_m) vkFreeMemory(ctx.device, ldr_m, nullptr);
    if (srgb_m) vkFreeMemory(ctx.device, srgb_m, nullptr);
    if (hdr_m) vkFreeMemory(ctx.device, hdr_m, nullptr);
    if (rgba_m) vkFreeMemory(ctx.device, rgba_m, nullptr);

    // Feature true rejected; extension-disabled plain device rejects the view
    // struct loudly.
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    feat.decodeModeSharedExponent = VK_TRUE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    const char* ext[] = {"VK_EXT_astc_decode_mode"};
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = ext;
    dci.pNext = &feat;
    VkDevice dtrue = VK_NULL_HANDLE;
    EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dtrue) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               dtrue == VK_NULL_HANDLE,
           "decodeModeSharedExponent true rejected");
    dci.pNext = nullptr;
    dci.enabledExtensionCount = 0;
    dci.ppEnabledExtensionNames = nullptr;
    VkDevice plain = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &plain));
    if (plain) {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (make_img(plain, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &img, &mem)) {
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
            EXPECT(try_view(plain, img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                            &dm) == VK_ERROR_FEATURE_NOT_PRESENT,
                   "decode-mode view struct requires the enabled extension");
        }
        if (img) vkDestroyImage(plain, img, nullptr);
        if (mem) vkFreeMemory(plain, mem, nullptr);
        vkDestroyDevice(plain, nullptr);
    }
    return true;
}

bool test_validation(GfxContext& ctx) {
    bool astc_decode_ok = test_astc_decode_mode_validation(ctx);
    auto make_image = [&](VkFormat format, VkSampleCountFlagBits samples,
                          VkImageUsageFlags usage) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = format;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        return r;
    };
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_2_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "2x image rejected");
    {
        // A sampler2DMS binding must reject a single-sampled image louder
        // than a silent zero/undefined fetch.
        Image one{};
        if (!create_image(ctx, &one, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        EXPECT(run_msaa_fetch_probe(ctx, one, "msaa_fetch.spv",
                                    VK_IMAGE_LAYOUT_UNDEFINED, false, false,
                                    "1x image bound to sampler2DMS", true),
               "sampler2DMS rejects a 1x image view");
        destroy_image(ctx, &one);
    }
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_16_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "16x image rejected");
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == VK_SUCCESS,
           "8x RGBA8 colour attachment accepted");
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT) == VK_SUCCESS,
           "8x sampled image accepted for sampler2DMS texelFetch");
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT) == VK_SUCCESS,
           "4x sampled image accepted for sampler2DMS texelFetch");
    EXPECT(make_image(VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT) != VK_SUCCESS,
           "4x sampled depth image rejected loudly");
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == VK_SUCCESS,
           "4x transfer source usage accepted for resolve");
    // Colour multisampled images do not require COLOR_ATTACHMENT usage:
    // transfer+input-attachment copies before resolving are valid.
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) == VK_SUCCESS,
           "4x input/transfer MSAA image without colour attachment accepted");
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) == VK_SUCCESS,
           "8x input/transfer MSAA image without colour attachment accepted");
    EXPECT(make_image(VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ==
               VK_SUCCESS,
           "4x D32 depth attachment accepted");
    EXPECT(make_image(VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ==
               VK_SUCCESS,
           "8x D32 depth attachment accepted");

    // Depth sample count must match the colour sample count.
    {
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[0].samples = VK_SAMPLE_COUNT_4_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].format = VK_FORMAT_D32_SFLOAT;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dr{
            1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cr;
        sub.pDepthStencilAttachment = &dr;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "render pass with mismatched colour/depth samples rejected");
    }

    // A resolve attachment requires a 4x colour attachment.
    {
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[0].samples = VK_SAMPLE_COUNT_1_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference rr{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cr;
        sub.pResolveAttachments = &rr;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "resolve attachment on a 1x colour attachment rejected");
    }

    // Pipeline/rasterizationSamples and sample-state validation.
    VkRenderPass rp4 = VK_NULL_HANDLE;
    RenderPassOptions rpo;
    rpo.samples = 4;
    if (!create_render_pass(ctx, rpo, &rp4)) return false;
    VkPipeline p = VK_NULL_HANDLE;
    PipelineOptions bad;
    bad.samples = 1;
    EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "pipeline rasterizationSamples=1 against a 4x pass rejected");
    bad = PipelineOptions{};
    bad.samples = 4;
    bad.sample_shading = true;
    bad.min_sample_shading = 0.0f;
    EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "minSampleShading <= 0 rejected");
    bad.min_sample_shading = 1.5f;
    EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "minSampleShading > 1 rejected");
    bad.min_sample_shading = 0.5f;
    EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) == VK_SUCCESS,
           "fractional minSampleShading accepted");
    if (p) {
        vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    bad = PipelineOptions{};
    bad.samples = 4;
    bad.sample_shading = true;
    bad.min_sample_shading = 1.0f;
    EXPECT(create_graphics_pipeline(ctx, rp4, bad, &p) == VK_SUCCESS,
           "sample shading with minSampleShading=1.0 accepted");
    if (p) {
        vkDestroyPipeline(ctx.device, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    vkDestroyRenderPass(ctx.device, rp4, nullptr);

    // Framebuffer attachments must match the render pass sample count.
    {
        VkRenderPass rp_ms = VK_NULL_HANDLE;
        RenderPassOptions rpo_ms;
        rpo_ms.samples = 4;
        if (!create_render_pass(ctx, rpo_ms, &rp_ms)) return false;
        Image one;
        if (!create_image(ctx, &one, VK_FORMAT_R8G8B8A8_UNORM, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT))
            return false;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp_ms;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &one.view;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        EXPECT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "1x colour view on a 4x render pass rejected");
        destroy_image(ctx, &one);
        vkDestroyRenderPass(ctx.device, rp_ms, nullptr);
    }
    std::printf("msaa: validation: 2x/16x, 4x/8x sampled accepted, sampled "
                "MSAA depth/sample mismatch/out-of-range minSampleShading "
                "rejected; fractional minSampleShading accepted\n");
    return astc_decode_ok;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_msaa: setup failed\n");
        return 1;
    }
    // The RTL SimBackend is a functional validation path, not a throughput
    // path. Keep its CTest row to one 4x draw (edge/interior/resolve), the
    // 1x regression and the validation matrix; the raw msaa_rtl row covers
    // the per-sample depth split. Unset runs the complete host suite.
    const char* only = std::getenv("AURORA_VK_MSAA_ONLY");
    const bool edge_only = only && std::strcmp(only, "edge") == 0;
    const bool fetch_only = only && std::strcmp(only, "fetch") == 0;
    bool ok = test_capabilities(ctx);
    if (fetch_only) {
        ok = ok && test_float_msaa_fetch(ctx);
        ok = ok && test_integer_msaa_fetch(ctx);
        ok = ok && test_generic_msaa_fetch(ctx);
        ok = ok && test_validation(ctx);
    } else {
        ok = ok && test_edge_and_average(ctx);
        ok = ok && test_edge_8x(ctx);
        if (!edge_only) {
            ok = ok && test_depth_resolve(ctx);
            ok = ok && test_explicit_resolve(ctx);
        }
        ok = ok && test_float_msaa_fetch(ctx);
        ok = ok && test_integer_msaa_fetch(ctx);
        ok = ok && test_generic_msaa_fetch(ctx);
        ok = ok && test_validation(ctx);
    }

    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);

    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_msaa: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_msaa: PASS\n");
    return 0;
}
