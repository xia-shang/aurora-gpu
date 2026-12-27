// Vulkan 1.3 / VK_KHR_copy_commands2 copy, blit and resolve tests for the
// Aurora ICD (direct link; runs on RefBackend and the RTL SimBackend).
//
// Positive coverage:
//   * extension enumeration + core/KHR entry points;
//   * vkCmdCopyBuffer2 / KHR alias with multiple regions and zero-size region;
//   * vkCmdCopyBufferToImage2 / vkCmdCopyImageToBuffer2 with padded
//     bufferRowLength/bufferImageHeight and non-zero offsets, mip/layer
//     subresources, 3D z slices, and a compressed full-mip image copy;
//   * vkCmdCopyImage2 subregions across mip/layers and 3D depth slices,
//     size-compatible formats (RGBA8_UINT <-> R32_UINT, RGBA8/BGRA8 alias)
//     and same-sample-count MSAA regions;
//   * vkCmdBlitImage2 bounded NEAREST (raw RGB(A) word) and LINEAR
//     (RGBA8_UNORM Q16.16 clamped bilinear) scaling/offset/mirrored paths;
//   * vkCmdResolveImage2 4x/8x RGBA8 exact average (same RTL ROP resolve job
//     as the render-pass resolve path);
//   * storage-image compute dispatch between copy2 upload/readback so the RTL
//     test executes a real kernel on the SimBackend, not only host copies.
//
// Negative coverage (separate mode): malformed sType/pNext chains, offsets,
// extents, strides, aspect/format/sample constraints, missing usage,
// overlapping regions and unsupported blit/resolve cases; rejected commands
// must leave their targets byte-for-byte untouched.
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
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        EXPECT(count == 1, "one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext = VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &ext;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        ::printf("copy_commands2 backend: %s\n", props.deviceName);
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
    size_t size = 0;
    void* mapped = nullptr;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint8_t* mapped = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageType type = VK_IMAGE_TYPE_2D;
    uint32_t width = 0, height = 0, depth = 1;
    uint32_t mips = 1, layers = 1, samples = 1;
};

bool make_buffer(Ctx& ctx, size_t size, VkBufferUsageFlags usage,
                 Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer);
    if (r != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    r = vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory);
    if (r != VK_SUCCESS) return false;
    r = vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0);
    if (r != VK_SUCCESS) return false;
    r = vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                    &out->mapped);
    if (r != VK_SUCCESS) return false;
    out->size = size;
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkResult create_image_raw(Ctx& ctx, VkImageType type, VkFormat format,
                          uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                          uint32_t layers, VkSampleCountFlagBits samples,
                          VkImageUsageFlags usage, VkImageCreateFlags flags,
                          Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = type;
    ii.format = format;
    ii.extent = {w, h, d};
    ii.mipLevels = mips;
    ii.arrayLayers = layers;
    ii.samples = samples;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.flags = flags;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    r = vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory);
    if (r != VK_SUCCESS) return r;
    r = vkBindImageMemory(ctx.device, out->image, out->memory, 0);
    if (r != VK_SUCCESS) return r;
    void* mapped = nullptr;
    r = vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (r != VK_SUCCESS) return r;
    out->mapped = static_cast<uint8_t*>(mapped);
    out->size = req.size;
    out->format = format;
    out->type = type;
    out->width = w;
    out->height = h;
    out->depth = d;
    out->mips = mips;
    out->layers = layers;
    out->samples = samples == VK_SAMPLE_COUNT_4_BIT
                       ? 4u
                       : (samples == VK_SAMPLE_COUNT_8_BIT ? 8u : 1u);
    return VK_SUCCESS;
}

bool create_image(Ctx& ctx, VkImageType type, VkFormat format, uint32_t w,
                  uint32_t h, uint32_t d, uint32_t mips, uint32_t layers,
                  VkSampleCountFlagBits samples, VkImageUsageFlags usage,
                  Image* out) {
    VkResult r = create_image_raw(ctx, type, format, w, h, d, mips, layers,
                                  samples, usage, 0, out);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: create_image fmt=%d %ux%ux%u -> %d\n",
                     static_cast<int>(format), w, h, d,
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->mapped) vkUnmapMemory(ctx.device, img->memory);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkResult create_view(Ctx& ctx, const Image& img, VkImageView* out) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = img.type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D
                                               : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mips, 0,
                           img.layers};
    return vkCreateImageView(ctx.device, &vi, nullptr, out);
}

bool begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
}

bool end_submit(Ctx& ctx) {
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

void image_barrier(Ctx& ctx, const Image& img, VkImageLayout old_layout,
                   VkImageLayout new_layout, VkAccessFlags src_access,
                   VkAccessFlags dst_access) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.image = img.image;
    const bool depth = img.format == VK_FORMAT_D32_SFLOAT ||
                       img.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                       img.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    b.subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                : VK_IMAGE_ASPECT_COLOR_BIT,
                          0, img.mips, 0, img.layers};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b);
}

uint8_t pattern_byte(uint32_t x, uint32_t y, uint32_t layer, uint32_t mip,
                     uint32_t c) {
    return static_cast<uint8_t>((x * 13 + y * 29 + layer * 47 + mip * 71 +
                                 c * 17 + 5) & 0xFFu);
}

void append_dump(std::vector<uint8_t>& dump, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    dump.insert(dump.end(), p, p + n);
}

// G6.6r.5: BC1..BC5 partial-copy matrix helpers.  The compressed-copy
// contract moves raw block bytes; no decode is performed by the copy path.
uint32_t bc_block_bytes(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
            return 16;
        default:
            return 8;
    }
}

void fill_bc_block(uint8_t* dst, uint32_t bb, uint32_t fmt_index,
                   uint32_t layer, uint32_t block, uint32_t seed) {
    for (uint32_t i = 0; i < bb; ++i)
        dst[i] = static_cast<uint8_t>(
            (fmt_index * 43 + layer * 67 + block * 19 + seed * 31 + i * 7 +
             5) & 0xFFu);
}

// Exercises bounded block-aligned partial buffer<->image and image<->image
// copies for BC1..BC5 (including sRGB variants): padded bufferRowLength and
// bufferImageHeight across a two-layer array, partial edge blocks (including
// non-multiple-of-4 width and height ending at the mip edge), and a partial
// block row/column image-to-image copy.  Appends the readback bytes to the
// deterministic RefBackend/RTL dump.
bool test_bc_partial_copies(Ctx& ctx, std::vector<uint8_t>& dump) {
    struct Fmt {
        VkFormat fmt;
        const char* name;
    };
    const Fmt formats[] = {
        {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, "BC1_UNORM"},
        {VK_FORMAT_BC1_RGBA_SRGB_BLOCK, "BC1_SRGB"},
        {VK_FORMAT_BC2_UNORM_BLOCK, "BC2_UNORM"},
        {VK_FORMAT_BC2_SRGB_BLOCK, "BC2_SRGB"},
        {VK_FORMAT_BC3_UNORM_BLOCK, "BC3_UNORM"},
        {VK_FORMAT_BC3_SRGB_BLOCK, "BC3_SRGB"},
        {VK_FORMAT_BC4_UNORM_BLOCK, "BC4_UNORM"},
        {VK_FORMAT_BC5_UNORM_BLOCK, "BC5_UNORM"},
    };
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = true;
    uint32_t passed = 0;
    for (uint32_t fi = 0; fi < sizeof(formats) / sizeof(formats[0]); ++fi) {
        const VkFormat fmt = formats[fi].fmt;
        const uint32_t bb = bc_block_bytes(fmt);
        Image src{}, dst{}, edge{};
        Buffer stage{}, readback{};
        bool fok = create_image(ctx, VK_IMAGE_TYPE_2D, fmt, 8, 8, 1, 1, 2,
                                VK_SAMPLE_COUNT_1_BIT, usage, &src) &&
                   create_image(ctx, VK_IMAGE_TYPE_2D, fmt, 8, 8, 1, 1, 2,
                                VK_SAMPLE_COUNT_1_BIT, usage, &dst) &&
                   create_image(ctx, VK_IMAGE_TYPE_2D, fmt, 6, 5, 1, 1, 1,
                                VK_SAMPLE_COUNT_1_BIT, usage, &edge) &&
                   make_buffer(ctx, 256,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               &stage) &&
                   make_buffer(ctx, 256,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               &readback);
        if (!fok) {
            ok = false;
            destroy_buffer(ctx, &readback);
            destroy_buffer(ctx, &stage);
            destroy_image(ctx, &edge);
            destroy_image(ctx, &dst);
            destroy_image(ctx, &src);
            continue;
        }

        // 8x8 two-layer compressed layout: layer-major dense 2x2 block ladders.
        std::vector<uint8_t> src_dense(8 * bb);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by)
                for (uint32_t bx = 0; bx < 2; ++bx)
                    fill_bc_block(&src_dense[((layer * 2 + by) * 2 + bx) * bb],
                                  bb, fi, layer, by * 2 + bx, 1);
        std::memset(stage.mapped, 0, 256);
        std::memcpy(stage.mapped, src_dense.data(), src_dense.size());
        fok = begin_cb(ctx);
        if (fok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            init.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            fok = end_submit(ctx);
        }

        // Partial buffer->image upload (block column x=4, both block rows and
        // both array layers) with padded bufferRowLength=8 and
        // bufferImageHeight=12.  Padding bytes in the buffer stay untouched.
        std::vector<uint8_t> src_expected = src_dense;
        std::memset(stage.mapped, 0x11, 256);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by) {
                const size_t buf_off = bb + layer * 6 * bb + by * 2 * bb;
                fill_bc_block(static_cast<uint8_t*>(stage.mapped) + buf_off, bb, fi, layer,
                              2 + by, 2);
                fill_bc_block(&src_expected[((layer * 2 + by) * 2 + 1) * bb],
                              bb, fi, layer, 2 + by, 2);
            }
        std::memset(readback.mapped, 0xCC, 256);
        if (fok) fok = begin_cb(ctx);
        if (fok) {
            VkBufferImageCopy up{};
            up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            up.imageOffset = {4, 0, 0};
            up.imageExtent = {4, 8, 1};
            up.bufferOffset = bb;
            up.bufferRowLength = 8;
            up.bufferImageHeight = 12;
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &up);
            VkBufferImageCopy rb{};
            rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            rb.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(ctx.cb, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1,
                                   &rb);
            fok = end_submit(ctx);
        }
        const bool upload_ok =
            fok && std::memcmp(readback.mapped, src_expected.data(),
                               src_expected.size()) == 0;
        EXPECT(upload_ok,
               "BC partial upload with padded row/height + layers exact");
        if (upload_ok) append_dump(dump, readback.mapped, src_expected.size());

        // Partial image->buffer readback with padded row/height: read block
        // column x=0 for both rows/layers; verify padding remains 0x22.
        std::vector<uint8_t> padded_expect(256, 0x22);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by) {
                const size_t buf_off = bb + layer * 6 * bb + by * 2 * bb;
                const size_t img_off = ((layer * 2 + by) * 2 + 0) * bb;
                std::memcpy(&padded_expect[buf_off], &src_expected[img_off],
                            bb);
            }
        std::memset(stage.mapped, 0x22, 256);
        bool pad_ok = fok && begin_cb(ctx);
        if (pad_ok) {
            VkBufferImageCopy down{};
            down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            down.imageOffset = {0, 0, 0};
            down.imageExtent = {4, 8, 1};
            down.bufferOffset = bb;
            down.bufferRowLength = 8;
            down.bufferImageHeight = 12;
            vkCmdCopyImageToBuffer(ctx.cb, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, stage.buffer, 1,
                                   &down);
            pad_ok = end_submit(ctx);
        }
        pad_ok = pad_ok &&
                 std::memcmp(stage.mapped, padded_expect.data(), 256) == 0;
        EXPECT(pad_ok,
               "BC partial padded readback leaves row/height padding intact");
        if (pad_ok) append_dump(dump, stage.mapped, 256);

        // Initialize dst, then block-aligned image->image partial copy of
        // source block (x=4,y=0) to destination block (x=0,y=4) on both layers.
        std::vector<uint8_t> dst_dense(8 * bb);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by)
                for (uint32_t bx = 0; bx < 2; ++bx)
                    fill_bc_block(&dst_dense[((layer * 2 + by) * 2 + bx) * bb],
                                  bb, fi, layer, by * 2 + bx, 3);
        std::memset(stage.mapped, 0, 256);
        std::memcpy(stage.mapped, dst_dense.data(), dst_dense.size());
        bool i2i_ok = fok && begin_cb(ctx);
        if (i2i_ok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            init.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, dst.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            if (fi == 7) {
                VkImageCopy core{};
                core.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
                core.srcOffset = {4, 0, 0};
                core.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
                core.dstOffset = {0, 4, 0};
                core.extent = {4, 4, 1};
                vkCmdCopyImage(ctx.cb, src.image, VK_IMAGE_LAYOUT_GENERAL,
                               dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &core);
            } else {
                VkImageCopy2 ic{};
                ic.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
                ic.srcOffset = {4, 0, 0};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
                ic.dstOffset = {0, 4, 0};
                ic.extent = {4, 4, 1};
                VkCopyImageInfo2 ci{};
                ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
                ci.srcImage = src.image;
                ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                ci.dstImage = dst.image;
                ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                ci.regionCount = 1;
                ci.pRegions = &ic;
                vkCmdCopyImage2(ctx.cb, &ci);
            }
            std::memset(readback.mapped, 0xCC, 256);
            VkBufferImageCopy rb{};
            rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            rb.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                                   VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1,
                                   &rb);
            i2i_ok = end_submit(ctx);
        }
        std::vector<uint8_t> dst_expected = dst_dense;
        for (uint32_t layer = 0; layer < 2; ++layer) {
            const size_t from = ((layer * 2 + 0) * 2 + 1) * bb;
            const size_t to = ((layer * 2 + 1) * 2 + 0) * bb;
            std::memcpy(&dst_expected[to], &src_expected[from], bb);
        }
        i2i_ok = i2i_ok &&
                 std::memcmp(readback.mapped, dst_expected.data(),
                             dst_expected.size()) == 0;
        EXPECT(i2i_ok,
               "BC block-aligned partial image-to-image copy leaves other "
               "blocks/cells untouched");
        if (i2i_ok) append_dump(dump, readback.mapped, dst_expected.size());

        // Edge-block padding: 6x5 image (2x2 block grid, padded right/bottom
        // blocks).  Copy a 2x4 width-edge subrect at x=4 and a 4x1
        // height-edge subrect at y=4; whole padded blocks move, other blocks
        // stay intact.
        std::vector<uint8_t> edge_dense(4 * bb);
        for (uint32_t by = 0; by < 2; ++by)
            for (uint32_t bx = 0; bx < 2; ++bx)
                fill_bc_block(&edge_dense[(by * 2 + bx) * bb], bb, fi, 0,
                              by * 2 + bx, 4);
        std::memset(stage.mapped, 0, 256);
        std::memcpy(stage.mapped, edge_dense.data(), edge_dense.size());
        fill_bc_block(static_cast<uint8_t*>(stage.mapped) + 4 * bb, bb, fi, 0, 0, 5);
        bool edge_ok = fok && begin_cb(ctx);
        if (edge_ok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            init.imageExtent = {6, 5, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            VkBufferImageCopy right{};
            right.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            right.imageOffset = {4, 0, 0};
            right.imageExtent = {2, 4, 1};
            right.bufferOffset = 4 * bb;
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &right);
            edge_ok = end_submit(ctx);
        }
        if (edge_ok) {
            std::memset(stage.mapped, 0, 256);
            fill_bc_block(static_cast<uint8_t*>(stage.mapped) + bb, bb, fi, 0, 0, 6);
            edge_ok = begin_cb(ctx);
            if (edge_ok) {
                VkBufferImageCopy bottom{};
                bottom.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bottom.imageOffset = {0, 4, 0};
                bottom.imageExtent = {4, 1, 1};
                bottom.bufferOffset = bb;
                vkCmdCopyBufferToImage(ctx.cb, stage.buffer, edge.image,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &bottom);
                std::memset(readback.mapped, 0xCC, 256);
                VkBufferImageCopy rb{};
                rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                rb.imageExtent = {6, 5, 1};
                vkCmdCopyImageToBuffer(ctx.cb, edge.image,
                                       VK_IMAGE_LAYOUT_GENERAL,
                                       readback.buffer, 1, &rb);
                edge_ok = end_submit(ctx);
            }
        }
        std::vector<uint8_t> edge_expected = edge_dense;
        fill_bc_block(&edge_expected[(0 * 2 + 1) * bb], bb, fi, 0, 0, 5);
        fill_bc_block(&edge_expected[(1 * 2 + 0) * bb], bb, fi, 0, 0, 6);
        edge_ok = edge_ok &&
                  std::memcmp(readback.mapped, edge_expected.data(),
                              edge_expected.size()) == 0;
        EXPECT(edge_ok,
               "BC partial edge-block copies (2x4 at x=4, 4x1 at y=4) exact");
        if (edge_ok) append_dump(dump, readback.mapped, edge_expected.size());

        const bool all_ok = upload_ok && pad_ok && i2i_ok && edge_ok;
        if (all_ok) {
            ++passed;
        } else {
            ok = false;
            std::fprintf(stderr, "FAIL: BC partial copy matrix %s\n",
                         formats[fi].name);
        }
        destroy_buffer(ctx, &readback);
        destroy_buffer(ctx, &stage);
        destroy_image(ctx, &edge);
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    EXPECT(passed == sizeof(formats) / sizeof(formats[0]),
           "BC1/BC2/BC3 UNORM+SRGB and BC4/BC5 partial copies exact");
    if (passed == sizeof(formats) / sizeof(formats[0])) {
        ::printf("ok   BC partial copy matrix: BC1/BC2/BC3 UNORM+sRGB and "
                 "BC4/BC5 uploads, padded readbacks, image-to-image and edge "
                 "blocks exact\n");
    }
    return ok;
}

// ---------------- extension / entry points --------------------------------
bool test_extension_advertised(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME) ==
            0) {
            found = true;
            EXPECT(e.specVersion == VK_KHR_COPY_COMMANDS_2_SPEC_VERSION,
                   "copy_commands2 spec version is 1");
        }
    }
    EXPECT(found, "VK_KHR_copy_commands2 advertised");
    const char* names[] = {
        "vkCmdCopyBuffer2",          "vkCmdCopyImage2",
        "vkCmdCopyBufferToImage2",   "vkCmdCopyImageToBuffer2",
        "vkCmdBlitImage2",           "vkCmdResolveImage2",
        "vkCmdCopyBuffer2KHR",       "vkCmdCopyImage2KHR",
        "vkCmdCopyBufferToImage2KHR", "vkCmdCopyImageToBuffer2KHR",
        "vkCmdBlitImage2KHR",        "vkCmdResolveImage2KHR",
    };
    for (const char* name : names) {
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr, name);
    }
    ::printf("ok   extension: VK_KHR_copy_commands2 advertised; six core and "
             "six KHR entry points resolve\n");
    return true;
}

// ---------------- buffer copy2 ---------------------------------------------
bool test_copy_buffer2(Ctx& ctx, std::vector<uint8_t>& dump) {
    Buffer src{}, dst{}, no_usage{};
    if (!make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &src) ||
        !make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &dst))
        return false;
    uint8_t* sp = static_cast<uint8_t*>(src.mapped);
    uint8_t* dp = static_cast<uint8_t*>(dst.mapped);
    for (size_t i = 0; i < 256; ++i) {
        sp[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
        dp[i] = 0xA5;
    }
    bool ok = begin_cb(ctx);
    VkBufferCopy2 regions[3]{};
    for (auto& r : regions) r.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
    regions[0].srcOffset = 0;
    regions[0].dstOffset = 16;
    regions[0].size = 32;
    regions[1].srcOffset = 48;
    regions[1].dstOffset = 80;
    regions[1].size = 64;
    regions[2].srcOffset = 128;
    regions[2].dstOffset = 200;
    regions[2].size = 0;
    VkCopyBufferInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
    info.srcBuffer = src.buffer;
    info.dstBuffer = dst.buffer;
    info.regionCount = 3;
    info.pRegions = regions;
    vkCmdCopyBuffer2(ctx.cb, &info);
    // KHR alias: one non-overlapping region.
    VkBufferCopy2 alias_region{};
    alias_region.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
    alias_region.srcOffset = 112;
    alias_region.dstOffset = 0;
    alias_region.size = 16;
    VkCopyBufferInfo2 alias_info = info;
    alias_info.regionCount = 1;
    alias_info.pRegions = &alias_region;
    vkCmdCopyBuffer2KHR(ctx.cb, &alias_info);
    ok = ok && end_submit(ctx);
    if (!ok) return false;
    std::vector<uint8_t> want(256, 0xA5);
    for (size_t i = 0; i < 32; ++i) want[16 + i] = sp[i];
    for (size_t i = 0; i < 64; ++i) want[80 + i] = sp[48 + i];
    for (size_t i = 0; i < 16; ++i) want[i] = sp[112 + i];
    EXPECT(std::memcmp(dp, want.data(), 256) == 0,
           "vkCmdCopyBuffer2/KHR regions and zero-size region exact");
    ::printf("ok   copy buffer2: 3 regions (incl zero-size) + KHR alias, "
             "256 bytes exact\n");
    append_dump(dump, dp, 256);
    destroy_buffer(ctx, &no_usage);
    destroy_buffer(ctx, &dst);
    destroy_buffer(ctx, &src);
    return true;
}

// ---------------- buffer/image + image/image copy2 -------------------------
bool test_copy_image2(Ctx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t W = 8, H = 6, M = 2, L = 2;
    Image src{}, dst{};
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                      M, L, VK_SAMPLE_COUNT_1_BIT, usage, &src) ||
        !create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, W, H, 1,
                      M, L, VK_SAMPLE_COUNT_1_BIT, usage, &dst))
        return false;
    std::memset(src.mapped, 0x5A, src.size);
    std::memset(dst.mapped, 0x5A, dst.size);

    Buffer stage{}, readback{};
    if (!make_buffer(ctx, 768, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &stage))
        return false;
    uint8_t* sb = static_cast<uint8_t*>(stage.mapped);
    std::memset(sb, 0xEE, stage.size);

    // Padded upload: full mip 0 layer 1, rowLength=10, imageHeight=8,
    // bufferOffset=16.
    const uint32_t row_len = 10, img_h = 8;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint64_t off = 16 + (y * row_len + x) * 4 + c;
                sb[off] = pattern_byte(x, y, 1, 0, c);
            }
        }
    }
    // Subregion upload: mip 1 layer 1 offset (1,1) extent 2x2,
    // rowLength=5, imageHeight=4, bufferOffset=448.
    for (uint32_t y = 0; y < 2; ++y) {
        for (uint32_t x = 0; x < 2; ++x) {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint64_t off = 448 + (y * 5 + x) * 4 + c;
                sb[off] = pattern_byte(x + 1, y + 1, 1, 1, c);
            }
        }
    }
    bool ok = begin_cb(ctx);
    {
        VkBufferImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r.bufferOffset = 16;
        r.bufferRowLength = row_len;
        r.bufferImageHeight = img_h;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
        r.imageExtent = {W, H, 1};
        VkCopyBufferToImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        info.srcBuffer = stage.buffer;
        info.dstImage = src.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyBufferToImage2(ctx.cb, &info);
    }
    {
        VkBufferImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r.bufferOffset = 448;
        r.bufferRowLength = 5;
        r.bufferImageHeight = 4;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1};
        r.imageOffset = {1, 1, 0};
        r.imageExtent = {2, 2, 1};
        VkCopyBufferToImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        info.srcBuffer = stage.buffer;
        info.dstImage = src.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyBufferToImage2(ctx.cb, &info);
    }
    ok = ok && end_submit(ctx);
    if (!ok) return false;

    // Verify through vkGetImageSubresourceLayout and the mapped image.
    auto sub_offset = [&](const Image& img, uint32_t mip, uint32_t layer,
                          uint64_t* off, uint64_t* pitch) -> bool {
        VkSubresourceLayout l{};
        VkImageSubresource s{VK_IMAGE_ASPECT_COLOR_BIT, mip, layer};
        vkGetImageSubresourceLayout(ctx.device, img.image, &s, &l);
        *off = l.offset;
        *pitch = l.rowPitch;
        return l.rowPitch != 0;
    };
    bool upload_ok = true;
    uint64_t off = 0, pitch = 0;
    if (!sub_offset(src, 0, 1, &off, &pitch)) upload_ok = false;
    for (uint32_t y = 0; y < H && upload_ok; ++y)
        for (uint32_t x = 0; x < W && upload_ok; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                if (src.mapped[off + y * pitch + x * 4 + c] !=
                    pattern_byte(x, y, 1, 0, c))
                    upload_ok = false;
    if (!sub_offset(src, 1, 1, &off, &pitch)) upload_ok = false;
    for (uint32_t y = 0; y < 3 && upload_ok; ++y)
        for (uint32_t x = 0; x < 4 && upload_ok; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                const bool inside =
                    x >= 1 && x <= 2 && y >= 1 && y <= 2;
                const uint8_t want =
                    inside ? pattern_byte(x, y, 1, 1, c) : 0x5A;
                if (src.mapped[off + y * pitch + x * 4 + c] != want)
                    upload_ok = false;
            }
    EXPECT(upload_ok,
           "CopyBufferToImage2 padded row/height + subregion upload exact");
    if (upload_ok)
        ::printf("ok   copy buffer->image2: padded rows/height, mip/layer "
                 "subregion exact\n");

    // Image-to-image copy: src layer 1 mip 0 (2,1) extent 4x3 ->
    // dst layer 0 mip 1 (0,0) extent 4x3.
    ok = begin_cb(ctx);
    {
        VkImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
        r.srcOffset = {2, 1, 0};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
        r.dstOffset = {0, 0, 0};
        r.extent = {4, 3, 1};
        VkCopyImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyImage2(ctx.cb, &info);
    }
    // Core vkCmdCopyImage path: copy a 2x2 block into dst layer 1 mip 1.
    {
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
        r.srcOffset = {0, 0, 0};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1};
        r.dstOffset = {2, 1, 0};
        r.extent = {2, 2, 1};
        vkCmdCopyImage(ctx.cb, src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    ok = ok && end_submit(ctx);
    if (!ok) return false;
    bool image_copy_ok = true;
    if (!sub_offset(dst, 1, 0, &off, &pitch)) image_copy_ok = false;
    for (uint32_t y = 0; y < 3 && image_copy_ok; ++y)
        for (uint32_t x = 0; x < 4 && image_copy_ok; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                if (dst.mapped[off + y * pitch + x * 4 + c] !=
                    pattern_byte(x + 2, y + 1, 1, 0, c))
                    image_copy_ok = false;
    if (!sub_offset(dst, 1, 1, &off, &pitch)) image_copy_ok = false;
    for (uint32_t y = 0; y < 3 && image_copy_ok; ++y)
        for (uint32_t x = 0; x < 4 && image_copy_ok; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                const bool inside =
                    x >= 2 && x < 4 && y >= 1 && y < 3;
                const uint8_t want = inside
                                         ? pattern_byte(x - 2, y - 1, 1, 0, c)
                                         : 0x5A;
                if (dst.mapped[off + y * pitch + x * 4 + c] != want)
                    image_copy_ok = false;
            }
    EXPECT(image_copy_ok,
           "CopyImage2 subregion mip/layer and core vkCmdCopyImage exact");
    if (image_copy_ok)
        ::printf("ok   copy image2: subregion mip/layer + core vkCmdCopyImage "
                 "exact\n");

    // Padded readback via CopyImageToBuffer2: dst mip 1 layer 0.
    if (!make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback))
        return false;
    uint8_t* rb = static_cast<uint8_t*>(readback.mapped);
    std::memset(rb, 0xCC, readback.size);
    ok = begin_cb(ctx);
    {
        VkBufferImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r.bufferOffset = 8;
        r.bufferRowLength = 6;
        r.bufferImageHeight = 5;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
        r.imageExtent = {4, 3, 1};
        VkCopyImageToBufferInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
        info.srcImage = dst.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstBuffer = readback.buffer;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyImageToBuffer2(ctx.cb, &info);
    }
    ok = ok && end_submit(ctx);
    if (!ok) return false;
    bool readback_ok = true;
    for (uint32_t y = 0; y < 5; ++y)
        for (uint32_t x = 0; x < 6; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                const bool inside = x < 4 && y < 3;
                const uint8_t want =
                    inside ? pattern_byte(x + 2, y + 1, 1, 0, c) : 0xCC;
                if (rb[8 + (y * 6 + x) * 4 + c] != want)
                    readback_ok = false;
            }
    EXPECT(readback_ok,
           "CopyImageToBuffer2 padded row/height readback exact");
    append_dump(dump, rb, 256);

    // 3D z-slice buffer->image2 and image->buffer2 with padded pitches, plus
    // image->image2 depth-slice copy.
    {
        Image v3s{}, v3d{};
        const VkImageUsageFlags vusage = usage;
        if (!create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                          4, 1, 1, VK_SAMPLE_COUNT_1_BIT, vusage, &v3s) ||
            !create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                          4, 1, 1, VK_SAMPLE_COUNT_1_BIT, vusage, &v3d))
            return false;
        std::memset(v3s.mapped, 0x5A, v3s.size);
        std::memset(v3d.mapped, 0x5A, v3d.size);
        std::vector<uint8_t> vol_src(512, 0xEE);
        for (uint32_t z = 0; z < 2; ++z)
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        vol_src[4 + (z * 5 * 6 + y * 6 + x) * 4 + c] =
                            pattern_byte(x, y, z, 0, c);
        std::memcpy(sb, vol_src.data(), vol_src.size());
        Buffer vstage{}, vread{};
        if (!make_buffer(ctx, 512, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &vstage) ||
            !make_buffer(ctx, 512, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &vread))
            return false;
        std::memcpy(vstage.mapped, vol_src.data(), vol_src.size());
        std::memset(vread.mapped, 0xCC, 512);
        ok = begin_cb(ctx);
        {
            VkBufferImageCopy2 r{};
            r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            r.bufferOffset = 4;
            r.bufferRowLength = 6;
            r.bufferImageHeight = 5;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {0, 0, 1};
            r.imageExtent = {4, 4, 2};
            VkCopyBufferToImageInfo2 info{};
            info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
            info.srcBuffer = vstage.buffer;
            info.dstImage = v3s.image;
            info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.regionCount = 1;
            info.pRegions = &r;
            vkCmdCopyBufferToImage2(ctx.cb, &info);
        }
        {
            VkImageCopy2 r{};
            r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.srcOffset = {0, 0, 1};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.dstOffset = {0, 0, 2};
            r.extent = {4, 4, 2};
            VkCopyImageInfo2 info{};
            info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            info.srcImage = v3s.image;
            info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.dstImage = v3d.image;
            info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.regionCount = 1;
            info.pRegions = &r;
            vkCmdCopyImage2(ctx.cb, &info);
        }
        {
            VkBufferImageCopy2 r{};
            r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            r.bufferOffset = 4;
            r.bufferRowLength = 6;
            r.bufferImageHeight = 5;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {0, 0, 2};
            r.imageExtent = {4, 4, 2};
            VkCopyImageToBufferInfo2 info{};
            info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
            info.srcImage = v3d.image;
            info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.dstBuffer = vread.buffer;
            info.regionCount = 1;
            info.pRegions = &r;
            vkCmdCopyImageToBuffer2(ctx.cb, &info);
        }
        ok = ok && end_submit(ctx);
        bool vok = ok;
        if (vok) {
            // Compare packed slice data in vread at z=0..1 (image z 2..3)
            // against vol_src z=0..1; padding bytes stay 0xCC except rows
            // 4..4 and columns 4..5 (written? only 4x4 extent rows 0..3).
            const uint8_t* got = static_cast<const uint8_t*>(vread.mapped);
            for (uint32_t z = 0; z < 2 && vok; ++z)
                for (uint32_t y = 0; y < 5 && vok; ++y)
                    for (uint32_t x = 0; x < 6 && vok; ++x)
                        for (uint32_t c = 0; c < 4; ++c) {
                            const bool inside = x < 4 && y < 4;
                            const uint8_t want =
                                inside ? pattern_byte(x, y, z, 0, c) : 0xCC;
                            if (got[4 + (z * 5 * 6 + y * 6 + x) * 4 + c] !=
                                want)
                                vok = false;
                        }
            append_dump(dump, got, 512);
        }
        EXPECT(vok, "3D CopyBufferToImage2/CopyImage2/CopyImageToBuffer2 "
                    "z-slices with padded pitches exact");
        if (vok)
            ::printf("ok   copy 3D slices: offset.z=1/2 depth=2 padded "
                     "pitches exact\n");
        destroy_buffer(ctx, &vread);
        destroy_buffer(ctx, &vstage);
        destroy_image(ctx, &v3d);
        destroy_image(ctx, &v3s);
    }

    // Compressed full-mip image copy (BC1, 8x8 = 4 blocks x 8 bytes).
    {
        Image csrc{}, cdst{};
        const VkImageUsageFlags cusage =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!create_image(ctx, VK_IMAGE_TYPE_2D,
                          VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, 1, 1, 1,
                          VK_SAMPLE_COUNT_1_BIT, cusage, &csrc) ||
            !create_image(ctx, VK_IMAGE_TYPE_2D,
                          VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, 1, 1, 1,
                          VK_SAMPLE_COUNT_1_BIT, cusage, &cdst))
            return false;
        for (uint32_t i = 0; i < 32; ++i)
            csrc.mapped[i] = static_cast<uint8_t>(0xA0 + i);
        std::memset(cdst.mapped, 0x3C, cdst.size);
        ok = begin_cb(ctx);
        VkImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.extent = {8, 8, 1};
        VkCopyImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        info.srcImage = csrc.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = cdst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyImage2(ctx.cb, &info);
        ok = ok && end_submit(ctx);
        bool cok = ok && std::memcmp(cdst.mapped, csrc.mapped, 32) == 0;
        EXPECT(cok, "compressed BC1 full-mip CopyImage2 exact");
        if (cok) ::printf("ok   copy image2 compressed: BC1 8x8 full mip, "
                          "32 bytes exact\n");
        append_dump(dump, cdst.mapped, 32);
        destroy_image(ctx, &cdst);
        destroy_image(ctx, &csrc);
    }
    destroy_buffer(ctx, &readback);
    destroy_buffer(ctx, &stage);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return true;
}

// ---------------- blit image2 ----------------------------------------------
void cpu_linear_blit(const Image& src, const VkOffset3D src_off[2],
                     const VkOffset3D dst_off[2], uint8_t* dst_base) {
    const uint64_t src_pitch = src.width * 4;
    const int64_t sx0 = src_off[0].x, sy0 = src_off[0].y;
    const int64_t sw = src_off[1].x - sx0;
    const int64_t sh = src_off[1].y - sy0;
    const int64_t dx0 = dst_off[0].x, dy0 = dst_off[0].y;
    const int64_t dw = dst_off[1].x - dx0;
    const int64_t dh = dst_off[1].y - dy0;
    for (int64_t y = 0; y < dh; ++y) {
        for (int64_t x = 0; x < dw; ++x) {
            const int64_t ux_raw =
                ((2 * x + 1) * sw * 32768) / dw - 32768;
            const int64_t uy_raw =
                ((2 * y + 1) * sh * 32768) / dh - 32768;
            const int64_t ux =
                std::max<int64_t>(0, std::min<int64_t>(ux_raw, (sw - 1) * 65536));
            const int64_t uy =
                std::max<int64_t>(0, std::min<int64_t>(uy_raw, (sh - 1) * 65536));
            const int64_t ix0 = ux / 65536, iy0 = uy / 65536;
            const int64_t ix1 = std::min<int64_t>(ix0 + 1, sw - 1);
            const int64_t iy1 = std::min<int64_t>(iy0 + 1, sh - 1);
            const int64_t fx = ux - ix0 * 65536;
            const int64_t fy = uy - iy0 * 65536;
            const uint64_t w00 = (65536 - fx) * (65536 - fy);
            const uint64_t w10 = fx * (65536 - fy);
            const uint64_t w01 = (65536 - fx) * fy;
            const uint64_t w11 = fx * fy;
            auto at = [&](int64_t ax, int64_t ay, int c) {
                return src.mapped[(sy0 + ay) * src_pitch +
                                  (sx0 + ax) * 4 + c];
            };
            for (int c = 0; c < 4; ++c) {
                const uint64_t sum =
                    static_cast<uint64_t>(at(ix0, iy0, c)) * w00 +
                    static_cast<uint64_t>(at(ix1, iy0, c)) * w10 +
                    static_cast<uint64_t>(at(ix0, iy1, c)) * w01 +
                    static_cast<uint64_t>(at(ix1, iy1, c)) * w11;
                dst_base[((dy0 + y) * 8 + (dx0 + x)) * 4 + c] =
                    static_cast<uint8_t>((sum + (1ull << 31)) >> 32);
            }
        }
    }
}

bool test_blit_image2(Ctx& ctx, std::vector<uint8_t>& dump) {
    Image src{}, dn{}, dl{};
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, usage, &src) ||
        !create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, usage, &dn) ||
        !create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, usage, &dl))
        return false;
    for (uint32_t y = 0; y < 4; ++y)
        for (uint32_t x = 0; x < 4; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                src.mapped[(y * 4 + x) * 4 + c] =
                    static_cast<uint8_t>((x * 41 + y * 23 + c * 7 + 3) & 0xFF);
    std::memset(dn.mapped, 0xEE, dn.size);
    std::memset(dl.mapped, 0xEE, dl.size);
    VkOffset3D s_off[2] = {{0, 0, 0}, {4, 4, 1}};
    VkOffset3D d_off[2] = {{0, 0, 0}, {8, 8, 1}};
    bool ok = begin_cb(ctx);
    {
        VkImageBlit2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = s_off[0];
        r.srcOffsets[1] = s_off[1];
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffsets[0] = d_off[0];
        r.dstOffsets[1] = d_off[1];
        VkBlitImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dn.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        info.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(ctx.cb, &info);
    }
    {
        VkImageBlit2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = s_off[0];
        r.srcOffsets[1] = s_off[1];
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffsets[0] = d_off[0];
        r.dstOffsets[1] = d_off[1];
        VkBlitImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dl.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        info.filter = VK_FILTER_LINEAR;
        vkCmdBlitImage2(ctx.cb, &info);
    }
    ok = ok && end_submit(ctx);
    if (!ok) return false;
    bool nok = true;
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t sx = ((2 * x + 1) * 4) / 16;
                const uint32_t sy = ((2 * y + 1) * 4) / 16;
                const uint8_t want =
                    src.mapped[(sy * 4 + sx) * 4 + c];
                if (dn.mapped[(y * 8 + x) * 4 + c] != want) nok = false;
            }
    EXPECT(nok, "vkCmdBlitImage2 nearest 4x4->8x8 exact");
    std::vector<uint8_t> want_lin(256, 0xEE);
    cpu_linear_blit(src, s_off, d_off, want_lin.data());
    const bool lok = std::memcmp(dl.mapped, want_lin.data(), 256) == 0;
    EXPECT(lok, "vkCmdBlitImage2 linear 4x4->8x8 RGB(A) exact bilinear");
    if (nok && lok)
        ::printf("ok   blit image2: nearest and Q16.16 linear 4x4->8x8 "
                 "256 bytes exact each\n");
    append_dump(dump, dn.mapped, 256);
    append_dump(dump, dl.mapped, 256);
    destroy_image(ctx, &dl);
    destroy_image(ctx, &dn);
    destroy_image(ctx, &src);
    return true;
}

// 3D blits (z-axis mirror/trilinear) and compressed-format compatibility:
// BC1 UNORM/SRGB/BC4 raw block copies, ASTC4x4 <-> R32G32B32A32 block-extent
// scaling, and loud rejection of incompatible compressed block extents.
bool test_transfer_3d_and_compressed_compat(Ctx& ctx) {
    const VkImageUsageFlags xfer =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = true;

    // ---- 3D nearest mirrored-z blit (core vkCmdBlitImage) ----------------
    {
        Image src{}, dst{};
        if (!create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4,
                          4, 4, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &src) ||
            !create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4,
                          4, 4, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &dst))
            return false;
        for (uint32_t z = 0; z < 4; ++z)
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        src.mapped[((z * 4 + y) * 4 + x) * 4 + c] =
                            static_cast<uint8_t>((x * 37 + y * 19 +
                                                  z * 61 + c * 11 + 5) &
                                                 0xFF);
        std::memset(dst.mapped, 0xEE, dst.size);
        bool cmd_ok = begin_cb(ctx);
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {4, 4, 4};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffsets[0] = {0, 0, 4};
        r.dstOffsets[1] = {4, 4, 0};
        vkCmdBlitImage(ctx.cb, src.image, VK_IMAGE_LAYOUT_GENERAL,
                       dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r,
                       VK_FILTER_NEAREST);
        cmd_ok = cmd_ok && end_submit(ctx);
        bool exact = cmd_ok;
        for (uint32_t z = 0; z < 4 && exact; ++z)
            for (uint32_t y = 0; y < 4 && exact; ++y)
                for (uint32_t x = 0; x < 4 && exact; ++x)
                    if (std::memcmp(dst.mapped + ((z * 4 + y) * 4 + x) * 4,
                                    src.mapped +
                                        (((3 - z) * 4 + y) * 4 + x) * 4,
                                    4) != 0)
                        exact = false;
        EXPECT(exact, "vkCmdBlitImage 3D nearest mirrored-z exact");
        if (exact)
            ::printf("ok   blit 3D: nearest mirrored-z 4x4x4 voxel-exact\n");
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
        ok = ok && exact;
    }

    // ---- 3D trilinear scaling blit (vkCmdBlitImage2) ---------------------
    {
        Image src{}, dst{};
        if (!create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4,
                          4, 4, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &src) ||
            !create_image(ctx, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 2,
                          2, 2, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &dst))
            return false;
        const uint8_t zr[4] = {0, 64, 128, 255};
        for (uint32_t z = 0; z < 4; ++z)
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x) {
                    uint8_t* p = src.mapped + ((z * 4 + y) * 4 + x) * 4;
                    p[0] = zr[z];
                    p[1] = 100;
                    p[2] = 200;
                    p[3] = 255;
                }
        std::memset(dst.mapped, 0xEE, dst.size);
        bool cmd_ok = begin_cb(ctx);
        VkImageBlit2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {4, 4, 4};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {2, 2, 2};
        VkBlitImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        info.filter = VK_FILTER_LINEAR;
        vkCmdBlitImage2(ctx.cb, &info);
        cmd_ok = cmd_ok && end_submit(ctx);
        const int expected_r[2] = {32, 192};
        bool lin_ok = cmd_ok;
        for (uint32_t z = 0; z < 2 && lin_ok; ++z)
            for (uint32_t y = 0; y < 2 && lin_ok; ++y)
                for (uint32_t x = 0; x < 2 && lin_ok; ++x) {
                    const uint8_t* p =
                        dst.mapped + ((z * 2 + y) * 2 + x) * 4;
                    if (std::abs(static_cast<int>(p[0]) -
                                 expected_r[z]) > 2 ||
                        std::abs(static_cast<int>(p[1]) - 100) > 2 ||
                        std::abs(static_cast<int>(p[2]) - 200) > 2 ||
                        p[3] != 255)
                        lin_ok = false;
                }
        EXPECT(lin_ok, "vkCmdBlitImage2 3D trilinear scaling 4x4x4->2x2x2");
        if (lin_ok)
            ::printf("ok   blit 3D: linear scaling interpolates the z axis\n");
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
        ok = ok && lin_ok;
    }

    // ---- compressed format compatibility and block-extent scaling --------
    {
        Image bc1{}, bcsrgb{}, bc4{}, bc2{}, astc4{}, astc8{}, r32{};
        bool setup =
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &bc1) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &bcsrgb) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_BC4_UNORM_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &bc4) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_BC2_UNORM_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &bc2) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &astc4) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_ASTC_8x8_UNORM_BLOCK, 8, 8, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &astc8) &&
            create_image(ctx, VK_IMAGE_TYPE_2D,
                         VK_FORMAT_R32G32B32A32_SFLOAT, 2, 2, 1, 1, 1,
                         VK_SAMPLE_COUNT_1_BIT, xfer, &r32);
        if (!setup) return false;
        auto copy_img = [&](Image& src, Image& dst, VkExtent3D extent)
            -> bool {
            const bool cb_ok = begin_cb(ctx);
            VkImageCopy2 r{};
            r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.extent = extent;
            VkCopyImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ci.srcImage = src.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.dstImage = dst.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.regionCount = 1;
            ci.pRegions = &r;
            vkCmdCopyImage2(ctx.cb, &ci);
            return cb_ok && end_submit(ctx);
        };
        std::vector<uint8_t> pat(64);
        for (size_t i = 0; i < pat.size(); ++i)
            pat[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
        std::memcpy(bc1.mapped, pat.data(), 32);
        std::memset(bcsrgb.mapped, 0xEE, bcsrgb.size);
        bool raw_ok = copy_img(bc1, bcsrgb, {8, 8, 1});
        raw_ok = raw_ok &&
                 std::memcmp(bcsrgb.mapped, pat.data(), 32) == 0;
        std::memset(bc1.mapped, 0xEE, bc1.size);
        raw_ok = raw_ok && copy_img(bcsrgb, bc1, {8, 8, 1});
        raw_ok = raw_ok &&
                 std::memcmp(bc1.mapped, pat.data(), 32) == 0;
        EXPECT(raw_ok,
               "BC1_UNORM <-> BC1_SRGB copies are raw block exact");
        std::memset(bc4.mapped, 0xEE, bc4.size);
        bool compat_ok = raw_ok && copy_img(bc1, bc4, {8, 8, 1});
        compat_ok = compat_ok &&
                    std::memcmp(bc4.mapped, pat.data(), 32) == 0;
        EXPECT(compat_ok, "BC1 <-> BC4 same-block-extent copy is raw exact");
        std::memcpy(astc4.mapped, pat.data(), 64);
        std::memset(r32.mapped, 0xEE, r32.size);
        bool scale_ok = copy_img(astc4, r32, {8, 8, 1});
        scale_ok = scale_ok &&
                   std::memcmp(r32.mapped, pat.data(), 64) == 0;
        EXPECT(scale_ok,
               "ASTC4x4 -> R32G32B32A32 block-extent scaling exact");
        for (size_t i = 0; i < pat.size(); ++i)
            pat[i] = static_cast<uint8_t>((i * 53 + 11) & 0xFF);
        std::memcpy(r32.mapped, pat.data(), 64);
        std::memset(astc4.mapped, 0xEE, astc4.size);
        scale_ok = copy_img(r32, astc4, {2, 2, 1}) && scale_ok;
        scale_ok = scale_ok &&
                   std::memcmp(astc4.mapped, pat.data(), 64) == 0;
        EXPECT(scale_ok,
               "R32G32B32A32 -> ASTC4x4 block-extent scaling exact");
        if (compat_ok && scale_ok)
            ::printf("ok   compressed compatibility: BC1 UNORM/SRGB/BC4, "
                     "BC1<->BC4 and ASTC4x4<->RGBA32F block-extent scaling "
                     "exact\n");
        // Incompatible block sizes (BC1 8B vs BC2 16B) and differing
        // compressed block extents (ASTC4x4 vs ASTC8x8) reject loudly and
        // leave the destination untouched.
        std::memset(bc2.mapped, 0xCC, bc2.size);
        std::memset(astc8.mapped, 0xCC, astc8.size);
        (void)begin_cb(ctx);
        VkImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.extent = {8, 8, 1};
        VkCopyImageInfo2 ci{};
        ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        ci.srcImage = bc1.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstImage = bc2.image;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.regionCount = 1;
        ci.pRegions = &r;
        vkCmdCopyImage2(ctx.cb, &ci);
        ci.srcImage = astc4.image;
        ci.dstImage = astc8.image;
        vkCmdCopyImage2(ctx.cb, &ci);
        const bool neg_submit = end_submit(ctx);
        bool untouched = true;
        for (size_t i = 0; i < static_cast<size_t>(bc2.size); ++i)
            if (bc2.mapped[i] != 0xCC) untouched = false;
        for (size_t i = 0; i < static_cast<size_t>(astc8.size); ++i)
            if (astc8.mapped[i] != 0xCC) untouched = false;
        EXPECT(neg_submit && untouched,
               "incompatible compressed copies reject without modifying data");
        ok = ok && compat_ok && scale_ok && neg_submit && untouched;
        destroy_image(ctx, &r32);
        destroy_image(ctx, &astc8);
        destroy_image(ctx, &astc4);
        destroy_image(ctx, &bc2);
        destroy_image(ctx, &bc4);
        destroy_image(ctx, &bcsrgb);
        destroy_image(ctx, &bc1);
    }
    return ok;
}

// VK_WHOLE_SIZE fill rounds the remaining range down to a multiple of four
// bytes (leaving the trailing partial word untouched), and a LINEAR blit is
// accepted when the source format has the linear-filter feature even if the
// destination format lacks it (destination only needs BLIT_DST).
bool test_fill_whole_size_and_dst_linear_blit(Ctx& ctx) {
    bool ok = true;

    // ---- vkCmdFillBuffer VK_WHOLE_SIZE non-multiple-of-4 range -----------
    {
        Buffer buf{};
        if (!make_buffer(ctx, 19, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf))
            return false;
        std::memset(buf.mapped, 0x5A, buf.size);
        bool cmd_ok = begin_cb(ctx);
        vkCmdFillBuffer(ctx.cb, buf.buffer, 4, VK_WHOLE_SIZE, 0xA1B2C3D4u);
        cmd_ok = cmd_ok && end_submit(ctx);
        const uint8_t* p = static_cast<const uint8_t*>(buf.mapped);
        const uint8_t word[4] = {0xD4, 0xC3, 0xB2, 0xA1};
        bool exact = cmd_ok;
        for (size_t i = 0; i < 4 && exact; ++i)
            if (p[i] != 0x5A) exact = false;
        for (size_t i = 16; i < 19 && exact; ++i)
            if (p[i] != 0x5A) exact = false;
        for (size_t i = 0; i < 12 && exact; ++i)
            if (p[4 + i] != word[i % 4]) exact = false;
        EXPECT(exact, "vkCmdFillBuffer VK_WHOLE_SIZE rounds down to 4 bytes");
        if (exact)
            ::printf("ok   fill buffer: VK_WHOLE_SIZE offset 4 size 19 fills "
                     "12 bytes and preserves tail\n");
        destroy_buffer(ctx, &buf);
        ok = ok && exact;
    }

    // ---- LINEAR blit with nearest-only (no linear-filter) destination -----
    {
        VkFormatProperties dp{};
        vkGetPhysicalDeviceFormatProperties(
            ctx.phys, VK_FORMAT_R32G32B32A32_SFLOAT, &dp);
        const bool dst_has_blit =
            (dp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
        const bool dst_has_linear =
            (dp.linearTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        EXPECT(dst_has_blit && !dst_has_linear,
               "R32G32B32A32_SFLOAT is BLIT_DST without linear-filter");
        const VkImageUsageFlags xfer =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Image src{}, dst{};
        if (!create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 2,
                          1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &src) ||
            !create_image(ctx, VK_IMAGE_TYPE_2D,
                          VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 1, 1, 1,
                          VK_SAMPLE_COUNT_1_BIT, xfer, &dst))
            return false;
        const uint8_t px[8] = {255, 0, 0, 255, 0, 255, 0, 255};
        std::memcpy(src.mapped, px, sizeof px);
        std::memset(dst.mapped, 0, dst.size);
        bool cmd_ok = begin_cb(ctx);
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {2, 1, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {1, 1, 1};
        vkCmdBlitImage(ctx.cb, src.image, VK_IMAGE_LAYOUT_GENERAL,
                       dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r,
                       VK_FILTER_LINEAR);
        cmd_ok = cmd_ok && end_submit(ctx);
        float out[4] = {};
        std::memcpy(out, dst.mapped, sizeof out);
        bool lin_ok = cmd_ok &&
                      std::fabs(out[0] - 0.5f) < 1e-3f &&
                      std::fabs(out[1] - 0.5f) < 1e-3f &&
                      std::fabs(out[2]) < 1e-3f &&
                      std::fabs(out[3] - 1.0f) < 1e-3f;
        EXPECT(lin_ok,
               "LINEAR blit to R32G32B32A32_SFLOAT destination accepted and exact");
        if (lin_ok)
            ::printf("ok   blit linear: nearest-only RGBA32F destination "
                     "accepted, 2x1->1x1 average exact\n");
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
        ok = ok && lin_ok;
    }
    return ok;
}

// Copy/blit breadth extensions: allowed overlapping source regions in both
// buffer/image directions, size-compatible format aliases (RGBA8_UINT ->
// R32_UINT, RGBA8 <-> BGRA8), same-sample-count MSAA image copy regions and
// mirrored nearest/linear blits.  No dump bytes are appended so the RTL
// differential dump-size contract is unchanged.
bool test_copy_breadth_extras(Ctx& ctx) {
    const VkImageUsageFlags xfer =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = true;

    // ---- overlapping source regions (source side may overlap) -----------
    {
        Buffer buf{};
        Image img{};
        bool setup =
            make_buffer(ctx, 256, xfer, &buf) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &img);
        if (!setup) return false;
        std::vector<uint8_t> want(64);
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 4; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    want[(y * 4 + x) * 4 + c] =
                        static_cast<uint8_t>((x * 41 + y * 23 + c * 7 + 9) & 0xFF);
        std::memcpy(buf.mapped, want.data(), 64);
        std::memset(img.mapped, 0xEE, img.size);
        bool cmd_ok = begin_cb(ctx);
        VkBufferImageCopy2 regs[2]{};
        for (auto& r : regs) {
            r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            r.bufferOffset = 0;  // same source bytes read twice
            r.bufferRowLength = 4;
            r.bufferImageHeight = 4;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
        }
        regs[0].imageOffset = {0, 0, 0};
        regs[1].imageOffset = {4, 0, 0};
        VkCopyBufferToImageInfo2 b2i{};
        b2i.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        b2i.srcBuffer = buf.buffer;
        b2i.dstImage = img.image;
        b2i.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        b2i.regionCount = 2;
        b2i.pRegions = regs;
        vkCmdCopyBufferToImage2(ctx.cb, &b2i);
        cmd_ok = cmd_ok && end_submit(ctx);
        bool exact = cmd_ok;
        for (uint32_t half = 0; half < 2 && exact; ++half)
            for (uint32_t y = 0; y < 4 && exact; ++y)
                for (uint32_t x = 0; x < 4 && exact; ++x)
                    if (std::memcmp(img.mapped +
                                        (y * 8 + half * 4 + x) * 4,
                                    want.data() + (y * 4 + x) * 4, 4) != 0)
                        exact = false;
        if (exact)
            for (uint32_t y = 4; y < 8; ++y)
                for (uint32_t x = 0; x < 8; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        if (img.mapped[(y * 8 + x) * 4 + c] != 0xEE)
                            exact = false;
        EXPECT(exact, "buffer->image overlapping source buffer regions exact");
        // Now image->buffer with overlapping source image rectangles (same
        // 4x4 source region written to two disjoint buffer ranges).
        std::memset(buf.mapped, 0xA5, 256);
        VkBufferImageCopy2 out[2]{};
        for (auto& r : out) {
            r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            r.bufferRowLength = 4;
            r.bufferImageHeight = 4;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageOffset = {0, 0, 0};
            r.imageExtent = {4, 4, 1};
        }
        out[0].bufferOffset = 0;
        out[1].bufferOffset = 64;
        VkCopyImageToBufferInfo2 i2b{};
        i2b.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
        i2b.srcImage = img.image;
        i2b.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        i2b.dstBuffer = buf.buffer;
        i2b.regionCount = 2;
        i2b.pRegions = out;
        cmd_ok = begin_cb(ctx);
        vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
        cmd_ok = cmd_ok && end_submit(ctx);
        const uint8_t* bm = static_cast<const uint8_t*>(buf.mapped);
        const bool out_exact =
            cmd_ok && std::memcmp(bm, want.data(), 64) == 0 &&
            std::memcmp(bm + 64, want.data(), 64) == 0 &&
            bm[128] == 0xA5 && bm[255] == 0xA5;
        EXPECT(out_exact, "image->buffer overlapping source image regions exact");
        ok = ok && exact && out_exact;
        if (exact && out_exact)
            ::printf("ok   copy overlap sources: shared buffer/image source "
                     "regions accepted in both directions\n");
        destroy_image(ctx, &img);
        destroy_buffer(ctx, &buf);
    }

    // ---- size-compatible formats and RGBA8/BGRA8 alias -------------------
    {
        Image u8{}, r32{}, rgba{}, bgra{}, bgra_blit{};
        bool setup =
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UINT,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &u8) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT, 8, 8, 1,
                         1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &r32) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &rgba) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &bgra) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer,
                         &bgra_blit);
        if (!setup) return false;
        for (size_t i = 0; i < 256; ++i)
            u8.mapped[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        for (size_t i = 0; i < 256; ++i)
            rgba.mapped[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
        std::memset(r32.mapped, 0xCC, 256);
        std::memset(bgra.mapped, 0xCC, 256);
        std::memset(bgra_blit.mapped, 0xCC, 256);
        auto copy_full = [&](VkImage src, VkImage dst) -> bool {
            if (!begin_cb(ctx)) return false;
            VkImageCopy2 r{};
            r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.extent = {8, 8, 1};
            VkCopyImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ci.srcImage = src;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.dstImage = dst;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.regionCount = 1;
            ci.pRegions = &r;
            vkCmdCopyImage2(ctx.cb, &ci);
            return end_submit(ctx);
        };
        const bool c1 = copy_full(u8.image, r32.image);
        const bool c2 = copy_full(rgba.image, bgra.image);
        // BGRA8 <-> RGBA8 alias blit (both internally canonical RGBA8).
        bool c3 = begin_cb(ctx);
        VkImageBlit2 br{};
        br.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        br.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        br.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        br.srcOffsets[0] = {0, 0, 0};
        br.srcOffsets[1] = {8, 8, 1};
        br.dstOffsets[0] = {0, 0, 0};
        br.dstOffsets[1] = {8, 8, 1};
        VkBlitImageInfo2 bi{};
        bi.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        bi.srcImage = rgba.image;
        bi.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bi.dstImage = bgra_blit.image;
        bi.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bi.regionCount = 1;
        bi.pRegions = &br;
        bi.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(ctx.cb, &bi);
        c3 = c3 && end_submit(ctx);
        // vkCmdCopyImage copies raw texel bytes.  The ICD stores BGRA8 images
        // in canonical RGBA8 byte order internally, so an RGBA8->BGRA8 raw
        // copy swaps bytes 0/2 in the internal representation; the mapped
        // linear destination then matches the source's physical BGRA byte
        // order.
        bool copy_alias_ok = true;
        for (size_t i = 0; i < 256; i += 4)
            if (bgra.mapped[i] != rgba.mapped[i + 2] ||
                bgra.mapped[i + 1] != rgba.mapped[i + 1] ||
                bgra.mapped[i + 2] != rgba.mapped[i] ||
                bgra.mapped[i + 3] != rgba.mapped[i + 3])
                copy_alias_ok = false;
        const bool alias_ok =
            c1 && c2 && c3 && std::memcmp(u8.mapped, r32.mapped, 256) == 0 &&
            copy_alias_ok &&
            std::memcmp(rgba.mapped, bgra_blit.mapped, 256) == 0;
        EXPECT(alias_ok,
               "size-compatible RGBA8_UINT->R32_UINT and RGBA8/BGRA8 alias "
               "copy/blit exact");
        if (alias_ok)
            ::printf("ok   format alias: RGBA8_UINT->R32_UINT copy and "
                     "RGBA8<->BGRA8 copy/blit exact\n");
        ok = ok && alias_ok;
        destroy_image(ctx, &bgra_blit);
        destroy_image(ctx, &bgra);
        destroy_image(ctx, &rgba);
        destroy_image(ctx, &r32);
        destroy_image(ctx, &u8);
    }

    // ---- same-sample-count MSAA image copy subregions --------------------
    {
        const VkImageUsageFlags msaa_usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        Image ms_src{}, ms_dst{};
        bool setup =
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, msaa_usage,
                         &ms_src) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         8, 8, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, msaa_usage,
                         &ms_dst);
        if (!setup) return false;
        for (size_t i = 0; i < ms_src.size; ++i)
            ms_src.mapped[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
        std::memset(ms_dst.mapped, 0xCC, ms_dst.size);
        bool cmd_ok = begin_cb(ctx);
        VkImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffset = {1, 2, 0};
        r.dstOffset = {2, 1, 0};
        r.extent = {3, 2, 1};
        VkCopyImageInfo2 ci{};
        ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        ci.srcImage = ms_src.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstImage = ms_dst.image;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.regionCount = 1;
        ci.pRegions = &r;
        vkCmdCopyImage2(ctx.cb, &ci);
        cmd_ok = cmd_ok && end_submit(ctx);
        const uint32_t pixel_bytes = 4 * 4;
        const uint32_t pitch = 8 * pixel_bytes;
        bool exact = cmd_ok;
        for (uint32_t dy = 0; dy < 8 && exact; ++dy)
            for (uint32_t dx = 0; dx < 8 && exact; ++dx) {
                const bool in = dx >= 2 && dx < 5 && dy >= 1 && dy < 3;
                for (uint32_t b = 0; b < pixel_bytes && exact; ++b) {
                    const uint8_t got =
                        ms_dst.mapped[dy * pitch + dx * pixel_bytes + b];
                    const uint8_t want =
                        in ? ms_src.mapped[(dy - 1 + 2) * pitch +
                                           (dx - 2 + 1) * pixel_bytes + b]
                           : 0xCC;
                    if (got != want) exact = false;
                }
            }
        EXPECT(exact, "same-sample-count MSAA partial image copy exact");
        if (exact)
            ::printf("ok   msaa image copy: 4x 8x8 partial region exact, "
                     "outside untouched\n");
        ok = ok && exact;
        destroy_image(ctx, &ms_dst);
        destroy_image(ctx, &ms_src);
    }

    // ---- mirrored nearest/linear blits ----------------------------------
    {
        Image src{}, dn{}, dl{};
        bool setup =
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         4, 4, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &src) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         4, 4, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &dn) &&
            create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                         4, 4, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &dl);
        if (!setup) return false;
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 4; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    src.mapped[(y * 4 + x) * 4 + c] =
                        static_cast<uint8_t>((x * 31 + y * 47 + c * 11 + 5) & 0xFF);
        std::memset(dn.mapped, 0xEE, dn.size);
        std::memset(dl.mapped, 0xEE, dl.size);
        bool cmd_ok = begin_cb(ctx);
        VkImageBlit2 rn{};
        rn.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        rn.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rn.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        rn.srcOffsets[0] = {0, 0, 0};
        rn.srcOffsets[1] = {4, 4, 1};
        rn.dstOffsets[0] = {4, 4, 0};
        rn.dstOffsets[1] = {0, 0, 1};
        VkBlitImageInfo2 infn{};
        infn.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        infn.srcImage = src.image;
        infn.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        infn.dstImage = dn.image;
        infn.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        infn.regionCount = 1;
        infn.pRegions = &rn;
        infn.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(ctx.cb, &infn);
        VkImageBlit2 rl = rn;
        rl.dstOffsets[0] = {4, 0, 0};
        rl.dstOffsets[1] = {0, 4, 1};
        VkBlitImageInfo2 infl = infn;
        infl.dstImage = dl.image;
        infl.pRegions = &rl;
        infl.filter = VK_FILTER_LINEAR;
        vkCmdBlitImage2(ctx.cb, &infl);
        cmd_ok = cmd_ok && end_submit(ctx);
        bool exact = cmd_ok;
        for (uint32_t y = 0; y < 4 && exact; ++y)
            for (uint32_t x = 0; x < 4 && exact; ++x)
                for (uint32_t c = 0; c < 4 && exact; ++c) {
                    const uint8_t want_xy =
                        src.mapped[((3 - y) * 4 + (3 - x)) * 4 + c];
                    const uint8_t want_x =
                        src.mapped[(y * 4 + (3 - x)) * 4 + c];
                    if (dn.mapped[(y * 4 + x) * 4 + c] != want_xy) exact = false;
                    if (dl.mapped[(y * 4 + x) * 4 + c] != want_x) exact = false;
                }
        EXPECT(exact, "mirrored nearest/linear blits exact");
        if (exact)
            ::printf("ok   blit mirror: nearest xy and linear x 4x4 exact\n");
        ok = ok && exact;
        destroy_image(ctx, &dl);
        destroy_image(ctx, &dn);
        destroy_image(ctx, &src);
    }
    return ok;
}

// ---------------- resolve image2 -------------------------------------------
bool test_resolve_image2(Ctx& ctx, uint32_t samples,
                         std::vector<uint8_t>& dump) {
    const VkSampleCountFlagBits sample_bits =
        samples == 8 ? VK_SAMPLE_COUNT_8_BIT : VK_SAMPLE_COUNT_4_BIT;
    Image src{}, dst{};
    if (!create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, sample_bits,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      &src) ||
        !create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      &dst))
        return false;
    const uint32_t row_pitch = 8 * samples * 4;
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t s = 0; s < samples; ++s)
                for (uint32_t c = 0; c < 4; ++c)
                    src.mapped[y * row_pitch + (x * samples + s) * 4 + c] =
                        static_cast<uint8_t>((x * 37 + y * 53 + s * 71 +
                                              c * 19 + 11) & 0xFF);
    std::memset(dst.mapped, 0xCC, dst.size);
    bool ok = begin_cb(ctx);
    VkImageResolve2 r{};
    r.sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2;
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {8, 8, 1};
    VkResolveImageInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2;
    info.srcImage = src.image;
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.dstImage = dst.image;
    info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.regionCount = 1;
    info.pRegions = &r;
    vkCmdResolveImage2(ctx.cb, &info);
    ok = ok && end_submit(ctx);
    if (!ok) return false;
    bool rok = true;
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t sum = 0;
                for (uint32_t s = 0; s < samples; ++s)
                    sum += src.mapped[y * row_pitch +
                                      (x * samples + s) * 4 + c];
                const uint8_t want =
                    static_cast<uint8_t>((sum + samples / 2) / samples);
                if (dst.mapped[(y * 8 + x) * 4 + c] != want) rok = false;
            }
    EXPECT(rok, samples == 8 ? "vkCmdResolveImage2 8x RGBA8 exact average"
                             : "vkCmdResolveImage2 4x RGBA8 exact average");
    if (rok)
        ::printf("ok   resolve image2: %ux 8x8 exact average 256 bytes\n",
                 samples);
    append_dump(dump, dst.mapped, 256);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return true;
}

// G6.9g.4 partial/unmatched resolve breadth across all four ROP colour
// formats: multiple non-overlapping source/destination rectangles, exact
// per-format per-field average, destination pixels outside the regions
// untouched, and a clean RefBackend/RTL dump.
bool test_resolve_partial_formats(Ctx& ctx, std::vector<uint8_t>& dump) {
    struct Case {
        VkFormat fmt;
        const char* name;
    };
    const Case cases[] = {
        {VK_FORMAT_R8G8B8A8_UNORM, "RGBA8"},
        {VK_FORMAT_R8G8B8A8_SRGB, "sRGB8"},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, "RGB10A2"},
        {VK_FORMAT_R16G16B16A16_UNORM, "RGBA16"},
    };
    auto bpp_of = [](VkFormat f) -> uint32_t {
        return f == VK_FORMAT_R16G16B16A16_UNORM ? 8u : 4u;
    };
    bool all_ok = true;
    for (const Case& cse : cases) {
        const uint32_t bpp = bpp_of(cse.fmt);
        Image src{}, dst{};
        if (!create_image(ctx, VK_IMAGE_TYPE_2D, cse.fmt, 8, 8, 1, 1, 1,
                          VK_SAMPLE_COUNT_4_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                          &src) ||
            !create_image(ctx, VK_IMAGE_TYPE_2D, cse.fmt, 8, 8, 1, 1, 1,
                          VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                          &dst)) {
            destroy_image(ctx, &dst);
            destroy_image(ctx, &src);
            return false;
        }
        std::memset(dst.mapped, 0xCC, dst.size);
        for (uint32_t y = 0; y < 8; ++y)
            for (uint32_t x = 0; x < 8; ++x)
                for (uint32_t s = 0; s < 4; ++s)
                    for (uint32_t b = 0; b < bpp; ++b)
                        src.mapped[(y * 8 * 4 + x * 4 + s) * bpp + b] =
                            static_cast<uint8_t>((x * 31 + y * 17 + s * 53 +
                                                  b * 23 + 7) & 0xFF);
        VkImageResolve2 regs[2]{};
        for (auto& r : regs) {
            r.sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2;
            r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.extent.depth = 1;
        }
        regs[0].srcOffset = {1, 1, 0};
        regs[0].dstOffset = {4, 2, 0};
        regs[0].extent = {3, 2, 1};
        regs[1].srcOffset = {5, 4, 0};
        regs[1].dstOffset = {0, 0, 0};
        regs[1].extent = {2, 2, 1};
        VkResolveImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 2;
        info.pRegions = regs;
        bool ok = begin_cb(ctx);
        vkCmdResolveImage2(ctx.cb, &info);
        ok = ok && end_submit(ctx);
        std::vector<uint8_t> want(dst.size, 0xCC);
        auto average_pixel = [&](uint32_t sx, uint32_t sy,
                                 uint8_t* out) {
            const uint8_t* base = src.mapped + (sy * 8 + sx) * 4 * bpp;
            if (cse.fmt == VK_FORMAT_R16G16B16A16_UNORM) {
                uint32_t ch[4] = {0, 0, 0, 0};
                for (uint32_t s = 0; s < 4; ++s) {
                    uint16_t v[4]{};
                    std::memcpy(v, base + s * 8, 8);
                    for (int q = 0; q < 4; ++q) ch[q] += v[q];
                }
                uint16_t o[4]{};
                for (int q = 0; q < 4; ++q)
                    o[q] = static_cast<uint16_t>((ch[q] + 2) / 4);
                std::memcpy(out, o, 8);
            } else if (cse.fmt ==
                       VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
                uint32_t outw = 0;
                for (int f = 0; f < 4; ++f) {
                    const int off = f == 3 ? 30 : f * 10;
                    const uint32_t mask = f == 3 ? 3u : 0x3FFu;
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < 4; ++s) {
                        uint32_t w = 0;
                        std::memcpy(&w, base + s * 4, 4);
                        sum += (w >> off) & mask;
                    }
                    outw |= (((sum + 2) / 4) & mask) << off;
                }
                std::memcpy(out, &outw, 4);
            } else {
                for (uint32_t b = 0; b < 4; ++b) {
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < 4; ++s)
                        sum += base[s * 4 + b];
                    out[b] = static_cast<uint8_t>((sum + 2) / 4);
                }
            }
        };
        for (const auto& r : regs)
            for (uint32_t y = 0; y < r.extent.height; ++y)
                for (uint32_t x = 0; x < r.extent.width; ++x)
                    average_pixel(static_cast<uint32_t>(r.srcOffset.x) + x,
                                  static_cast<uint32_t>(r.srcOffset.y) + y,
                                  want.data() +
                                      ((static_cast<uint32_t>(r.dstOffset.y) + y) *
                                           8 +
                                       static_cast<uint32_t>(r.dstOffset.x) + x) *
                                          bpp);
        const bool exact =
            ok && std::memcmp(dst.mapped, want.data(), want.size()) == 0;
        EXPECT(exact, (std::string("partial resolve exact ") + cse.name).c_str());
        if (!exact) {
            std::fprintf(stderr, "FAIL: partial resolve %s\n", cse.name);
            all_ok = false;
        }
        if (ok) append_dump(dump, dst.mapped, dst.size);
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    if (all_ok)
        ::printf("ok   partial resolve matrix: RGBA8/sRGB/RGB10A2/RGBA16 "
                 "multi-rect exact, outside untouched\n");
    return all_ok;
}

// ---------------- copy2 <-> RTL compute interop ----------------------------
struct StoragePipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

bool create_storage_pipeline(Ctx& ctx, StoragePipeline* p,
                             const std::string& spv_path) {
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1] = binds[0];
    binds[1].binding = 1;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    ps.descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read shader %s\n", spv_path.c_str());
        ++g_failures;
        return false;
    }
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
    cpi.layout = p->layout;
    const VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

void destroy_storage_pipeline(Ctx& ctx, StoragePipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = StoragePipeline{};
}

bool test_copy_compute_interop(Ctx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t N = 8 * 8 * 4;
    Image src{}, dst{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, usage, &src) ||
        !create_image(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, usage, &dst))
        return false;
    VkImageView src_view = VK_NULL_HANDLE, dst_view = VK_NULL_HANDLE;
    if (create_view(ctx, src, &src_view) != VK_SUCCESS ||
        create_view(ctx, dst, &dst_view) != VK_SUCCESS)
        return false;
    Buffer upload{}, readback{};
    if (!make_buffer(ctx, N, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upload) ||
        !make_buffer(ctx, N, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback))
        return false;
    for (uint32_t i = 0; i < N; ++i)
        static_cast<uint8_t*>(upload.mapped)[i] =
            static_cast<uint8_t>((i * 53 + 17) & 0xFF);
    std::memset(readback.mapped, 0xCC, N);

    // Upload pass: copy2 buffer->image then transition both to GENERAL.
    bool ok = begin_cb(ctx);
    image_barrier(ctx, src, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                  VK_ACCESS_TRANSFER_WRITE_BIT);
    image_barrier(ctx, dst, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                  VK_ACCESS_TRANSFER_WRITE_BIT);
    {
        VkBufferImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {8, 8, 1};
        VkCopyBufferToImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        info.srcBuffer = upload.buffer;
        info.dstImage = src.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyBufferToImage2(ctx.cb, &info);
    }
    image_barrier(ctx, src, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT);
    image_barrier(ctx, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT);
    ok = ok && end_submit(ctx);
    if (!ok) return false;

    StoragePipeline pipe{};
    const std::string spv = std::string(AURORA_SPV_DIR) + "/storage_image_rtl.spv";
    ok = create_storage_pipeline(ctx, &pipe, spv);
    if (ok) {
        VkDescriptorImageInfo ii[2]{};
        ii[0].imageView = src_view;
        ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ii[1].imageView = dst_view;
        ii[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet w[2]{};
        for (int i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = pipe.set;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[i].pImageInfo = &ii[i];
        }
        vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
        ok = begin_cb(ctx);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipe.layout, 0, 1, &pipe.set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        ok = ok && end_submit(ctx);
    }
    if (ok) {
        // Readback pass: copy2 image->buffer.
        ok = begin_cb(ctx);
        image_barrier(ctx, dst, VK_IMAGE_LAYOUT_GENERAL,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      VK_ACCESS_SHADER_WRITE_BIT,
                      VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy2 r{};
        r.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {8, 8, 1};
        VkCopyImageToBufferInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
        info.srcImage = dst.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        info.dstBuffer = readback.buffer;
        info.regionCount = 1;
        info.pRegions = &r;
        vkCmdCopyImageToBuffer2(ctx.cb, &info);
        ok = ok && end_submit(ctx);
    }
    const bool exact =
        ok && std::memcmp(readback.mapped, upload.mapped, N) == 0;
    EXPECT(exact, "copy2 upload -> storage-image compute -> copy2 readback "
                  "match");
    if (exact)
        ::printf("ok   copy2/compute interop: CopyBufferToImage2 -> dispatch -> "
                 "CopyImageToBuffer2, 256 bytes exact\n");
    append_dump(dump, readback.mapped, N);
    if (pipe.pipeline || pipe.pool || pipe.layout || pipe.set_layout)
        destroy_storage_pipeline(ctx, &pipe);
    if (dst_view) vkDestroyImageView(ctx.device, dst_view, nullptr);
    if (src_view) vkDestroyImageView(ctx.device, src_view, nullptr);
    destroy_buffer(ctx, &readback);
    destroy_buffer(ctx, &upload);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return ok;
}

// ---------------- positive driver ------------------------------------------
bool run_positive() {
    Ctx ctx;
    if (!ctx.init()) return false;
    bool ok = test_extension_advertised(ctx);
    std::vector<uint8_t> dump;
    ok = test_copy_buffer2(ctx, dump) && ok;
    ok = test_copy_image2(ctx, dump) && ok;
    ok = test_blit_image2(ctx, dump) && ok;
    ok = test_transfer_3d_and_compressed_compat(ctx) && ok;
    ok = test_fill_whole_size_and_dst_linear_blit(ctx) && ok;
    ok = test_copy_breadth_extras(ctx) && ok;
    ok = test_resolve_image2(ctx, 4, dump) && ok;
    ok = test_resolve_image2(ctx, 8, dump) && ok;
    ok = test_resolve_partial_formats(ctx, dump) && ok;
    ok = test_copy_compute_interop(ctx, dump) && ok;
    ok = test_bc_partial_copies(ctx, dump) && ok;
    const char* out = std::getenv("AURORA_VK_COPY2_OUT");
    if (out && *out) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(dump.data()),
                static_cast<std::streamsize>(dump.size()));
        ok = ok && static_cast<bool>(f);
    }
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no live ICD objects");
    if (!ok) return false;
    ::printf("test_copy_commands2: PASS%s (dump %zu bytes)\n",
             ctx.sim ? " (RTL backend)" : "", dump.size());
    return true;
}

// ---------------- negative matrix ------------------------------------------
// A pNext payload that is not a supported copy transform/extension struct.
struct UnsupportedPNext {
    VkStructureType sType;
    const void* pNext;
    uint32_t payload;
};

bool run_negative() {
    Ctx ctx;
    if (!ctx.init()) return false;
    bool any_ok = true;
    const VkImageUsageFlags xfer =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const auto make_img = [&](VkImageType type, VkFormat fmt, uint32_t w,
                             uint32_t h, uint32_t d, uint32_t mips,
                             uint32_t layers, VkSampleCountFlagBits samples,
                             VkImageUsageFlags usage, Image* out,
                             uint8_t fill) {
        const VkResult r = create_image_raw(ctx, type, fmt, w, h, d, mips,
                                            layers, samples, usage, 0, out);
        if (r == VK_SUCCESS) std::memset(out->mapped, fill, out->size);
        return r == VK_SUCCESS;
    };

    // ---- buffer copy negatives ----
    {
        Buffer src{}, dst{}, same{}, bad_usage{};
        any_ok = make_buffer(ctx, 256,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             &src) &&
                 any_ok;
        any_ok = make_buffer(ctx, 256,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             &dst) &&
                 any_ok;
        any_ok = make_buffer(ctx, 256,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             &same) &&
                 any_ok;
        any_ok = make_buffer(ctx, 64, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                             &bad_usage) &&
                 any_ok;
        std::memset(src.mapped, 0x11, 256);
        std::memset(dst.mapped, 0xA5, 256);
        std::memset(same.mapped, 0x22, 256);
        std::memset(bad_usage.mapped, 0x33, 64);
        const std::vector<uint8_t> dst_before(
            static_cast<uint8_t*>(dst.mapped),
            static_cast<uint8_t*>(dst.mapped) + 256);
        const std::vector<uint8_t> same_before(
            static_cast<uint8_t*>(same.mapped),
            static_cast<uint8_t*>(same.mapped) + 256);
        const std::vector<uint8_t> bad_before(
            static_cast<uint8_t*>(bad_usage.mapped),
            static_cast<uint8_t*>(bad_usage.mapped) + 64);
        bool ok = begin_cb(ctx);
        VkBufferCopy2 good{};
        good.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
        good.size = 16;
        VkCopyBufferInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
        info.srcBuffer = src.buffer;
        info.dstBuffer = dst.buffer;
        info.regionCount = 1;
        info.pRegions = &good;
        // bad sType / pNext / out-of-bounds / missing usage / overlap.
        VkCopyBufferInfo2 bad = info;
        bad.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        UnsupportedPNext chain{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                               nullptr, 1};
        bad = info;
        bad.pNext = &chain;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        VkBufferCopy2 bad_region = good;
        bad_region.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        bad = info;
        bad.pRegions = &bad_region;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        VkBufferCopy2 bad_pnext = good;
        bad_pnext.pNext = &chain;
        bad = info;
        bad.pRegions = &bad_pnext;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        VkBufferCopy2 oob = good;
        oob.srcOffset = 250;
        oob.size = 16;
        bad = info;
        bad.pRegions = &oob;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        VkBufferCopy2 oob_dst = good;
        oob_dst.dstOffset = 250;
        oob_dst.size = 16;
        bad = info;
        bad.pRegions = &oob_dst;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        bad = info;
        bad.pRegions = nullptr;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        // Overlapping destination regions in one call.
        VkBufferCopy2 ov[2]{good, good};
        ov[1].dstOffset = 8;
        ov[1].srcOffset = 32;
        bad = info;
        bad.regionCount = 2;
        bad.pRegions = ov;
        vkCmdCopyBuffer2(ctx.cb, &bad);
        // Same-buffer source/destination overlap.
        VkBufferCopy2 self{};
        self.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
        self.srcOffset = 0;
        self.dstOffset = 8;
        self.size = 16;
        VkCopyBufferInfo2 self_info = info;
        self_info.srcBuffer = same.buffer;
        self_info.dstBuffer = same.buffer;
        self_info.pRegions = &self;
        vkCmdCopyBuffer2(ctx.cb, &self_info);
        // Missing transfer usage.
        VkCopyBufferInfo2 usage_info = info;
        usage_info.srcBuffer = bad_usage.buffer;
        usage_info.dstBuffer = bad_usage.buffer;
        vkCmdCopyBuffer2(ctx.cb, &usage_info);
        ok = ok && end_submit(ctx);
        any_ok = any_ok && ok;
        const bool untouched =
            std::memcmp(dst.mapped, dst_before.data(), 256) == 0 &&
            std::memcmp(same.mapped, same_before.data(), 256) == 0 &&
            std::memcmp(bad_usage.mapped, bad_before.data(), 64) == 0;
        EXPECT(untouched, "buffer copy2 negative matrix left targets untouched");
        if (untouched)
            ::printf("ok   negative buffer copy2: sType/pNext/oob/usage/self/"
                     "dest-overlap rejected\n");
        any_ok = any_ok && untouched;
        destroy_buffer(ctx, &bad_usage);
        destroy_buffer(ctx, &same);
        destroy_buffer(ctx, &dst);
        destroy_buffer(ctx, &src);
    }

    // ---- image copy / buffer-image negatives ----
    {
        Image img{}, img2{}, fourx{}, bad_usage_img{}, compressed{},
            compressed16{}, compressed_srgb{}, bc_array{}, d3d{};
        Image mismatch{};
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &mismatch,
                          0x9A) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          2, 2, VK_SAMPLE_COUNT_1_BIT, xfer, &img, 0x44) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          2, 2, VK_SAMPLE_COUNT_1_BIT, xfer, &img2, 0x55) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_4_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &fourx,
                          0x66) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_SAMPLED_BIT, &bad_usage_img, 0x77) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8,
                          8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          xfer | VK_IMAGE_USAGE_SAMPLED_BIT, &compressed,
                          0x88) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC2_UNORM_BLOCK, 8,
                          8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          xfer | VK_IMAGE_USAGE_SAMPLED_BIT, &compressed16,
                          0x89) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8,
                          8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          xfer | VK_IMAGE_USAGE_SAMPLED_BIT,
                          &compressed_srgb, 0x8A) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8,
                          8, 1, 1, 2, VK_SAMPLE_COUNT_1_BIT,
                          xfer | VK_IMAGE_USAGE_SAMPLED_BIT, &bc_array,
                          0x8B) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 4,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &d3d, 0x99) &&
                 any_ok;
        // G6.6r.5/Batch 14 X1: BC1..BC5 3D images are bounded 2D-slice
        // compressed volumes; BC6H/BC7 compressed volumes must reject.
        {
            VkImageCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            vi.imageType = VK_IMAGE_TYPE_3D;
            vi.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
            vi.extent = {8, 8, 2};
            vi.mipLevels = 1;
            vi.arrayLayers = 1;
            vi.samples = VK_SAMPLE_COUNT_1_BIT;
            vi.tiling = VK_IMAGE_TILING_LINEAR;
            vi.usage = xfer | VK_IMAGE_USAGE_SAMPLED_BIT;
            vi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            vi.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage vol = VK_NULL_HANDLE;
            const VkResult vr = vkCreateImage(ctx.device, &vi, nullptr, &vol);
            EXPECT(vr == VK_SUCCESS, "3D BC1 compressed volume accepted");
            if (vr == VK_SUCCESS)
                vkDestroyImage(ctx.device, vol, nullptr);
            vi.format = VK_FORMAT_BC6H_UFLOAT_BLOCK;
            vol = VK_NULL_HANDLE;
            const VkResult bad =
                vkCreateImage(ctx.device, &vi, nullptr, &vol);
            EXPECT(bad != VK_SUCCESS,
                   "3D BC6H compressed volume rejected");
            if (bad == VK_SUCCESS)
                vkDestroyImage(ctx.device, vol, nullptr);
        }
        Buffer buf{}, bad_buf{};
        any_ok = make_buffer(ctx, 512,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             &buf) &&
                 any_ok;
        any_ok = make_buffer(ctx, 512, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                             &bad_buf) &&
                 any_ok;
        std::memset(buf.mapped, 0x12, 512);
        std::memset(bad_buf.mapped, 0x34, 512);
        const std::vector<uint8_t> img_before(img.mapped, img.mapped + img.size);
        const std::vector<uint8_t> img2_before(img2.mapped,
                                               img2.mapped + img2.size);
        const std::vector<uint8_t> mismatch_before(
            mismatch.mapped, mismatch.mapped + mismatch.size);
        const std::vector<uint8_t> bad_before(bad_usage_img.mapped,
                                              bad_usage_img.mapped +
                                                  bad_usage_img.size);
        const std::vector<uint8_t> comp_before(compressed.mapped,
                                               compressed.mapped +
                                                   compressed.size);
        const std::vector<uint8_t> comp16_before(compressed16.mapped,
                                                 compressed16.mapped +
                                                     compressed16.size);
        const std::vector<uint8_t> compsrgb_before(compressed_srgb.mapped,
                                                   compressed_srgb.mapped +
                                                       compressed_srgb.size);
        const std::vector<uint8_t> bca_before(bc_array.mapped,
                                              bc_array.mapped +
                                                  bc_array.size);
        bool ok = begin_cb(ctx);
        // Buffer->image negatives: aspect, layers, mip, offsets, extents,
        // row/height pitch, alignment, overrun, overlap, compressed shape,
        // usage, 3D shape, sType and pNext.
        VkBufferImageCopy2 bc{};
        bc.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        bc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bc.imageExtent = {8, 8, 1};
        VkCopyBufferToImageInfo2 binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        binfo.srcBuffer = buf.buffer;
        binfo.dstImage = img2.image;
        binfo.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        binfo.regionCount = 1;
        VkBufferImageCopy2 r = bc;
        auto bad_b2i = [&](VkBufferImageCopy2 region,
                           VkCopyBufferToImageInfo2 info) {
            info.regionCount = 1;
            info.pRegions = &region;
            vkCmdCopyBufferToImage2(ctx.cb, &info);
        };
        // wrong aspects / plane masks
        r = bc;
        r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        bad_b2i(r, binfo);
        r = bc;
        r.imageSubresource.aspectMask =
            VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
        bad_b2i(r, binfo);
        // layer/mip bounds
        r = bc;
        r.imageSubresource.layerCount = 0;
        bad_b2i(r, binfo);
        r = bc;
        r.imageSubresource.baseArrayLayer = 1;
        r.imageSubresource.layerCount = 2;
        bad_b2i(r, binfo);
        r = bc;
        r.imageSubresource.mipLevel = 2;
        bad_b2i(r, binfo);
        // offsets/extents
        r = bc;
        r.imageOffset = {-1, 0, 0};
        bad_b2i(r, binfo);
        r = bc;
        r.imageOffset = {0, 0, 1};
        bad_b2i(r, binfo);
        r = bc;
        r.imageOffset = {4, 0, 0};
        r.imageExtent = {8, 8, 1};
        bad_b2i(r, binfo);
        // row/height pitches, alignment, overrun
        r = bc;
        r.bufferRowLength = 7;
        bad_b2i(r, binfo);
        r = bc;
        r.bufferImageHeight = 7;
        bad_b2i(r, binfo);
        r = bc;
        r.bufferOffset = 1;
        bad_b2i(r, binfo);
        r = bc;
        r.bufferOffset = 508;
        bad_b2i(r, binfo);
        r = bc;
        r.bufferRowLength = 64;
        r.bufferImageHeight = 16;
        bad_b2i(r, binfo);  // padded row stride overruns the 512-byte buffer
        // two overlapping regions in one command
        r = bc;
        r.imageExtent = {4, 4, 1};
        {
            VkBufferImageCopy2 pair[2] = {r, r};
            VkCopyBufferToImageInfo2 info2 = binfo;
            info2.regionCount = 2;
            info2.pRegions = pair;
            vkCmdCopyBufferToImage2(ctx.cb, &info2);
        }
        // G6.6r.5 BC1..BC5 partial-copy negatives: non-block-aligned
        // offsets, extents not a block multiple and not ending at the mip
        // edge, non-block-aligned/small padded row/height, misaligned buffer
        // offsets for 8-byte (BC1/BC4) and 16-byte (BC2/BC3/BC5) blocks,
        // out-of-range and overlapping regions must be dropped loudly.
        {
            VkCopyBufferToImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
            ci.srcBuffer = buf.buffer;
            ci.dstImage = compressed.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.regionCount = 1;
            auto bad_bc_b2i = [&](VkBufferImageCopy2 region,
                                  VkCopyBufferToImageInfo2 info) {
                info.regionCount = 1;
                info.pRegions = &region;
                vkCmdCopyBufferToImage2(ctx.cb, &info);
            };
            VkBufferImageCopy2 cr = bc;
            cr.imageOffset = {2, 0, 0};  // x not multiple of 4
            cr.imageExtent = {4, 4, 1};
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageOffset = {0, 2, 0};  // y not multiple of 4
            cr.imageExtent = {4, 4, 1};
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {6, 4, 1};  // non-multiple, not at 8-wide edge
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 6, 1};  // non-multiple, not at 8-high edge
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            cr.bufferRowLength = 6;  // not block-aligned
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {8, 8, 1};
            cr.bufferRowLength = 4;  // smaller than the extent width
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            cr.bufferImageHeight = 6;  // not block-aligned
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {8, 8, 1};
            cr.bufferImageHeight = 4;  // smaller than the extent height
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            cr.bufferOffset = 4;  // BC1/BC4 need an 8-byte block offset
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            cr.imageOffset = {4, 0, 0};
            cr.imageExtent = {8, 4, 1};  // beyond the 8-wide mip edge
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {8, 8, 1};
            cr.bufferOffset = 504;  // 32-byte footprint overruns 512 B
            bad_bc_b2i(cr, ci);
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            VkBufferImageCopy2 pair[2] = {cr, cr};
            ci.regionCount = 2;
            ci.pRegions = pair;  // overlapping buffer/image region
            vkCmdCopyBufferToImage2(ctx.cb, &ci);
            // BC2/BC3/BC5 require 16-byte buffer offsets.
            ci.dstImage = compressed16.image;
            cr = bc;
            cr.imageExtent = {4, 4, 1};
            cr.bufferOffset = 8;
            bad_bc_b2i(cr, ci);
            // BC array region still validates block alignment per layer.
            ci.dstImage = bc_array.image;
            cr = bc;
            cr.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            cr.imageExtent = {4, 4, 1};
            cr.imageOffset = {1, 0, 0};
            bad_bc_b2i(cr, ci);
        }
        // missing image transfer usage
        {
            VkCopyBufferToImageInfo2 bi = binfo;
            bi.dstImage = bad_usage_img.image;
            bad_b2i(bc, bi);
        }
        // missing buffer transfer usage
        {
            VkCopyBufferToImageInfo2 bi = binfo;
            bi.srcBuffer = bad_buf.buffer;
            bad_b2i(bc, bi);
        }
        // 3D shape errors
        {
            VkBufferImageCopy2 vr{};
            vr.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
            vr.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
            vr.imageExtent = {4, 4, 1};
            VkCopyBufferToImageInfo2 vi = binfo;
            vi.dstImage = d3d.image;
            bad_b2i(vr, vi);
            vr.imageSubresource.baseArrayLayer = 0;
            vr.imageSubresource.layerCount = 2;
            bad_b2i(vr, vi);
            vr.imageSubresource.layerCount = 1;
            vr.imageOffset = {0, 0, 3};
            vr.imageExtent = {4, 4, 2};
            bad_b2i(vr, vi);
        }
        // bad sType and pNext on info/region
        {
            r = bc;
            VkCopyBufferToImageInfo2 bi = binfo;
            bi.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
            bad_b2i(r, bi);
            bi = binfo;
            UnsupportedPNext chain{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, nullptr, 2};
            bi.pNext = &chain;
            bad_b2i(r, bi);
            r = bc;
            r.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            bad_b2i(r, binfo);
            r = bc;
            r.pNext = &chain;
            bad_b2i(r, binfo);
        }
        // Image->buffer negatives: mip, 4x source, layout, aspect, usage.
        {
            VkBufferImageCopy2 r2 = bc;
            VkCopyImageToBufferInfo2 i2b{};
            i2b.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
            i2b.srcImage = img2.image;
            i2b.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            i2b.dstBuffer = buf.buffer;
            i2b.regionCount = 1;
            r2.imageSubresource.mipLevel = 2;
            i2b.pRegions = &r2;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
            r2 = bc;
            i2b.srcImage = fourx.image;
            i2b.pRegions = &r2;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
            i2b.srcImage = img2.image;
            i2b.srcImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
            i2b.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            r2.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
            r2.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            i2b.srcImage = bad_usage_img.image;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
            // overlapping destination buffer regions stay rejected
            i2b.srcImage = img2.image;
            VkBufferImageCopy2 ov[2] = {bc, bc};
            ov[0].imageExtent = {4, 4, 1};
            ov[1].imageExtent = {4, 4, 1};
            i2b.regionCount = 2;
            i2b.pRegions = ov;
            vkCmdCopyImageToBuffer2(ctx.cb, &i2b);
        }
        // Image->image negatives.
        {
            VkImageCopy2 ic{};
            ic.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {4, 4, 1};
            VkCopyImageInfo2 ii{};
            ii.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ii.srcImage = img.image;
            ii.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ii.dstImage = img2.image;
            ii.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ii.regionCount = 1;
            ii.pRegions = &ic;
            auto bad_i2i = [&](VkImageCopy2 region, VkCopyImageInfo2 info) {
                info.regionCount = 1;
                info.pRegions = &region;
                vkCmdCopyImage2(ctx.cb, &info);
            };
            // 2D -> 3D and 3D -> 2D cross-type copies are valid under
            // Vulkan 1.1 only when extent.depth matches the opposite array
            // layerCount; depth 2 vs 1 layer is rejected.
            {
                VkImageCopy2 r2d_to_3d = ic;
                r2d_to_3d.extent.depth = 2;
                bad_i2i(r2d_to_3d, [&] {
                    VkCopyImageInfo2 b = ii;
                    b.dstImage = d3d.image;
                    return b;
                }());
                VkImageCopy2 r3d_to_2d = ic;
                r3d_to_2d.extent.depth = 2;
                bad_i2i(r3d_to_2d, [&] {
                    VkCopyImageInfo2 b = ii;
                    b.srcImage = d3d.image;
                    return b;
                }());
            }
            // format mismatch (different texel block size)
            bad_i2i(ic, [&] {
                VkCopyImageInfo2 b = ii;
                b.dstImage = mismatch.image;
                return b;
            }());
            // missing transfer usage on destination
            bad_i2i(ic, [&] {
                VkCopyImageInfo2 b = ii;
                b.dstImage = bad_usage_img.image;
                return b;
            }());
            // bad layouts
            bad_i2i(ic, [&] {
                VkCopyImageInfo2 b = ii;
                b.srcImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                return b;
            }());
            bad_i2i(ic, [&] {
                VkCopyImageInfo2 b = ii;
                b.dstImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                return b;
            }());
            // aspect / mip / offset / extent
            {
                VkImageCopy2 r2 = ic;
                r2.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
                bad_i2i(r2, ii);
                r2 = ic;
                r2.dstSubresource.mipLevel = 2;
                bad_i2i(r2, ii);
                r2 = ic;
                r2.srcOffset = {-1, 0, 0};
                bad_i2i(r2, ii);
                r2 = ic;
                r2.srcOffset = {5, 5, 0};
                r2.extent = {4, 4, 1};
                bad_i2i(r2, ii);
            }
            // same-image overlapping source/destination
            bad_i2i(ic, [&] {
                VkCopyImageInfo2 b = ii;
                b.srcImage = img.image;
                b.dstImage = img.image;
                return b;
            }());
            // overlapping destination regions in one command
            {
                VkImageCopy2 pair[2] = {ic, ic};
                pair[1].dstOffset = {2, 2, 0};
                VkCopyImageInfo2 b = ii;
                b.regionCount = 2;
                b.pRegions = pair;
                vkCmdCopyImage2(ctx.cb, &b);
            }
            // G6.6r.5 BC partial image-to-image negatives: misaligned
            // offsets/extents and BC1<->BC2 block-size mismatches.  (UNORM
            // <-> sRGB of the same compressed block layout is a valid raw
            // block copy and is covered positively elsewhere.)
            {
                VkImageCopy2 r2 = ic;
                r2.srcOffset = {2, 0, 0};
                r2.extent = {4, 4, 1};
                VkCopyImageInfo2 b = ii;
                b.srcImage = compressed.image;
                b.dstImage = compressed.image;
                b.regionCount = 1;
                b.pRegions = &r2;
                vkCmdCopyImage2(ctx.cb, &b);
                r2 = ic;
                r2.extent = {6, 4, 1};  // non-multiple, not at edge
                vkCmdCopyImage2(ctx.cb, &b);
                r2 = ic;
                r2.extent = {8, 8, 1};
                b.srcImage = compressed.image;
                b.dstImage = compressed16.image;  // BC1 -> BC2
                vkCmdCopyImage2(ctx.cb, &b);
                // Compressed copy layerCount mismatch (1 vs 2).
                r2 = ic;
                r2.extent = {4, 4, 1};
                b.srcImage = bc_array.image;
                b.dstImage = compressed.image;
                r2.srcSubresource.layerCount = 2;
                b.pRegions = &r2;
                vkCmdCopyImage2(ctx.cb, &b);
            }
            // image-to-image layerCount mismatch on uncompressed arrays
            {
                VkImageCopy2 r2 = ic;
                r2.extent = {8, 8, 1};
                r2.srcSubresource.layerCount = 2;
                VkCopyImageInfo2 b = ii;
                b.regionCount = 1;
                b.pRegions = &r2;
                vkCmdCopyImage2(ctx.cb, &b);
            }
            // multisampled source
            {
                VkImageCopy2 r2 = ic;
                r2.extent = {8, 8, 1};
                VkCopyImageInfo2 b = ii;
                b.srcImage = fourx.image;
                b.regionCount = 1;
                b.pRegions = &r2;
                vkCmdCopyImage2(ctx.cb, &b);
            }
            // format mismatch using a different format image: use sRGB
            // source/destination pair is not created here; cover sType/pNext.
            {
                VkImageCopy2 r2 = ic;
                r2.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
                bad_i2i(r2, ii);
                VkImageCopy2 pr = ic;
                UnsupportedPNext chain{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, nullptr, 3};
                pr.pNext = &chain;
                bad_i2i(pr, ii);
                VkCopyImageInfo2 b = ii;
                b.pNext = &chain;
                bad_i2i(pr, b);
            }
        }
        ok = ok && end_submit(ctx);
        any_ok = any_ok && ok;
        const bool u_img =
            std::memcmp(img.mapped, img_before.data(), img.size) == 0;
        const bool u_img2 =
            std::memcmp(img2.mapped, img2_before.data(), img2.size) == 0;
        const bool u_mismatch =
            std::memcmp(mismatch.mapped, mismatch_before.data(),
                        mismatch.size) == 0;
        const bool u_bad =
            std::memcmp(bad_usage_img.mapped, bad_before.data(),
                        bad_usage_img.size) == 0;
        const bool u_comp =
            std::memcmp(compressed.mapped, comp_before.data(),
                        compressed.size) == 0 &&
            std::memcmp(compressed16.mapped, comp16_before.data(),
                        compressed16.size) == 0 &&
            std::memcmp(compressed_srgb.mapped, compsrgb_before.data(),
                        compressed_srgb.size) == 0 &&
            std::memcmp(bc_array.mapped, bca_before.data(),
                        bc_array.size) == 0;
        const bool untouched =
            u_img && u_img2 && u_mismatch && u_bad && u_comp;
        if (!u_img) ::printf("info: img changed\n");
        if (!u_mismatch) ::printf("info: mismatch image changed\n");
        if (!u_img2) {
            size_t at = 0;
            while (at < img2.size && img2.mapped[at] == img2_before[at]) ++at;
            ::printf("info: img2 changed at %zu size %llu (%02x -> %02x)\n",
                     at, static_cast<unsigned long long>(img2.size),
                     at < img2_before.size() ? img2_before[at] : 0,
                     at < img2.size ? img2.mapped[at] : 0);
        }
        if (!u_bad) ::printf("info: bad_usage_img changed\n");
        if (!u_comp) ::printf("info: BC partial-copy target changed\n");
        EXPECT(untouched, "image copy2 negative matrix left targets untouched");
        if (untouched)
            ::printf("ok   negative image/buffer copy2: aspect/layout/mip/"
                     "layer/stride/offset/overlap/usage/format/BC-partial/"
                     "pNext rejected\n");
        any_ok = any_ok && untouched;
        destroy_buffer(ctx, &bad_buf);
        destroy_buffer(ctx, &buf);
        destroy_image(ctx, &mismatch);
        destroy_image(ctx, &d3d);
        destroy_image(ctx, &bc_array);
        destroy_image(ctx, &compressed_srgb);
        destroy_image(ctx, &compressed16);
        destroy_image(ctx, &compressed);
        destroy_image(ctx, &bad_usage_img);
        destroy_image(ctx, &fourx);
        destroy_image(ctx, &img2);
        destroy_image(ctx, &img);
    }

    // ---- blit negatives ----
    {
        Image src{}, sgrb{}, sgrb_dst{}, dst{}, d3d{}, compressed{},
            compressed_dst{};
        const VkImageUsageFlags blit_usage =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, blit_usage, &src,
                          0x21) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB, 4, 4, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, blit_usage, &sgrb,
                          0x22) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, blit_usage, &sgrb_dst,
                          0x23) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, blit_usage, &dst,
                          0xEE) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 4,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, blit_usage, &d3d,
                          0x33) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8,
                          8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          blit_usage | VK_IMAGE_USAGE_SAMPLED_BIT, &compressed,
                          0x44) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8,
                          8, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          blit_usage | VK_IMAGE_USAGE_SAMPLED_BIT,
                          &compressed_dst, 0x45) &&
                 any_ok;
        const std::vector<uint8_t> dst_before(dst.mapped, dst.mapped + dst.size);
        bool ok = begin_cb(ctx);
        VkImageBlit2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {4, 4, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {8, 8, 1};
        VkBlitImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
        info.srcImage = src.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        info.filter = VK_FILTER_NEAREST;
        // Compressed rejected (same format).  sRGB linear filtering and
        // same-size sRGB<->UNORM component conversion are supported by the
        // generic mandatory-format blit path and belong to the positive
        // matrix, not this negative one.
        info.srcImage = compressed.image;
        info.dstImage = compressed_dst.image;
        r.srcOffsets[1] = {8, 8, 1};
        vkCmdBlitImage2(ctx.cb, &info);  // compressed same-format rejected
        info.srcImage = src.image;
        info.dstImage = dst.image;
        r.srcOffsets[1] = {4, 4, 1};
        info.dstImage = d3d.image;
        r.dstOffsets[1] = {4, 4, 1};
        vkCmdBlitImage2(ctx.cb, &info);  // 3D rejected
        info.dstImage = dst.image;
        r.dstOffsets[1] = {8, 8, 1};
        info.filter = static_cast<VkFilter>(99);
        vkCmdBlitImage2(ctx.cb, &info);  // bad filter
        info.filter = VK_FILTER_NEAREST;
        VkImageBlit2 reversed = r;
        reversed.dstOffsets[0] = {4, 0, 0};
        reversed.dstOffsets[1] = {4, 8, 1};
        info.pRegions = &reversed;
        vkCmdBlitImage2(ctx.cb, &info);  // zero-width reversed span
        VkImageBlit2 oob = r;
        oob.dstOffsets[0] = {4, 4, 0};
        oob.dstOffsets[1] = {10, 10, 1};
        info.pRegions = &oob;
        vkCmdBlitImage2(ctx.cb, &info);  // out of bounds
        VkImageBlit2 badz = r;
        badz.dstOffsets[0].z = 1;
        badz.dstOffsets[1].z = 2;
        info.pRegions = &badz;
        vkCmdBlitImage2(ctx.cb, &info);
        // same-image overlap
        info.srcImage = dst.image;
        info.pRegions = &r;
        vkCmdBlitImage2(ctx.cb, &info);
        // layerCount mismatch
        info.srcImage = src.image;
        VkImageBlit2 lay = r;
        lay.dstSubresource.layerCount = 2;
        info.pRegions = &lay;
        vkCmdBlitImage2(ctx.cb, &info);
        // pNext/sType
        UnsupportedPNext chain{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                               nullptr, 4};
        info.pRegions = &r;
        info.pNext = &chain;
        vkCmdBlitImage2(ctx.cb, &info);
        info.pNext = nullptr;
        VkImageBlit2 br = r;
        br.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        info.pRegions = &br;
        vkCmdBlitImage2(ctx.cb, &info);
        br.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        br.pNext = &chain;
        info.pRegions = &br;
        vkCmdBlitImage2(ctx.cb, &info);
        ok = ok && end_submit(ctx);
        any_ok = any_ok && ok;
        const bool untouched = std::memcmp(dst.mapped, dst_before.data(),
                                           dst.size) == 0;
        EXPECT(untouched, "blit image2 negative matrix left target untouched");
        if (untouched)
            ::printf("ok   negative blit2: format/filter/3D/zero-span/bounds/"
                     "overlap/layer/pNext rejected\n");
        any_ok = any_ok && untouched;
        destroy_image(ctx, &compressed_dst);
        destroy_image(ctx, &compressed);
        destroy_image(ctx, &d3d);
        destroy_image(ctx, &dst);
        destroy_image(ctx, &sgrb_dst);
        destroy_image(ctx, &sgrb);
        destroy_image(ctx, &src);
    }

    // ---- resolve negatives ----
    {
        Image one{}, fourx{}, dst{}, bad_dst{}, bad_fmt{};
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT, xfer, &one, 0x10) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_4_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &fourx,
                          0x20) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &dst, 0x30) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_4_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &bad_dst,
                          0x40) &&
                 any_ok;
        any_ok = make_img(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB, 8, 8, 1,
                          1, 1, VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &bad_fmt, 0x50) &&
                 any_ok;
        const std::vector<uint8_t> dst_before(dst.mapped, dst.mapped + dst.size);
        bool ok = begin_cb(ctx);
        VkImageResolve2 r{};
        r.sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2;
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.extent = {8, 8, 1};
        VkResolveImageInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2;
        info.srcImage = fourx.image;
        info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.dstImage = dst.image;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &r;
        VkResolveImageInfo2 bad = info;
        bad.srcImage = one.image;
        vkCmdResolveImage2(ctx.cb, &bad);  // 1x source rejected
        bad = info;
        bad.dstImage = bad_dst.image;
        vkCmdResolveImage2(ctx.cb, &bad);  // 4x dst rejected
        bad = info;
        bad.dstImage = bad_fmt.image;
        vkCmdResolveImage2(ctx.cb, &bad);  // format mismatch
        bad = info;
        bad.srcImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        vkCmdResolveImage2(ctx.cb, &bad);
        bad = info;
        bad.dstImage = fourx.image;  // source/destination alias rejected
        vkCmdResolveImage2(ctx.cb, &bad);
        VkImageResolve2 sub = r;
        sub.srcOffset = {5, 0, 0};  // out of bounds with full extent
        bad = info;
        bad.pRegions = &sub;
        vkCmdResolveImage2(ctx.cb, &bad);
        sub = r;
        sub.extent = {9, 9, 1};  // out of bounds
        bad = info;
        bad.pRegions = &sub;
        vkCmdResolveImage2(ctx.cb, &bad);
        sub = r;
        sub.srcOffset = {1, 0, 0};  // negative/out of range destination offset
        sub.dstOffset = {-1, 0, 0};
        bad = info;
        bad.pRegions = &sub;
        vkCmdResolveImage2(ctx.cb, &bad);
        sub = r;
        sub.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        bad.pRegions = &sub;
        vkCmdResolveImage2(ctx.cb, &bad);
        VkImageResolve2 pair[2] = {r, r};
        bad = info;
        bad.regionCount = 2;
        bad.pRegions = pair;
        vkCmdResolveImage2(ctx.cb, &bad);  // overlapping full-image regions
        VkImageResolve2 ov[2] = {r, r};
        ov[0].extent = {4, 4, 1};
        ov[0].dstOffset = {0, 0, 0};
        ov[1].srcOffset = {2, 2, 0};
        ov[1].extent = {4, 4, 1};
        ov[1].dstOffset = {2, 2, 0};
        bad = info;
        bad.regionCount = 2;
        bad.pRegions = ov;
        vkCmdResolveImage2(ctx.cb, &bad);  // overlapping partial regions
        UnsupportedPNext chain{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                               nullptr, 5};
        bad = info;
        bad.pNext = &chain;
        vkCmdResolveImage2(ctx.cb, &bad);
        bad = info;
        VkImageResolve2 br = r;
        br.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
        bad.pRegions = &br;
        vkCmdResolveImage2(ctx.cb, &bad);
        br.sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2;
        br.pNext = &chain;
        bad = info;
        bad.pRegions = &br;
        vkCmdResolveImage2(ctx.cb, &bad);
        ok = ok && end_submit(ctx);
        any_ok = any_ok && ok;
        const bool untouched = std::memcmp(dst.mapped, dst_before.data(),
                                           dst.size) == 0;
        EXPECT(untouched,
               "resolve image2 negative matrix left target untouched");
        if (untouched)
            ::printf("ok   negative resolve2: sample/format/layout/offset/"
                     "extent/overlap/pNext rejected\n");
        any_ok = any_ok && untouched;
        destroy_image(ctx, &bad_fmt);
        destroy_image(ctx, &bad_dst);
        destroy_image(ctx, &dst);
        destroy_image(ctx, &fourx);
        destroy_image(ctx, &one);
    }

    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no live ICD objects");
    return any_ok && g_failures == 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "positive";
    bool ok = false;
    if (mode == "negative") {
        ok = run_negative();
        if (ok) ::printf("test_copy_commands2 negative: PASS\n");
    } else {
        ok = run_positive();
    }
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_copy_commands2: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    return 0;
}
