// Vulkan 1.1 mandatory depth/stencil format support on the Aurora ICD.
//
// Covers the depth/stencil query contract (format features, image format
// properties, sparse format properties2, MSAA/mip consistency), aspect-aware
// transfer/clear/readback for D16/D32/X8_D24/D24S8/D32S8/S8, and the bounded
// NEAREST depth blit path advertised for D16_UNORM / D32_SFLOAT.  Every query
// result is checked against the actual vkCreateImage/vkCmd* behaviour so the
// advertised matrix stays truthful on both host and RTL backends.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                    \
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
        }                                                                   \
    } while (0)

uint16_t depth16_from_float(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 0xFFFF;
    return static_cast<uint16_t>(std::lround(v * 65535.0f));
}

uint32_t depth24_from_float(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 0xFFFFFF;
    return static_cast<uint32_t>(std::lround(v * 16777215.0f));
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        if (!instance) return false;
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        CHECK(count == 1, "one physical device");
        if (count != 1) return false;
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
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        if (!device) return false;
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &cai, &cb));
        return device != VK_NULL_HANDLE;
    }

    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }

    uint32_t mem_type(VkMemoryPropertyFlags flags) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
        return 0;
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

Buffer make_buffer(Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b{};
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
    ai.memoryTypeIndex = c.mem_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &b.memory));
    VK_CHECK(vkBindBufferMemory(c.device, b.buffer, b.memory, 0));
    return b;
}

void destroy_buffer(Ctx& c, Buffer& b) {
    if (b.buffer) vkDestroyBuffer(c.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(c.device, b.memory, nullptr);
    b = {};
}

void write_buffer(Ctx& c, Buffer& b, const void* data, size_t n) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memcpy(p, data, std::min<size_t>(n, b.size));
    vkUnmapMemory(c.device, b.memory);
}

std::vector<uint8_t> read_buffer(Ctx& c, Buffer& b, size_t n) {
    std::vector<uint8_t> out(n, 0);
    void* p = nullptr;
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memcpy(out.data(), p, std::min<size_t>(n, b.size));
    vkUnmapMemory(c.device, b.memory);
    return out;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageType type = VK_IMAGE_TYPE_2D;
    uint32_t width = 0, height = 0, depth = 1;
    uint32_t samples = 1;
    uint32_t mips = 1;
    uint32_t layers = 1;
};

VkResult try_create_image(Ctx& c, VkFormat fmt, VkImageType type,
                          uint32_t w, uint32_t h, uint32_t d,
                          uint32_t mips, uint32_t layers, uint32_t samples,
                          VkImageUsageFlags usage, VkImageLayout initial,
                          Image* out) {
    *out = Image{};
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = type;
    ci.format = fmt;
    ci.extent = {w, h, d};
    ci.mipLevels = mips;
    ci.arrayLayers = layers;
    ci.samples = static_cast<VkSampleCountFlagBits>(samples);
    ci.tiling = VK_IMAGE_TILING_LINEAR;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = initial;
    VkImage im = VK_NULL_HANDLE;
    VkResult r = vkCreateImage(c.device, &ci, nullptr, &im);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(c.device, im, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = c.mem_type(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = vkAllocateMemory(c.device, &ai, nullptr, &mem);
    if (r != VK_SUCCESS) {
        vkDestroyImage(c.device, im, nullptr);
        return r;
    }
    r = vkBindImageMemory(c.device, im, mem, 0);
    if (r != VK_SUCCESS) {
        vkFreeMemory(c.device, mem, nullptr);
        vkDestroyImage(c.device, im, nullptr);
        return r;
    }
    out->image = im;
    out->memory = mem;
    out->format = fmt;
    out->type = type;
    out->width = w;
    out->height = h;
    out->depth = d;
    out->samples = samples;
    out->mips = mips;
    out->layers = layers;
    return VK_SUCCESS;
}

Image make_image(Ctx& c, VkFormat fmt, VkImageType type, uint32_t w,
                 uint32_t h, uint32_t d, uint32_t mips, uint32_t layers,
                 uint32_t samples, VkImageUsageFlags usage,
                 VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED) {
    Image im{};
    VkResult r = try_create_image(c, fmt, type, w, h, d, mips, layers,
                                  samples, usage, initial, &im);
    CHECK(r == VK_SUCCESS, "valid image creation");
    return im;
}

void destroy_image(Ctx& c, Image& im) {
    if (im.image) vkDestroyImage(c.device, im.image, nullptr);
    if (im.memory) vkFreeMemory(c.device, im.memory, nullptr);
    im = {};
}

void barrier(Ctx& c, VkImage img, VkImageAspectFlags aspect,
             VkImageLayout old_layout, VkImageLayout new_layout,
             VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b);
}

void upload_image(Ctx& c, Image& im, VkImageAspectFlags aspect,
                  const std::vector<uint8_t>& bytes,
                  uint32_t bpp_per_texel) {
    Buffer src = make_buffer(c, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    write_buffer(c, src, bytes.data(), bytes.size());
    c.begin();
    barrier(c, im.image, aspect, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy r{};
    r.imageSubresource = {aspect, 0, 0, 1};
    r.imageExtent = {im.width, im.height, im.depth};
    r.bufferRowLength = im.width;
    r.bufferImageHeight = im.height;
    vkCmdCopyBufferToImage(c.cb, src.buffer, im.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    barrier(c, im.image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    c.submit();
    destroy_buffer(c, src);
    (void)bpp_per_texel;
}

std::vector<uint8_t> readback_image(Ctx& c, Image& im,
                                    VkImageAspectFlags aspect,
                                    VkImageLayout layout, uint32_t bpp) {
    const size_t bytes =
        static_cast<size_t>(im.width) * im.height * im.depth * bpp;
    Buffer dst = make_buffer(c, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    c.begin();
    VkBufferImageCopy r{};
    r.imageSubresource = {aspect, 0, 0, 1};
    r.imageExtent = {im.width, im.height, im.depth};
    r.bufferRowLength = im.width;
    r.bufferImageHeight = im.height;
    vkCmdCopyImageToBuffer(c.cb, im.image, layout, dst.buffer, 1, &r);
    c.submit();
    std::vector<uint8_t> out = read_buffer(c, dst, bytes);
    destroy_buffer(c, dst);
    return out;
}

void test_format_queries(Ctx& c) {
    const VkFormat all_depth[] = {
        VK_FORMAT_D16_UNORM,          VK_FORMAT_X8_D24_UNORM_PACK32,
        VK_FORMAT_D32_SFLOAT,         VK_FORMAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,  VK_FORMAT_D32_SFLOAT_S8_UINT,
    };
    for (VkFormat f : all_depth) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        const VkFormatFeatureFlags required =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        CHECK((fp.linearTilingFeatures & required) == required,
              "depth format linear features include attachment + transfer");
        CHECK((fp.optimalTilingFeatures & required) == required,
              "depth format optimal features include attachment + transfer");
        CHECK((fp.linearTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) == 0 &&
                  (fp.optimalTilingFeatures &
                   VK_FORMAT_FEATURE_DISJOINT_BIT) == 0,
              "depth format does not advertise DISJOINT");
        if (f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT) {
            CHECK((fp.linearTilingFeatures &
                   VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
                  "D16/D32 mandatory sampled-image feature");
            CHECK((fp.optimalTilingFeatures &
                   VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0,
                  "D16/D32 mandatory BLIT_SRC feature");
            CHECK((fp.optimalTilingFeatures &
                   VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0,
                  "D16/D32 bounded depth blit destination advertised");
        }
        VkFormatProperties3 fp3{};
        fp3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        fp2.pNext = &fp3;
        vkGetPhysicalDeviceFormatProperties2(c.phys, f, &fp2);
        CHECK(fp3.linearTilingFeatures == fp.linearTilingFeatures &&
                  fp3.optimalTilingFeatures == fp.optimalTilingFeatures &&
                  fp3.bufferFeatures == fp.bufferFeatures,
              "FormatProperties2/FormatProperties3 mirror core query");
    }

    for (VkFormat f : all_depth) {
        for (VkImageTiling tiling :
             {VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL}) {
            VkImageFormatProperties ifp{};
            const VkResult r = vkGetPhysicalDeviceImageFormatProperties(
                c.phys, f, VK_IMAGE_TYPE_2D, tiling,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0, &ifp);
            CHECK(r == VK_SUCCESS, "depth attachment image format query");
            if (r != VK_SUCCESS) continue;
            CHECK(ifp.maxMipLevels == 1,
                  "depth attachment query advertises single mip");
            const bool msaa_format =
                f == VK_FORMAT_D32_SFLOAT ||
                f == VK_FORMAT_D24_UNORM_S8_UINT ||
                f == VK_FORMAT_D32_SFLOAT_S8_UINT;
            const VkSampleCountFlags expected =
                (tiling == VK_IMAGE_TILING_OPTIMAL && msaa_format)
                    ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                       VK_SAMPLE_COUNT_8_BIT)
                    : VK_SAMPLE_COUNT_1_BIT;
            CHECK(ifp.sampleCounts == expected,
                  "depth attachment sampleCounts match implemented MSAA set");
            // Actual creation with each advertised count agrees with query.
            for (uint32_t sc : {1u, 4u, 8u}) {
                if ((ifp.sampleCounts &
                     static_cast<VkSampleCountFlags>(sc)) == 0)
                    continue;
                Image img{};
                const VkResult cr = try_create_image(
                    c, f, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, sc,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, &img);
                CHECK(cr == VK_SUCCESS,
                      "advertised depth sample count creates image");
                if (img.image) destroy_image(c, img);
            }
            Image mip2{};
            const VkResult mr = try_create_image(
                c, f, VK_IMAGE_TYPE_2D, 4, 4, 1, 2, 1, 1,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, &mip2);
            CHECK(mr != VK_SUCCESS,
                  "depth attachment mip2 rejected consistent with maxMip=1");
            if (mip2.image) destroy_image(c, mip2);
        }
    }

    // D16 shadow role keeps its packed mip ladder; D32 shadow role stays 1 mip.
    {
        VkImageFormatProperties d16{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D,
                  VK_IMAGE_TILING_LINEAR,
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  0, &d16) == VK_SUCCESS &&
                  d16.maxMipLevels == 13 &&
                  d16.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
              "D16 shadow query preserves mip ladder");
        VkImageFormatProperties d32{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
                  VK_IMAGE_TILING_LINEAR,
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  0, &d32) == VK_SUCCESS &&
                  d32.maxMipLevels == 13 &&
                  d32.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
              "D32 shadow query preserves mip ladder");
        VkImageFormatProperties d32_3d{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_3D,
                  VK_IMAGE_TILING_LINEAR,
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  0, &d32_3d) == VK_SUCCESS &&
                  d32_3d.maxMipLevels == 13 &&
                  d32_3d.maxArrayLayers == 1,
              "D32 3D sampled volume query preserves mip ladder");
        Image d16_mip2{};
        CHECK(try_create_image(
                  c, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, 4, 4, 1, 2, 1,
                  1,
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  VK_IMAGE_LAYOUT_UNDEFINED, &d16_mip2) == VK_SUCCESS,
              "D16 shadow mip2 create accepted");
        if (d16_mip2.image) destroy_image(c, d16_mip2);
        Image d32_mip2{};
        CHECK(try_create_image(
                  c, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, 4, 4, 1, 2, 1,
                  1,
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  VK_IMAGE_LAYOUT_UNDEFINED, &d32_mip2) == VK_SUCCESS,
              "D32 shadow mip2 create accepted consistent with query");
        if (d32_mip2.image) destroy_image(c, d32_mip2);
    }

    // sparse image format properties2 agrees with sparse-binding disabled.
    for (VkFormat f : all_depth) {
        VkPhysicalDeviceSparseImageFormatInfo2 info{};
        info.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2;
        info.format = f;
        info.type = VK_IMAGE_TYPE_2D;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        uint32_t count = 99;
        vkGetPhysicalDeviceSparseImageFormatProperties2(c.phys, &info, &count,
                                                        nullptr);
        CHECK(count == 0, "sparse image format properties2 zero for depth");
    }
    {
        VkPhysicalDeviceSparseImageFormatInfo2 bad{};
        bad.sType = static_cast<VkStructureType>(0x7fff0001);
        uint32_t count = 99;
        vkGetPhysicalDeviceSparseImageFormatProperties2(c.phys, &bad, &count,
                                                        nullptr);
        CHECK(count == 0, "malformed sparse info2 returns zero properties");
    }
    std::printf("depth format queries PASS\n");
}

void test_depth_blit_d16(Ctx& c) {
    const uint32_t w = 8, h = 8;
    Image src = make_image(
        c, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, w, h, 1, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Image dst = make_image(
        c, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    std::vector<uint8_t> src_bytes(w * h * 2);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const uint16_t v = static_cast<uint16_t>(100u + x * 1000u + y * 17u);
            std::memcpy(&src_bytes[(y * w + x) * 2], &v, 2);
        }
    upload_image(c, src, VK_IMAGE_ASPECT_DEPTH_BIT, src_bytes, 2);
    upload_image(c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
                 std::vector<uint8_t>(4 * 4 * 2, 0), 2);

    c.begin();
    barrier(c, src.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_READ_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageBlit r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    r.srcOffsets[0] = {0, 0, 0};
    r.srcOffsets[1] = {static_cast<int32_t>(w), static_cast<int32_t>(h), 1};
    r.dstOffsets[0] = {0, 0, 0};
    r.dstOffsets[1] = {4, 4, 1};
    vkCmdBlitImage(c.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r,
                   VK_FILTER_NEAREST);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c.submit();

    const std::vector<uint8_t> got = readback_image(
        c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 2);
    bool ok = true;
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t sx = 2 * x + 1;
            const uint32_t sy = 2 * y + 1;
            uint16_t want = 0, have = 0;
            std::memcpy(&want, &src_bytes[(sy * w + sx) * 2], 2);
            std::memcpy(&have, &got[(y * 4 + x) * 2], 2);
            if (want != have) ok = false;
        }
    }
    CHECK(ok, "D16 NEAREST depth blit copies exact scaled texels");

    // Clear a transfer-only D16 shadow image with a DEPTH-aspect range.
    Image clr = make_image(
        c, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, clr.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue cv{0.5f, 0};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(c.cb, clr.image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                                &range);
    barrier(c, clr.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c.submit();
    const std::vector<uint8_t> cleared = readback_image(
        c, clr, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 2);
    uint16_t want_clear = depth16_from_float(0.5f);
    bool clear_ok = true;
    for (size_t i = 0; i < 16; ++i) {
        uint16_t v = 0;
        std::memcpy(&v, &cleared[i * 2], 2);
        if (v != want_clear) clear_ok = false;
    }
    CHECK(clear_ok, "D16 transfer-only shadow depth clear/readback");

    // LINEAR and cross-format depth blits are rejected without mutating dst.
    const std::vector<uint8_t> before = readback_image(
        c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 2);
    Image d32 = make_image(
        c, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, src.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_READ_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdBlitImage(c.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r,
                   VK_FILTER_LINEAR);
    barrier(c, d32.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdBlitImage(c.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   d32.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r,
                   VK_FILTER_NEAREST);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c.submit();
    const std::vector<uint8_t> after = readback_image(
        c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 2);
    CHECK(before == after, "rejected depth blits leave destination untouched");

    destroy_image(c, d32);
    destroy_image(c, clr);
    destroy_image(c, dst);
    destroy_image(c, src);
    std::printf("D16 depth blit/clear/negative PASS\n");
}

void test_depth_blit_d32_3d(Ctx& c) {
    const uint32_t w = 4, h = 4, d = 4;
    Image src = make_image(
        c, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_3D, w, h, d, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Image dst = make_image(
        c, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_3D, 2, 2, 2, 1, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    std::vector<uint8_t> src_bytes(w * h * d * 4);
    for (uint32_t z = 0; z < d; ++z)
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                const float v = 0.1f + 0.05f * x + 0.1f * y + 0.2f * z;
                std::memcpy(&src_bytes[((z * h + y) * w + x) * 4], &v, 4);
            }
    upload_image(c, src, VK_IMAGE_ASPECT_DEPTH_BIT, src_bytes, 4);
    upload_image(c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
                 std::vector<uint8_t>(2 * 2 * 2 * 4, 0), 4);
    c.begin();
    barrier(c, src.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_READ_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageBlit r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    r.srcOffsets[0] = {0, 0, 0};
    r.srcOffsets[1] = {4, 4, 4};
    r.dstOffsets[0] = {0, 0, 0};
    r.dstOffsets[1] = {2, 2, 2};
    vkCmdBlitImage(c.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r,
                   VK_FILTER_NEAREST);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c.submit();
    const std::vector<uint8_t> got = readback_image(
        c, dst, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 4);
    bool ok = true;
    for (uint32_t z = 0; z < 2; ++z)
        for (uint32_t y = 0; y < 2; ++y)
            for (uint32_t x = 0; x < 2; ++x) {
                const uint32_t sx = 2 * x + 1, sy = 2 * y + 1,
                               sz = 2 * z + 1;
                float want = 0, have = 0;
                std::memcpy(&want,
                            &src_bytes[((sz * h + sy) * w + sx) * 4], 4);
                std::memcpy(&have, &got[((z * 2 + y) * 2 + x) * 4], 4);
                if (want != have) ok = false;
            }
    CHECK(ok, "D32 3D NEAREST depth blit copies scaled volume texels");
    destroy_image(c, dst);
    destroy_image(c, src);
    std::printf("D32 3D depth blit PASS\n");
}

void test_combined_and_packed_transfers(Ctx& c) {
    // D24S8 buffer/image aspect copy preserves the other aspect.
    Image d24 = make_image(
        c, VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, d24.image, VK_IMAGE_ASPECT_DEPTH_BIT |
                               VK_IMAGE_ASPECT_STENCIL_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue cv{0.25f, 0x5A};
    VkImageSubresourceRange both{VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT,
                                 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(c.cb, d24.image, VK_IMAGE_LAYOUT_GENERAL, &cv,
                                1, &both);
    c.submit();

    const std::vector<uint8_t> depth = readback_image(
        c, d24, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    const std::vector<uint8_t> stencil = readback_image(
        c, d24, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    uint32_t want_depth = depth24_from_float(0.25f);
    bool depth_ok = true, stencil_ok = true;
    for (size_t i = 0; i < 16; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, &depth[i * 4], 4);
        if ((v & 0xFFFFFFu) != want_depth) depth_ok = false;
        if (stencil[i] != 0x5A) stencil_ok = false;
    }
    CHECK(depth_ok, "D24S8 depth aspect readback");
    CHECK(stencil_ok, "D24S8 stencil aspect readback");

    // Stencil-only upload must leave the depth component intact.
    upload_image(c, d24, VK_IMAGE_ASPECT_STENCIL_BIT,
                 std::vector<uint8_t>(16, 0x11), 1);
    const std::vector<uint8_t> depth2 = readback_image(
        c, d24, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    const std::vector<uint8_t> stencil2 = readback_image(
        c, d24, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    bool preserved_depth = true, new_stencil = true;
    for (size_t i = 0; i < 16; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, &depth2[i * 4], 4);
        if ((v & 0xFFFFFFu) != want_depth) preserved_depth = false;
        if (stencil2[i] != 0x11) new_stencil = false;
    }
    CHECK(preserved_depth, "D24S8 stencil upload preserves depth");
    CHECK(new_stencil, "D24S8 stencil upload updates stencil");

    // Depth-only upload must leave the stencil component intact.
    std::vector<uint8_t> new_depth(16 * 4, 0xEE);
    for (size_t i = 0; i < 16; ++i) {
        uint32_t d = 0x123456u + static_cast<uint32_t>(i);
        std::memcpy(&new_depth[i * 4], &d, 4);
    }
    upload_image(c, d24, VK_IMAGE_ASPECT_DEPTH_BIT, new_depth, 4);
    const std::vector<uint8_t> depth3 = readback_image(
        c, d24, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    const std::vector<uint8_t> stencil3 = readback_image(
        c, d24, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    bool depth_updated = true, stencil_preserved = true;
    for (size_t i = 0; i < 16; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, &depth3[i * 4], 4);
        if ((v & 0xFFFFFFu) !=
            ((0x123456u + static_cast<uint32_t>(i)) & 0xFFFFFFu))
            depth_updated = false;
        if (stencil3[i] != 0x11) stencil_preserved = false;
    }
    CHECK(depth_updated, "D24S8 depth upload updates depth");
    CHECK(stencil_preserved, "D24S8 depth upload preserves stencil");

    // Image-to-image single-aspect copy preserves the untouched component.
    Image src = make_image(
        c, VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Image dst = make_image(
        c, VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, src.image, VK_IMAGE_ASPECT_DEPTH_BIT |
                               VK_IMAGE_ASPECT_STENCIL_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    barrier(c, dst.image, VK_IMAGE_ASPECT_DEPTH_BIT |
                               VK_IMAGE_ASPECT_STENCIL_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue src_cv{0.5f, 0xAA};
    VkClearDepthStencilValue dst_cv{0.125f, 0x55};
    vkCmdClearDepthStencilImage(c.cb, src.image, VK_IMAGE_LAYOUT_GENERAL,
                                &src_cv, 1, &both);
    vkCmdClearDepthStencilImage(c.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                                &dst_cv, 1, &both);
    VkImageCopy ic{};
    ic.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    ic.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    ic.extent = {4, 4, 1};
    vkCmdCopyImage(c.cb, src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image,
                   VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
    c.submit();
    const std::vector<uint8_t> copied_depth = readback_image(
        c, dst, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    const std::vector<uint8_t> copied_stencil = readback_image(
        c, dst, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    bool copy_depth_ok = true, copy_stencil_ok = true;
    for (size_t i = 0; i < 16; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, &copied_depth[i * 4], 4);
        if ((v & 0xFFFFFFu) != depth24_from_float(0.5f)) copy_depth_ok = false;
        if (copied_stencil[i] != 0x55) copy_stencil_ok = false;
    }
    CHECK(copy_depth_ok, "D24S8 depth-only image copy updates depth");
    CHECK(copy_stencil_ok,
          "D24S8 depth-only image copy preserves stencil");

    destroy_image(c, dst);
    destroy_image(c, src);
    destroy_image(c, d24);

    // D32S8 depth/stencil aspect layout and D16/X8/S8 transfer matrix.
    Image d32s8 = make_image(
        c, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_TYPE_2D, 2, 2, 1, 1, 1, 1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, d32s8.image, VK_IMAGE_ASPECT_DEPTH_BIT |
                                VK_IMAGE_ASPECT_STENCIL_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue d32_cv{0.75f, 0x33};
    vkCmdClearDepthStencilImage(c.cb, d32s8.image, VK_IMAGE_LAYOUT_GENERAL,
                                &d32_cv, 1, &both);
    c.submit();
    const std::vector<uint8_t> d32_depth = readback_image(
        c, d32s8, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    const std::vector<uint8_t> d32_st = readback_image(
        c, d32s8, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    bool d32_ok = true, d32st_ok = true;
    for (size_t i = 0; i < 4; ++i) {
        float v = 0;
        std::memcpy(&v, &d32_depth[i * 4], 4);
        if (std::fabs(v - 0.75f) > 1e-5f) d32_ok = false;
        if (d32_st[i] != 0x33) d32st_ok = false;
    }
    CHECK(d32_ok, "D32S8 depth clear/readback");
    CHECK(d32st_ok, "D32S8 stencil clear/readback");
    destroy_image(c, d32s8);

    // X8_D24 depth transfer and S8_UINT stencil-only transfer.
    Image x8 = make_image(
        c, VK_FORMAT_X8_D24_UNORM_PACK32, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1,
        1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, x8.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue x8_cv{0.75f, 0};
    VkImageSubresourceRange dep_only{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(c.cb, x8.image, VK_IMAGE_LAYOUT_GENERAL,
                                &x8_cv, 1, &dep_only);
    c.submit();
    const std::vector<uint8_t> x8_depth = readback_image(
        c, x8, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL, 4);
    bool x8_ok = true;
    for (size_t i = 0; i < 16; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, &x8_depth[i * 4], 4);
        if ((v & 0xFFFFFFu) != depth24_from_float(0.75f)) x8_ok = false;
    }
    CHECK(x8_ok, "X8_D24 clear/readback");
    destroy_image(c, x8);

    Image s8 = make_image(
        c, VK_FORMAT_S8_UINT, VK_IMAGE_TYPE_2D, 4, 4, 1, 1, 1, 1,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    c.begin();
    barrier(c, s8.image, VK_IMAGE_ASPECT_STENCIL_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue s8_cv{0.0f, 0x77};
    VkImageSubresourceRange st_only{VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(c.cb, s8.image, VK_IMAGE_LAYOUT_GENERAL,
                                &s8_cv, 1, &st_only);
    c.submit();
    const std::vector<uint8_t> st = readback_image(
        c, s8, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, 1);
    bool s8_ok = true;
    for (size_t i = 0; i < 16; ++i)
        if (st[i] != 0x77) s8_ok = false;
    CHECK(s8_ok, "S8_UINT stencil clear/readback");
    destroy_image(c, s8);
    std::printf("combined/packed depth-stencil transfer PASS\n");
}

}  // namespace

int main() {
    Ctx c;
    if (!c.init()) {
        std::fprintf(stderr, "FAIL: context init\n");
        return 1;
    }
    test_format_queries(c);
    test_depth_blit_d16(c);
    test_depth_blit_d32_3d(c);
    test_combined_and_packed_transfers(c);
    c.destroy();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("all depth format tests passed\n");
    return 0;
}
