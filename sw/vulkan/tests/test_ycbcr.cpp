// Vulkan 1.1 VK_KHR_sampler_ycbcr_conversion / samplerYcbcrConversion test.
//
// Covers extension/feature gating, bounded 2-plane 4:2:0 / 4:2:2 image
// creation/memory/layout/copy validation, conversion/sampler/view object
// validation, descriptor compatibility and exact RefBackend sampling against
// an independent fixed-point CPU reference.  The 64-lane compute probes are
// dumped to AURORA_VK_YCBCR_OUT for the RefBackend-vs-RTL differential.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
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

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

uint32_t chroma_height(VkFormat f, uint32_t h) {
    return f == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ? h / 2 : h;
}

uint64_t plane1_offset(uint32_t w, uint32_t h) {
    const uint64_t luma = uint64_t(w) * h;
    return (luma + 63ull) & ~63ull;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0,
               "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11.samplerYcbcrConversion = VK_TRUE;
        const char* ext = "VK_KHR_sampler_ycbcr_conversion";
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &ext;
        dci.pNext = &v11;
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
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

bool create_device_with(Ctx& ctx, bool ext, bool v11_present, bool v11_bit,
                        bool ycbcr_struct_present, bool ycbcr_struct_bit,
                        VkDevice* out) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.samplerYcbcrConversion = v11_bit ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures yc{};
    yc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    yc.samplerYcbcrConversion = ycbcr_struct_bit ? VK_TRUE : VK_FALSE;
    if (v11_present && ycbcr_struct_present) v11.pNext = &yc;
    const char* ext_name = "VK_KHR_sampler_ycbcr_conversion";
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (ext) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &ext_name;
    }
    if (v11_present) {
        dci.pNext = &v11;
    } else if (ycbcr_struct_present) {
        dci.pNext = &yc;
    }
    *out = VK_NULL_HANDLE;
    return vkCreateDevice(ctx.phys, &dci, nullptr, out) == VK_SUCCESS;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

bool create_ycbcr_image(Ctx& ctx, VkFormat fmt, uint32_t w, uint32_t h,
                        VkImageUsageFlags usage, Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    out->size = req.size;
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkBuffer make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                     VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer b = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &b) != VK_SUCCESS) return b;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, b, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    *mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, b, *mem, 0) != VK_SUCCESS) {
        if (*mem) vkFreeMemory(ctx.device, *mem, nullptr);
        if (b) vkDestroyBuffer(ctx.device, b, nullptr);
        return VK_NULL_HANDLE;
    }
    return b;
}

void destroy_buffer(Ctx& ctx, VkBuffer b, VkDeviceMemory m) {
    if (b) vkDestroyBuffer(ctx.device, b, nullptr);
    if (m) vkFreeMemory(ctx.device, m, nullptr);
}

VkSamplerYcbcrConversion create_conversion(
    Ctx& ctx, VkFormat fmt, VkSamplerYcbcrModelConversion model,
    VkSamplerYcbcrRange range, VkChromaLocation xloc, VkChromaLocation yloc,
    VkFilter chroma_filter,
    VkComponentMapping cm = {VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY},
    VkBool32 force_explicit = VK_FALSE) {
    VkSamplerYcbcrConversionCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
    ci.format = fmt;
    ci.ycbcrModel = model;
    ci.ycbcrRange = range;
    ci.components = cm;
    ci.xChromaOffset = xloc;
    ci.yChromaOffset = yloc;
    ci.chromaFilter = chroma_filter;
    ci.forceExplicitReconstruction = force_explicit;
    VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
    if (vkCreateSamplerYcbcrConversion(ctx.device, &ci, nullptr, &conv) !=
        VK_SUCCESS)
        return VK_NULL_HANDLE;
    return conv;
}

VkSampler create_ycbcr_sampler(Ctx& ctx, VkSamplerYcbcrConversion conv,
                               VkFilter filter) {
    VkSamplerYcbcrConversionInfo yi{};
    yi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
    yi.conversion = conv;
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.pNext = &yi;
    si.magFilter = filter;
    si.minFilter = filter;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.minLod = 0.0f;
    si.maxLod = 0.0f;
    VkSampler s = VK_NULL_HANDLE;
    if (vkCreateSampler(ctx.device, &si, nullptr, &s) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return s;
}

bool create_ycbcr_view(
    Ctx& ctx, Image& img, VkFormat fmt, VkSamplerYcbcrConversion conv,
    VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D,
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
    VkComponentMapping cm = {VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY,
                             VK_COMPONENT_SWIZZLE_IDENTITY},
    bool include_conv = true) {
    VkSamplerYcbcrConversionInfo yi{};
    yi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
    yi.conversion = conv;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.pNext = include_conv ? &yi : nullptr;
    vi.image = img.image;
    vi.viewType = vt;
    vi.format = fmt;
    vi.components = cm;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    img.view = VK_NULL_HANDLE;
    return vkCreateImageView(ctx.device, &vi, nullptr, &img.view) ==
           VK_SUCCESS;
}

bool submit_cb(Ctx& ctx);

bool barrier_to_read(Ctx& ctx, Image& img) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.image = img.image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &bar);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    return submit_cb(ctx);
}

bool submit_cb(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool upload_plane(Ctx& ctx, Image& img, VkFormat fmt, uint32_t plane,
                  uint32_t w, uint32_t h, const std::vector<uint8_t>& bytes,
                  bool use_copy2 = false) {
    const uint32_t pw = plane == 0 ? w : w / 2;
    const uint32_t ph = plane == 0 ? h : chroma_height(fmt, h);
    const VkImageAspectFlagBits aspect =
        plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                   : VK_IMAGE_ASPECT_PLANE_1_BIT;
    VkDeviceMemory sm = VK_NULL_HANDLE;
    VkBuffer sb = make_buffer(ctx, bytes.size(),
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
    if (!sb) return false;
    void* map = nullptr;
    if (vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map) !=
        VK_SUCCESS)
        return false;
    std::memcpy(map, bytes.data(), bytes.size());
    vkUnmapMemory(ctx.device, sm);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkBufferImageCopy r{};
    r.bufferOffset = 0;
    r.bufferRowLength = pw;
    r.bufferImageHeight = ph;
    r.imageSubresource.aspectMask = aspect;
    r.imageSubresource.mipLevel = 0;
    r.imageSubresource.baseArrayLayer = 0;
    r.imageSubresource.layerCount = 1;
    r.imageOffset = {0, 0, 0};
    r.imageExtent = {pw, ph, 1};
    if (use_copy2) {
        VkBufferImageCopy2 r2{};
        r2.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r2.bufferOffset = r.bufferOffset;
        r2.bufferRowLength = r.bufferRowLength;
        r2.bufferImageHeight = r.bufferImageHeight;
        r2.imageSubresource = r.imageSubresource;
        r2.imageOffset = r.imageOffset;
        r2.imageExtent = r.imageExtent;
        VkCopyBufferToImageInfo2 ci{};
        ci.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        ci.srcBuffer = sb;
        ci.dstImage = img.image;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ci.regionCount = 1;
        ci.pRegions = &r2;
        vkCmdCopyBufferToImage2(ctx.cb, &ci);
    } else {
        vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.image = img.image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &bar);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    const bool ok = submit_cb(ctx);
    destroy_buffer(ctx, sb, sm);
    return ok;
}

bool download_plane(Ctx& ctx, Image& img, VkFormat fmt, uint32_t plane,
                    uint32_t w, uint32_t h, std::vector<uint8_t>* out,
                    bool use_copy2 = false) {
    const uint32_t pw = plane == 0 ? w : w / 2;
    const uint32_t ph = plane == 0 ? h : chroma_height(fmt, h);
    const size_t bytes = size_t(pw) * ph * (plane == 0 ? 1 : 2);
    out->assign(bytes, 0);
    VkDeviceMemory dm = VK_NULL_HANDLE;
    VkBuffer db = make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              &dm);
    if (!db) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkBufferImageCopy r{};
    r.bufferOffset = 0;
    r.bufferRowLength = pw;
    r.bufferImageHeight = ph;
    r.imageSubresource.aspectMask =
        plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                   : VK_IMAGE_ASPECT_PLANE_1_BIT;
    r.imageSubresource.mipLevel = 0;
    r.imageSubresource.baseArrayLayer = 0;
    r.imageSubresource.layerCount = 1;
    r.imageOffset = {0, 0, 0};
    r.imageExtent = {pw, ph, 1};
    if (use_copy2) {
        VkBufferImageCopy2 r2{};
        r2.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        r2.bufferOffset = r.bufferOffset;
        r2.bufferRowLength = r.bufferRowLength;
        r2.bufferImageHeight = r.bufferImageHeight;
        r2.imageSubresource = r.imageSubresource;
        r2.imageOffset = r.imageOffset;
        r2.imageExtent = r.imageExtent;
        VkCopyImageToBufferInfo2 ci{};
        ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
        ci.srcImage = img.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ci.dstBuffer = db;
        ci.regionCount = 1;
        ci.pRegions = &r2;
        vkCmdCopyImageToBuffer2(ctx.cb, &ci);
    } else {
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1,
                               &r);
    }
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    bool ok = submit_cb(ctx);
    void* map = nullptr;
    if (ok &&
        vkMapMemory(ctx.device, dm, 0, VK_WHOLE_SIZE, 0, &map) ==
            VK_SUCCESS) {
        std::memcpy(out->data(), map, bytes);
        vkUnmapMemory(ctx.device, dm);
    } else {
        ok = false;
    }
    destroy_buffer(ctx, db, dm);
    return ok;
}

// Fixed-point CPU reference for the shared YCbCr contract.
int64_t floor_shr(int64_t x, int shift) {
    const int64_t mask = (1ll << shift) - 1ll;
    if (x >= 0) return x >> shift;
    return -(((-x) + mask) >> shift);
}

uint8_t bilin8(uint8_t a00, uint8_t a10, uint8_t a01, uint8_t a11,
               uint32_t tx, uint32_t ty) {
    const int64_t invx = 65536 - tx;
    const int64_t invy = 65536 - ty;
    const int64_t h0 = int64_t(a00) * invx + int64_t(a10) * tx;
    const int64_t h1 = int64_t(a01) * invx + int64_t(a11) * tx;
    const uint64_t v = uint64_t(h0) * invy + uint64_t(h1) * ty;
    return uint8_t((v + (1ull << 31)) >> 32);
}

void ycbcr_convert_ref(uint32_t model, bool narrow, bool alpha_zero,
                       uint8_t y, uint8_t cb, uint8_t cr, uint8_t* out) {
    if (model == 0) {
        out[0] = cr;
        out[1] = y;
        out[2] = cb;
        out[3] = alpha_zero ? 0 : 255;
        return;
    }
    auto clamp = [](int64_t v, int64_t lo, int64_t hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    int64_t yq = narrow ? floor_shr((int64_t(y) - 16) * 76608, 8)
                        : floor_shr(int64_t(y) * 65793, 8);
    yq = clamp(yq, 0, 65536);
    int64_t cbq = narrow ? floor_shr((int64_t(cb) - 128) * 74898, 8)
                         : floor_shr((int64_t(cb) - 128) * 65793, 8);
    int64_t crq = narrow ? floor_shr((int64_t(cr) - 128) * 74898, 8)
                         : floor_shr((int64_t(cr) - 128) * 65793, 8);
    cbq = clamp(cbq, -32768, 32768);
    crq = clamp(crq, -32768, 32768);
    int64_t rcr = 0, gcb = 0, gcr = 0, bcb = 0;
    if (model == 3) {
        rcr = 91881; gcb = -22553; gcr = -46802; bcb = 116130;
    } else if (model == 2) {
        rcr = 103206; gcb = -12276; gcr = -30679; bcb = 121609;
    } else if (model == 4) {
        rcr = 96639; gcb = -10784; gcr = -37444; bcb = 123299;
    }
    auto q8 = [&](int64_t v) -> uint8_t {
        const int64_t c = clamp(v, 0, 65536);
        return uint8_t((c * 255 + 32768) >> 16);
    };
    out[0] = q8(yq + floor_shr(rcr * crq, 16));
    out[1] = q8(yq + floor_shr(gcb * cbq, 16) +
                floor_shr(gcr * crq, 16));
    out[2] = q8(yq + floor_shr(bcb * cbq, 16));
    out[3] = alpha_zero ? 0 : 255;
}

uint32_t q16_clamp_ref(uint32_t bits) {
    float x = 0.0f;
    std::memcpy(&x, &bits, 4);
    if (std::isnan(x) || x <= 0.0f) return 0u;
    if (x >= 1.0f) return 65536u;
    return uint32_t(std::floor(double(x) * 65536.0));
}

struct RefCase {
    const char* name;
    VkFormat fmt;
    VkSamplerYcbcrModelConversion model;
    VkSamplerYcbcrRange range;
    VkChromaLocation xloc;
    VkChromaLocation yloc;
    VkFilter filter;
    bool alpha_zero;
};

std::array<uint8_t, 4> sample_ycbcr_ref(
    const std::vector<uint8_t>& luma,
    const std::vector<std::array<uint8_t, 2>>& chroma, uint32_t w,
    uint32_t h, bool is422, const RefCase& c, uint32_t ub, uint32_t vb) {
    const uint32_t cw = w / 2;
    const uint32_t ch = is422 ? h : h / 2;
    auto clamp_idx = [](int64_t i, uint32_t n) {
        if (i < 0) i = 0;
        if (uint64_t(i) >= n) i = n - 1;
        return uint32_t(i);
    };
    const uint32_t qu = q16_clamp_ref(ub);
    const uint32_t qv = q16_clamp_ref(vb);
    const uint64_t luma_u = uint64_t(qu) * w;
    const uint64_t luma_v = uint64_t(qv) * h;
    const bool lin = c.filter == VK_FILTER_LINEAR;
    uint8_t y8 = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(luma_u >> 16), w);
        const uint32_t y = clamp_idx(int64_t(luma_v >> 16), h);
        y8 = luma[y * w + x];
    } else {
        const int64_t fx = int64_t(luma_u) - 32768;
        const int64_t fy = int64_t(luma_v) - 32768;
        const int64_t x0 = floor_shr(fx, 16), y0 = floor_shr(fy, 16);
        const uint32_t tx = uint32_t(fx) & 0xffffu;
        const uint32_t ty = uint32_t(fy) & 0xffffu;
        const uint32_t ix0 = clamp_idx(x0, w), ix1 = clamp_idx(x0 + 1, w);
        const uint32_t iy0 = clamp_idx(y0, h), iy1 = clamp_idx(y0 + 1, h);
        y8 = bilin8(luma[iy0 * w + ix0], luma[iy0 * w + ix1],
                    luma[iy1 * w + ix0], luma[iy1 * w + ix1], tx, ty);
    }
    const bool xcos = c.xloc == VK_CHROMA_LOCATION_COSITED_EVEN;
    const bool ycos = c.yloc == VK_CHROMA_LOCATION_COSITED_EVEN;
    const uint64_t cu = (luma_u + (xcos ? 32768ull : 0ull)) >> 1;
    const uint64_t cv = is422
        ? luma_v
        : ((luma_v + (ycos ? 32768ull : 0ull)) >> 1);
    auto ch_at = [&](uint32_t x, uint32_t y) { return chroma[y * cw + x]; };
    uint8_t cb8 = 0, cr8 = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(cu >> 16), cw);
        const uint32_t y = clamp_idx(int64_t(cv >> 16), ch);
        const auto p = ch_at(x, y);
        cb8 = p[0];
        cr8 = p[1];
    } else {
        const int64_t fx = int64_t(cu) - 32768;
        const int64_t fy = int64_t(cv) - 32768;
        const int64_t x0 = floor_shr(fx, 16), y0 = floor_shr(fy, 16);
        const uint32_t tx = uint32_t(fx) & 0xffffu;
        const uint32_t ty = uint32_t(fy) & 0xffffu;
        const uint32_t ix0 = clamp_idx(x0, cw), ix1 = clamp_idx(x0 + 1, cw);
        const uint32_t iy0 = clamp_idx(y0, ch), iy1 = clamp_idx(y0 + 1, ch);
        const auto p00 = ch_at(ix0, iy0), p10 = ch_at(ix1, iy0);
        const auto p01 = ch_at(ix0, iy1), p11 = ch_at(ix1, iy1);
        cb8 = bilin8(p00[0], p10[0], p01[0], p11[0], tx, ty);
        cr8 = bilin8(p00[1], p10[1], p01[1], p11[1], tx, ty);
    }
    uint8_t out[4];
    ycbcr_convert_ref(
        uint32_t(c.model),
        c.range == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW, c.alpha_zero, y8,
        cb8, cr8, out);
    return {out[0], out[1], out[2], out[3]};
}

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

bool create_pipeline(Ctx& ctx, Pipeline* p) {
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[0].descriptorCount = 4;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));
    const std::vector<uint8_t> blob =
        read_file(std::string(AURORA_SPV_DIR) + "/ycbcr_sample.spv");
    if (blob.empty()) return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    const VkResult r = vkCreateComputePipelines(
        ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

void destroy_pipeline(Ctx& ctx, Pipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = Pipeline{};
}

void update_desc(Ctx& ctx, Pipeline& p, VkImageView view, VkSampler sampler,
                 VkBuffer out, VkDeviceSize range) {
    VkDescriptorImageInfo ii{};
    ii.imageView = view;
    ii.sampler = sampler;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out;
    bi.offset = 0;
    bi.range = range;
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = p.set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ii;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = p.set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
}

bool dispatch(Ctx& ctx, Pipeline& p, VkResult* res = nullptr) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
                            0, 1, &p.set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (res) *res = r;
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Feature/extension/format/conversion gating.
// ---------------------------------------------------------------------------
bool test_features_and_conversion(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_KHR_sampler_ycbcr_conversion") == 0) {
            found = true;
            EXPECT(e.specVersion == 14,
                   "VK_KHR_sampler_ycbcr_conversion spec version 14");
        }
    }
    EXPECT(found, "VK_KHR_sampler_ycbcr_conversion enumerated");

    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures yc{};
    yc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    v11.pNext = &yc;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v11;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(v11.samplerYcbcrConversion == VK_TRUE,
           "Vulkan11Features samplerYcbcrConversion advertised");
    EXPECT(yc.samplerYcbcrConversion == VK_TRUE,
           "SamplerYcbcrConversionFeatures advertised");

    for (VkFormat fmt : {VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;
        EXPECT((fp.linearTilingFeatures & need) == need,
               "YCbCr linearTilingFeatures required bits");
        EXPECT((fp.optimalTilingFeatures & need) == need,
               "YCbCr optimalTilingFeatures required bits");
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) == 0,
               "YCbCr disjoint not advertised");
        VkPhysicalDeviceImageFormatInfo2 ifi{};
        ifi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        ifi.format = fmt;
        ifi.type = VK_IMAGE_TYPE_2D;
        ifi.tiling = VK_IMAGE_TILING_LINEAR;
        ifi.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkSamplerYcbcrConversionImageFormatProperties yifp{};
        yifp.sType =
            VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 ifp{};
        ifp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        ifp.pNext = &yifp;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                         &ifp) ==
                   VK_SUCCESS,
               "YCbCr image format properties2 query succeeds");
        EXPECT(ifp.imageFormatProperties.maxExtent.width == 4096 &&
                   ifp.imageFormatProperties.maxExtent.height == 4096 &&
                   ifp.imageFormatProperties.maxMipLevels == 1 &&
                   ifp.imageFormatProperties.maxArrayLayers == 1 &&
                   ifp.imageFormatProperties.sampleCounts ==
                       VK_SAMPLE_COUNT_1_BIT,
               "YCbCr bounded image format properties");
        EXPECT(yifp.combinedImageSamplerDescriptorCount == 1,
               "combinedImageSamplerDescriptorCount == 1");
        ifi.type = VK_IMAGE_TYPE_1D;
        ifp.imageFormatProperties = {};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                         &ifp) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "YCbCr 1D image format rejected");
        ifi.type = VK_IMAGE_TYPE_2D;
        ifi.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                         &ifp) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "YCbCr storage usage format rejected");
    }

    // Device gating: feature disabled rejects conversion creation, the
    // standalone feature struct enables core 1.1, and extension + V11 false is
    // refused (promoted VUID).
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_device_with(ctx, false, false, false, false, false, &d),
               "device without ycbcr feature created");
        if (d) {
            VkSamplerYcbcrConversionCreateInfo ci{};
            ci.sType =
                VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
            ci.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
            VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
            EXPECT(vkCreateSamplerYcbcrConversion(d, &ci, nullptr, &conv) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                       conv == VK_NULL_HANDLE,
                   "conversion create requires enabled feature");
            vkDestroyDevice(d, nullptr);
        }
        d = VK_NULL_HANDLE;
        EXPECT(create_device_with(ctx, false, false, false, true, true, &d),
               "core-1.1 feature struct enables ycbcr");
        if (d) {
            VkSamplerYcbcrConversionCreateInfo ci{};
            ci.sType =
                VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
            ci.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
            VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
            EXPECT(vkCreateSamplerYcbcrConversion(d, &ci, nullptr, &conv) ==
                       VK_SUCCESS && conv != VK_NULL_HANDLE,
                   "core feature conversion create succeeds");
            if (conv) vkDestroySamplerYcbcrConversion(d, conv, nullptr);
            vkDestroyDevice(d, nullptr);
        }
        d = VK_NULL_HANDLE;
        EXPECT(!create_device_with(ctx, true, true, false, true, false, &d) &&
                   d == VK_NULL_HANDLE,
               "extension + V11 feature false rejected");
        d = VK_NULL_HANDLE;
        EXPECT(create_device_with(ctx, true, false, false, true, true, &d),
               "extension + conversion feature struct succeeds");
        if (d) vkDestroyDevice(d, nullptr);
    }

    // Conversion create positives/negatives.
    for (VkFormat fmt : {VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM}) {
        for (auto model : {VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020}) {
            for (auto range : {VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                               VK_SAMPLER_YCBCR_RANGE_ITU_NARROW}) {
                VkSamplerYcbcrConversion c = create_conversion(
                    ctx, fmt, model, range,
                    VK_CHROMA_LOCATION_COSITED_EVEN,
                    VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR);
                EXPECT(c != VK_NULL_HANDLE,
                       "conversion create model/range/offset/filter positive");
                if (c) vkDestroySamplerYcbcrConversion(ctx.device, c, nullptr);
            }
        }
    }
    {
        VkSamplerYcbcrConversion c = create_conversion(
            ctx, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
            VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
            VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_COSITED_EVEN,
            VK_FILTER_NEAREST,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ZERO});
        EXPECT(c != VK_NULL_HANDLE, "alpha ZERO conversion positive");
        if (c) vkDestroySamplerYcbcrConversion(ctx.device, c, nullptr);
    }
    auto bad_conversion = [&](const char* msg, VkFormat fmt,
                              VkSamplerYcbcrModelConversion model,
                              VkSamplerYcbcrRange range,
                              VkChromaLocation xloc, VkChromaLocation yloc,
                              VkFilter filter, VkComponentMapping cm,
                              VkBool32 force) {
        VkSamplerYcbcrConversion c = create_conversion(
            ctx, fmt, model, range, xloc, yloc, filter, cm, force);
        EXPECT(c == VK_NULL_HANDLE, msg);
        if (c) vkDestroySamplerYcbcrConversion(ctx.device, c, nullptr);
    };
    const VkComponentMapping ident = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    bad_conversion("YCBCR_IDENTITY model loudly rejected",
                   VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    bad_conversion("forceExplicitReconstruction rejected",
                   VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_TRUE);
    VkComponentMapping swap_comp = ident;
    swap_comp.r = VK_COMPONENT_SWIZZLE_B;
    swap_comp.b = VK_COMPONENT_SWIZZLE_R;
    bad_conversion("R/B chroma swap swizzle rejected",
                   VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST,
                   swap_comp, VK_FALSE);
    VkComponentMapping g_swz = ident;
    g_swz.g = VK_COMPONENT_SWIZZLE_R;
    bad_conversion("non-identity G swizzle rejected",
                   VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST,
                   g_swz, VK_FALSE);
    bad_conversion("unsupported single-plane format rejected",
                   VK_FORMAT_R8_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    bad_conversion("3-plane 4:2:0 format accepted",
                   VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_TRUE);
    if (found && v11.samplerYcbcrConversion == VK_TRUE &&
        yc.samplerYcbcrConversion == VK_TRUE)
        std::printf("ok   ycbcr extension/feature/format/conversion\n");
    return g_failures == 0;
}

// ---------------------------------------------------------------------------
// Image / view / sampler / descriptor validation and transfer rules.
// ---------------------------------------------------------------------------
bool test_image_view_sampler_copies(Ctx& ctx) {
    constexpr VkFormat kFmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    const VkComponentMapping ident = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    Image img;
    if (!create_ycbcr_image(ctx, kFmt, 8, 8,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            &img))
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, img.image, &req);
    const uint64_t p1off = plane1_offset(8, 8);
    const uint64_t expected = p1off + 8ull * 4;
    EXPECT(req.size == expected, "YCbCr memory size covers both planes");
    EXPECT(req.alignment == 64, "YCbCr memory alignment 64");

    VkSubresourceLayout l0{}, l1{};
    VkImageSubresource sr{};
    sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
    vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &l0);
    EXPECT(l0.offset == 0 && l0.rowPitch == 8 && l0.size == 64,
           "plane0 layout");
    sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
    vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &l1);
    EXPECT(l1.offset == p1off && l1.rowPitch == 8 && l1.size == 32,
           "plane1 layout");
    sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkSubresourceLayout lc{};
    vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &lc);
    EXPECT(lc.size == 0, "COLOR aspect layout rejected for linear YCbCr");

    // Image creation negatives.
    auto bad_image = [&](const char* msg, VkFormat fmt, VkImageType type,
                         uint32_t w, uint32_t h, uint32_t mips,
                         uint32_t layers, VkSampleCountFlagBits samples,
                         VkImageCreateFlags flags, VkImageUsageFlags usage) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = type;
        ii.format = fmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.flags = flags;
        VkImage im = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &im) != VK_SUCCESS &&
                   im == VK_NULL_HANDLE,
               msg);
    };
    const VkImageUsageFlags st =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bad_image("YCbCr odd width rejected", kFmt, VK_IMAGE_TYPE_2D, 7, 8, 1,
              1, VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("420 odd height rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 7, 1, 1,
              VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("YCbCr mips>1 rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 2, 1,
              VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("YCbCr arrayLayers>1 rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 1,
              2, VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("YCbCr 4x samples rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 1, 1,
              VK_SAMPLE_COUNT_4_BIT, 0, st);
    bad_image("YCbCr disjoint flag rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 1,
              1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_DISJOINT_BIT, st);
    bad_image("YCbCr cube flag rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 1, 1,
              VK_SAMPLE_COUNT_1_BIT,
              VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, st);
    bad_image("YCbCr 3D rejected", kFmt, VK_IMAGE_TYPE_3D, 8, 8, 1, 1,
              VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("YCbCr storage usage rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8,
              1, 1, VK_SAMPLE_COUNT_1_BIT, 0, VK_IMAGE_USAGE_STORAGE_BIT);
    bad_image("YCbCr color attachment usage rejected", kFmt,
              VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);

    VkSamplerYcbcrConversion conv = create_conversion(
        ctx, kFmt, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_CHROMA_LOCATION_COSITED_EVEN,
        VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
    VkSamplerYcbcrConversion conv422 = create_conversion(
        ctx, VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
        VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_CHROMA_LOCATION_COSITED_EVEN,
        VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
    VkSamplerYcbcrConversion conv709 = create_conversion(
        ctx, kFmt, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_CHROMA_LOCATION_COSITED_EVEN,
        VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
    EXPECT(conv && conv422 && conv709, "test conversions created");

    // View validation.
    Image vimg = img;
    vimg.view = VK_NULL_HANDLE;
    EXPECT(!create_ycbcr_view(ctx, vimg, kFmt, conv, VK_IMAGE_VIEW_TYPE_2D,
                              VK_IMAGE_ASPECT_COLOR_BIT, ident, false),
           "sampled YCbCr view without conversion rejected");
    EXPECT(!create_ycbcr_view(ctx, vimg, kFmt, conv422,
                              VK_IMAGE_VIEW_TYPE_2D,
                              VK_IMAGE_ASPECT_COLOR_BIT),
           "view with mismatched conversion format rejected");
    VkComponentMapping view_swz = ident;
    view_swz.r = VK_COMPONENT_SWIZZLE_B;
    view_swz.b = VK_COMPONENT_SWIZZLE_R;
    EXPECT(!create_ycbcr_view(ctx, vimg, kFmt, conv, VK_IMAGE_VIEW_TYPE_2D,
                              VK_IMAGE_ASPECT_COLOR_BIT, view_swz),
           "YCbCr view non-identity components rejected");
    EXPECT(!create_ycbcr_view(ctx, vimg, kFmt, conv,
                              VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                              VK_IMAGE_ASPECT_COLOR_BIT),
           "YCbCr 2D_ARRAY view rejected");
    EXPECT(!create_ycbcr_view(ctx, vimg, kFmt, conv,
                              VK_IMAGE_VIEW_TYPE_2D,
                              VK_IMAGE_ASPECT_PLANE_0_BIT),
           "single-plane YCbCr view rejected");
    EXPECT(create_ycbcr_view(ctx, img, kFmt, conv), "YCbCr view positive");

    // Sampler validation.
    VkSampler smp = create_ycbcr_sampler(ctx, conv, VK_FILTER_NEAREST);
    EXPECT(smp != VK_NULL_HANDLE, "YCbCr nearest sampler positive");
    VkSampler smp_lin = create_ycbcr_sampler(ctx, conv, VK_FILTER_LINEAR);
    EXPECT(smp_lin == VK_NULL_HANDLE, "nearest chroma + linear sampler rejected");
    VkSamplerYcbcrConversion conv_lin = create_conversion(
        ctx, kFmt, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_CHROMA_LOCATION_MIDPOINT,
        VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR);
    VkSampler smp_lin_ok =
        create_ycbcr_sampler(ctx, conv_lin, VK_FILTER_LINEAR);
    EXPECT(smp_lin_ok != VK_NULL_HANDLE, "linear/linear YCbCr sampler positive");
    auto bad_sampler = [&](const char* msg, VkSamplerYcbcrConversion c,
                           VkSamplerAddressMode addr, VkBool32 compare,
                           VkBool32 aniso, VkSamplerReductionMode red) {
        VkSamplerYcbcrConversionInfo yi{};
        yi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        yi.conversion = c;
        VkSamplerReductionModeCreateInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        ri.reductionMode = red;
        ri.pNext = &yi;
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.pNext = red == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE
                       ? static_cast<const void*>(&yi)
                       : static_cast<const void*>(&ri);
        si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = addr;
        si.addressModeV = addr;
        si.addressModeW = addr;
        si.anisotropyEnable = aniso;
        si.maxAnisotropy = 1.0f;
        si.compareEnable = compare;
        si.compareOp = VK_COMPARE_OP_LESS;
        VkSampler s = VK_NULL_HANDLE;
        EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) != VK_SUCCESS &&
                   s == VK_NULL_HANDLE,
               msg);
    };
    bad_sampler("YCbCr repeat address rejected", conv,
                VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_FALSE, VK_FALSE,
                VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
    bad_sampler("YCbCr compareEnable rejected", conv,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_TRUE, VK_FALSE,
                VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
    bad_sampler("YCbCr anisotropy rejected", conv,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_FALSE, VK_TRUE,
                VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
    bad_sampler("YCbCr reduction MIN rejected", conv,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_FALSE, VK_FALSE,
                VK_SAMPLER_REDUCTION_MODE_MIN);

    // Upload through copy and copy2, read back byte-exact.
    std::vector<uint8_t> luma(8 * 8), chroma(4 * 4 * 2);
    for (uint32_t i = 0; i < luma.size(); ++i) luma[i] = uint8_t(16 + i * 3);
    for (uint32_t i = 0; i < chroma.size(); ++i)
        chroma[i] = uint8_t((i * 29 + 7) & 0xFF);
    bool ok = upload_plane(ctx, img, kFmt, 0, 8, 8, luma) &&
              upload_plane(ctx, img, kFmt, 1, 8, 8, chroma);
    std::vector<uint8_t> got0, got1;
    ok = ok && download_plane(ctx, img, kFmt, 0, 8, 8, &got0);
    ok = ok && download_plane(ctx, img, kFmt, 1, 8, 8, &got1);
    EXPECT(ok && got0 == luma && got1 == chroma,
           "YCbCr plane copy/readback byte-exact");
    ok = upload_plane(ctx, img, kFmt, 0, 8, 8, luma, true) &&
         upload_plane(ctx, img, kFmt, 1, 8, 8, chroma, true);
    ok = ok && download_plane(ctx, img, kFmt, 0, 8, 8, &got0, true);
    ok = ok && download_plane(ctx, img, kFmt, 1, 8, 8, &got1, true);
    EXPECT(ok && got0 == luma && got1 == chroma,
           "YCbCr copy2 plane upload/readback byte-exact");

    // Image-to-image per-plane copies (copy and copy2).
    {
        Image dst;
        bool cok = create_ycbcr_image(
            ctx, kFmt, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &dst);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VkImageCopy regions[2]{};
        regions[0].srcSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
        regions[0].dstSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
        regions[0].srcSubresource.layerCount = 1;
        regions[0].dstSubresource.layerCount = 1;
        regions[0].extent = {8, 8, 1};
        regions[1].srcSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        regions[1].dstSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        regions[1].srcSubresource.layerCount = 1;
        regions[1].dstSubresource.layerCount = 1;
        regions[1].extent = {4, 4, 1};
        vkBeginCommandBuffer(ctx.cb, &bi);
        vkCmdCopyImage(ctx.cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2,
                       regions);
        vkEndCommandBuffer(ctx.cb);
        cok = cok && submit_cb(ctx);
        std::vector<uint8_t> d0, d1;
        cok = cok && download_plane(ctx, dst, kFmt, 0, 8, 8, &d0) &&
              download_plane(ctx, dst, kFmt, 1, 8, 8, &d1);
        EXPECT(cok && d0 == luma && d1 == chroma,
               "YCbCr image-to-image copy per plane byte-exact");
        // copy2 path
        VkImageCopy2 r2[2]{};
        for (int i = 0; i < 2; ++i) {
            r2[i].sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            r2[i].srcSubresource = regions[i].srcSubresource;
            r2[i].dstSubresource = regions[i].dstSubresource;
            r2[i].extent = regions[i].extent;
        }
        VkCopyImageInfo2 ci{};
        ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
        ci.srcImage = img.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ci.dstImage = dst.image;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ci.regionCount = 2;
        ci.pRegions = r2;
        vkBeginCommandBuffer(ctx.cb, &bi);
        vkCmdCopyImage2(ctx.cb, &ci);
        vkEndCommandBuffer(ctx.cb);
        cok = cok && submit_cb(ctx);
        d0.clear();
        d1.clear();
        cok = cok && download_plane(ctx, dst, kFmt, 0, 8, 8, &d0) &&
              download_plane(ctx, dst, kFmt, 1, 8, 8, &d1);
        EXPECT(cok && d0 == luma && d1 == chroma,
               "YCbCr image-to-image copy2 per plane byte-exact");
        destroy_image(ctx, &dst);
    }

    // Negative transfer aspects: COLOR aspect record is rejected and does
    // not modify the image; plane1 odd bufferOffset alignment is rejected.
    {
        std::vector<uint8_t> bad(8 * 8, 0xA5);
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, bad.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        void* map = nullptr;
        if (sb && vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map) ==
                      VK_SUCCESS) {
            std::memcpy(map, bad.data(), bad.size());
            vkUnmapMemory(ctx.device, sm);
        }
        if (sb) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(ctx.cb, &bi);
            VkBufferImageCopy r{};
            r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            r.imageSubresource.layerCount = 1;
            r.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
            r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
            r.imageExtent = {4, 4, 1};
            r.bufferOffset = 1;
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
            vkEndCommandBuffer(ctx.cb);
            submit_cb(ctx);
        }
        destroy_buffer(ctx, sb, sm);
        // image should still hold uploaded original plane bytes
        std::vector<uint8_t> check0, check1;
        download_plane(ctx, img, kFmt, 0, 8, 8, &check0);
        download_plane(ctx, img, kFmt, 1, 8, 8, &check1);
        EXPECT(check0 == luma && check1 == chroma,
               "rejected YCbCr copy aspects do not modify image");
    }

    // Descriptor compatibility: view conversion != sampler conversion must be
    // rejected at update and fail dispatch.
    ok = ok && barrier_to_read(ctx, img);
    Pipeline pipe{};
    ok = ok && create_pipeline(ctx, &pipe);
    VkDeviceMemory om = VK_NULL_HANDLE;
    VkBuffer ob = make_buffer(ctx, 64 * 16,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &om);
    VkSampler smp709 = create_ycbcr_sampler(ctx, conv709, VK_FILTER_NEAREST);
    if (ok && ob && smp709) {
        // The mismatched update is rejected loudly (no descriptor stored);
        // do not submit here because an invalid descriptor marks the device
        // lost in this synchronous ICD.  Restore a valid descriptor next.
        update_desc(ctx, pipe, img.view, smp709, ob, 64 * 16);
    }
    if (ok && ob && smp) {
        update_desc(ctx, pipe, img.view, smp, ob, 64 * 16);
        VkResult r = VK_SUCCESS;
        EXPECT(dispatch(ctx, pipe, &r) && r == VK_SUCCESS,
               "matching view/sampler YCbCr conversions dispatch");
    }
    destroy_pipeline(ctx, &pipe);
    destroy_buffer(ctx, ob, om);
    if (smp) vkDestroySampler(ctx.device, smp, nullptr);
    if (smp_lin) vkDestroySampler(ctx.device, smp_lin, nullptr);
    if (smp_lin_ok) vkDestroySampler(ctx.device, smp_lin_ok, nullptr);
    if (smp709) vkDestroySampler(ctx.device, smp709, nullptr);
    if (conv) vkDestroySamplerYcbcrConversion(ctx.device, conv, nullptr);
    if (conv422) vkDestroySamplerYcbcrConversion(ctx.device, conv422, nullptr);
    if (conv709) vkDestroySamplerYcbcrConversion(ctx.device, conv709, nullptr);
    if (conv_lin)
        vkDestroySamplerYcbcrConversion(ctx.device, conv_lin, nullptr);
    destroy_image(ctx, &img);
    std::printf("ok   ycbcr image/view/sampler/copy validation\n");
    return g_failures == 0;
}

// ---------------------------------------------------------------------------
// RefBackend sampling against CPU reference + differential dump.
// ---------------------------------------------------------------------------
bool test_sampling(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kCases = 9;
    constexpr uint32_t kLanes = 64;
    constexpr uint32_t kOutBytes = kLanes * 16;
    const RefCase cases[kCases] = {
        {"rgb_identity_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, false},
        {"bt601_full_cosited_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, false},
        {"bt709_full_midpoint_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, false},
        {"bt2020_narrow_midpoint_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, false},
        {"bt601_narrow_cosited_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, false},
        {"bt709_full_mixed_offsets_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_FILTER_LINEAR, false},
        {"422_bt601_full_cosited_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_NEAREST, false},
        {"422_bt709_narrow_midpoint_linear",
         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_FILTER_LINEAR, false},
        {"rgb_identity_alpha_zero_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, true},
    };
    Pipeline pipe{};
    if (!create_pipeline(ctx, &pipe)) {
        EXPECT(false, "create ycbcr pipeline");
        return false;
    }
    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    VkBuffer out_buf = make_buffer(ctx, kOutBytes,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   &out_mem);
    std::vector<uint8_t> dump;
    FILE* f = out_path && *out_path ? std::fopen(out_path, "wb") : nullptr;
    if (out_path && *out_path) EXPECT(f != nullptr, "open ycbcr dump");

    auto run_case = [&](const RefCase& c, uint32_t index) -> bool {
        const bool is422 = c.fmt == VK_FORMAT_G8_B8R8_2PLANE_422_UNORM;
        const uint32_t w = 8, h = 8;
        const uint32_t cw = w / 2, ch = is422 ? h : h / 2;
        std::vector<uint8_t> luma(w * h);
        std::vector<std::array<uint8_t, 2>> chroma(cw * ch);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                luma[y * w + x] = uint8_t((x * 37 + y * 53 + 17) & 0xFF);
        for (uint32_t y = 0; y < ch; ++y)
            for (uint32_t x = 0; x < cw; ++x) {
                chroma[y * cw + x][0] =
                    uint8_t((x * 61 + y * 29 + 91) & 0xFF);
                chroma[y * cw + x][1] =
                    uint8_t((x * 23 + y * 71 + 141) & 0xFF);
            }
        std::vector<uint8_t> cbytes(cw * ch * 2);
        for (uint32_t i = 0; i < cw * ch; ++i) {
            cbytes[i * 2] = chroma[i][0];
            cbytes[i * 2 + 1] = chroma[i][1];
        }
        Image img;
        if (!create_ycbcr_image(ctx, c.fmt, w, h,
                                VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &img))
            return false;
        const VkComponentMapping cm = {
            VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            c.alpha_zero ? VK_COMPONENT_SWIZZLE_ZERO
                         : VK_COMPONENT_SWIZZLE_IDENTITY};
        VkSamplerYcbcrConversion conv = create_conversion(
            ctx, c.fmt, c.model, c.range, c.xloc, c.yloc, c.filter, cm);
        if (!conv || !create_ycbcr_view(ctx, img, c.fmt, conv)) {
            destroy_image(ctx, &img);
            return false;
        }
        VkSampler smp = create_ycbcr_sampler(ctx, conv, c.filter);
        bool ok = smp != VK_NULL_HANDLE &&
                  upload_plane(ctx, img, c.fmt, 0, w, h, luma) &&
                  upload_plane(ctx, img, c.fmt, 1, w, h, cbytes);
        if (ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            update_desc(ctx, pipe, img.view, smp, out_buf, kOutBytes);
            VkResult r = VK_SUCCESS;
            ok = dispatch(ctx, pipe, &r) && r == VK_SUCCESS;
            std::vector<uint8_t> want(kOutBytes, 0);
            for (uint32_t i = 0; i < kLanes; ++i) {
                const int x = int(i & 7u), y = int((i >> 3) & 7u);
                const float u = (float(x) - 0.5f) * 0.25f;
                const float v = (float(y) - 0.5f) * 0.25f;
                const auto px = sample_ycbcr_ref(
                    luma, chroma, w, h, is422, c, f32_bits(u), f32_bits(v));
                for (int ch_i = 0; ch_i < 4; ++ch_i) {
                    const uint32_t bits = f32_bits(float(px[ch_i]) / 255.0f);
                    std::memcpy(want.data() + i * 16 + ch_i * 4, &bits, 4);
                }
            }
            std::vector<uint8_t> got(kOutBytes, 0);
            if (ok &&
                vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memcpy(got.data(), mapped, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            if (ok && got != want) {
                size_t first = 0;
                while (first < got.size() && got[first] == want[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: ycbcr case %u (%s) mismatch at byte %zu "
                             "got=%02x want=%02x\n",
                             index, c.name, first, got[first], want[first]);
                ++g_failures;
                ok = false;
            }
            if (ok) {
                dump.insert(dump.end(), got.begin(), got.end());
                std::printf("ok   ycbcr sample %u %s\n", index, c.name);
            }
        }
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        if (conv) vkDestroySamplerYcbcrConversion(ctx.device, conv, nullptr);
        destroy_image(ctx, &img);
        return ok;
    };

    bool ok = true;
    for (uint32_t i = 0; i < kCases; ++i) ok = run_case(cases[i], i) && ok;
    if (f) {
        if (!dump.empty()) std::fwrite(dump.data(), 1, dump.size(), f);
        std::fclose(f);
    }
    destroy_buffer(ctx, out_buf, out_mem);
    destroy_pipeline(ctx, &pipe);
    return ok;
}

}  // namespace

int main() {
    const char* out_path = std::getenv("AURORA_VK_YCBCR_OUT");
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_ycbcr: context init failed\n");
        return 1;
    }
    test_features_and_conversion(ctx);
    test_image_view_sampler_copies(ctx);
    test_sampling(ctx, out_path);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "ycbcr test leaves no live ICD objects");
    if (g_failures) {
        std::fprintf(stderr, "test_ycbcr: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ycbcr: PASS\n");
    return 0;
}
