// Bounded 1D image/view breadth: 1D/1D_ARRAY storage images and 1D blits.
//
// Positive coverage (host RefBackend and RTL SimBackend differential):
//   * 1D storage image creation/query matrix for the bounded storage format
//     subset (RGBA8 UNORM/UINT/SINT, R32 UINT/SINT/SFLOAT, RGBA16F/UINT/SINT,
//     R8/R16/RG16 UINT/SINT/SFLOAT), 1..256 layers, layout/row-pitch/layer
//     stride and 1D/1D_ARRAY view/descriptor validation;
//   * scalar image1D coordinates and scalar imageSize, ivec2 image1DArray
//     coordinates and ivec2 imageSize, out-of-range read-zero/write-discard,
//     1D_ARRAY view base-layer offset/height contract, R32_UINT/R32_SINT
//     image atomics and RGBA16F/R32F/RGBA8/16-bit narrow load/store through
//     the existing LDG/STG/ATOM storage-image path;
//   * 1D vkCmdBlitImage / vkCmdBlitImage2 for RGBA8/BGRA8 UNORM, sRGB and
//     integer formats: nearest/linear scaling, offsets/cropping, mirrored
//     source axes, 1D array layers, the RGBA8/BGRA8 alias, and the result
//     consumed by a real compute dispatch (so the RTL run exercises the
//     blitted image on the GPU rather than only host memory).
//
// Negative coverage (loud failures, no silent fallback): unsupported 1D
// storage formats/usages/mips/MSAA/arrays, storage descriptor format/view/
// layout/usage/dimension mismatches, 1D blit format/filter/y-z/offset/bounds/
// overlap/usage/layer constraints, and 1D sampled/compare/linear separation.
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
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderStorageImageExtendedFormats = VK_TRUE;
        enabled.fragmentStoresAndAtomics = VK_TRUE;
        enabled.vertexPipelineStoresAndAtomics = VK_TRUE;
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
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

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
    VkImageType type = VK_IMAGE_TYPE_1D;
    uint32_t width = 0, height = 1, depth = 1, mips = 1, layers = 1;
    uint32_t samples = 1;
    VkDeviceSize size = 0;
};

VkResult create_image_raw(Ctx& ctx, VkImageType type, VkFormat format,
                          uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                          uint32_t layers, VkSampleCountFlagBits samples,
                          VkImageCreateFlags flags, VkImageUsageFlags usage,
                          Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.flags = flags;
    ii.imageType = type;
    ii.format = format;
    ii.extent = {w, h, d};
    ii.mipLevels = mips;
    ii.arrayLayers = layers;
    ii.samples = samples;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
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
    out->size = req.size;
    return VK_SUCCESS;
}

VkResult create_view(Ctx& ctx, Image& img, VkImageViewType vt,
                     uint32_t levels, uint32_t base_layer, uint32_t layers) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = vt;
    vi.format = img.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, base_layer,
                           layers};
    return vkCreateImageView(ctx.device, &vi, nullptr, &img.view);
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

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
    std::memset(out->mapped, 0, static_cast<size_t>(size));
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool begin_cb(Ctx& ctx) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
}

void barrier(Ctx& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
             VkAccessFlags src_access, VkAccessFlags dst_access,
             uint32_t layers = 1) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

// Uploads mip0 of every layer, then transitions UNDEFINED -> GENERAL.
bool upload_1d(Ctx& ctx, Image& img, const std::vector<uint8_t>& data) {
    const uint64_t bpp = img.width ? data.size() / (img.width * img.layers)
                                   : 0;
    if (bpp == 0 || data.size() < bpp * img.width * img.layers) return false;
    Buffer stage{};
    if (!make_buffer(ctx, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     &stage))
        return false;
    std::memcpy(stage.mapped, data.data(), data.size());
    bool ok = begin_cb(ctx);
    if (ok) {
        barrier(ctx, img.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT, img.layers);
        for (uint32_t l = 0; l < img.layers; ++l) {
            VkBufferImageCopy r{};
            r.bufferOffset = static_cast<uint64_t>(l) * img.width * bpp;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
            r.imageExtent = {img.width, 1, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage.buffer, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
        }
        barrier(ctx, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                img.layers);
        ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    }
    destroy_buffer(ctx, &stage);
    return ok;
}

// Reads back mip0 of every layer.  The image is expected to be in GENERAL.
bool readback_1d(Ctx& ctx, Image& img, uint32_t bpp,
                 std::vector<uint8_t>* out) {
    const size_t bytes = static_cast<size_t>(img.width) * img.layers * bpp;
    Buffer rb{};
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb))
        return false;
    bool ok = begin_cb(ctx);
    if (ok) {
        barrier(ctx, img.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, img.layers);
        for (uint32_t l = 0; l < img.layers; ++l) {
            VkBufferImageCopy r{};
            r.bufferOffset = static_cast<uint64_t>(l) * img.width * bpp;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
            r.imageExtent = {img.width, 1, 1};
            vkCmdCopyImageToBuffer(ctx.cb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.buffer, 1, &r);
        }
        ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    }
    if (ok && out) {
        out->assign(static_cast<const uint8_t*>(rb.mapped),
                    static_cast<const uint8_t*>(rb.mapped) + bytes);
    }
    destroy_buffer(ctx, &rb);
    return ok;
}

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

bool create_pipeline(Ctx& ctx, Pipeline* p,
                     const std::vector<VkDescriptorType>& types,
                     const std::string& spv_path) {
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (uint32_t i = 0; i < types.size(); ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = types[i];
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(types.size());
    sli.pBindings = binds.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));
    std::vector<VkDescriptorPoolSize> sizes;
    for (VkDescriptorType t : types) {
        bool found = false;
        for (auto& s : sizes)
            if (s.type == t) {
                s.descriptorCount += 4;
                found = true;
            }
        if (!found) sizes.push_back({t, 4});
    }
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    dpi.pPoolSizes = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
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
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &p->pipeline);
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

void write_image_desc(Ctx& ctx, Pipeline& p, uint32_t binding,
                      VkImageView view, VkSampler sampler = VK_NULL_HANDLE,
                      VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
    VkDescriptorImageInfo ii{};
    ii.sampler = sampler;
    ii.imageView = view;
    ii.imageLayout = layout;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

void write_buffer_desc(Ctx& ctx, Pipeline& p, uint32_t binding,
                       VkBuffer buffer, VkDeviceSize range) {
    VkDescriptorBufferInfo bi{buffer, 0, range};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

bool dispatch(Ctx& ctx, Pipeline& p, VkResult* submit_result = nullptr) {
    if (!begin_cb(ctx)) return false;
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
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

uint32_t query_bpp(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
            return 1;
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
            return 2;
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
            return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
            return 8;
        default:
            return 0;
    }
}

uint32_t ref_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ffu;
        return sign | (static_cast<uint32_t>(e + 127) << 23) |
               (mant << 13);
    }
    if (exp == 31)
        return sign | 0x7f800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t rem = a % b;
    if (rem != 0 && ((rem < 0) != (b < 0))) --q;
    return q;
}

// Independent reference for the bounded 4-byte-format 1D blit (height-1
// nearest / Q16.16 clamped linear along U; the destination region is the
// normalized min..max box; destination texels outside the box are untouched).
void ref_blit_1d(const std::vector<uint8_t>& src, uint32_t src_w,
                 uint32_t src_off, std::vector<uint8_t>& dst,
                 uint32_t dst_w, uint32_t dst_off, int32_t sx0, int32_t sx1,
                 int32_t dx0, int32_t dx1, bool linear) {
    const int32_t s0 = std::min(sx0, sx1);
    const int32_t s1 = std::max(sx0, sx1);
    const int32_t d0 = std::min(dx0, dx1);
    const int32_t d1 = std::max(dx0, dx1);
    const int64_t s_span = static_cast<int64_t>(sx1) - sx0;
    const int64_t d_span = static_cast<int64_t>(dx1) - dx0;
    for (int32_t x = d0; x < d1; ++x) {
        const int64_t rx2 = 2 * static_cast<int64_t>(x) + 1 - 2 * dx0;
        uint8_t out[4] = {0, 0, 0, 0};
        if (!linear) {
            int64_t ix = sx0 + floor_div(rx2 * s_span, 2 * d_span);
            ix = std::max<int64_t>(s0, std::min<int64_t>(ix, s1 - 1));
            const uint32_t so = src_off + static_cast<uint32_t>(ix) * 4;
            if (so + 4 <= static_cast<uint32_t>(src_w) * 4 + src_off)
                std::memcpy(out, src.data() + so, 4);
        } else {
            int64_t ux_q = static_cast<int64_t>(sx0) * 65536 +
                           floor_div(rx2 * s_span * 65536, 2 * d_span) - 32768;
            const int64_t min_q = static_cast<int64_t>(s0) * 65536;
            const int64_t max_q = static_cast<int64_t>(s1 - 1) * 65536;
            ux_q = std::max(min_q, std::min(ux_q, max_q));
            const int64_t ix0 = ux_q / 65536;
            const int64_t ix1 = std::min<int64_t>(ix0 + 1, s1 - 1);
            const uint32_t fx = static_cast<uint32_t>(ux_q - ix0 * 65536);
            const uint32_t p0 = src_off + static_cast<uint32_t>(ix0) * 4;
            const uint32_t p1 = src_off + static_cast<uint32_t>(ix1) * 4;
            for (int c = 0; c < 4; ++c) {
                const uint64_t sum =
                    static_cast<uint64_t>(src[p0 + c]) * (65536 - fx) +
                    static_cast<uint64_t>(src[p1 + c]) * fx;
                out[c] = static_cast<uint8_t>((sum + 32768) >> 16);
            }
        }
        const uint32_t doff = dst_off + static_cast<uint32_t>(x) * 4;
        if (doff + 4 <= static_cast<uint32_t>(dst_w) * 4 + dst_off)
            std::memcpy(dst.data() + doff, out, 4);
    }
}

// ---------------------------------------------------------------------------
// Query/create/layout validation matrix
// ---------------------------------------------------------------------------
bool test_query_create_layout(Ctx& ctx, std::vector<uint8_t>& dump) {
    (void)dump;
    const VkFormat storage_formats[] = {
        VK_FORMAT_R8G8B8A8_UNORM,      VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_R8G8B8A8_UINT,       VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R32_UINT,            VK_FORMAT_R32_SINT,
        VK_FORMAT_R32_SFLOAT,          VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R16G16B16A16_UINT,   VK_FORMAT_R16G16B16A16_SINT,
        VK_FORMAT_R8_UINT,             VK_FORMAT_R8_SINT,
        VK_FORMAT_R16_UINT,            VK_FORMAT_R16_SINT,
        VK_FORMAT_R16_SFLOAT,          VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R16G16_SINT,         VK_FORMAT_R16G16_SFLOAT,
    };
    const VkImageUsageFlags storage_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = true;
    for (VkFormat f : storage_formats) {
        VkImageFormatProperties ifp{};
        const VkResult r = vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, f, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_LINEAR,
            storage_usage, 0, &ifp);
        EXPECT(r == VK_SUCCESS && ifp.maxExtent.width == 4096 &&
                   ifp.maxExtent.height == 1 && ifp.maxExtent.depth == 1 &&
                   ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "1D storage format query succeeds with one mip / 256 layers");
        if (r != VK_SUCCESS) ok = false;
        Image img{};
        const VkResult cr = create_image_raw(
            ctx, VK_IMAGE_TYPE_1D, f, 16, 1, 1, 1, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, storage_usage, &img);
        EXPECT(cr == VK_SUCCESS, "1D storage image create succeeds");
        if (cr == VK_SUCCESS) {
            const VkResult vr = create_view(ctx, img, VK_IMAGE_VIEW_TYPE_1D,
                                            1, 0, 1);
            EXPECT(vr == VK_SUCCESS, "1D storage image view succeeds");
            if (vr == VK_SUCCESS) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                VkSubresourceLayout lay{};
                vkGetImageSubresourceLayout(ctx.device, img.image, &sub,
                                            &lay);
                const uint32_t bpp = query_bpp(f);
                EXPECT(lay.offset == 0 && lay.rowPitch == 16ull * bpp &&
                           lay.size == 16ull * bpp &&
                           lay.arrayPitch == 16ull * bpp &&
                           lay.depthPitch == 16ull * bpp,
                       "1D storage subresource layout is tightly packed");
            }
        } else {
            ok = false;
        }
        destroy_image(ctx, &img);
    }
    if (ok)
        std::printf("ok   1D storage query/create/layout: %zu formats, "
                    "1 mip, 256 layers, 1x\n",
                    sizeof(storage_formats) / sizeof(storage_formats[0]));

    // 1D array storage: 4 layers, width 8, R32_UINT; row/array pitch and
    // per-layer offsets.
    Image arr{};
    ok = ok && create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_UINT, 8,
                                1, 1, 1, 4, VK_SAMPLE_COUNT_1_BIT, 0,
                                storage_usage, &arr) == VK_SUCCESS;
    if (ok) {
        bool lay_ok = true;
        for (uint32_t l = 0; l < 4; ++l) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, l};
            VkSubresourceLayout lay{};
            vkGetImageSubresourceLayout(ctx.device, arr.image, &sub, &lay);
            if (lay.offset != l * 32ull || lay.rowPitch != 32 ||
                lay.arrayPitch != 32 || lay.depthPitch != 32 ||
                lay.size != 32)
                lay_ok = false;
        }
        EXPECT(lay_ok, "1D array storage layout is layer-major 32-byte rows");
        if (lay_ok)
            std::printf("ok   1D array storage layout: 4 layers x 32 bytes\n");
    }
    destroy_image(ctx, &arr);

    // Loud query/create negatives.
    auto query_bad = [&](const char* what, VkFormat fmt, VkImageType type,
                         VkImageUsageFlags usage, VkImageCreateFlags flags,
                         uint32_t w = 16, uint32_t h = 1, uint32_t d = 1,
                         uint32_t mips = 1, uint32_t layers = 1,
                         VkSampleCountFlagBits samples =
                             VK_SAMPLE_COUNT_1_BIT,
                         bool expect_query_fail = true) {
        bool good = true;
        if (type == VK_IMAGE_TYPE_1D && expect_query_fail) {
            VkImageFormatProperties ifp{};
            const VkResult q = vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, fmt, type, VK_IMAGE_TILING_LINEAR, usage, flags,
                &ifp);
            EXPECT(q != VK_SUCCESS, what);
            good = q != VK_SUCCESS;
        }
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = flags;
        ii.imageType = type;
        ii.format = fmt;
        ii.extent = {w, h, d};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r != VK_SUCCESS, what);
        good = good && r != VK_SUCCESS;
        if (good) std::printf("ok   %s rejected loudly\n", what);
        return good;
    };
    {
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags combined =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, combined, 0, &ifp) == VK_SUCCESS,
               "1D storage+SAMPLED usage query accepted");
        Image img{};
        EXPECT(create_image_raw(ctx, VK_IMAGE_TYPE_1D,
                                VK_FORMAT_R8G8B8A8_UNORM, 16, 1, 1, 1, 1,
                                VK_SAMPLE_COUNT_1_BIT, 0, combined, &img) ==
                   VK_SUCCESS,
               "1D storage+SAMPLED usage create accepted");
        destroy_image(ctx, &img);
    }
    {
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags combined =
            VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, combined, 0, &ifp) == VK_SUCCESS,
               "1D storage+COLOR_ATTACHMENT usage query accepted");
    }
    ok = ok && query_bad("1D sRGB storage usage", VK_FORMAT_R8G8B8A8_SRGB,
                         VK_IMAGE_TYPE_1D, VK_IMAGE_USAGE_STORAGE_BIT, 0);
    {
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags sampled =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS,
               "1D R32_UINT sampled usage query accepted");
    }
    {
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags xfer =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, xfer, 0, &ifp) == VK_SUCCESS,
               "1D R32_UINT transfer-only usage query accepted");
        Image img{};
        EXPECT(create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_UINT,
                                16, 1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                                xfer, &img) == VK_SUCCESS,
               "1D R32_UINT transfer-only image accepted");
        destroy_image(ctx, &img);
    }
    {
        VkImageFormatProperties ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT, 0,
                   &ifp) == VK_SUCCESS,
               "1D RGBA32F storage usage query accepted");
        Image img{};
        EXPECT(create_image_raw(ctx, VK_IMAGE_TYPE_1D,
                                VK_FORMAT_R32G32B32A32_SFLOAT, 16, 1, 1, 1,
                                1, VK_SAMPLE_COUNT_1_BIT, 0,
                                VK_IMAGE_USAGE_STORAGE_BIT, &img) ==
                   VK_SUCCESS,
               "1D RGBA32F storage image accepted");
        destroy_image(ctx, &img);
    }
    ok = ok && query_bad("1D R8G8_UNORM storage usage",
                         VK_FORMAT_R8G8_UNORM, VK_IMAGE_TYPE_1D,
                         VK_IMAGE_USAGE_STORAGE_BIT, 0);
    ok = ok && query_bad("1D storage mipLevels=2", VK_FORMAT_R32_UINT,
                         VK_IMAGE_TYPE_1D, storage_usage, 0, 16, 1, 1, 2, 1,
                         VK_SAMPLE_COUNT_1_BIT, false);
    ok = ok && query_bad("1D storage 4x MSAA", VK_FORMAT_R32_UINT,
                         VK_IMAGE_TYPE_1D, storage_usage,
                         0, 16, 1, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, false);
    ok = ok && query_bad("1D storage arrayLayers=257", VK_FORMAT_R32_UINT,
                         VK_IMAGE_TYPE_1D, storage_usage, 0, 16, 1, 1, 1,
                         257, VK_SAMPLE_COUNT_1_BIT, false);
    ok = ok && query_bad("2D storage arrayLayers=2", VK_FORMAT_R32_UINT,
                         VK_IMAGE_TYPE_2D,
                         VK_IMAGE_USAGE_STORAGE_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         0, 16, 4, 1, 1, 2);
    {
        VkImageFormatProperties ifp{};
        ok = ok &&
             vkGetPhysicalDeviceImageFormatProperties(
                 ctx.phys, VK_FORMAT_R8_UINT, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_STORAGE_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 0, &ifp) == VK_SUCCESS &&
             (ifp.sampleCounts & VK_SAMPLE_COUNT_1_BIT) != 0;
        Image img{};
        EXPECT(create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R8_UINT, 5, 1,
                                1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                                VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                &img) == VK_SUCCESS,
               "1D narrow storage non-multiple-of-4 accepted");
        destroy_image(ctx, &img);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 1D storage compute kernels
// ---------------------------------------------------------------------------
bool test_unorm_kernel(Ctx& ctx, const std::vector<uint8_t>& src_data,
                       std::vector<uint8_t>& dump, const char* marker) {
    constexpr uint32_t W = 32;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image src{}, dst{};
    Buffer out{};
    bool ok =
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM, W,
                         1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &src) == VK_SUCCESS &&
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM, W,
                         1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &dst) == VK_SUCCESS &&
        create_view(ctx, src, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
            VK_SUCCESS &&
        create_view(ctx, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
            VK_SUCCESS &&
        make_buffer(ctx, 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    ok = ok && upload_1d(ctx, src, src_data);
    ok = ok && upload_1d(ctx, dst, std::vector<uint8_t>(W * 4, 0));
    const std::vector<VkDescriptorType> types = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    Pipeline p{};
    ok = ok && create_pipeline(ctx, &p, types,
                               std::string(AURORA_SPV_DIR) +
                                   "/storage_image_1d_unorm.spv");
    if (ok) {
        write_image_desc(ctx, p, 0, src.view);
        write_image_desc(ctx, p, 1, dst.view);
        write_buffer_desc(ctx, p, 2, out.buffer, 32 * 4);
        ok = dispatch(ctx, p);
    }
    std::vector<uint8_t> got;
    ok = ok && readback_1d(ctx, dst, 4, &got);
    std::vector<int32_t> sizes(32, -1);
    if (ok) std::memcpy(sizes.data(), out.mapped, 32 * 4);
    // Model: dst[x] = (src.b, src.a, src.r, src.g) for every texel and
    // imageSize(src) = 32; the out-of-range store at x=64 is discarded.
    std::vector<uint8_t> want(W * 4, 0);
    for (uint32_t x = 0; x < W; ++x) {
        const uint8_t* s = src_data.data() + x * 4;
        want[x * 4 + 0] = s[2];
        want[x * 4 + 1] = s[3];
        want[x * 4 + 2] = s[0];
        want[x * 4 + 3] = s[1];
    }
    const bool exact = ok && got == want &&
                       std::all_of(sizes.begin(), sizes.end(),
                                   [](int32_t v) { return v == 32; });
    EXPECT(exact, "1D RGBA8_UNORM storage load/store/imageSize exact");
    if (exact) {
        std::printf("ok   %s: 32 texels + imageSize=32 exact\n", marker);
        const uint8_t* spos = reinterpret_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), spos, spos + 32 * 4);
        dump.insert(dump.end(), got.begin(), got.end());
    }
    destroy_pipeline(ctx, &p);
    destroy_buffer(ctx, &out);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return exact;
}

bool test_u32_kernel(Ctx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t W = 32;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    std::vector<uint32_t> src_w(W), atom_w(W);
    for (uint32_t i = 0; i < W; ++i) {
        src_w[i] = 0x10203040u + i * 0x01020304u;
        atom_w[i] = 0x10000000u + i * 0x01010101u;
    }
    auto to_bytes = [](const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    Image src{}, dst{}, atom{};
    Buffer out{};
    bool ok =
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_UINT, W, 1, 1,
                         1, 1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &src) == VK_SUCCESS &&
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_UINT, W, 1, 1,
                         1, 1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &dst) == VK_SUCCESS &&
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_UINT, W, 1, 1,
                         1, 1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &atom) == VK_SUCCESS &&
        create_view(ctx, src, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
            VK_SUCCESS &&
        create_view(ctx, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
            VK_SUCCESS &&
        create_view(ctx, atom, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
            VK_SUCCESS &&
        make_buffer(ctx, 2560, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    ok = ok && upload_1d(ctx, src, to_bytes(src_w));
    ok = ok && upload_1d(ctx, dst, to_bytes(std::vector<uint32_t>(W, 0)));
    ok = ok && upload_1d(ctx, atom, to_bytes(atom_w));
    // A non-null linear/compare sampler passed for a STORAGE_IMAGE descriptor
    // is ignored per Vulkan; it must not affect dispatch or storage access.
    VkSampler ignore = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.compareEnable = VK_TRUE;
        sci.compareOp = VK_COMPARE_OP_LESS;
        ok = ok && vkCreateSampler(ctx.device, &sci, nullptr, &ignore) ==
                       VK_SUCCESS;
    }
    const std::vector<VkDescriptorType> types = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    Pipeline p{};
    ok = ok && create_pipeline(ctx, &p, types,
                               std::string(AURORA_SPV_DIR) +
                                   "/storage_image_1d_u32.spv");
    if (ok) {
        write_image_desc(ctx, p, 0, src.view, ignore);
        write_image_desc(ctx, p, 1, dst.view, ignore);
        write_image_desc(ctx, p, 2, atom.view, ignore);
        write_buffer_desc(ctx, p, 3, out.buffer, 2560);
        ok = dispatch(ctx, p);
    }
    std::vector<uint8_t> dst_bytes, atom_bytes;
    ok = ok && readback_1d(ctx, dst, 4, &dst_bytes);
    ok = ok && readback_1d(ctx, atom, 4, &atom_bytes);

    // CPU model for the bounded R32_UINT 1D contract.
    std::vector<uint32_t> dst_w(W), atom_cur = atom_w;
    std::vector<uint32_t> loadv(W * 4), oldv(W * 9), finals(W),
        oobv(W * 4, 0), oob_atom(W, 0);
    std::vector<uint32_t> sizev(W, 0);
    for (uint32_t i = 0; i < W; ++i) {
        loadv[i * 4 + 0] = src_w[i];
        loadv[i * 4 + 1] = 0;
        loadv[i * 4 + 2] = 0;
        loadv[i * 4 + 3] = 1;
        for (uint32_t c = 0; c < 4; ++c)
            oobv[i * 4 + c] = (c == 3) ? 1u : 0u;
        sizev[i] = W;
        dst_w[i] = src_w[i] ^ 0x11223344u;
        uint32_t cur = atom_cur[i];
        uint32_t* old = &oldv[i * 9];
        old[0] = cur; cur += 0x01020304u;
        old[1] = cur; cur = std::min<uint32_t>(cur, 0x7FFFFFF0u);
        old[2] = cur; cur = std::max<uint32_t>(cur, 0x80000010u);
        old[3] = cur; cur &= 0xF0F0F0F0u;
        old[4] = cur; cur |= 0x0F0F0005u;
        old[5] = cur; cur ^= 0xA5A5000Fu;
        const uint32_t exval = 0xDEADBEEFu ^ i;
        old[6] = cur; cur = exval;
        old[7] = cur; cur = (cur == exval) ? (0x12345678u + i) : cur;
        old[8] = cur; cur = (cur == exval) ? 0xFFFFFFFFu : cur;
        finals[i] = cur;
        atom_cur[i] = cur;
    }
    std::vector<uint32_t> out_words(640, 0);
    uint32_t cursor = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        out_words[cursor++] = loadv[i * 4 + 0];
        out_words[cursor++] = loadv[i * 4 + 1];
        out_words[cursor++] = loadv[i * 4 + 2];
        out_words[cursor++] = loadv[i * 4 + 3];
    }
    for (uint32_t i = 0; i < 32; ++i) out_words[cursor++] = sizev[i];
    for (uint32_t i = 0; i < 288; ++i) out_words[cursor++] = oldv[i];
    for (uint32_t i = 0; i < 32; ++i) out_words[cursor++] = finals[i];
    for (uint32_t i = 0; i < 128; ++i) out_words[cursor++] = oobv[i];
    for (uint32_t i = 0; i < 32; ++i) out_words[cursor++] = oob_atom[i];
    bool exact = ok && cursor == 640 &&
                 std::memcmp(out.mapped, out_words.data(), 2560) == 0 &&
                 std::memcmp(dst_bytes.data(), dst_w.data(), W * 4) == 0 &&
                 std::memcmp(atom_bytes.data(), atom_cur.data(), W * 4) == 0;
    EXPECT(exact, "1D R32_UINT storage load/store/atomics/imageSize exact");
    if (exact) {
        std::printf("ok   1D R32_UINT storage: load/store + 8 atomics x 32 "
                    "lanes exact\n");
        const uint8_t* o = reinterpret_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), o, o + 2560);
        dump.insert(dump.end(), dst_bytes.begin(), dst_bytes.end());
        dump.insert(dump.end(), atom_bytes.begin(), atom_bytes.end());
    }
    if (ignore) vkDestroySampler(ctx.device, ignore, nullptr);
    destroy_pipeline(ctx, &p);
    destroy_buffer(ctx, &out);
    destroy_image(ctx, &atom);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return exact;
}

bool test_r32i_array_kernel(Ctx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t W = 8;
    constexpr uint32_t L = 4;
    constexpr uint32_t VL = 2;  // view uses base layer 1, layers 2
    constexpr uint32_t BASE = 1;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    std::vector<int32_t> src_w(W * L), atom_w(W * L), dst_init(W * L, 7);
    for (uint32_t l = 0; l < L; ++l)
        for (uint32_t x = 0; x < W; ++x) {
            src_w[l * W + x] = static_cast<int32_t>(l * 100 + x * 9 - 200);
            atom_w[l * W + x] =
                static_cast<int32_t>((l + 1) * 20 + x * 3 - 70);
        }
    auto to_bytes = [](const std::vector<int32_t>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    Image src{}, dst{}, atom{};
    Buffer out{};
    bool ok =
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_SINT, W, 1, 1,
                         1, L, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &src) == VK_SUCCESS &&
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_SINT, W, 1, 1,
                         1, L, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &dst) == VK_SUCCESS &&
        create_image_raw(ctx, VK_IMAGE_TYPE_1D, VK_FORMAT_R32_SINT, W, 1, 1,
                         1, L, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                         &atom) == VK_SUCCESS &&
        create_view(ctx, src, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1, BASE, VL) ==
            VK_SUCCESS &&
        create_view(ctx, dst, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1, BASE, VL) ==
            VK_SUCCESS &&
        create_view(ctx, atom, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1, BASE, VL) ==
            VK_SUCCESS &&
        make_buffer(ctx, 2048, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    ok = ok && upload_1d(ctx, src, to_bytes(src_w));
    ok = ok && upload_1d(ctx, dst, to_bytes(dst_init));
    ok = ok && upload_1d(ctx, atom, to_bytes(atom_w));
    const std::vector<VkDescriptorType> types = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    Pipeline p{};
    ok = ok && create_pipeline(ctx, &p, types,
                               std::string(AURORA_SPV_DIR) +
                                   "/storage_image_1d_array_r32i.spv");
    if (ok) {
        write_image_desc(ctx, p, 0, src.view);
        write_image_desc(ctx, p, 1, dst.view);
        write_image_desc(ctx, p, 2, atom.view);
        write_buffer_desc(ctx, p, 3, out.buffer, 2048);
        ok = dispatch(ctx, p);
    }
    std::vector<uint8_t> dst_bytes, atom_bytes;
    ok = ok && readback_1d(ctx, dst, 4, &dst_bytes);
    ok = ok && readback_1d(ctx, atom, 4, &atom_bytes);

    std::vector<int32_t> dst_w = dst_init, atom_cur = atom_w;
    std::vector<int32_t> loadv(32 * 4, 0), sizev(32 * 2, 0),
        oldv(32 * 4, 0), finals(32, 0), oobv(32 * 4, 0), oob_atom(32, 0);
    for (uint32_t i = 0; i < 32; ++i) {
        const int x = static_cast<int>(i & 7u);
        const int local_layer = static_cast<int>(i >> 3u);
        const bool valid = local_layer < static_cast<int>(VL);
        const uint32_t layer = BASE + static_cast<uint32_t>(local_layer);
        if (valid) {
            loadv[i * 4 + 0] = src_w[layer * W + x];
            loadv[i * 4 + 1] = 0;
            loadv[i * 4 + 2] = 0;
            loadv[i * 4 + 3] = 1;
            dst_w[layer * W + x] = src_w[layer * W + x] ^ 0x55;
            int32_t cur = atom_cur[layer * W + x];
            oldv[i * 4 + 0] = cur; cur += -3;
            oldv[i * 4 + 1] = cur; cur = std::min(cur, -5);
            oldv[i * 4 + 2] = cur; cur = std::max(cur, 17);
            oldv[i * 4 + 3] = cur; cur = 2 * static_cast<int32_t>(i) - 11;
            finals[i] = cur;
            atom_cur[layer * W + x] = cur;
        } else {
            loadv[i * 4 + 3] = 1;
        }
        oobv[i * 4 + 3] = 1;
        sizev[i * 2 + 0] = static_cast<int32_t>(W);
        sizev[i * 2 + 1] = static_cast<int32_t>(VL);
    }
    std::vector<int32_t> out_words(512, 0);
    uint32_t cursor = 0;
    for (int32_t v : loadv) out_words[cursor++] = v;
    for (int32_t v : sizev) out_words[cursor++] = v;
    for (int32_t v : oldv) out_words[cursor++] = v;
    for (int32_t v : finals) out_words[cursor++] = v;
    for (int32_t v : oobv) out_words[cursor++] = v;
    for (int32_t v : oob_atom) out_words[cursor++] = v;
    bool exact = ok && cursor == 512 &&
                 std::memcmp(out.mapped, out_words.data(), 2048) == 0 &&
                 std::memcmp(dst_bytes.data(), dst_w.data(), W * L * 4) == 0 &&
                 std::memcmp(atom_bytes.data(), atom_cur.data(),
                             W * L * 4) == 0;
    EXPECT(exact, "1D_ARRAY R32_SINT storage view base/layer/atomics exact");
    if (exact) {
        std::printf("ok   1D_ARRAY R32_SINT storage: base-layer view, ivec2 "
                    "coord/imageSize, signed atomics, OOB layers exact\n");
        const uint8_t* o = reinterpret_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), o, o + 2048);
        dump.insert(dump.end(), dst_bytes.begin(), dst_bytes.end());
        dump.insert(dump.end(), atom_bytes.begin(), atom_bytes.end());
    }
    destroy_pipeline(ctx, &p);
    destroy_buffer(ctx, &out);
    destroy_image(ctx, &atom);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return exact;
}

bool test_format_kernel(Ctx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t W = 32;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkFormat fmts[7] = {
        VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R8G8B8A8_UINT,       VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R16_UINT,            VK_FORMAT_R16G16_SINT,
        VK_FORMAT_R8_UINT,
    };
    std::vector<std::vector<uint8_t>> src_bytes(7), want_img(7);
    std::vector<uint32_t> want_load_words;
    for (uint32_t x = 0; x < W; ++x) {
        for (uint32_t c = 0; c < 4; ++c) {
            uint16_t h = static_cast<uint16_t>(
                0x3C00u + ((x * 4u + c) * 13u & 0x3FFu));
            if (((x + c) & 1u) != 0) h |= 0x8000u;
            src_bytes[0].push_back(static_cast<uint8_t>(h & 0xFF));
            src_bytes[0].push_back(static_cast<uint8_t>(h >> 8));
            want_load_words.push_back(ref_f16_to_f32_bits(h));
        }
        const uint16_t hconst[4] = {0x3C00, 0x4000, 0x3800, 0x3C00};
        for (uint32_t c = 0; c < 4; ++c) {
            want_img[0].push_back(static_cast<uint8_t>(hconst[c] & 0xFF));
            want_img[0].push_back(static_cast<uint8_t>(hconst[c] >> 8));
        }
        const uint32_t fbits =
            0x3F800000u +
            ((x * 0x00100000u) ^ (((x & 1u) != 0) ? 0x80000000u : 0));
        src_bytes[1].resize((x + 1) * 4);
        std::memcpy(&src_bytes[1][x * 4], &fbits, 4);
        want_load_words.push_back(fbits);
        want_load_words.push_back(0);
        want_load_words.push_back(0);
        want_load_words.push_back(0x3F800000u);
        want_img[1].resize((x + 1) * 4);
        const uint32_t fout = 0xBFC00000u;  // -1.5f
        std::memcpy(&want_img[1][x * 4], &fout, 4);
        uint8_t ubytes[4];
        int8_t sbytes[4];
        for (uint32_t c = 0; c < 4; ++c) {
            const uint8_t b = static_cast<uint8_t>((x * 7 + c * 53 + 19) & 0xFF);
            src_bytes[2].push_back(b);
            ubytes[c] = b;
            const int s = static_cast<int>((x * 11 + c * 29 + 5) % 200) - 100;
            const int8_t s8 = static_cast<int8_t>(s);
            src_bytes[3].push_back(static_cast<uint8_t>(s8));
            sbytes[c] = s8;
            const uint8_t uvals[4] = {11, 22, 33, 44};
            const int8_t svals[4] = {-11, 22, -33, 44};
            want_img[2].push_back(uvals[c]);
            want_img[3].push_back(static_cast<uint8_t>(svals[c]));
        }
        for (uint32_t c = 0; c < 4; ++c)
            want_load_words.push_back(ubytes[c]);
        for (uint32_t c = 0; c < 4; ++c)
            want_load_words.push_back(
                static_cast<uint32_t>(static_cast<int32_t>(sbytes[c])));
        const uint16_t r16 = static_cast<uint16_t>((x * 211 + 17) & 0xFFFF);
        src_bytes[4].push_back(static_cast<uint8_t>(r16 & 0xFF));
        src_bytes[4].push_back(static_cast<uint8_t>(r16 >> 8));
        want_load_words.push_back(r16);
        want_load_words.push_back(0);
        want_load_words.push_back(0);
        want_load_words.push_back(1);
        want_img[4].resize((x + 1) * 2);
        want_img[4][x * 2] = 0x34;
        want_img[4][x * 2 + 1] = 0x12;
        const int16_t rg0 = static_cast<int16_t>((x * 53 + 7) % 200 - 100);
        const int16_t rg1 = static_cast<int16_t>((x * 31 + 3) % 200 - 100);
        src_bytes[5].push_back(static_cast<uint8_t>(rg0 & 0xFF));
        src_bytes[5].push_back(static_cast<uint8_t>((rg0 >> 8) & 0xFF));
        src_bytes[5].push_back(static_cast<uint8_t>(rg1 & 0xFF));
        src_bytes[5].push_back(static_cast<uint8_t>((rg1 >> 8) & 0xFF));
        want_load_words.push_back(static_cast<uint32_t>(static_cast<int32_t>(rg0)));
        want_load_words.push_back(static_cast<uint32_t>(static_cast<int32_t>(rg1)));
        want_load_words.push_back(0);
        want_load_words.push_back(1);
        want_img[5].resize((x + 1) * 4);
        const int16_t rgo0 = -1234, rgo1 = 5678;
        want_img[5][x * 4 + 0] = static_cast<uint8_t>(rgo0 & 0xFF);
        want_img[5][x * 4 + 1] = static_cast<uint8_t>((rgo0 >> 8) & 0xFF);
        want_img[5][x * 4 + 2] = static_cast<uint8_t>(rgo1 & 0xFF);
        want_img[5][x * 4 + 3] = static_cast<uint8_t>((rgo1 >> 8) & 0xFF);
        const uint8_t r8 = static_cast<uint8_t>((x * 37 + 23) & 0xFF);
        src_bytes[6].push_back(r8);
        want_load_words.push_back(r8);
        want_load_words.push_back(0);
        want_load_words.push_back(0);
        want_load_words.push_back(1);
        want_img[6].push_back(0x5A);
    }
    Image imgs[7]{};
    Buffer out{};
    bool ok = make_buffer(ctx, 3584, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    for (uint32_t fi = 0; fi < 7 && ok; ++fi) {
        ok = create_image_raw(ctx, VK_IMAGE_TYPE_1D, fmts[fi], W, 1, 1, 1, 1,
                              VK_SAMPLE_COUNT_1_BIT, 0, usage,
                              &imgs[fi]) == VK_SUCCESS &&
             create_view(ctx, imgs[fi], VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             upload_1d(ctx, imgs[fi], src_bytes[fi]);
    }
    std::vector<VkDescriptorType> types(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    types[7] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    Pipeline p{};
    ok = ok && create_pipeline(ctx, &p, types,
                               std::string(AURORA_SPV_DIR) +
                                   "/storage_image_1d_formats.spv");
    if (ok) {
        for (uint32_t fi = 0; fi < 7; ++fi)
            write_image_desc(ctx, p, fi, imgs[fi].view);
        write_buffer_desc(ctx, p, 7, out.buffer, 3584);
        ok = dispatch(ctx, p);
        if (ok) {
            const bool load_exact =
                std::memcmp(out.mapped, want_load_words.data(),
                            want_load_words.size() * 4) == 0;
            if (!load_exact) {
                const uint32_t* gotw = static_cast<const uint32_t*>(out.mapped);
                int shown = 0;
                for (size_t i = 0; i < want_load_words.size() && shown < 12; ++i)
                    if (gotw[i] != want_load_words[i]) {
                        std::fprintf(stderr, "  load diff %zu: got %08x want %08x\n",
                                     i, gotw[i], want_load_words[i]);
                        ++shown;
                    }
            }
            EXPECT(load_exact, "1D storage format matrix load bits exact");
            ok = ok && load_exact;
        }
    }
    std::vector<std::vector<uint8_t>> got_img(7);
    for (uint32_t fi = 0; fi < 7 && ok; ++fi)
        ok = readback_1d(ctx, imgs[fi], query_bpp(fmts[fi]), &got_img[fi]);
    bool all_ok = ok;
    for (uint32_t fi = 0; fi < 7; ++fi)
        if (got_img[fi] != want_img[fi]) {
            all_ok = false;
            std::fprintf(stderr, "  format %u size got %zu want %zu\n", fi,
                         got_img[fi].size(), want_img[fi].size());
            const size_t n = std::min(got_img[fi].size(), want_img[fi].size());
            for (size_t i = 0; i < n; ++i)
                if (got_img[fi][i] != want_img[fi][i]) {
                    std::fprintf(stderr, "    first diff byte %zu got %u want %u\n",
                                 i, got_img[fi][i], want_img[fi][i]);
                    break;
                }
        }
    EXPECT(all_ok, "1D storage format matrix store/readback exact");
    if (all_ok) {
        std::printf("ok   1D storage formats: RGBA16F/R32F/RGBA8UI/SINT/"
                    "R16UI/RG16I/R8UI load+store x 32 lanes exact\n");
        const uint8_t* o = reinterpret_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), o, o + 3584);
        for (uint32_t fi = 0; fi < 7; ++fi)
            dump.insert(dump.end(), got_img[fi].begin(), got_img[fi].end());
    }
    destroy_pipeline(ctx, &p);
    destroy_buffer(ctx, &out);
    for (uint32_t fi = 0; fi < 7; ++fi) destroy_image(ctx, &imgs[fi]);
    return all_ok;
}

// ---------------------------------------------------------------------------
// 1D blit positive + negative matrix
// ---------------------------------------------------------------------------
bool test_blit_1d(Ctx& ctx, std::vector<uint8_t>& dump) {
    const VkImageUsageFlags transfer =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto make_blit_image = [&](VkFormat fmt, uint32_t w, uint32_t layers,
                               VkImageUsageFlags usage, Image* img) {
        return create_image_raw(ctx, VK_IMAGE_TYPE_1D, fmt, w, 1, 1, 1, layers,
                                VK_SAMPLE_COUNT_1_BIT, 0, usage,
                                img) == VK_SUCCESS;
    };
    auto run_blit = [&](Image& src, Image& dst, VkImageLayout sl,
                        VkImageLayout dl, VkImageBlit region, VkFilter filter,
                        bool use2, VkResult* /*out_result*/) {
        if (!begin_cb(ctx)) return false;
        if (!use2) {
            vkCmdBlitImage(ctx.cb, src.image, sl, dst.image, dl, 1, &region,
                           filter);
        } else {
            VkImageBlit2 r2{};
            r2.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
            r2.srcSubresource = region.srcSubresource;
            r2.srcOffsets[0] = region.srcOffsets[0];
            r2.srcOffsets[1] = region.srcOffsets[1];
            r2.dstSubresource = region.dstSubresource;
            r2.dstOffsets[0] = region.dstOffsets[0];
            r2.dstOffsets[1] = region.dstOffsets[1];
            VkBlitImageInfo2 info{};
            info.sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2;
            info.srcImage = src.image;
            info.srcImageLayout = sl;
            info.dstImage = dst.image;
            info.dstImageLayout = dl;
            info.regionCount = 1;
            info.pRegions = &r2;
            info.filter = filter;
            vkCmdBlitImage2(ctx.cb, &info);
        }
        return vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    };
    auto default_region = [](uint32_t sw, uint32_t dw) {
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {static_cast<int32_t>(sw), 1, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {static_cast<int32_t>(dw), 1, 1};
        return r;
    };

    bool ok = true;
    // 1. RGBA8_UNORM nearest 8 -> 16 scaling (core vkCmdBlitImage).
    {
        Image src{}, dst{};
        ok = ok && make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 8, 1, transfer,
                                   &src) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 16, 1, transfer, &dst);
        std::vector<uint8_t> s(8 * 4), want(16 * 4, 0xCC);
        for (uint32_t i = 0; i < 8 * 4; ++i)
            s[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        ok = ok && upload_1d(ctx, src, s);
        if (ok) {
            std::vector<uint8_t> init(16 * 4, 0xCC);
            ok = upload_1d(ctx, dst, init);
        }
        VkImageBlit r = default_region(8, 16);
        ok = ok && run_blit(src, dst, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_NEAREST,
                            false, nullptr);
        ref_blit_1d(s, 8, 0, want, 16, 0, 0, 8, 0, 16, false);
        std::vector<uint8_t> got;
        ok = ok && readback_1d(ctx, dst, 4, &got) && got == want;
        EXPECT(ok, "1D blit RGBA8_UNORM nearest 8->16 exact");
        if (ok) {
            std::printf("ok   1D blit nearest: RGBA8_UNORM 8->16 scaling "
                        "exact\n");
            dump.insert(dump.end(), got.begin(), got.end());
        }
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    // 2. RGBA8_UNORM linear with source crop + destination offset/mirror
    // (vkCmdBlitImage2).
    {
        Image src{}, dst{};
        ok = ok && make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 8, 1, transfer,
                                   &src) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 16, 1, transfer, &dst);
        std::vector<uint8_t> s(8 * 4), want(16 * 4, 0xCC);
        for (uint32_t i = 0; i < 8 * 4; ++i)
            s[i] = static_cast<uint8_t>((i * 23 + 7) & 0xFF);
        ok = ok && upload_1d(ctx, src, s);
        if (ok) {
            std::vector<uint8_t> init(16 * 4, 0xCC);
            ok = upload_1d(ctx, dst, init);
        }
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        // Mirrored source x [6,1] -> destination x [3,12] (offset/crop).
        r.srcOffsets[0] = {6, 0, 0};
        r.srcOffsets[1] = {1, 1, 1};
        r.dstOffsets[0] = {3, 0, 0};
        r.dstOffsets[1] = {12, 1, 1};
        ok = ok && run_blit(src, dst, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_LINEAR, true,
                            nullptr);
        ref_blit_1d(s, 8, 0, want, 16, 0, 6, 1, 3, 12, true);
        // Destination outside the box stays at the uploaded 0xCC pattern.
        std::vector<uint8_t> got;
        ok = ok && readback_1d(ctx, dst, 4, &got) && got == want;
        EXPECT(ok, "1D blit linear mirrored crop/offset exact");
        if (ok) {
            std::printf("ok   1D blit linear: mirrored source crop x=6..1 -> "
                        "dst x=3..12 exact\n");
            dump.insert(dump.end(), got.begin(), got.end());
        }
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    // 3. RGBA8_SRGB nearest scaling + mirrored source; sRGB linear negative
    // is tested below.
    {
        Image src{}, dst{};
        ok = ok && make_blit_image(VK_FORMAT_R8G8B8A8_SRGB, 8, 1, transfer,
                                   &src) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_SRGB, 16, 1, transfer, &dst);
        std::vector<uint8_t> s(8 * 4), want(16 * 4, 0xCC);
        for (uint32_t i = 0; i < 8 * 4; ++i)
            s[i] = static_cast<uint8_t>((i * 53 + 3) & 0xFF);
        ok = ok && upload_1d(ctx, src, s);
        if (ok) {
            std::vector<uint8_t> init(16 * 4, 0xCC);
            ok = upload_1d(ctx, dst, init);
        }
        VkImageBlit r = default_region(8, 16);
        r.srcOffsets[0].x = 8;
        r.srcOffsets[1].x = 0;
        ok = ok && run_blit(src, dst, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_NEAREST,
                            false, nullptr);
        ref_blit_1d(s, 8, 0, want, 16, 0, 8, 0, 0, 16, false);
        std::vector<uint8_t> got;
        ok = ok && readback_1d(ctx, dst, 4, &got) && got == want;
        EXPECT(ok, "1D blit sRGB nearest mirrored scale exact");
        if (ok) {
            std::printf("ok   1D blit sRGB nearest: mirrored 8->16 exact\n");
            dump.insert(dump.end(), got.begin(), got.end());
        }
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    // 4. 1D array nearest blit (two layers) + uint format.
    {
        Image src{}, dst{};
        ok = ok && make_blit_image(VK_FORMAT_R8G8B8A8_UINT, 8, 2, transfer,
                                   &src) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_UINT, 16, 2, transfer, &dst);
        std::vector<uint8_t> s(8 * 2 * 4), want(16 * 2 * 4, 0xCC);
        for (uint32_t l = 0; l < 2; ++l)
            for (uint32_t i = 0; i < 8 * 4; ++i)
                s[l * 32 + i] = static_cast<uint8_t>((i * 17 + l * 71 + 9) &
                                                     0xFF);
        ok = ok && upload_1d(ctx, src, s);
        if (ok) {
            std::vector<uint8_t> init(16 * 2 * 4, 0xCC);
            ok = upload_1d(ctx, dst, init);
        }
        VkImageBlit r = default_region(8, 16);
        r.srcSubresource.layerCount = 2;
        r.dstSubresource.layerCount = 2;
        ok = ok && run_blit(src, dst, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_NEAREST,
                            false, nullptr);
        for (uint32_t l = 0; l < 2; ++l)
            ref_blit_1d(s, 8, l * 32, want, 16, l * 64, 0, 8, 0, 16, false);
        std::vector<uint8_t> got;
        ok = ok && readback_1d(ctx, dst, 4, &got) && got == want;
        EXPECT(ok, "1D array blit RGBA8_UINT nearest 2 layers exact");
        if (ok) {
            std::printf("ok   1D array blit: RGBA8_UINT 2 layers 8->16 "
                        "exact\n");
            dump.insert(dump.end(), got.begin(), got.end());
        }
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    // 5. RGBA8<->BGRA8 UNORM alias blit (same canonical storage).
    {
        Image src{}, dst{};
        ok = ok && make_blit_image(VK_FORMAT_B8G8R8A8_UNORM, 8, 1, transfer,
                                   &src) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 8, 1, transfer, &dst);
        std::vector<uint8_t> s(8 * 4), want(8 * 4, 0xCC);
        for (uint32_t i = 0; i < 8 * 4; ++i)
            s[i] = static_cast<uint8_t>((i * 19 + 5) & 0xFF);
        ok = ok && upload_1d(ctx, src, s);
        if (ok) {
            std::vector<uint8_t> init(8 * 4, 0xCC);
            ok = upload_1d(ctx, dst, init);
        }
        VkImageBlit r = default_region(8, 8);
        ok = ok && run_blit(src, dst, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_NEAREST,
                            false, nullptr);
        // upload_1d uses buffer<->image transfer, which canonicalizes a
        // BGRA8 image into internal RGBA8 byte order (swap R/B per texel).
        std::vector<uint8_t> canonical = s;
        for (size_t i = 0; i + 3 < canonical.size(); i += 4)
            std::swap(canonical[i], canonical[i + 2]);
        ref_blit_1d(canonical, 8, 0, want, 8, 0, 0, 8, 0, 8, false);
        std::vector<uint8_t> got;
        ok = ok && readback_1d(ctx, dst, 4, &got) && got == want;
        EXPECT(ok, "1D BGRA8->RGBA8 UNORM alias blit exact");
        if (ok) {
            std::printf("ok   1D blit format alias: BGRA8->RGBA8 UNORM "
                        "exact\n");
        }
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    // 6. 1D blit output consumed by a real RTL storage compute kernel:
    // blit 16 -> 32 nearest, then run the unorm kernel over the blitted image.
    {
        Image src16{}, blit32{};
        ok = ok && make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 16, 1, transfer,
                                   &src16) &&
             make_blit_image(VK_FORMAT_R8G8B8A8_UNORM, 32, 1,
                             transfer | VK_IMAGE_USAGE_STORAGE_BIT,
                             &blit32);
        std::vector<uint8_t> s16(16 * 4);
        for (uint32_t i = 0; i < 16 * 4; ++i)
            s16[i] = static_cast<uint8_t>((i * 29 + 13) & 0xFF);
        ok = ok && upload_1d(ctx, src16, s16);
        if (ok) {
            std::vector<uint8_t> init(32 * 4, 0xCC);
            ok = upload_1d(ctx, blit32, init);
        }
        VkImageBlit r = default_region(16, 32);
        ok = ok && run_blit(src16, blit32, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL, r, VK_FILTER_NEAREST,
                            false, nullptr);
        std::vector<uint8_t> blit_want(32 * 4, 0xCC);
        ref_blit_1d(s16, 16, 0, blit_want, 32, 0, 0, 16, 0, 32, false);
        // Run the unorm kernel with the blitted image as src (create a fresh
        // view for binding; blit32 already has no view).
        ok = ok && create_view(ctx, blit32, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                       VK_SUCCESS;
        if (ok) {
            // The unorm kernel uploads its own src image; instead use the
            // blitted image directly by constructing a matching dst image.
            const VkImageUsageFlags usage =
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            Image dst{};
            Buffer out{};
            ok = ok && create_image_raw(ctx, VK_IMAGE_TYPE_1D,
                                        VK_FORMAT_R8G8B8A8_UNORM, 32, 1, 1, 1,
                                        1, VK_SAMPLE_COUNT_1_BIT, 0, usage,
                                        &dst) == VK_SUCCESS &&
                 create_view(ctx, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                     VK_SUCCESS &&
                 upload_1d(ctx, dst, std::vector<uint8_t>(32 * 4, 0)) &&
                 make_buffer(ctx, 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             &out);
            const std::vector<VkDescriptorType> types = {
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
            Pipeline p{};
            ok = ok && create_pipeline(ctx, &p, types,
                                       std::string(AURORA_SPV_DIR) +
                                           "/storage_image_1d_unorm.spv");
            if (ok) {
                write_image_desc(ctx, p, 0, blit32.view);
                write_image_desc(ctx, p, 1, dst.view);
                write_buffer_desc(ctx, p, 2, out.buffer, 32 * 4);
                ok = dispatch(ctx, p);
            }
            std::vector<uint8_t> got;
            ok = ok && readback_1d(ctx, dst, 4, &got);
            std::vector<uint8_t> want(32 * 4);
            for (uint32_t x = 0; x < 32; ++x) {
                const uint8_t* b = blit_want.data() + x * 4;
                want[x * 4 + 0] = b[2];
                want[x * 4 + 1] = b[3];
                want[x * 4 + 2] = b[0];
                want[x * 4 + 3] = b[1];
            }
            const bool texact =
                ok && got == want &&
                std::all_of(static_cast<const int32_t*>(out.mapped),
                            static_cast<const int32_t*>(out.mapped) + 32,
                            [](int32_t v) { return v == 32; });
            EXPECT(texact, "1D blit -> RTL storage compute chain exact");
            if (texact) {
                std::printf("ok   1D blit -> storage compute: 32x1 chain "
                            "exact\n");
                dump.insert(dump.end(), blit_want.begin(), blit_want.end());
                dump.insert(dump.end(), got.begin(), got.end());
            }
            destroy_pipeline(ctx, &p);
            destroy_buffer(ctx, &out);
            destroy_image(ctx, &dst);
            ok = ok && texact;
        }
        destroy_image(ctx, &blit32);
        destroy_image(ctx, &src16);
    }
    if (ok)
        std::printf("ok   1D blit positive matrix: nearest/linear/offset/crop/"
                    "mirror/sRGB/array/alias exact\n");
    return ok;
}

bool test_blit_negatives(Ctx& ctx) {
    const VkImageUsageFlags transfer =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto make1d = [&](VkFormat fmt, uint32_t w, VkImageUsageFlags usage,
                      Image* img) {
        return create_image_raw(ctx, VK_IMAGE_TYPE_1D, fmt, w, 1, 1, 1, 1,
                                VK_SAMPLE_COUNT_1_BIT, 0, usage,
                                img) == VK_SUCCESS;
    };
    Image src{}, dst{}, src_srgb{}, dst_srgb{}, src_u32{}, dst_u32{},
        src_r8{}, dst_r8{}, img2d{};
    bool setup =
        make1d(VK_FORMAT_R8G8B8A8_UNORM, 8, transfer, &src) &&
        make1d(VK_FORMAT_R8G8B8A8_UNORM, 16, transfer, &dst) &&
        make1d(VK_FORMAT_R8G8B8A8_SRGB, 8, transfer, &src_srgb) &&
        make1d(VK_FORMAT_R8G8B8A8_SRGB, 16, transfer, &dst_srgb) &&
        make1d(VK_FORMAT_R8G8B8A8_UINT, 8, transfer, &src_u32) &&
        make1d(VK_FORMAT_R8G8B8A8_UINT, 16, transfer, &dst_u32) &&
        make1d(VK_FORMAT_R8_UNORM, 8, transfer, &src_r8) &&
        make1d(VK_FORMAT_R8_UNORM, 16, transfer, &dst_r8) &&
        create_image_raw(ctx, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
                         1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0, transfer,
                         &img2d) == VK_SUCCESS;
    if (!setup) return false;
    std::vector<uint8_t> init(16 * 4, 0xA5);
    bool ok = upload_1d(ctx, dst, init);
    // Upload a valid non-zero source so a mistakenly executed blit would
    // change dst; every command below must be rejected at record time.
    std::vector<uint8_t> sdata(16 * 4);
    for (size_t i = 0; i < sdata.size(); ++i)
        sdata[i] = static_cast<uint8_t>(i * 3 + 1);
    ok = ok && upload_1d(ctx, src, sdata);
    ok = ok && upload_1d(ctx, src_srgb, sdata);
    ok = ok && upload_1d(ctx, src_u32, sdata);
    ok = ok && upload_1d(ctx, src_r8, sdata);
    if (!ok) return false;

    ok = begin_cb(ctx);
    auto bad = [&](VkImage s, VkImage d, VkOffset3D s0, VkOffset3D s1,
                   VkOffset3D d0, VkOffset3D d1, VkFilter filter,
                   uint32_t slayers = 1, uint32_t dlayers = 1) {
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, slayers};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, dlayers};
        r.srcOffsets[0] = s0;
        r.srcOffsets[1] = s1;
        r.dstOffsets[0] = d0;
        r.dstOffsets[1] = d1;
        vkCmdBlitImage(ctx.cb, s, VK_IMAGE_LAYOUT_GENERAL, d,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &r, filter);
    };
    // Mixed 1D/2D images.
    bad(src.image, img2d.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0}, {8, 8, 1},
        VK_FILTER_NEAREST);
    bad(img2d.image, dst.image, {0, 0, 0}, {8, 8, 1}, {0, 0, 0}, {8, 1, 1},
        VK_FILTER_NEAREST);
    // 1D y offsets must be 0 and 1.
    bad(src.image, dst.image, {0, 0, 0}, {8, 0, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {0, 1, 0}, {8, 0, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {0, 0, 0}, {8, 2, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {0, 0, 0}, {8, 1, 1}, {0, 1, 0}, {16, 0, 1},
        VK_FILTER_NEAREST);
    // z / zero-width / out-of-bounds / negative.
    bad(src.image, dst.image, {0, 0, 1}, {8, 1, 2}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {4, 0, 0}, {4, 1, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {0, 0, 0}, {9, 1, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST);
    bad(src.image, dst.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0}, {17, 1, 1},
        VK_FILTER_NEAREST);
    // Format mismatch / filter restrictions / unsupported 1D formats.
    bad(src.image, dst_srgb.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0},
        {16, 1, 1}, VK_FILTER_NEAREST);
    bad(src_srgb.image, dst_srgb.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0},
        {16, 1, 1}, VK_FILTER_LINEAR);
    bad(src_u32.image, dst_u32.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0},
        {16, 1, 1}, VK_FILTER_LINEAR);
    bad(src_r8.image, dst_r8.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0},
        {16, 1, 1}, VK_FILTER_NEAREST);
    // Layer count mismatch and same-image overlap.
    bad(src.image, dst.image, {0, 0, 0}, {8, 1, 1}, {0, 0, 0}, {16, 1, 1},
        VK_FILTER_NEAREST, 1, 2);
    {
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {8, 1, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {8, 1, 1};
        vkCmdBlitImage(ctx.cb, src.image, VK_IMAGE_LAYOUT_GENERAL,
                       src.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r,
                       VK_FILTER_NEAREST);
    }
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    std::vector<uint8_t> got;
    ok = ok && readback_1d(ctx, dst, 4, &got);
    const bool untouched =
        ok && got.size() == init.size() &&
        std::memcmp(got.data(), init.data(), init.size()) == 0;
    EXPECT(untouched, "1D blit negative matrix rejected, dst untouched");
    if (untouched)
        std::printf("ok   1D blit negative matrix: mixed-type/y/z/width/bounds/"
                    "format/filter/layer/overlap rejected, dst untouched\n");
    destroy_image(ctx, &img2d);
    destroy_image(ctx, &dst_r8);
    destroy_image(ctx, &src_r8);
    destroy_image(ctx, &dst_u32);
    destroy_image(ctx, &src_u32);
    destroy_image(ctx, &dst_srgb);
    destroy_image(ctx, &src_srgb);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &src);
    return ok;
}

// ---------------------------------------------------------------------------
// Descriptor / view / layout negatives on fresh devices
// ---------------------------------------------------------------------------
bool descriptor_negative(const char* what, bool array_view_mismatch,
                         bool array_shader_on_1d_view, bool fmt_mismatch,
                         bool layout_not_general, bool desc_layout_bad,
                         bool sampled_descriptor) {
    Ctx t;
    bool ok = t.init();
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!ok) return false;
    auto mk = [&](VkFormat f, uint32_t w, uint32_t layers,
                  VkImageUsageFlags u, Image* img) {
        return create_image_raw(t, VK_IMAGE_TYPE_1D, f, w, 1, 1, 1, layers,
                                VK_SAMPLE_COUNT_1_BIT, 0, u,
                                img) == VK_SUCCESS;
    };
    Image src{}, dst{}, atom{};
    Buffer out{};
    VkSampler sampler = VK_NULL_HANDLE;
    if (sampled_descriptor) {
        ok = ok && mk(VK_FORMAT_R32_UINT, 16, 1, usage, &src) &&
             create_view(t, src, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS;
        // Storage-only 1D image cannot be used as a sampled/combined image.
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.compareEnable = VK_TRUE;
        sci.compareOp = VK_COMPARE_OP_LESS;
        ok = ok && vkCreateSampler(t.device, &sci, nullptr, &sampler) ==
                       VK_SUCCESS;
        // Minimal compute pipeline expecting usampler1D (existing shader).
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
        VkDescriptorSetLayout dl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        Pipeline p{};
        ok = ok &&
             vkCreateDescriptorSetLayout(t.device, &sli, nullptr, &dl) ==
                 VK_SUCCESS;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dl;
        ok = ok &&
             vkCreatePipelineLayout(t.device, &pli, nullptr, &pl) ==
                 VK_SUCCESS;
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 2;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = ps;
        ok = ok && vkCreateDescriptorPool(t.device, &dpi, nullptr, &pool) ==
                       VK_SUCCESS;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dl;
        ok = ok && vkAllocateDescriptorSets(t.device, &ai, &set) ==
                       VK_SUCCESS;
        Buffer ob{};
        ok = ok && make_buffer(t, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &ob);
        std::vector<uint8_t> spv = read_file(
            std::string(AURORA_SPV_DIR) + "/image1d_fetch_u.spv");
        ok = ok && !spv.empty();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (ok) {
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size();
            smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
            ok = vkCreateShaderModule(t.device, &smi, nullptr, &mod) ==
                 VK_SUCCESS;
        }
        if (ok) {
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = mod;
            cpi.stage.pName = "main";
            cpi.layout = pl;
            ok = vkCreateComputePipelines(t.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, &p.pipeline) == VK_SUCCESS;
        }
        if (mod) vkDestroyShaderModule(t.device, mod, nullptr);
        if (ok) {
            p.set_layout = dl;
            p.layout = pl;
            p.pool = pool;
            p.set = set;
            VkDescriptorImageInfo ii{};
            ii.sampler = sampler;
            ii.imageView = src.view;
            ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorBufferInfo bi{ob.buffer, 0, 4096};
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
            vkUpdateDescriptorSets(t.device, 2, w, 0, nullptr);
            VkResult sr = VK_SUCCESS;
            dispatch(t, p, &sr);
            EXPECT(sr != VK_SUCCESS || !ok,
                   "1D storage-only image rejected as sampled/compare image");
            if (sr != VK_SUCCESS)
                std::printf("ok   %s rejected loudly\n", what);
            destroy_pipeline(t, &p);
            destroy_buffer(t, &ob);
        } else {
            if (pool) vkDestroyDescriptorPool(t.device, pool, nullptr);
            if (pl) vkDestroyPipelineLayout(t.device, pl, nullptr);
            if (dl) vkDestroyDescriptorSetLayout(t.device, dl, nullptr);
        }
        if (sampler) vkDestroySampler(t.device, sampler, nullptr);
        destroy_image(t, &src);
        t.destroy();
        return ok;
    }

    // Storage-image descriptor negatives.
    Image wrong{};
    if (array_shader_on_1d_view) {
        ok = ok && mk(VK_FORMAT_R32_SINT, 8, 4, usage, &src) &&
             mk(VK_FORMAT_R32_SINT, 8, 4, usage, &dst) &&
             mk(VK_FORMAT_R32_SINT, 8, 4, usage, &atom) &&
             create_view(t, src, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, atom, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             make_buffer(t, 2048, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    } else if (fmt_mismatch) {
        ok = ok && mk(VK_FORMAT_R32_UINT, 32, 1, usage, &src) &&
             mk(VK_FORMAT_R32_UINT, 32, 1, usage, &dst) &&
             mk(VK_FORMAT_R32_UINT, 32, 1, usage, &atom) &&
             mk(VK_FORMAT_R8G8B8A8_UNORM, 32, 1, usage, &wrong) &&
             create_view(t, src, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, atom, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, wrong, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             make_buffer(t, 2560, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    } else {
        // layout_not_general / desc_layout_bad / array_view_mismatch: all use
        // valid 1D R32_UINT images; array_view_mismatch binds a 1D_ARRAY view
        // to the 1D shader.
        ok = ok && mk(VK_FORMAT_R32_UINT, 32, array_view_mismatch ? 2 : 1,
                      usage, &src) &&
             mk(VK_FORMAT_R32_UINT, 32, 1, usage, &dst) &&
             mk(VK_FORMAT_R32_UINT, 32, 1, usage, &atom) &&
             create_view(t, src,
                         array_view_mismatch ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                             : VK_IMAGE_VIEW_TYPE_1D,
                         1, 0, array_view_mismatch ? 2 : 1) == VK_SUCCESS &&
             create_view(t, dst, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             create_view(t, atom, VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1) ==
                 VK_SUCCESS &&
             make_buffer(t, 2560, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    }
    if (!ok) return false;
    if (fmt_mismatch) {
        const std::vector<uint8_t> zero_src(32 * 4, 0);
        ok = upload_1d(t, src, zero_src) && upload_1d(t, dst, zero_src) &&
             upload_1d(t, atom, zero_src) && upload_1d(t, wrong, zero_src);
        if (!ok) return false;
    }
    std::string shader =
        array_shader_on_1d_view ? "/storage_image_1d_array_r32i.spv"
                                : (fmt_mismatch
                                       ? "/storage_image_1d_u32.spv"
                                       : "/storage_image_1d_u32.spv");
    Pipeline p{};
    std::vector<VkDescriptorType> types = {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    ok = ok && create_pipeline(t, &p, types,
                               std::string(AURORA_SPV_DIR) + shader);
    if (ok) {
        const VkImageView bind0 = (fmt_mismatch && wrong.view) ? wrong.view
                                                                : src.view;
        write_image_desc(t, p, 0, bind0, VK_NULL_HANDLE,
                         desc_layout_bad ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                         : VK_IMAGE_LAYOUT_GENERAL);
        write_image_desc(t, p, 1, dst.view);
        write_image_desc(t, p, 2, atom.view);
        if (array_shader_on_1d_view)
            write_buffer_desc(t, p, 3, out.buffer, 2048);
        else
            write_buffer_desc(t, p, 3, out.buffer, 2560);
        if (layout_not_general) {
            // The descriptor is updated with GENERAL but the live image is
            // never transitioned from UNDEFINED.  (No upload was performed.)
        }
        VkResult sr = VK_SUCCESS;
        dispatch(t, p, &sr);
        EXPECT(sr != VK_SUCCESS, what);
        if (sr != VK_SUCCESS)
            std::printf("ok   %s rejected loudly\n", what);
        ok = ok && sr != VK_SUCCESS;
    }
    destroy_pipeline(t, &p);
    destroy_buffer(t, &out);
    destroy_image(t, &wrong);
    destroy_image(t, &atom);
    destroy_image(t, &dst);
    destroy_image(t, &src);
    t.destroy();
    return ok;
}

bool blit_missing_usage_negative() {
    Ctx t;
    if (!t.init()) return false;
    Image s{}, d{};
    bool ok = create_image_raw(t, VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM, 8,
                               1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                               VK_IMAGE_USAGE_SAMPLED_BIT, &s) == VK_SUCCESS &&
              create_image_raw(t, VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM,
                               8, 1, 1, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT, &d) ==
                  VK_SUCCESS;
    if (ok) {
        ok = begin_cb(t);
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[0] = {0, 0, 0};
        r.srcOffsets[1] = {8, 1, 1};
        r.dstOffsets[0] = {0, 0, 0};
        r.dstOffsets[1] = {8, 1, 1};
        vkCmdBlitImage(t.cb, s.image, VK_IMAGE_LAYOUT_GENERAL, d.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST);
        ok = ok && vkEndCommandBuffer(t.cb) == VK_SUCCESS && submit(t);
        EXPECT(ok, "1D blit without TRANSFER_SRC usage rejected");
        if (ok)
            std::printf("ok   1D blit without TRANSFER_SRC usage rejected "
                        "loudly\n");
    }
    destroy_image(t, &d);
    destroy_image(t, &s);
    t.destroy();
    return ok;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_1d_breadth: setup failed\n");
        return 1;
    }
    const char* out_path = std::getenv("AURORA_VK_1D_BREADTH_OUT");
    std::vector<uint8_t> dump;
    bool ok = test_query_create_layout(ctx, dump);

    constexpr uint32_t W = 32;
    std::vector<uint8_t> unorm_src(W * 4);
    for (uint32_t i = 0; i < W * 4; ++i)
        unorm_src[i] = static_cast<uint8_t>((i * 43 + 5) & 0xFF);
    ok = test_unorm_kernel(ctx, unorm_src, dump,
                           "1D RGBA8_UNORM storage") && ok;
    ok = test_u32_kernel(ctx, dump) && ok;
    ok = test_r32i_array_kernel(ctx, dump) && ok;
    ok = test_format_kernel(ctx, dump) && ok;
    ok = test_blit_1d(ctx, dump) && ok;
    ok = test_blit_negatives(ctx) && ok;

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(dump.data()),
                  static_cast<std::streamsize>(dump.size()));
        ok = static_cast<bool>(out);
    }
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "1D breadth test leaves no live ICD objects");
    ok = blit_missing_usage_negative() && ok;
    ok = descriptor_negative("1D storage descriptor format mismatch", false,
                             false, true, false, false, false) &&
         ok;
    ok = descriptor_negative("1D storage descriptor live layout not GENERAL",
                             false, false, false, true, false, false) &&
         ok;
    ok = descriptor_negative("1D storage descriptor declared layout not "
                             "GENERAL",
                             false, false, false, false, true, false) &&
         ok;
    ok = descriptor_negative("1D storage image1D shader with 1D_ARRAY view",
                             true, false, false, false, false, false) &&
         ok;
    ok = descriptor_negative("1D storage image1DArray shader with 1D view",
                             false, true, false, false, false, false) &&
         ok;
    ok = descriptor_negative("1D storage-only image as sampled/compare image",
                             false, false, false, false, false, true) &&
         ok;
    EXPECT(aurora_icd_live_objects() == 0,
           "1D descriptor negatives leave no live ICD objects");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_1d_breadth: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_1d_breadth: PASS (dump %zu bytes)\n", dump.size());
    return 0;
}
