// Batch-14 K1 storage-image format/atomic/layout/alias matrix test.
//
// Exercises all supported storage formats (RGBA8_UNORM/UINT/SINT,
// R32_UINT/SINT/SFLOAT, RGBA16F/UINT/SINT), guarded out-of-range
// reads/writes/atomics, R32_UINT and R32_SINT integer image atomics, layout
// validation/transition rules and the bounded storage-vs-sampled alias rule on
// the host RefBackend and (through run_storage_matrix_rtl.py) the Verilator
// SimBackend.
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

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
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
        dci.pNext = &f2;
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

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
};

VkResult create_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                      VkImageUsageFlags usage, uint32_t mip_levels,
                      uint32_t layers, VkImageLayout initial_layout,
                      Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = mip_levels;
    ii.arrayLayers = layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = initial_layout;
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
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(ctx.device, &vi, nullptr, &out->view);
    out->bytes = req.size ? static_cast<VkDeviceSize>(w) * h *
                                (format == VK_FORMAT_R16G16B16A16_SFLOAT ||
                                         format == VK_FORMAT_R16G16B16A16_UINT ||
                                         format == VK_FORMAT_R16G16B16A16_SINT
                                     ? 8
                                     : 4)
                          : 0;
    return r;
}

VkResult create_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                      VkImageUsageFlags usage, uint32_t mips, Image* out) {
    return create_image(ctx, w, h, format, usage, mips, 1,
                        VK_IMAGE_LAYOUT_UNDEFINED, out);
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

void barrier(Ctx& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
             VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b);
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::string spv_path;
};

bool create_pipeline(Ctx& ctx, Pipeline* p, const std::string& spv_path,
                     const std::vector<VkDescriptorType>& types,
                     uint32_t storage_images) {
    p->spv_path = spv_path;
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = types[i];
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(binds.size());
    sli.pBindings = binds.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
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
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: pipeline %s rejected (%d)\n",
                     spv_path.c_str(), static_cast<int>(r));
        ++g_failures;
        return false;
    }
    std::vector<VkDescriptorPoolSize> sizes;
    for (VkDescriptorType t : types) {
        VkDescriptorPoolSize s{};
        s.type = t;
        s.descriptorCount = 20;
        bool found = false;
        for (auto& e : sizes)
            if (e.type == t) {
                e.descriptorCount += 20;
                found = true;
            }
        if (!found) sizes.push_back(s);
    }
    if (storage_images) {
        VkDescriptorPoolSize s{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 20};
        bool found = false;
        for (auto& e : sizes)
            if (e.type == s.type) {
                e.descriptorCount += 20;
                found = true;
            }
        if (!found) sizes.push_back(s);
    }
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = 4;
    pi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    pi.pPoolSizes = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));
    return true;
}

void destroy_pipeline(Ctx& ctx, Pipeline* p) {
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = Pipeline{};
    p->spv_path = "";
}

void write_image(Ctx& ctx, Pipeline& p, uint32_t binding, VkImageView view,
                 VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
    VkDescriptorImageInfo ii{};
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

void write_buffer(Ctx& ctx, Pipeline& p, uint32_t binding, VkBuffer buffer,
                  VkDeviceSize size) {
    VkDescriptorBufferInfo bi{buffer, 0, size};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 5;
constexpr uint32_t kLanes = 32;

uint32_t bits_of_float(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
float float_of_bits(uint32_t b) {
    float f = 0;
    std::memcpy(&f, &b, 4);
    return f;
}
uint32_t u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
uint32_t f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ff;
        return sign | (static_cast<uint32_t>(e + 127) << 23) |
               (mant << 13);
    }
    if (exp == 31) return sign | 0x7f800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}
uint16_t f32_to_f16_bits(uint32_t x) {
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu)
        return static_cast<uint16_t>(sign | 0x7c00u |
                                     (mant ? 0x200u : 0u));
    int e = static_cast<int>(exp) - 112;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int sh = 14 - e;
        uint32_t half = mant >> sh;
        const uint32_t rem = mant & ((1u << sh) - 1u);
        const uint32_t halfway = 1u << (sh - 1);
        if (rem > halfway || (rem == halfway && (half & 1u)))
            ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u)))
        ++half;
    return static_cast<uint16_t>(sign | half);
}

const char* format_name(int kind) {
    static const char* names[] = {
        "RGBA8_UNORM", "R32_SFLOAT", "R32_UINT", "R32_SINT", "RGBA16F",
        "RGBA8_UINT", "RGBA8_SINT", "RGBA16_UINT", "RGBA16_SINT",
        "ATOM_U32", "ATOM_S32",
    };
    return names[kind];
}

constexpr int kKinds = 11;
constexpr VkFormat kFormats[kKinds] = {
    VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R32_SFLOAT,
    VK_FORMAT_R32_UINT,
    VK_FORMAT_R32_SINT,
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R8G8B8A8_UINT,
    VK_FORMAT_R8G8B8A8_SINT,
    VK_FORMAT_R16G16B16A16_UINT,
    VK_FORMAT_R16G16B16A16_SINT,
    VK_FORMAT_R32_UINT,
    VK_FORMAT_R32_SINT,
};

uint32_t kind_bpp(int kind) {
    if (kind == 4 || kind == 7 || kind == 8) return 8;
    return 4;
}

VkImageUsageFlags storage_usage() {
    return VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
}

void expected_old(int kind, const uint8_t* texel, uint32_t out[4]) {
    const float inv255 = 1.0f;
    (void)inv255;
    switch (kind) {
        case 0: {
            for (int c = 0; c < 4; ++c) {
                const float f = static_cast<float>(texel[c]) *
                                float_of_bits(0x3B808081u);
                out[c] = bits_of_float(f);
            }
            break;
        }
        case 1: {
            out[0] = u32_le(texel);
            out[1] = 0;
            out[2] = 0;
            out[3] = 0x3F800000u;
            break;
        }
        case 2:
        case 3: {
            out[0] = u32_le(texel);
            out[1] = 0;
            out[2] = 0;
            out[3] = 1;
            break;
        }
        case 4: {
            const uint32_t w0 = u32_le(texel);
            const uint32_t w1 = u32_le(texel + 4);
            const uint16_t h[4] = {
                static_cast<uint16_t>(w0 & 0xffffu),
                static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 & 0xffffu),
                static_cast<uint16_t>(w1 >> 16),
            };
            for (int c = 0; c < 4; ++c) out[c] = f16_to_f32_bits(h[c]);
            break;
        }
        case 5: {
            for (int c = 0; c < 4; ++c) out[c] = texel[c];
            break;
        }
        case 6: {
            for (int c = 0; c < 4; ++c)
                out[c] = static_cast<uint32_t>(
                    static_cast<int32_t>(static_cast<int8_t>(texel[c])));
            break;
        }
        case 7:
        case 8: {
            const uint32_t w0 = u32_le(texel);
            const uint32_t w1 = u32_le(texel + 4);
            const uint16_t h[4] = {
                static_cast<uint16_t>(w0 & 0xffffu),
                static_cast<uint16_t>(w0 >> 16),
                static_cast<uint16_t>(w1 & 0xffffu),
                static_cast<uint16_t>(w1 >> 16),
            };
            for (int c = 0; c < 4; ++c) {
                out[c] = kind == 8
                             ? static_cast<uint32_t>(static_cast<int32_t>(
                                   static_cast<int16_t>(h[c])))
                             : h[c];
            }
            break;
        }
        default:
            for (int c = 0; c < 4; ++c) out[c] = 0;
            break;
    }
}

void expected_oob(int kind, uint32_t out[4]) {
    switch (kind) {
        case 0:
            out[0] = out[1] = out[2] = out[3] = 0;
            break;
        case 1:
            out[0] = 0;
            out[1] = 0;
            out[2] = 0;
            out[3] = 0x3F800000u;
            break;
        case 2:
        case 3:
            out[0] = 0;
            out[1] = 0;
            out[2] = 0;
            out[3] = 1;
            break;
        default:
            out[0] = out[1] = out[2] = out[3] = 0;
            break;
    }
}

void expected_new_bytes(int kind, uint32_t lane, uint8_t* texel) {
    if (kind == 0) {
        const uint32_t vals[4] = {lane & 3u, (lane >> 2u) & 3u, 2, 4};
        for (int c = 0; c < 4; ++c) {
            const float f = vals[c] * 0.25f;
            const float scaled = f * 255.0f + 0.5f;
            uint32_t v = static_cast<uint32_t>(scaled);
            if (v > 255) v = 255;
            texel[c] = static_cast<uint8_t>(v);
        }
    } else if (kind == 1) {
        const uint32_t w = bits_of_float(static_cast<float>(lane) * 0.5f -
                                         3.0f);
        std::memcpy(texel, &w, 4);
    } else if (kind == 2) {
        const uint32_t w = lane * 0x01010101u + 7u;
        std::memcpy(texel, &w, 4);
    } else if (kind == 3) {
        const int32_t w = -static_cast<int32_t>(lane) * 1000 - 7;
        std::memcpy(texel, &w, 4);
    } else if (kind == 4) {
        const uint16_t h[4] = {
            f32_to_f16_bits(bits_of_float(static_cast<float>(lane))),
            static_cast<uint16_t>(0x8000u),
            static_cast<uint16_t>(0x3800u),
            static_cast<uint16_t>(0x3400u),
        };
        const uint32_t w0 = h[0] | (static_cast<uint32_t>(h[1]) << 16);
        const uint32_t w1 = h[2] | (static_cast<uint32_t>(h[3]) << 16);
        std::memcpy(texel, &w0, 4);
        std::memcpy(texel + 4, &w1, 4);
    } else if (kind == 5) {
        texel[0] = static_cast<uint8_t>((lane + 1u) & 255u);
        texel[1] = static_cast<uint8_t>((lane * 3u + 7u) & 255u);
        texel[2] = 200;
        texel[3] = 255;
    } else if (kind == 6) {
        texel[0] = static_cast<uint8_t>(-static_cast<int32_t>(lane) - 1);
        texel[1] = 0x80;
        texel[2] = 0x7f;
        texel[3] = 0;
    } else if (kind == 7) {
        const uint16_t c[4] = {
            static_cast<uint16_t>((lane * 257u) & 0xffffu), 0x1234u, 0xffffu,
            static_cast<uint16_t>(lane * 100u)};
        const uint32_t w0 = c[0] | (static_cast<uint32_t>(c[1]) << 16);
        const uint32_t w1 = c[2] | (static_cast<uint32_t>(c[3]) << 16);
        std::memcpy(texel, &w0, 4);
        std::memcpy(texel + 4, &w1, 4);
    } else if (kind == 8) {
        const int16_t c[4] = {
            static_cast<int16_t>(-static_cast<int32_t>(lane) * 100 - 1),
            static_cast<int16_t>(-32768), static_cast<int16_t>(32767), 0};
        const uint32_t w0 = static_cast<uint16_t>(c[0]) |
                            (static_cast<uint32_t>(
                                 static_cast<uint16_t>(c[1]))
                             << 16);
        const uint32_t w1 = static_cast<uint16_t>(c[2]) |
                            (static_cast<uint32_t>(
                                 static_cast<uint16_t>(c[3]))
                             << 16);
        std::memcpy(texel, &w0, 4);
        std::memcpy(texel + 4, &w1, 4);
    }
}

bool test_positive(Ctx& ctx, std::vector<uint32_t>* dump_words,
                   std::vector<uint8_t>* dump_images) {
    const std::string dir = AURORA_SPV_DIR;
    Pipeline pa1, pa2, pa3, pb1, pb2;
    bool ok = true;
    ok = ok && create_pipeline(
                   ctx, &pa1, dir + "/storage_image_matrix_a1.spv",
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   3);
    ok = ok && create_pipeline(
                   ctx, &pa2, dir + "/storage_image_matrix_a2.spv",
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   1);
    ok = ok && create_pipeline(
                   ctx, &pa3, dir + "/storage_image_matrix_a3.spv",
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   1);
    ok = ok && create_pipeline(
                   ctx, &pb1, dir + "/storage_image_matrix_b1.spv",
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   4);
    ok = ok && create_pipeline(
                   ctx, &pb2, dir + "/storage_image_matrix_b2.spv",
                   {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                   2);
    if (!ok) return false;

    Image imgs[kKinds];
    std::vector<uint8_t> initial[kKinds];
    for (int k = 0; k < kKinds; ++k) {
        const VkResult r = create_image(ctx, kW, kH, kFormats[k],
                                        storage_usage(), 1, &imgs[k]);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: storage image %s create -> %d\n",
                         format_name(k), static_cast<int>(r));
            ++g_failures;
            return false;
        }
        const uint32_t bpp = kind_bpp(k);
        initial[k].resize(kW * kH * bpp);
        for (size_t i = 0; i < initial[k].size(); ++i)
            initial[k][i] =
                static_cast<uint8_t>((k * 53 + 17 + i * 37) & 0xff);
    }

    const uint32_t out_words[kKinds] = {402, 134, 134, 536, 642, 0, 0, 0, 0,
                                        0, 0};
    Buffer out[5];
    for (int i = 0; i < 5; ++i)
        ok = ok && make_buffer(ctx, out_words[i] * 4,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out[i]);
    Buffer upload{};
    const uint32_t total_image_bytes = 6 * kW * kH * 4 + 3 * kW * kH * 8 +
                                       2 * kW * kH * 4;
    ok = ok && make_buffer(ctx, total_image_bytes,
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upload);
    if (!ok) return false;
    size_t upload_off = 0;
    std::vector<size_t> image_upload_off(kKinds);
    for (int k = 0; k < kKinds; ++k) {
        image_upload_off[k] = upload_off;
        std::memcpy(static_cast<uint8_t*>(upload.mapped) + upload_off,
                    initial[k].data(), initial[k].size());
        upload_off += initial[k].size();
    }

    // Upload every image and transition to GENERAL.
    ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    ok = ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    for (int k = 0; k < kKinds; ++k)
        barrier(ctx, imgs[k].image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
    for (int k = 0; k < kKinds; ++k) {
        VkBufferImageCopy r{};
        r.bufferOffset = image_upload_off[k];
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kW, kH, 1};
        vkCmdCopyBufferToImage(ctx.cb, upload.buffer, imgs[k].image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    for (int k = 0; k < kKinds; ++k)
        barrier(ctx, imgs[k].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    if (!ok) {
        std::fprintf(stderr, "FAIL: storage matrix upload failed\n");
        ++g_failures;
        return false;
    }

    // Bind descriptors: A1 0..2, A2 3, A3 4, B1 5..8, B2 9..10.
    for (int k = 0; k < 3; ++k) write_image(ctx, pa1, k, imgs[k].view);
    write_buffer(ctx, pa1, 3, out[0].buffer, out[0].size);
    write_image(ctx, pa2, 0, imgs[3].view);
    write_buffer(ctx, pa2, 1, out[1].buffer, out[1].size);
    write_image(ctx, pa3, 0, imgs[4].view);
    write_buffer(ctx, pa3, 1, out[2].buffer, out[2].size);
    for (int k = 0; k < 4; ++k)
        write_image(ctx, pb1, k, imgs[5 + k].view);
    write_buffer(ctx, pb1, 4, out[3].buffer, out[3].size);
    write_image(ctx, pb2, 0, imgs[9].view);
    write_image(ctx, pb2, 1, imgs[10].view);
    write_buffer(ctx, pb2, 2, out[4].buffer, out[4].size);

    ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    ok = ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    Pipeline* pipes[5] = {&pa1, &pa2, &pa3, &pb1, &pb2};
    for (Pipeline* p : pipes) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          p->pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                p->layout, 0, 1, &p->set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
    }
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    if (!ok) {
        std::fprintf(stderr, "FAIL: storage matrix dispatch failed\n");
        ++g_failures;
        return false;
    }

    const uint32_t* a1 = static_cast<const uint32_t*>(out[0].mapped);
    const uint32_t* a2 = static_cast<const uint32_t*>(out[1].mapped);
    const uint32_t* a3 = static_cast<const uint32_t*>(out[2].mapped);
    const uint32_t* b1 = static_cast<const uint32_t*>(out[3].mapped);
    const uint32_t* b2 = static_cast<const uint32_t*>(out[4].mapped);

    // Validate recorded old texel words, out-of-range loads and imageSize.
    for (int k = 0; k < 9; ++k) {
        const uint32_t* old_base = nullptr;
        const uint32_t* oob_base = nullptr;
        int fmt_index = 0;
        if (k < 3) {
            old_base = a1;
            oob_base = a1 + 3 * 32 * 4 + 6;
            fmt_index = k;
        } else if (k == 3) {
            old_base = a2;
            oob_base = a2 + 32 * 4 + 2;
            fmt_index = 0;
        } else if (k == 4) {
            old_base = a3;
            oob_base = a3 + 32 * 4 + 2;
            fmt_index = 0;
        } else {
            old_base = b1;
            oob_base = b1 + 4 * 32 * 4 + 8;
            fmt_index = k - 5;
        }
        uint32_t oob_expect[4];
        expected_oob(k, oob_expect);
        for (int c = 0; c < 4; ++c)
            EXPECT(oob_base[fmt_index * 4 + c] == oob_expect[c],
                   (std::string(format_name(k)) + " oob load component " +
                    std::to_string(c))
                       .c_str());
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t x = lane & 7u;
            const uint32_t y = lane >> 3u;
            const uint8_t* texel = initial[k].data() +
                                   (y * kW + x) * kind_bpp(k);
            uint32_t expect[4];
            expected_old(k, texel, expect);
            for (int c = 0; c < 4; ++c) {
                const uint32_t got =
                    old_base[(fmt_index * kLanes + lane) * 4 + c];
                if (got != expect[c]) {
                    std::fprintf(stderr,
                                 "FAIL: %s lane %u old[%d] = %#x expect %#x\n",
                                 format_name(k), lane, c, got, expect[c]);
                    ++g_failures;
                }
            }
        }
    }
    const uint32_t size_expect_a1[6] = {kW, kH, kW, kH, kW, kH};
    for (int i = 0; i < 6; ++i)
        EXPECT(a1[3 * 32 * 4 + i] == size_expect_a1[i],
               "A1 imageSize words");
    EXPECT(a2[32 * 4] == kW && a2[32 * 4 + 1] == kH,
           "A2 imageSize words");
    EXPECT(a3[32 * 4] == kW && a3[32 * 4 + 1] == kH,
           "A3 imageSize words");
    EXPECT(b1[4 * 32 * 4] == kW && b1[4 * 32 * 4 + 1] == kH &&
               b1[4 * 32 * 4 + 2] == kW && b1[4 * 32 * 4 + 3] == kH,
           "B1 imageSize words");

    // Validate atomics and finals.
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        const uint32_t x = lane & 7u;
        const uint32_t y = lane >> 3u;
        const uint8_t* tu = initial[9].data() + (y * kW + x) * 4;
        uint32_t w = u32_le(tu);
        uint32_t olds[9];
        olds[0] = w; w = w + 0x01020304u;
        olds[1] = w; w = std::min(w, 0x7ffffff0u);
        olds[2] = w; w = std::max(w, 0x80000010u);
        olds[3] = w; w &= 0xf0f0f0f0u;
        olds[4] = w; w |= 0x0f0f0005u;
        olds[5] = w; w ^= 0xa5a5000fu;
        const uint32_t exu = 0xdeadbeefu ^ lane;
        olds[6] = w; w = exu;
        olds[7] = w; if (w == exu) w = 0x12345678u + lane;
        olds[8] = w; if (w == exu) w = 0xffffffffu;
        const uint32_t fin_u = w;
        for (int j = 0; j < 9; ++j) {
            if (b2[lane * 9u + j] != olds[j]) {
                std::fprintf(stderr,
                             "FAIL: atomU lane %u old[%d] = %#x expect %#x\n",
                             lane, j, b2[lane * 9u + j], olds[j]);
                ++g_failures;
            }
        }
        if (b2[32 * 9 + lane] != fin_u) {
            std::fprintf(stderr,
                         "FAIL: atomU lane %u final = %#x expect %#x\n",
                         lane, b2[32 * 9 + lane], fin_u);
            ++g_failures;
        }

        const uint8_t* ts = initial[10].data() + (y * kW + x) * 4;
        int32_t sw = static_cast<int32_t>(u32_le(ts));
        int32_t sold[9];
        sold[0] = sw;
        sw = static_cast<int32_t>(static_cast<uint32_t>(sw) + 1000u);
        sold[1] = sw; sw = std::min(sw, -5);
        sold[2] = sw; sw = std::max(sw, 500);
        sold[3] = sw;
        sw = static_cast<int32_t>(static_cast<uint32_t>(sw) & 0x0f0f0f0fu);
        sold[4] = sw;
        sw = static_cast<int32_t>(static_cast<uint32_t>(sw) | 0x10100001u);
        sold[5] = sw;
        sw = static_cast<int32_t>(static_cast<uint32_t>(sw) ^ 0x00ff0ff0u);
        const int32_t exs = 0x0badf00d ^ static_cast<int32_t>(lane);
        sold[6] = sw; sw = exs;
        sold[7] = sw; if (sw == exs) sw = 0x12345678 + static_cast<int32_t>(lane);
        sold[8] = sw; if (sw == exs) sw = -1;
        const int32_t fin_s = sw;
        for (int j = 0; j < 9; ++j) {
            const uint32_t got = b2[32 * 9 + 32 + lane * 9u + j];
            if (got != static_cast<uint32_t>(sold[j])) {
                std::fprintf(stderr,
                             "FAIL: atomS lane %u old[%d] = %#x expect %#x\n",
                             lane, j, got,
                             static_cast<uint32_t>(sold[j]));
                ++g_failures;
            }
        }
        const uint32_t got_s = b2[32 * 9 + 32 + 32 * 9 + lane];
        if (got_s != static_cast<uint32_t>(fin_s)) {
            std::fprintf(stderr,
                         "FAIL: atomS lane %u final = %#x expect %#x\n",
                         lane, got_s, static_cast<uint32_t>(fin_s));
            ++g_failures;
        }
    }
    const uint32_t oob_off = 2 * (32 * 9) + 2 * 32;
    EXPECT(b2[oob_off] == 0 && b2[oob_off + 1] == 0,
           "out-of-range image atomics return zero");

    // Read back all images in one command and verify every texel/row sentinel.
    Buffer readback{};
    ok = make_buffer(ctx, total_image_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &readback);
    if (!ok) return false;
    ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    ok = ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    for (int k = 0; k < kKinds; ++k)
        barrier(ctx, imgs[k].image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    for (int k = 0; k < kKinds; ++k) {
        VkBufferImageCopy r{};
        r.bufferOffset = image_upload_off[k];
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kW, kH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, imgs[k].image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &r);
    }
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    if (!ok) return false;
    const uint8_t* rb = static_cast<const uint8_t*>(readback.mapped);
    for (int k = 0; k < kKinds; ++k) {
        const uint32_t bpp = kind_bpp(k);
        const uint8_t* img = rb + image_upload_off[k];
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                const size_t off = (y * kW + x) * bpp;
                if (y == 4) {
                    const uint8_t* src = initial[k].data() + off;
                    if (std::memcmp(img + off, src, bpp) != 0) {
                        std::fprintf(stderr,
                                     "FAIL: %s sentinel row changed at (%u,%u)"
                                     "\n",
                                     format_name(k), x, y);
                        ++g_failures;
                    }
                    continue;
                }
                const uint32_t lane = y * kW + x;
                uint8_t expect[8] = {};
                if (k == 9 || k == 10) {
                    // Recompute the final atomic word written above.
                    uint32_t w = u32_le(initial[k].data() + off);
                    if (k == 9) {
                        w += 0x01020304u;
                        w = std::min(w, 0x7ffffff0u);
                        w = std::max(w, 0x80000010u);
                        w &= 0xf0f0f0f0u;
                        w |= 0x0f0f0005u;
                        w ^= 0xa5a5000fu;
                        const uint32_t exu = 0xdeadbeefu ^ lane;
                        w = exu;
                        if (w == exu) w = 0x12345678u + lane;
                        if (w == exu) w = 0xffffffffu;
                    } else {
                        int32_t sw = static_cast<int32_t>(w);
                        sw = static_cast<int32_t>(
                            static_cast<uint32_t>(sw) + 1000u);
                        sw = std::min(sw, -5);
                        sw = std::max(sw, 500);
                        sw = static_cast<int32_t>(
                            static_cast<uint32_t>(sw) & 0x0f0f0f0fu);
                        sw = static_cast<int32_t>(
                            static_cast<uint32_t>(sw) | 0x10100001u);
                        sw = static_cast<int32_t>(
                            static_cast<uint32_t>(sw) ^ 0x00ff0ff0u);
                        const int32_t exs =
                            0x0badf00d ^ static_cast<int32_t>(lane);
                        sw = exs;
                        if (sw == exs)
                            sw = 0x12345678 + static_cast<int32_t>(lane);
                        if (sw == exs) sw = -1;
                        w = static_cast<uint32_t>(sw);
                    }
                    std::memcpy(expect, &w, 4);
                } else {
                    expected_new_bytes(k, lane, expect);
                }
                if (std::memcmp(img + off, expect, bpp) != 0) {
                    std::fprintf(stderr,
                                 "FAIL: %s new texel (%u,%u) mismatch\n",
                                 format_name(k), x, y);
                    ++g_failures;
                }
            }
        }
    }

    if (dump_words) {
        for (int i = 0; i < 5; ++i) {
            const uint32_t* p = static_cast<const uint32_t*>(out[i].mapped);
            dump_words->insert(dump_words->end(), p, p + out_words[i]);
        }
    }
    if (dump_images) {
        dump_images->assign(rb, rb + total_image_bytes);
    }
    std::printf("storage matrix: 9 formats + signed/unsigned atomics + "
                "guards exact (%u lanes x %u images)\n",
                kLanes, kKinds);

    // Cleanup positive resources.
    for (int k = 0; k < kKinds; ++k) destroy_image(ctx, &imgs[k]);
    for (int i = 0; i < 5; ++i) destroy_buffer(ctx, &out[i]);
    destroy_buffer(ctx, &upload);
    destroy_buffer(ctx, &readback);
    destroy_pipeline(ctx, &pa1);
    destroy_pipeline(ctx, &pa2);
    destroy_pipeline(ctx, &pa3);
    destroy_pipeline(ctx, &pb1);
    destroy_pipeline(ctx, &pb2);
    return true;
}

void test_format_negatives(Ctx& ctx) {
    // RGBA8 UINT/SINT are dual-use: they keep their sampled integer-texture
    // features and now also advertise storage/transfer features, with no
    // colour-attachment/atomic claim.
    const VkFormat dual_fmts[] = {VK_FORMAT_R8G8B8A8_UINT,
                                  VK_FORMAT_R8G8B8A8_SINT};
    for (VkFormat f : dual_fmts) {
        const std::string nm = "format " + std::to_string(static_cast<int>(f));
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f, &fp);
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        EXPECT((fp.linearTilingFeatures & need) == need,
               (nm + " sampled+storage/transfer feature query").c_str());
        EXPECT((fp.linearTilingFeatures &
                (VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                 VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT)) == 0,
               (nm + " rejects linear/atomic feature query").c_str());
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0,
               (nm + " advertises mandatory colour-attachment features")
                   .c_str());
        Image img{};
        EXPECT(create_image(ctx, kW, kH, f, storage_usage(), 1, &img) ==
                   VK_SUCCESS,
               (nm + " storage usage accepted").c_str());
        destroy_image(ctx, &img);
        EXPECT(create_image(ctx, kW, kH, f,
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            1, &img) == VK_SUCCESS,
               (nm + " sampled usage accepted").c_str());
        destroy_image(ctx, &img);
        EXPECT(create_image(ctx, kW, kH, f,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_STORAGE_BIT,
                            1, &img) == VK_SUCCESS,
               (nm + " combined color attachment+storage usage accepted")
                   .c_str());
        destroy_image(ctx, &img);
    }
    const VkFormat fmts[] = {
        VK_FORMAT_R16G16B16A16_UINT,
        VK_FORMAT_R16G16B16A16_SINT,
    };
    for (VkFormat f : fmts) {
        const std::string nm = "format " + std::to_string(static_cast<int>(f));
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f, &fp);
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        EXPECT((fp.linearTilingFeatures & need) == need,
               (nm + " storage/transfer feature query").c_str());
        EXPECT((fp.linearTilingFeatures &
                (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) ==
                   (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
               (nm + " advertises mandatory sampled/color features").c_str());
        EXPECT(((fp.linearTilingFeatures &
                 VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0) == false,
               (nm + " has no atomic feature").c_str());
        Image bad{};
        EXPECT(create_image(ctx, kW, kH, f,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_SAMPLED_BIT,
                            1, &bad) == VK_SUCCESS,
               (nm + " combined sampled+storage usage accepted").c_str());
        destroy_image(ctx, &bad);
        EXPECT(create_image(ctx, kW, kH, f,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            1, &bad) == VK_SUCCESS,
               (nm + " transfer-only usage accepted").c_str());
        destroy_image(ctx, &bad);
        EXPECT(create_image(ctx, kW, kH, f, storage_usage(), 2, &bad) !=
                   VK_SUCCESS,
               (nm + " mipmapped rejected").c_str());
        destroy_image(ctx, &bad);
        EXPECT(create_image(ctx, kW, kH, f,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_STORAGE_BIT,
                            1, &bad) == VK_SUCCESS,
               (nm + " combined color attachment+storage usage accepted")
                   .c_str());
        destroy_image(ctx, &bad);
        EXPECT(create_image(ctx, kW, kH, f, storage_usage(), 1, 2,
                            VK_IMAGE_LAYOUT_UNDEFINED, &bad) != VK_SUCCESS,
               (nm + " array layers rejected").c_str());
        destroy_image(ctx, &bad);
        EXPECT(create_image(ctx, kW, kH, f, storage_usage(), 1, 1,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            &bad) == VK_SUCCESS,
               (nm + " initial SHADER_READ_ONLY accepted for sampled/storage "
               "format").c_str());
        destroy_image(ctx, &bad);
    }
    // R32_SINT and R32_SFLOAT atomic feature queries must be true.
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R32_SINT, &fp);
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0,
           "R32_SINT atomic feature advertised");
    vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R32_SFLOAT, &fp);
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0 &&
               (fp.bufferFeatures &
                VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT) != 0,
           "R32_SFLOAT image/texel atomic feature advertised");

    // Barrier layout transition to an unsupported layout is rejected and
    // leaves the tracked live layout GENERAL so a subsequent storage dispatch
    // still succeeds.
    {
        Image img{};
        Pipeline p{};
        Buffer ob{};
        bool setup =
            create_pipeline(ctx, &p,
                            std::string(AURORA_SPV_DIR) +
                                "/storage_image_matrix_a2.spv",
                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            1) &&
            create_image(ctx, kW, kH, VK_FORMAT_R32_SINT, storage_usage(), 1,
                         1, VK_IMAGE_LAYOUT_GENERAL, &img) == VK_SUCCESS &&
            make_buffer(ctx, 134 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &ob);
        EXPECT(setup, "storage layout-negative resources");
        if (setup) {
            write_image(ctx, p, 0, img.view);
            write_buffer(ctx, p, 1, ob.buffer, ob.size);
            vkResetCommandBuffer(ctx.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(ctx.cb, &bi);
            barrier(ctx, img.image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 0);
            barrier(ctx, img.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, 0, 0);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              p.pipeline);
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    p.layout, 0, 1, &p.set, 0, nullptr);
            vkCmdDispatch(ctx.cb, 1, 1, 1);
            vkEndCommandBuffer(ctx.cb);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            EXPECT(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                       VK_SUCCESS,
                   "mandatory sampled/storage format SHADER_READ_ONLY barrier "
                   "accepted and round-trips to GENERAL");
        }
        destroy_buffer(ctx, &ob);
        destroy_image(ctx, &img);
        destroy_pipeline(ctx, &p);
    }
}

void test_alias_and_layout_negatives() {
    Ctx neg;
    if (!neg.init()) {
        neg.destroy();
        return;
    }
    const std::string dir = AURORA_SPV_DIR;
    // Wrong descriptor layout (update must reject, dispatch must fail).
    {
        Pipeline p{};
        Image img{};
        if (create_pipeline(neg, &p, dir + "/storage_image_matrix_a2.spv",
                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            1) &&
            create_image(neg, kW, kH, VK_FORMAT_R32_SINT, storage_usage(), 1,
                         &img) == VK_SUCCESS) {
            Buffer ob{};
            make_buffer(neg, 134 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &ob);
            write_image(neg, p, 0, img.view,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            write_buffer(neg, p, 1, ob.buffer, ob.size);
            vkResetCommandBuffer(neg.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(neg.cb, &bi);
            vkCmdBindPipeline(neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              p.pipeline);
            vkCmdBindDescriptorSets(neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    p.layout, 0, 1, &p.set, 0, nullptr);
            vkCmdDispatch(neg.cb, 1, 1, 1);
            vkEndCommandBuffer(neg.cb);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &neg.cb;
            const bool rejected =
                vkQueueSubmit(neg.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS;
            EXPECT(rejected,
                   "storage image non-GENERAL descriptor layout rejected");
            if (rejected)
                std::printf("storage image non-GENERAL descriptor layout "
                            "rejected\n");
            destroy_buffer(neg, &ob);
        }
        destroy_image(neg, &img);
        destroy_pipeline(neg, &p);
    }
    // Positive layout + format mismatch: bind R32_SINT image to R32_UINT
    // pipeline (A1's binding 2) and attach output buffer.
    {
        Pipeline p{};
        Image imgs[3]{};
        Buffer ob{};
        if (create_pipeline(
                neg, &p, dir + "/storage_image_matrix_a1.spv",
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                3)) {
            make_buffer(neg, 402 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &ob);
            create_image(neg, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                         storage_usage(), 1, &imgs[0]);
            create_image(neg, kW, kH, VK_FORMAT_R32_SFLOAT, storage_usage(),
                         1, &imgs[1]);
            create_image(neg, kW, kH, VK_FORMAT_R32_SINT, storage_usage(),
                         1, &imgs[2]);
            for (int k = 0; k < 3; ++k)
                write_image(neg, p, k, imgs[k].view);
            write_buffer(neg, p, 3, ob.buffer, ob.size);
            vkResetCommandBuffer(neg.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(neg.cb, &bi);
            for (int k = 0; k < 3; ++k)
                barrier(neg, imgs[k].image, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL, 0,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              p.pipeline);
            vkCmdBindDescriptorSets(neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    p.layout, 0, 1, &p.set, 0, nullptr);
            vkCmdDispatch(neg.cb, 1, 1, 1);
            vkEndCommandBuffer(neg.cb);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &neg.cb;
            const bool rejected =
                vkQueueSubmit(neg.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS;
            EXPECT(rejected,
                   "storage image shader/bound format mismatch rejected");
            if (rejected)
                std::printf("storage image shader/bound format mismatch "
                            "rejected\n");
            destroy_buffer(neg, &ob);
        }
        for (int k = 0; k < 3; ++k) destroy_image(neg, &imgs[k]);
        destroy_pipeline(neg, &p);
    }
    // Aliasing: same RGBA8 image bound as storage and combined sampled image.
    {
        Pipeline p{};
        Image img{};
        Buffer ob{};
        VkSampler sampler = VK_NULL_HANDLE;
        if (create_pipeline(
                neg, &p, dir + "/storage_alias.spv",
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                1)) {
            VkImageUsageFlags usage = storage_usage() |
                                      VK_IMAGE_USAGE_SAMPLED_BIT;
            if (create_image(neg, kW, kH, VK_FORMAT_R8G8B8A8_UNORM, usage,
                             1, &img) == VK_SUCCESS) {
                make_buffer(neg, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ob);
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = VK_FILTER_NEAREST;
                si.minFilter = VK_FILTER_NEAREST;
                si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.maxLod = 0.0f;
                vkCreateSampler(neg.device, &si, nullptr, &sampler);
                // Transition image to GENERAL (layout is no-op for validation).
                if (img.image) {
                    VkDescriptorImageInfo ii{};
                    ii.imageView = img.view;
                    ii.sampler = sampler;
                    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    VkDescriptorImageInfo sii = ii;
                    sii.sampler = VK_NULL_HANDLE;
                    VkWriteDescriptorSet w[2]{};
                    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w[0].dstSet = p.set;
                    w[0].dstBinding = 0;
                    w[0].descriptorCount = 1;
                    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    w[0].pImageInfo = &sii;
                    w[1] = w[0];
                    w[1].dstBinding = 1;
                    w[1].descriptorType =
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    w[1].pImageInfo = &ii;
                    vkUpdateDescriptorSets(neg.device, 2, w, 0, nullptr);
                    write_buffer(neg, p, 2, ob.buffer, ob.size);
                    vkResetCommandBuffer(neg.cb, 0);
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    vkBeginCommandBuffer(neg.cb, &bi);
                    barrier(neg, img.image, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL, 0,
                            VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT);
                    vkCmdBindPipeline(neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      p.pipeline);
                    vkCmdBindDescriptorSets(
                        neg.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0,
                        1, &p.set, 0, nullptr);
                    vkCmdDispatch(neg.cb, 1, 1, 1);
                    vkEndCommandBuffer(neg.cb);
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &neg.cb;
                    const bool rejected =
                        vkQueueSubmit(neg.queue, 1, &si, VK_NULL_HANDLE) !=
                        VK_SUCCESS;
                    EXPECT(rejected, "storage/sampled image alias rejected");
                    if (rejected)
                        std::printf("storage/sampled image alias rejected\n");
                }
                if (sampler)
                    vkDestroySampler(neg.device, sampler, nullptr);
                destroy_buffer(neg, &ob);
            }
        }
        destroy_image(neg, &img);
        destroy_pipeline(neg, &p);
    }
    neg.destroy();
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_storage_matrix: setup failed\n");
        return 1;
    }
    std::vector<uint32_t> dump_words;
    std::vector<uint8_t> dump_images;
    const bool ok = test_positive(ctx, &dump_words, &dump_images);
    test_format_negatives(ctx);
    ctx.destroy();
    test_alias_and_layout_negatives();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (const char* path = std::getenv("AURORA_STORAGE_MATRIX_DUMP")) {
        std::ofstream f(path, std::ios::binary);
        if (f) {
            f.write(reinterpret_cast<const char*>(dump_words.data()),
                    static_cast<std::streamsize>(dump_words.size() * 4));
            f.write(reinterpret_cast<const char*>(dump_images.data()),
                    static_cast<std::streamsize>(dump_images.size()));
        }
    }
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_storage_matrix: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_storage_matrix: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
