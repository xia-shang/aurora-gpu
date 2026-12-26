// Vulkan 1.1 maintenance1/2/3 feature-slice tests for the Aurora ICD.
//
// Exercises the spec behavior beyond the original bounded core-API subset:
//   * maintenance1: 3D <-> 2D-array vkCmdCopyImage compatibility, TrimCommandPool
//     and the negative/zero viewport-height contracts already covered by
//     test_core11_api.
//   * maintenance2: VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT 2D/2D_ARRAY views
//     of 3D images (sampling, framebuffer rendering/clears), block-texel views
//     of compressed images (storage compute and compressed colour attachments),
//     VkImageViewUsageCreateInfo interaction, and input-attachment aspect
//     selection for colour and depth/stencil render passes.
//   * maintenance3: descriptor-set layout support for sampler/input-attachment
//     arrays and the maxPerSetDescriptors / maxMemoryAllocationSize limits.
//
// The same binary runs on the host RefBackend and the RTL SimBackend; the dumps
// under AURORA_VK_MAINT123_OUT are byte-compared by run_maintenance123_rtl.py.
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

std::string g_outdir;

void write_dump(const char* name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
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
    VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &m));
    return m;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};

    void init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "one physical device");
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        const char* exts[] = {
            "VK_KHR_maintenance1", "VK_KHR_maintenance2",
            "VK_KHR_maintenance3",
        };
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.largePoints = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 3;
        dci.ppEnabledExtensionNames = exts;
        dci.pEnabledFeatures = &feat;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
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
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));
    }

    void destroy() {
        if (device) {
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }

    void transition(VkImage image, VkImageAspectFlags aspect,
                    VkImageLayout old_layout, VkImageLayout new_layout,
                    uint32_t layers = 1) {
        begin();
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                          VK_ACCESS_MEMORY_WRITE_BIT |
                          VK_ACCESS_SHADER_READ_BIT |
                          VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {aspect, 0, 1, 0, layers};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
        submit();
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
        VK_CHECK(vkResetFences(device, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    uint32_t mem_type(VkMemoryPropertyFlags flags, uint32_t bits = ~0u) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((bits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        std::fprintf(stderr, "no memory type for flags 0x%x bits 0x%x\n",
                     static_cast<unsigned>(flags), bits);
        std::exit(1);
    }

    Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                       bool host_visible = true) {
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
        ai.memoryTypeIndex = mem_type(
            host_visible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                         : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            req.memoryTypeBits);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &b.memory));
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        return b;
    }

    void destroy_buffer(Buffer& b) {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }

    void write_buffer(const Buffer& b, const void* data, size_t bytes) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(p, data, std::min<size_t>(bytes, b.size));
        vkUnmapMemory(device, b.memory);
    }

    std::vector<uint8_t> read_buffer(const Buffer& b, size_t bytes) {
        std::vector<uint8_t> out(bytes);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(out.data(), p, std::min<size_t>(bytes, out.size()));
        vkUnmapMemory(device, b.memory);
        return out;
    }

    Image make_image(VkImageType type, VkFormat format, VkExtent3D extent,
                     uint32_t mips, uint32_t layers, VkImageUsageFlags usage,
                     VkImageCreateFlags flags,
                     const std::vector<VkFormat>& fmt_list = {},
                     VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED,
                     VkResult* result_out = nullptr) {
        Image img;
        img.format = format;
        VkImageFormatListCreateInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        fl.viewFormatCount = static_cast<uint32_t>(fmt_list.size());
        fl.pViewFormats = fmt_list.empty() ? nullptr : fmt_list.data();
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = fmt_list.empty() ? nullptr : &fl;
        ii.flags = flags;
        ii.imageType = type;
        ii.format = format;
        ii.extent = extent;
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = initial;
        VkResult r = vkCreateImage(device, &ii, nullptr, &img.image);
        if (result_out) *result_out = r;
        if (r != VK_SUCCESS) {
            img.image = VK_NULL_HANDLE;
            return img;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, img.image, &req);
        img.size = req.size;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mem_type(0, req.memoryTypeBits);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &img.memory));
        VK_CHECK(vkBindImageMemory(device, img.image, img.memory, 0));
        return img;
    }

    void destroy_image(Image& img) {
        if (img.image) vkDestroyImage(device, img.image, nullptr);
        if (img.memory) vkFreeMemory(device, img.memory, nullptr);
        img = Image{};
    }

    std::vector<uint8_t> map_image(const Image& img, size_t bytes) {
        std::vector<uint8_t> out(bytes);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, img.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(out.data(), p, std::min<size_t>(bytes, img.size));
        vkUnmapMemory(device, img.memory);
        return out;
    }

    void fill_image(const Image& img, const std::vector<uint8_t>& bytes) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, img.memory, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(p, bytes.data(),
                    std::min<size_t>(bytes.size(), img.size));
        vkUnmapMemory(device, img.memory);
    }

    VkImageView make_view(VkImage image, VkImageViewType type, VkFormat fmt,
                          VkImageAspectFlags aspect, uint32_t base_mip,
                          uint32_t levels, uint32_t base_layer,
                          uint32_t layers,
                          const VkImageViewUsageCreateInfo* usage = nullptr,
                          VkResult* result_out = nullptr) {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = usage;
        vi.image = image;
        vi.viewType = type;
        vi.format = fmt;
        vi.subresourceRange = {aspect, base_mip, levels, base_layer, layers};
        VkImageView view = VK_NULL_HANDLE;
        VkResult r = vkCreateImageView(device, &vi, nullptr, &view);
        if (result_out) *result_out = r;
        return view;
    }

    VkPipelineLayout make_layout(const std::vector<VkDescriptorSetLayout>& dsls = {}) {
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = static_cast<uint32_t>(dsls.size());
        pli.pSetLayouts = dsls.empty() ? nullptr : dsls.data();
        VkPipelineLayout l = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &l));
        return l;
    }
};

struct Vertex {
    float pos[4];
    float color[4];
};

VkDescriptorSetLayout make_dsl(Ctx& c,
                               const std::vector<VkDescriptorSetLayoutBinding>& bs) {
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bs.size());
    ci.pBindings = bs.data();
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(c.device, &ci, nullptr, &l));
    return l;
}

VkDescriptorSetLayoutBinding binding(uint32_t b, VkDescriptorType t,
                                     uint32_t count,
                                     VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding x{};
    x.binding = b;
    x.descriptorType = t;
    x.descriptorCount = count;
    x.stageFlags = stages;
    return x;
}

    VkSampler make_sampler(Ctx& c, bool integer_border = false) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.borderColor = integer_border
                         ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK
                         : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler s = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(c.device, &si, nullptr, &s));
    return s;
}

VkPipeline make_compute(Ctx& c, VkPipelineLayout layout, const char* spv) {
    VkShaderModule m = make_module(c.device, spv);
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                      nullptr, &p));
    vkDestroyShaderModule(c.device, m, nullptr);
    return p;
}

// ---------------------------------------------------------------------------
// maintenance1: 3D <-> 2D-array image copies and TrimCommandPool
// ---------------------------------------------------------------------------
void test_maintenance1(Ctx& c) {
    // TrimCommandPool on a pool whose spare capacity can be released.
    {
        std::vector<VkCommandBuffer> tmp(16);
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = c.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 16;
        VK_CHECK(vkAllocateCommandBuffers(c.device, &ai, tmp.data()));
        vkFreeCommandBuffers(c.device, c.pool, 16, tmp.data());
        vkTrimCommandPool(c.device, c.pool, 0);
        vkTrimCommandPoolKHR(c.device, c.pool, 0);
        // Existing live command buffer remains usable after trimming.
        c.begin();
        c.submit();
    }

    const uint32_t W = 8, H = 4, D = 3;
    const size_t kW = W, kH = H, kD = D;
    std::vector<uint8_t> src3d(kW * kH * kD * 4);
    for (size_t z = 0; z < kD; ++z)
        for (size_t y = 0; y < kH; ++y)
            for (size_t x = 0; x < kW; ++x) {
                uint8_t* p = src3d.data() + ((z * kH + y) * kW + x) * 4;
                p[0] = static_cast<uint8_t>(0x10 + z * 0x40);
                p[1] = static_cast<uint8_t>(0x20 + x * 0x10);
                p[2] = static_cast<uint8_t>(0x30 + y * 0x20);
                p[3] = static_cast<uint8_t>(0xF0 ^ (z * 0x11));
            }
    Image img3d = c.make_image(
        VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, D}, 1, 1,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT,
        0);
    c.fill_image(img3d, src3d);

    std::vector<uint8_t> base_arr(kW * kH * kD * 4);
    for (size_t z = 0; z < kD; ++z)
        for (size_t y = 0; y < kH; ++y)
            for (size_t x = 0; x < kW; ++x) {
                uint8_t* p = base_arr.data() + ((z * kH + y) * kW + x) * 4;
                p[0] = 0xA0; p[1] = 0xB0; p[2] = 0xC0; p[3] = 0xD0;
            }
    Image img2d = c.make_image(
        VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, D,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0);
    c.fill_image(img2d, base_arr);

    // Full 3D -> 2D by slices.
    {
        c.begin();
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffset = {0, 0, 0};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, D};
        r.dstOffset = {0, 0, 0};
        r.extent = {W, H, D};
        vkCmdCopyImage(c.cb, img3d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img2d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        c.submit();
        std::vector<uint8_t> got = c.map_image(img2d, base_arr.size());
        write_dump("maint_copy_3d_to_2d.bin", got);
        EXPECT(got == src3d, "3D slices copy to 2D array layers");
    }

    // 2D -> 3D by layers into a fresh 3D image with a subset layer range.
    {
        Image out3d = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, D}, 1, 1,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            0);
        std::vector<uint8_t> zero(kW * kH * kD * 4, 0);
        // Copy source layers 1..2 into 3D slices 0..1 with a sub-region.
        c.begin();
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2};
        r.srcOffset = {1, 1, 0};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstOffset = {2, 0, 1};
        r.extent = {4, 2, 2};
        vkCmdCopyImage(c.cb, img2d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out3d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        c.submit();
        std::vector<uint8_t> got = c.map_image(out3d, zero.size());
        bool ok = true;
        for (size_t z = 0; z < kD; ++z)
            for (size_t y = 0; y < kH; ++y)
                for (size_t x = 0; x < kW; ++x) {
                    bool in_region = (z >= 1 && z < 3) && (y < 2) &&
                                     (x >= 2 && x < 6);
                    uint8_t* gp = got.data() + ((z * kH + y) * kW + x) * 4;
                    if (!in_region) {
                        if (gp[0] || gp[1] || gp[2] || gp[3]) ok = false;
                    } else {
                        // source layer = src base 1 + (z - 1), source y =
                        // srcOffset.y 1 + y, source x = srcOffset.x 1 +
                        // (x - dstOffset.x 2).
                        uint8_t* sp =
                            src3d.data() +
                            (((1 + (z - 1)) * kH + (1 + y)) * kW +
                             (1 + (x - 2))) *
                                4;
                        if (std::memcmp(gp, sp, 4) != 0) ok = false;
                    }
                }
        write_dump("maint_copy_2d_to_3d.bin", got);
        EXPECT(ok, "2D array layers copy to 3D slices with region mapping");
        c.destroy_image(out3d);
    }

    // Negative: wrong extent.depth/layerCount relation and 3D base layer.
    {
        Image probe = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 2,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            0);
        std::vector<uint8_t> before(kW * kH * 2 * 4, 0x5A);
        c.fill_image(probe, before);
        c.begin();
        VkImageCopy bad{};
        bad.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bad.srcOffset = {0, 0, 0};
        bad.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
        bad.dstOffset = {0, 0, 0};
        bad.extent = {W, H, 1};  // depth 1 != dst layerCount 2
        vkCmdCopyImage(c.cb, img3d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, probe.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bad);
        c.submit();
        EXPECT(c.map_image(probe, before.size()) == before,
               "3D->2D copy rejects extent.depth != layerCount");

        // 2D -> 3D: destination is 3D, so layerCount must be 1 and
        // extent.depth must equal the source 2D layerCount.
        c.begin();
        bad.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bad.srcOffset = {0, 0, 0};
        bad.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
        bad.dstOffset = {0, 0, 0};
        bad.extent = {W, H, 1};
        vkCmdCopyImage(c.cb, img2d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img3d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bad);
        c.submit();
        EXPECT(c.map_image(img3d, src3d.size()) == src3d,
               "2D->3D copy rejects destination layerCount != 1");

        // 3D source: baseArrayLayer must be 0 and layerCount must be 1.
        c.begin();
        bad.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
        bad.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bad.extent = {W, H, 1};
        vkCmdCopyImage(c.cb, img3d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img2d.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bad);
        c.submit();
        EXPECT(c.map_image(img2d, base_arr.size()) == src3d,
               "3D source copy rejects baseArrayLayer != 0");
        c.destroy_image(probe);
    }
    std::printf("maintenance1 copy/trim contract PASS\n");
    c.destroy_image(img2d);
    c.destroy_image(img3d);
}

// ---------------------------------------------------------------------------
// maintenance2: 2D/2D_ARRAY views of 3D images
// ---------------------------------------------------------------------------
void test_maintenance2_3d_views(Ctx& c) {
    // Negative creation gating: 2D_ARRAY_COMPATIBLE requires 3D images.
    {
        VkResult r = VK_SUCCESS;
        Image bad = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY_COMPATIBLE rejects 2D image type");
        if (bad.image) c.destroy_image(bad);
    }

    // 3D image with 2D_ARRAY_COMPATIBLE: views, validation and mips.
    Image img = c.make_image(
        VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 4}, 2, 1,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, {},
        VK_IMAGE_LAYOUT_UNDEFINED);
    {
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D_ARRAY view of 3D image accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        // levelCount must be 1 for a 2D/2D_ARRAY view of a 3D image.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 2, 0, 4, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY view of 3D image rejects levelCount > 1");
        EXPECT(v == VK_NULL_HANDLE, "rejected view leaves null");

        // Layer range beyond mip depth is rejected.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 1, 3, 2, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY view rejects layers beyond mip depth");
        EXPECT(v == VK_NULL_HANDLE, "rejected layer view leaves null");

        // Mip level 1 has depth 2; base layer 1 + count 1 is valid, base 2 is
        // rejected.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        1, 1, 1, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "2D_ARRAY view at mip 1 uses the mip depth (2 slices)");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        1, 1, 2, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY view at mip 1 rejects base layer beyond mip depth");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        // A normal 3D view remains valid.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_3D,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "3D view with 2D_ARRAY_COMPATIBLE accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);
    }

    // A 3D image without the flag rejects 2D and 2D_ARRAY views.
    {
        Image plain3d = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 2}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0);
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            plain3d.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D view of plain 3D image rejected");
        EXPECT(v == VK_NULL_HANDLE, "rejected plain view leaves null");
        r = VK_SUCCESS;
        v = c.make_view(plain3d.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 1, 0, 2, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY view of plain 3D image rejected");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        c.destroy_image(plain3d);
    }

    // Upload 4 distinct slices; sample slice 2 through a 2D view using the
    // existing 2D sampling shader.
    {
        std::vector<uint8_t> bytes(8 * 8 * 4 * 4);
        for (size_t z = 0; z < 4; ++z)
            for (size_t i = 0; i < 8 * 8; ++i) {
                uint8_t* p = bytes.data() + (z * 64 + i) * 4;
                p[0] = static_cast<uint8_t>(0x20 + z * 0x30);
                p[1] = static_cast<uint8_t>(0x10 + z * 0x20);
                p[2] = static_cast<uint8_t>(0x40 + z * 0x10);
                p[3] = 0xFF;
            }
        c.fill_image(img, bytes);
        c.transition(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkResult vr = VK_SUCCESS;
        VkImageView view2d = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1, nullptr, &vr);
        EXPECT(vr == VK_SUCCESS, "2D slice view created");
        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT),
                         binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT)});
        VkPipelineLayout pl = c.make_layout({dsl});
        VkPipeline pipe = make_compute(c, pl, "format_list_sample.spv");
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 1;
        pci.poolSizeCount = 2;
        pci.pPoolSizes = ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(c.device, &pci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
        VkSampler samp = make_sampler(c);
        Buffer out = c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorImageInfo ii{};
        ii.sampler = samp;
        ii.imageView = view2d;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorBufferInfo bi{out.buffer, 0, out.size};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType =
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &ii;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.read_buffer(out, 64 * 16);
        write_dump("maint3d_2d_sample.bin", got);
        bool ok = true;
        for (size_t i = 0; i < 64; ++i) {
            const float* f = reinterpret_cast<const float*>(got.data()) + i * 4;
            auto near = [](float a, float b) {
                return std::fabs(a - b) <= 1.0f / 255.0f + 1e-4f;
            };
            if (!near(f[0], (0x20 + 2 * 0x30) / 255.0f) ||
                !near(f[1], (0x10 + 2 * 0x20) / 255.0f) ||
                !near(f[2], (0x40 + 2 * 0x10) / 255.0f) ||
                !near(f[3], 1.0f))
                ok = false;
        }
        EXPECT(ok, "2D view of 3D image samples the selected z slice");
        c.destroy_buffer(out);
        vkDestroySampler(c.device, samp, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, view2d, nullptr);
    }

    // Sample two z slices through a 2D_ARRAY view using integer texelFetch.
    {
        Image uimg = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UINT, {8, 8, 4}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
        std::vector<uint8_t> ub(8 * 8 * 4 * 4);
        for (size_t z = 0; z < 4; ++z)
            for (size_t y = 0; y < 8; ++y)
                for (size_t x = 0; x < 8; ++x) {
                    uint8_t* p = ub.data() + ((z * 8 + y) * 8 + x) * 4;
                    p[0] = static_cast<uint8_t>(0x10 * z + x);
                    p[1] = static_cast<uint8_t>(0x20 + y);
                    p[2] = static_cast<uint8_t>(0x30 + z);
                    p[3] = 0xEE;
                }
        c.fill_image(uimg, ub);
        c.transition(uimg.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkResult vr = VK_SUCCESS;
        VkImageView arr_view = c.make_view(
            uimg.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2, nullptr, &vr);
        EXPECT(vr == VK_SUCCESS, "2D_ARRAY slice-range view created");
        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  1, VK_SHADER_STAGE_COMPUTE_BIT),
                         binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT)});
        VkPipelineLayout pl = c.make_layout({dsl});
        VkPipeline pipe = make_compute(c, pl, "array_fetch.spv");
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 1;
        pci.poolSizeCount = 2;
        pci.pPoolSizes = ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(c.device, &pci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
        VkSampler ismp = make_sampler(c, true);
        Buffer out = c.make_buffer(32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorImageInfo ii{};
        ii.imageView = arr_view;
        ii.sampler = ismp;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorBufferInfo bi{out.buffer, 0, out.size};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &ii;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.read_buffer(out, 32 * 16);
        write_dump("maint3d_array_fetch.bin", got);
        const uint32_t* words = reinterpret_cast<const uint32_t*>(got.data());
        bool ok = true;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t x = i & 7u, y = (i >> 3) & 3u, layer = i & 1u;
            uint32_t z = 1 + layer;
            uint32_t exp[4] = {0x10u * z + x, 0x20u + y, 0x30u + z, 0xEEu};
            for (int k = 0; k < 4; ++k)
                if (words[i * 4 + k] != exp[k]) ok = false;
        }
        EXPECT(ok, "2D_ARRAY view of 3D image fetches selected slice layers");
        c.destroy_buffer(out);
        vkDestroySampler(c.device, ismp, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, arr_view, nullptr);
        c.destroy_image(uimg);
    }

    // Render into a 2D_ARRAY view of a 3D image: only the view's base slice
    // is cleared/drawn; other slices stay untouched.
    {
        Image target = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 3}, 1, 1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
        std::vector<uint8_t> zero(8 * 8 * 3 * 4, 0);
        c.fill_image(target, zero);
        VkImageView view = c.make_view(
            target.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2,
            nullptr, nullptr);
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference ref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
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
        VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 8;
        fbi.height = 8;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));

        VkShaderModule vs = make_module(c.device, "provoking.vert.spv");
        VkShaderModule fs = make_module(c.device, "provoking.frag.spv");
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1] = st[0];
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        VkVertexInputBindingDescription bd{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription at[2] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}};
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bd;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = at;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 8, 8, 0, 1};
        VkRect2D sc{{0, 0}, {8, 8}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &pl));
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = pl;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &pipe));
        Vertex verts[3] = {
            {{-1.0f, -1.0f, 0.0f, 1.0f}, {1, 0, 0, 1}},
            {{0.875f, -1.0f, 0.0f, 1.0f}, {1, 0, 0, 1}},
            {{-1.0f, 0.875f, 0.0f, 1.0f}, {1, 0, 0, 1}},
        };
        Buffer vb = c.make_buffer(sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        c.write_buffer(vb, verts, sizeof verts);
        c.begin();
        VkClearValue clear{};
        clear.color.float32[0] = 0.0f;
        clear.color.float32[1] = 0.0f;
        clear.color.float32[2] = 1.0f;
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {8, 8}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> got = c.map_image(target, zero.size());
        write_dump("maint3d_render_2d_array.bin", got);
        auto px = [&](size_t z, size_t x, size_t y, int k) {
            return got[((z * 8 + y) * 8 + x) * 4 + k];
        };
        bool other_slices_zero = true;
        for (size_t z = 0; z < 3; ++z) {
            if (z == 1) continue;
            for (size_t i = 0; i < 8 * 8 * 4; ++i)
                if (got[(z * 64) * 4 + i] != 0) other_slices_zero = false;
        }
        EXPECT(other_slices_zero,
               "render to 2D_ARRAY view of 3D image leaves other slices intact");
        EXPECT(px(1, 1, 1, 0) == 255 && px(1, 1, 1, 1) == 0 &&
                   px(1, 1, 1, 2) == 0 && px(1, 1, 1, 3) == 255,
               "2D_ARRAY view of 3D image draws red triangle into base slice");
        EXPECT(px(1, 6, 1, 0) == 0 && px(1, 6, 1, 1) == 0 &&
                   px(1, 6, 1, 2) == 255 && px(1, 6, 1, 3) == 255,
               "2D_ARRAY view of 3D image clears untouched pixels in slice");
        c.destroy_buffer(vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(target);
    }
    std::printf("maintenance2 3d-view contract PASS\n");
    c.destroy_image(img);
}

// ---------------------------------------------------------------------------
// maintenance2: block-texel-compatible compressed images and uncompressed views
// ---------------------------------------------------------------------------
void test_maintenance2_block_texel(Ctx& c) {
    // Negative creation rules.
    {
        VkResult r = VK_SUCCESS;
        Image bad = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {}, VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "BLOCK_TEXEL_VIEW_COMPATIBLE rejects uncompressed image format");
        if (bad.image) c.destroy_image(bad);

        r = VK_SUCCESS;
        bad = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "BLOCK_TEXEL_VIEW_COMPATIBLE requires MUTABLE_FORMAT");
        if (bad.image) c.destroy_image(bad);

        const VkImageCreateFlags ok_flags =
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        r = VK_SUCCESS;
        bad = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            ok_flags, {VK_FORMAT_R8G8B8A8_UNORM}, VK_IMAGE_LAYOUT_UNDEFINED,
            &r);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "format list rejects size-mismatched block-texel view format");
        if (bad.image) c.destroy_image(bad);
    }

    Image comp = c.make_image(
        VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {8, 8, 1}, 1, 1,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
    EXPECT(comp.image != VK_NULL_HANDLE && comp.size == 32,
           "BC1 8x8 block-texel image has four 8-byte blocks");
    {
        // Uncompressed view validation: 8-byte view formats accepted; wrong
        // size, layerCount>1 and levelCount>1 rejected.
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            comp.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "4-byte view format rejected for 8-byte BC1 blocks");
        EXPECT(v == VK_NULL_HANDLE, "rejected block view leaves null");

        VkImageViewUsageCreateInfo use{};
        use.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        use.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        r = VK_SUCCESS;
        v = c.make_view(comp.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R16G16B16A16_UINT,
                        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, &use, &r);
        EXPECT(r == VK_SUCCESS,
               "R16G16B16A16_UINT view of BC1 image accepted with usage subset");
        if (v) vkDestroyImageView(c.device, v, nullptr);
    }

    // Storage access through the uncompressed block view: imageSize is the
    // 2x2 block grid and each load/store accesses whole blocks.
    {
        VkImageViewUsageCreateInfo use{};
        use.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        use.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageView view = c.make_view(
            comp.image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R16G16B16A16_UINT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
            1, &use, nullptr);
        std::vector<uint8_t> seed(32);
        const uint16_t block_words[4][4] = {
            {0x1111, 0x2222, 0x3333, 0x4444},
            {0x5555, 0x6666, 0x7777, 0x8888},
            {0x9999, 0xaaaa, 0xbbbb, 0xcccc},
            {0xdddd, 0xeeee, 0x1212, 0x3434}};
        for (int b = 0; b < 4; ++b)
            std::memcpy(seed.data() + b * 8, block_words[b], 8);
        c.fill_image(comp, seed);
        c.transition(comp.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT),
                         binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT)});
        VkPipelineLayout pl = c.make_layout({dsl});
        VkPipeline pipe = make_compute(c, pl, "maint_block_texel.spv");
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 1;
        pci.poolSizeCount = 2;
        pci.pPoolSizes = ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(c.device, &pci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
        Buffer out = c.make_buffer(128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorImageInfo ii{};
        ii.imageView = view;
        ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorBufferInfo bi{out.buffer, 0, out.size};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[0].pImageInfo = &ii;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1,
                                &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.read_buffer(out, 128);
        write_dump("maint_block_storage_out.bin", got);
        std::vector<uint8_t> img_after = c.map_image(comp, 32);
        write_dump("maint_block_storage_img.bin", img_after);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(got.data());
        bool ok = true;
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t x = i & 1u, y = (i >> 1) & 1u;
            uint32_t b = y * 2 + x;
            if (w[i * 8 + 0] != 2 || w[i * 8 + 1] != 2) ok = false;
            for (int k = 0; k < 4; ++k)
                if (w[i * 8 + 4 + k] != block_words[b][k]) ok = false;
        }
        EXPECT(ok, "block-texel storage imageSize and loads expose raw blocks");
        bool ok_after = true;
        for (int b = 0; b < 4; ++b) {
            uint16_t v[4] = {static_cast<uint16_t>(0x1000u + b),
                             static_cast<uint16_t>(0x2000u + b),
                             static_cast<uint16_t>(0x3000u + b),
                             static_cast<uint16_t>(0x4000u + b)};
            if (std::memcmp(img_after.data() + b * 8, v, 8) != 0)
                ok_after = false;
        }
        EXPECT(ok_after,
               "block-texel storage stores modify exact compressed blocks");
        c.destroy_buffer(out);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
    }

    // Render a RGBA16_UNORM colour target backed by the BC1 blocks: the 2x2
    // uncompressed view writes one 8-byte block per target pixel.
    {
        VkImageViewUsageCreateInfo use{};
        use.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        use.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkResult r = VK_SUCCESS;
        VkImageView view = c.make_view(
            comp.image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
            1, &use, &r);
        EXPECT(r == VK_SUCCESS,
               "R16G16B16A16_UNORM block-texel colour view created");

        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R16G16B16A16_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkAttachmentReference ref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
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
        VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 2;
        fbi.height = 2;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));

        // Clear-only pass writes the known RGBA16 pattern into all blocks.
        const uint16_t cr = static_cast<uint16_t>(
            std::lround(0.5 * 65535.0));
        const uint16_t cg = static_cast<uint16_t>(
            std::lround(0.25 * 65535.0));
        const uint16_t cbv = static_cast<uint16_t>(
            std::lround(0.75 * 65535.0));
        c.begin();
        VkClearValue cv{};
        cv.color.float32[0] = 0.5f;
        cv.color.float32[1] = 0.25f;
        cv.color.float32[2] = 0.75f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {2, 2}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &cv;
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> cleared = c.map_image(comp, 32);
        write_dump("maint_block_attach_clear.bin", cleared);
        uint16_t expect[4] = {cr, cg, cbv, 65535};
        bool clear_ok = true;
        for (int b = 0; b < 4; ++b)
            if (std::memcmp(cleared.data() + b * 8, expect, 8) != 0)
                clear_ok = false;
        EXPECT(clear_ok,
               "block-texel colour attachment clear writes RGBA16 blocks");

        // Fullscreen draw overwrites every block with opaque red via the RTL
        // or host graphics path.
        VkShaderModule vs = make_module(c.device, "provoking.vert.spv");
        VkShaderModule fs = make_module(c.device, "provoking.frag.spv");
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1] = st[0];
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        VkVertexInputBindingDescription bd{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription at[2] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}};
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bd;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = at;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 2, 2, 0, 1};
        VkRect2D sc{{0, 0}, {2, 2}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &pl));
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = pl;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &pipe));
        Vertex verts[6] = {
            {{-1, -1, 0, 1}, {1, 0, 0, 1}}, {{1, -1, 0, 1}, {1, 0, 0, 1}},
            {{-1, 1, 0, 1}, {1, 0, 0, 1}},  {{-1, 1, 0, 1}, {1, 0, 0, 1}},
            {{1, -1, 0, 1}, {1, 0, 0, 1}},  {{1, 1, 0, 1}, {1, 0, 0, 1}},
        };
        Buffer vb = c.make_buffer(sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        c.write_buffer(vb, verts, sizeof verts);
        c.begin();
        VkClearValue clear2{};
        clear2.color.float32[0] = 0;
        clear2.color.float32[1] = 0;
        clear2.color.float32[2] = 1;
        clear2.color.float32[3] = 1;
        rbi.pClearValues = &clear2;
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> drawn = c.map_image(comp, 32);
        write_dump("maint_block_attach_draw.bin", drawn);
        uint16_t red[4] = {0xFFFF, 0, 0, 0xFFFF};
        bool draw_ok = true;
        for (int b = 0; b < 4; ++b)
            if (std::memcmp(drawn.data() + b * 8, red, 8) != 0)
                draw_ok = false;
        EXPECT(draw_ok,
               "block-texel colour attachment draw writes RGBA16 blocks");
        c.destroy_buffer(vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
    }
    std::printf("maintenance2 block-texel contract PASS\n");
    c.destroy_image(comp);
}

// ---------------------------------------------------------------------------
// maintenance2: input-attachment aspect references and depth/stencil aspects
// ---------------------------------------------------------------------------
VkResult make_aspect_rp(Ctx& c, VkFormat depth_format, VkImageAspectFlags mask,
                        bool with_depth_input) {
    VkAttachmentDescription atts[2]{};
    atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts[1] = atts[0];
    atts[1].format = depth_format;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_input{
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkSubpassDescription subs[2]{};
    subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[0].colorAttachmentCount = 1;
    subs[0].pColorAttachments = &color_ref;
    subs[0].pDepthStencilAttachment = &depth_ref;
    subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subs[1].colorAttachmentCount = 1;
    subs[1].pColorAttachments = &color_ref;
    if (with_depth_input) {
        subs[1].inputAttachmentCount = 1;
        subs[1].pInputAttachments = &depth_input;
    }
    VkSubpassDependency dep{};
    dep.srcSubpass = 0;
    dep.dstSubpass = 1;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    VkInputAttachmentAspectReference ref{1, 0, mask};
    VkRenderPassInputAttachmentAspectCreateInfo ia{};
    ia.sType =
        VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO;
    ia.aspectReferenceCount = with_depth_input ? 1u : 0u;
    ia.pAspectReferences = with_depth_input ? &ref : nullptr;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pNext = with_depth_input ? &ia : nullptr;
    rpi.attachmentCount = 2;
    rpi.pAttachments = atts;
    rpi.subpassCount = 2;
    rpi.pSubpasses = subs;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkResult r = vkCreateRenderPass(c.device, &rpi, nullptr, &rp);
    if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    return r;
}

void test_maintenance2_input_aspect(Ctx& c) {
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT, true),
                  VK_SUCCESS, "depth-only aspect reference on D24S8 accepted");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_IMAGE_ASPECT_STENCIL_BIT, true),
                  VK_SUCCESS, "stencil aspect reference on D24S8 accepted");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT,
                                 true),
                  VK_SUCCESS, "combined aspect reference on D24S8 accepted");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D24_UNORM_S8_UINT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, true),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "colour aspect reference on depth attachment rejected");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D24_UNORM_S8_UINT, 0, true),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "zero aspect reference on depth attachment rejected");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D32_SFLOAT,
                                 VK_IMAGE_ASPECT_DEPTH_BIT, true),
                  VK_SUCCESS, "depth aspect reference on D32 accepted");
    EXPECT_RESULT(make_aspect_rp(c, VK_FORMAT_D32_SFLOAT,
                                 VK_IMAGE_ASPECT_STENCIL_BIT, true),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "stencil aspect reference on D32 rejected");

    // A depth view with DEPTH aspect is accepted by descriptor writes for
    // INPUT_ATTACHMENT (the TEX read path still rejects depth/stencil reads
    // loudly at draw time, but validation and view/binding creation work).
    {
        Image dimg = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_D24_UNORM_S8_UINT, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
            0);
        VkResult vr = VK_SUCCESS;
        VkImageView dview = c.make_view(
            dimg.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D24_UNORM_S8_UINT,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1, nullptr, &vr);
        EXPECT(vr == VK_SUCCESS, "depth aspect image view created");
        VkImageView sview = c.make_view(
            dimg.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D24_UNORM_S8_UINT,
            VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1, nullptr, &vr);
        EXPECT(vr == VK_SUCCESS, "stencil aspect image view created");
        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2,
                                  VK_SHADER_STAGE_FRAGMENT_BIT)});
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2};
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 1;
        pci.poolSizeCount = 1;
        pci.pPoolSizes = &ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(c.device, &pci, nullptr, &dp));
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
        VkDescriptorImageInfo infos[2]{};
        infos[0].imageView = dview;
        infos[0].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        infos[1].imageView = sview;
        infos[1].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 0;
        w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        w.pImageInfo = infos;
        vkUpdateDescriptorSets(c.device, 1, &w, 0, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, dview, nullptr);
        vkDestroyImageView(c.device, sview, nullptr);
        c.destroy_image(dimg);
    }
    std::printf("maintenance2 input-aspect contract PASS\n");
}

// ---------------------------------------------------------------------------
// maintenance3: descriptor set layout support and property limits
// ---------------------------------------------------------------------------
void test_maintenance3(Ctx& c) {
    // Property aliases and limits.
    {
        VkPhysicalDeviceMaintenance3PropertiesKHR khr{};
        khr.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &khr;
        vkGetPhysicalDeviceProperties2(c.phys, &p2);
        EXPECT(khr.maxPerSetDescriptors >= 1024u &&
                   khr.maxMemoryAllocationSize >= (1ull << 30),
               "Maintenance3 KHR properties meet spec minimums");
    }
    // Sampler and input-attachment descriptor arrays are supported through
    // vkCreateDescriptorSetLayout and vkGetDescriptorSetLayoutSupport.
    {
        VkDescriptorSetLayoutBinding bs[2] = {
            binding(0, VK_DESCRIPTOR_TYPE_SAMPLER, 4,
                    VK_SHADER_STAGE_FRAGMENT_BIT),
            binding(1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2,
                    VK_SHADER_STAGE_FRAGMENT_BIT)};
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 2;
        ci.pBindings = bs;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE,
               "sampler/input-attachment array layout reported supported");
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(c.device, &ci, nullptr,
                                                  &dsl),
                      VK_SUCCESS,
                      "sampler/input-attachment array layout created");
        if (dsl) vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
    }
    // More than maxPerSetDescriptors (1024) is rejected by both query and
    // creation; exactly 1024 descriptors is supported.
    {
        std::vector<VkDescriptorSetLayoutBinding> bs(33);
        for (uint32_t i = 0; i < bs.size(); ++i)
            bs[i] = binding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32,
                            VK_SHADER_STAGE_COMPUTE_BIT);
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        ci.bindingCount = 32;
        ci.pBindings = bs.data();
        sup.supported = VK_FALSE;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE, "1024-descriptor layout supported");
        ci.bindingCount = 33;
        sup.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "1056-descriptor layout reported unsupported");
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(c.device, &ci, nullptr,
                                                  &dsl),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "over-maxPerSetDescriptors layout creation rejected");
        // Bad description structures leave supported false.
        VkDescriptorSetLayoutSupport bad{};
        bad.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        bad.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(c.device, &ci, &bad);
        EXPECT(bad.supported == VK_FALSE,
               "bad support sType rejected with supported=false");
    }
    // maxMemoryAllocationSize: an allocation above the reported 1 GiB limit
    // is rejected as out of device memory, and the 256 MiB UMA heap stays the
    // practical allocation bound.
    {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = (1ull << 30) + 4096;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "allocation above maxMemoryAllocationSize rejected");
        EXPECT(mem == VK_NULL_HANDLE, "rejected allocation leaves null");
        ai.allocationSize = 1ull << 29;
        EXPECT_RESULT(vkAllocateMemory(c.device, &ai, nullptr, &mem),
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "allocation above the flat UMA heap rejected");
    }
    std::printf("maintenance3 contract PASS\n");
}

}  // namespace

int main() {
    if (const char* out = std::getenv("AURORA_VK_MAINT123_OUT")) g_outdir = out;
    Ctx c;
    c.init();
    test_maintenance1(c);
    test_maintenance2_3d_views(c);
    test_maintenance2_block_texel(c);
    test_maintenance2_input_aspect(c);
    test_maintenance3(c);
    c.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (g_failures) {
        std::fprintf(stderr, "test_maintenance123: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_maintenance123: PASS\n");
    return 0;
}
