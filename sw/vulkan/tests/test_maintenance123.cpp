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

    void init(bool expect_empty = true,
              bool enable_image_2d_view = true,
              bool image_2d_view_feature = true,
              bool sampler_2d_view_feature = true) {
        if (expect_empty)
            EXPECT(aurora_icd_live_objects() == 0,
                   "ICD starts with live objects");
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
        std::vector<const char*> exts = {
            "VK_KHR_maintenance1", "VK_KHR_maintenance2",
            "VK_KHR_maintenance3", "VK_EXT_mutable_descriptor_type",
            "VK_EXT_load_store_op_none",
            "VK_EXT_subpass_merge_feedback",
            "VK_EXT_separate_stencil_usage",
        };
        if (enable_image_2d_view)
            exts.push_back("VK_EXT_image_2d_view_of_3d");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.largePoints = VK_TRUE;
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mdt{};
        mdt.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mdt.mutableDescriptorType = VK_TRUE;
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT view2d{};
        view2d.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        view2d.image2DViewOf3D =
            image_2d_view_feature ? VK_TRUE : VK_FALSE;
        view2d.sampler2DViewOf3D =
            sampler_2d_view_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf{};
        smf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        smf.subpassMergeFeedback = VK_TRUE;
        mdt.pNext = &view2d;
        view2d.pNext = &smf;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &mdt;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.data();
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

    // VK_REMAINING_MIP_LEVELS / VK_REMAINING_ARRAY_LAYERS are normalized on
    // image views, including the 2D_ARRAY view layer range of a 3D image.
    {
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1,
            VK_REMAINING_ARRAY_LAYERS, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "3D image 2D_ARRAY view accepts VK_REMAINING_ARRAY_LAYERS");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        // At mip 1 the 3D depth is 2; base layer 1 remaining is one layer.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                        1, 1, 1, VK_REMAINING_ARRAY_LAYERS, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "3D image 2D view accepts remaining single slice at mip 1");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        // A 2D view may only expose one slice, even with the remaining macro.
        r = VK_SUCCESS;
        v = c.make_view(img.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                        VK_REMAINING_ARRAY_LAYERS, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "3D image 2D view rejects remaining layerCount > 1");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        Image arr2d = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 1}, 2, 4,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0);
        r = VK_SUCCESS;
        v = c.make_view(arr2d.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_ASPECT_COLOR_BIT, 0,
                        VK_REMAINING_MIP_LEVELS, 1,
                        VK_REMAINING_ARRAY_LAYERS, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "2D_ARRAY view accepts remaining mip and layer macros");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        c.destroy_image(arr2d);

        // 2D_ARRAY_COMPATIBLE is only valid on 3D images.
        Image bad1d = c.make_image(
            VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM, {8, 1, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "2D_ARRAY_COMPATIBLE rejects 1D image type");
        if (bad1d.image) c.destroy_image(bad1d);
    }

    // 2D view of a 3D image as a storage image: the view descriptor addresses
    // the selected z slice through the existing image2D storage path.
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, VK_FORMAT_R8G8B8A8_UNORM,
                                            &fp);
        VkImageFormatProperties ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   c.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                   VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT,
                   VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, &ifp) ==
                   VK_SUCCESS && ifp.maxMipLevels == 1 &&
                   ifp.maxArrayLayers == 1,
               "3D array-compatible STORAGE format query succeeds with "
               "single mip/layer limits");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   c.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                   VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT, 0,
                   &ifp) == VK_SUCCESS && ifp.maxMipLevels == 1 &&
                   ifp.maxArrayLayers == 1,
               "3D STORAGE query without 2D_ARRAY_COMPATIBLE succeeds with "
               "single mip/layer limits");

        VkResult r = VK_SUCCESS;
        Image vol = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 3}, 1, 1,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_SUCCESS,
               "3D image with 2D_ARRAY_COMPATIBLE accepts STORAGE usage");
        if (r == VK_SUCCESS) {
            std::vector<uint8_t> src(8 * 8 * 3 * 4);
            for (size_t z = 0; z < 3; ++z)
                for (size_t i = 0; i < 64; ++i) {
                    uint8_t* p = src.data() + (z * 64 + i) * 4;
                    p[0] = static_cast<uint8_t>(0x10 + z * 0x40 + i);
                    p[1] = static_cast<uint8_t>(0x20 + z * 0x20 + i);
                    p[2] = static_cast<uint8_t>(0x30 + z * 0x10 + i);
                    p[3] = 0xA5;
                }
            c.fill_image(vol, src);
            c.transition(vol.image, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

            VkImageView slice_view = c.make_view(
                vol.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 1, nullptr, &r);
            EXPECT(r == VK_SUCCESS, "3D STORAGE 2D slice view created");

            Image dst = c.make_image(
                VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 1}, 1, 1,
                VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0);
            std::vector<uint8_t> zero(8 * 8 * 4, 0);
            c.fill_image(dst, zero);
            c.transition(dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            VkImageView dst_view = c.make_view(
                dst.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
            EXPECT(r == VK_SUCCESS, "2D STORAGE destination view created");

            VkDescriptorSetLayout dsl =
                make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                      VK_SHADER_STAGE_COMPUTE_BIT),
                             binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                      VK_SHADER_STAGE_COMPUTE_BIT)});
            VkPipelineLayout pl = c.make_layout({dsl});
            VkPipeline pipe = make_compute(c, pl, "storage_image.spv");
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2};
            VkDescriptorPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets = 1;
            pci.poolSizeCount = 1;
            pci.pPoolSizes = &ps;
            VkDescriptorPool dp = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorPool(c.device, &pci, nullptr, &dp));
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = dp;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &dsl;
            VkDescriptorSet set = VK_NULL_HANDLE;
            VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, &set));
            VkDescriptorImageInfo ii[2]{};
            ii[0].imageView = slice_view;
            ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ii[1].imageView = dst_view;
            ii[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkWriteDescriptorSet w[2]{};
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[0].dstSet = set;
            w[0].dstBinding = 0;
            w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[0].pImageInfo = &ii[0];
            w[1] = w[0];
            w[1].dstBinding = 1;
            w[1].pImageInfo = &ii[1];
            vkUpdateDescriptorSets(c.device, 2, w, 0, nullptr);
            c.begin();
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                    0, 1, &set, 0, nullptr);
            vkCmdDispatch(c.cb, 1, 1, 1);
            c.submit();
            std::vector<uint8_t> got = c.map_image(dst, zero.size());
            write_dump("maint3d_storage_slice.bin", got);
            const uint8_t* slice_src = src.data() + 64 * 4;
            EXPECT(got ==
                       std::vector<uint8_t>(slice_src, slice_src + 64 * 4),
                   "STORAGE 2D view reads the selected z slice of a 3D image");
            EXPECT(c.map_image(vol, src.size()) == src,
                   "STORAGE 2D view leaves the 3D image unchanged");
            vkDestroyDescriptorPool(c.device, dp, nullptr);
            vkDestroyPipeline(c.device, pipe, nullptr);
            vkDestroyPipelineLayout(c.device, pl, nullptr);
            vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
            vkDestroyImageView(c.device, dst_view, nullptr);
            vkDestroyImageView(c.device, slice_view, nullptr);
            c.destroy_image(dst);
            c.destroy_image(vol);
        }
    }

    // Dynamic rendering into a 2D slice view of a 3D colour image: clear and
    // draw affect only the selected slice.
    {
        Image target = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 3}, 1, 1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
        std::vector<uint8_t> zero(8 * 8 * 3 * 4, 0);
        c.fill_image(target, zero);
        VkResult r = VK_SUCCESS;
        VkImageView view = c.make_view(
            target.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D depth-slice colour view created");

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
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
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
        VkPipelineRenderingCreateInfo rci{};
        rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rci.colorAttachmentCount = 1;
        rci.pColorAttachmentFormats = &target.format;
        VkPipelineLayout pl = c.make_layout();
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rci;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &pipe));
        // Full-screen quad giving a red fragment colour (provoking vertex 0
        // carries opaque red; the fragment shader uses flat interpolation).
        Vertex verts[6] = {
            {{-1, -1, 0, 1}, {1, 0, 0, 1}}, {{1, -1, 0, 1}, {1, 0, 0, 1}},
            {{-1, 1, 0, 1}, {1, 0, 0, 1}},  {{-1, 1, 0, 1}, {1, 0, 0, 1}},
            {{1, -1, 0, 1}, {1, 0, 0, 1}},  {{1, 1, 0, 1}, {1, 0, 0, 1}},
        };
        Buffer vb = c.make_buffer(sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        c.write_buffer(vb, verts, sizeof verts);
        VkClearValue clear{};
        clear.color.float32[2] = 1.0f;
        clear.color.float32[3] = 1.0f;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue = clear;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {8, 8}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        c.begin();
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(c.cb, 6, 1, 0, 0);
        vkCmdEndRendering(c.cb);
        c.submit();
        std::vector<uint8_t> got = c.map_image(target, zero.size());
        write_dump("maint3d_dynamic_slice.bin", got);
        bool other_zero = true;
        for (size_t z = 0; z < 3; ++z) {
            if (z == 2) continue;
            for (size_t i = (z * 64) * 4; i < ((z + 1) * 64) * 4; ++i)
                if (got[i] != 0) other_zero = false;
        }
        bool slice_red = true;
        for (size_t i = 0; i < 64; ++i) {
            const uint8_t* p = got.data() + (2 * 64 + i) * 4;
            if (p[0] != 255 || p[1] != 0 || p[2] != 0 || p[3] != 255)
                slice_red = false;
        }
        EXPECT(other_zero,
               "dynamic rendering 2D slice view leaves other z slices intact");
        EXPECT(slice_red,
               "dynamic rendering 2D slice view clears/draws only slice 2");
        c.destroy_buffer(vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(target);
    }

    // Dynamic-rendering depth clear on a 2D slice view of a 3D depth image.
    {
        Image depth = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_D32_SFLOAT, {8, 8, 3}, 1, 1,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
        std::vector<uint8_t> zero(8 * 8 * 3 * 4, 0);
        c.fill_image(depth, zero);
        VkResult r = VK_SUCCESS;
        VkImageView view = c.make_view(
            depth.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 1, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D slice view of 3D D32 image created");
        VkClearValue clear{};
        clear.depthStencil.depth = 0.625f;
        clear.depthStencil.stencil = 0;
        VkRenderingAttachmentInfo da{};
        da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da.imageView = view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue = clear;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {8, 8}};
        ri.layerCount = 1;
        ri.pDepthAttachment = &da;
        c.begin();
        vkCmdBeginRendering(c.cb, &ri);
        vkCmdEndRendering(c.cb);
        c.submit();
        std::vector<uint8_t> got = c.map_image(depth, zero.size());
        write_dump("maint3d_depth_dynamic_slice.bin", got);
        bool ok = true;
        for (size_t z = 0; z < 3; ++z)
            for (size_t i = 0; i < 64; ++i) {
                float v = 0.0f;
                std::memcpy(&v, got.data() + (z * 64 + i) * 4, 4);
                const float want = z == 1 ? 0.625f : 0.0f;
                if (v != want) ok = false;
            }
        EXPECT(ok, "dynamic rendering depth clear targets only slice 1");
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(depth);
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
    // Additional compressed/uncompressed size-compatible view formats and
    // validation (32-bit two/four-component integer and float formats).
    {
        Image bc1 = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            bc1.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32G32_UINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "R32G32_UINT block-texel view of 8-byte BC1 accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        r = VK_SUCCESS;
        v = c.make_view(bc1.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R32G32B32A32_UINT,
                        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "16-byte block-texel view format rejected for 8-byte BC1");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        Image bc2 = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC2_UNORM_BLOCK, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        r = VK_SUCCESS;
        v = c.make_view(bc2.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R32G32B32A32_UINT,
                        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "R32G32B32A32_UINT block-texel view of 16-byte BC2 accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        r = VK_SUCCESS;
        v = c.make_view(bc2.image, VK_IMAGE_VIEW_TYPE_2D,
                        VK_FORMAT_R32G32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                        1, 0, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "8-byte block-texel view format rejected for 16-byte BC2");
        if (v) vkDestroyImageView(c.device, v, nullptr);

        // Compressed <-> uncompressed size-compatible image copy in both
        // directions raw-copies one compressed block per uncompressed texel.
        Image u8 = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_UINT, {2, 2, 1}, 1, 1,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            0);
        std::vector<uint8_t> blocks(32);
        for (size_t i = 0; i < blocks.size(); ++i)
            blocks[i] = static_cast<uint8_t>(0x11 * (i + 1));
        std::vector<uint8_t> uzero(32, 0);
        c.fill_image(bc1, blocks);
        c.fill_image(u8, uzero);
        c.begin();
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.srcOffset = {0, 0, 0};
        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstOffset = {0, 0, 0};
        cp.extent = {8, 8, 1};
        vkCmdCopyImage(c.cb, bc1.image, VK_IMAGE_LAYOUT_GENERAL, u8.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        c.submit();
        EXPECT(c.map_image(u8, 32) == blocks,
               "BC1 -> size-compatible uncompressed copy maps blocks to texels");
        std::vector<uint8_t> bczero(32, 0);
        c.fill_image(bc1, bczero);
        c.begin();
        cp.extent = {2, 2, 1};
        vkCmdCopyImage(c.cb, u8.image, VK_IMAGE_LAYOUT_GENERAL, bc1.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        c.submit();
        EXPECT(c.map_image(bc1, 32) == blocks,
               "uncompressed -> BC1 size-compatible copy maps texels to blocks");

        // Compressed/compressed raw copy requires equal texel block extents.
        {
            Image astc = c.make_image(
                VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, {5, 4, 1},
                1, 1,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                0);
            std::vector<uint8_t> before(16, 0x5A);
            c.fill_image(astc, before);
            c.begin();
            cp.extent = {5, 4, 1};
            vkCmdCopyImage(c.cb, bc2.image, VK_IMAGE_LAYOUT_GENERAL,
                           astc.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            c.submit();
            EXPECT(c.map_image(astc, 16) == before,
                   "compressed/compressed copy rejects different block extents");
            c.destroy_image(astc);
        }
        c.destroy_image(u8);
        c.destroy_image(bc2);
        c.destroy_image(bc1);
    }

    // Sampling and texelFetch through uncompressed block-texel views of BC1:
    // the view grid is 8x8 compressed blocks of a 32x32 image, and each block
    // is read with the uncompressed view format encoding.  Both RefBackend
    // and the RTL SimBackend execute the additive generic descriptor IDs
    // 128..163 (R16G16B16A16*/R16G16B16A16_SNORM/R32G32*/
    // R32G32B32A32* view formats).
    {
        Image big = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {32, 32, 1}, 1,
            1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        std::vector<uint8_t> raw(64 * 8);
        for (size_t b = 0; b < 64; ++b)
            for (size_t k = 0; k < 8; ++k)
                raw[b * 8 + k] = static_cast<uint8_t>((b * 7 + k * 13) & 0xFF);
        c.fill_image(big, raw);
        c.transition(big.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkResult r = VK_SUCCESS;
        VkImageView uview = c.make_view(
            big.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_UINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "RGBA16_UINT block-texel texelFetch view");

        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  1, VK_SHADER_STAGE_COMPUTE_BIT),
                         binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT)});
        VkPipelineLayout pl = c.make_layout({dsl});
        VkPipeline pipe = make_compute(c, pl, "integer_fetch_u.spv");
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
        VkSampler isamp = make_sampler(c, true);
        Buffer out = c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorImageInfo ii{};
        ii.sampler = isamp;
        ii.imageView = uview;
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
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.read_buffer(out, 64 * 16);
        write_dump("maint_block_fetch.bin", got);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(got.data());
        bool ok = true;
        for (size_t b = 0; b < 64; ++b) {
            const uint8_t* blk = raw.data() + b * 8;
            uint16_t exp[4];
            for (int k = 0; k < 4; ++k)
                std::memcpy(&exp[k], blk + k * 2, 2);
            for (int k = 0; k < 4; ++k)
                if (w[b * 4 + k] != exp[k]) ok = false;
        }
        EXPECT(ok, "RGBA16_UINT block-texel texelFetch reads raw blocks");
        c.destroy_buffer(out);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyImageView(c.device, uview, nullptr);

        // Float sampling through RGBA16_SFLOAT block view.
        std::vector<uint8_t> fraw(64 * 8, 0);
        for (size_t b = 0; b < 64; ++b) {
            uint16_t vals[4] = {0x3C00u, 0x4000u, 0x3800u,
                                static_cast<uint16_t>(0x3C00u + (b & 3))};
            std::memcpy(fraw.data() + b * 8, vals, 8);
        }
        c.fill_image(big, fraw);
        VkImageView fview = c.make_view(
            big.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "RGBA16_SFLOAT block-texel sampled view");
        VkPipeline fpipe = make_compute(c, pl, "format_list_sample.spv");
        VkDescriptorImageInfo fi{};
        fi.sampler = isamp;
        fi.imageView = fview;
        fi.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        Buffer fout = c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorBufferInfo fbi{fout.buffer, 0, fout.size};
        writes[0].pImageInfo = &fi;
        writes[1].pBufferInfo = &fbi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> fgot = c.read_buffer(fout, 64 * 16);
        write_dump("maint_block_sample.bin", fgot);
        const float* fw = reinterpret_cast<const float*>(fgot.data());
        bool fok = true;
        for (size_t b = 0; b < 64; ++b) {
            if (std::fabs(fw[b * 4 + 0] - 1.0f) > 1e-4f ||
                std::fabs(fw[b * 4 + 1] - 2.0f) > 1e-4f ||
                std::fabs(fw[b * 4 + 2] - 0.5f) > 1e-4f ||
                fw[b * 4 + 3] < 1.0f || fw[b * 4 + 3] > 5.0f)
                fok = false;
        }
        EXPECT(fok, "RGBA16_SFLOAT block-texel sampling decodes block words");
        c.destroy_buffer(fout);
        vkDestroyPipeline(c.device, fpipe, nullptr);
        vkDestroyImageView(c.device, fview, nullptr);

        // R32G32_UINT block-texel texelFetch (8-byte view over BC1).
        std::vector<uint8_t> raw32(64 * 8);
        for (size_t b = 0; b < 64; ++b) {
            uint32_t vals[2] = {
                static_cast<uint32_t>(0x12340000u + b),
                static_cast<uint32_t>(0xA5A50000u + b * 3u)};
            std::memcpy(raw32.data() + b * 8, vals, 8);
        }
        c.fill_image(big, raw32);
        VkImageView rv = c.make_view(
            big.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32G32_UINT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "R32G32_UINT block-texel texelFetch view");
        VkPipeline upipe = make_compute(c, pl, "integer_fetch_u.spv");
        VkDescriptorImageInfo ri{};
        ri.sampler = isamp;
        ri.imageView = rv;
        ri.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        Buffer rout = c.make_buffer(64 * 16,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorBufferInfo rbi{rout.buffer, 0, rout.size};
        writes[0].pImageInfo = &ri;
        writes[1].pBufferInfo = &rbi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, upipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> rgot = c.read_buffer(rout, 64 * 16);
        write_dump("maint_block_r32g32_fetch.bin", rgot);
        const uint32_t* rw = reinterpret_cast<const uint32_t*>(rgot.data());
        bool rok = true;
        for (size_t b = 0; b < 64; ++b) {
            uint32_t vals[2];
            std::memcpy(vals, raw32.data() + b * 8, 8);
            if (rw[b * 4 + 0] != vals[0] || rw[b * 4 + 1] != vals[1] ||
                rw[b * 4 + 2] != 0 || rw[b * 4 + 3] != 1)
                rok = false;
        }
        EXPECT(rok, "R32G32_UINT block-texel texelFetch reads raw blocks");
        c.destroy_buffer(rout);
        vkDestroyPipeline(c.device, upipe, nullptr);
        vkDestroyImageView(c.device, rv, nullptr);

        // R32G32_SFLOAT block-texel sampling (8-byte view over BC1).
        std::vector<uint8_t> rawf(64 * 8, 0);
        for (size_t b = 0; b < 64; ++b) {
            float vals[2] = {static_cast<float>(b + 1),
                             static_cast<float>(b) * 0.5f};
            std::memcpy(rawf.data() + b * 8, vals, 8);
        }
        c.fill_image(big, rawf);
        VkImageView rfview = c.make_view(
            big.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32G32_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "R32G32_SFLOAT block-texel sampled view");
        VkPipeline rpipe = make_compute(c, pl, "format_list_sample.spv");
        VkDescriptorImageInfo rfi{};
        rfi.sampler = isamp;
        rfi.imageView = rfview;
        rfi.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        Buffer rfout = c.make_buffer(64 * 16,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorBufferInfo rfbi{rfout.buffer, 0, rfout.size};
        writes[0].pImageInfo = &rfi;
        writes[1].pBufferInfo = &rfbi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, rpipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> rfgot = c.read_buffer(rfout, 64 * 16);
        write_dump("maint_block_r32g32_sample.bin", rfgot);
        const float* rfw = reinterpret_cast<const float*>(rfgot.data());
        bool rfok = true;
        for (size_t b = 0; b < 64; ++b) {
            if (std::fabs(rfw[b * 4 + 0] - static_cast<float>(b + 1)) >
                    1e-5f ||
                std::fabs(rfw[b * 4 + 1] - static_cast<float>(b) * 0.5f) >
                    1e-5f ||
                std::fabs(rfw[b * 4 + 2]) > 1e-6f ||
                std::fabs(rfw[b * 4 + 3] - 1.0f) > 1e-6f)
                rfok = false;
        }
        EXPECT(rfok, "R32G32_SFLOAT block-texel sampling decodes raw floats");
        c.destroy_buffer(rfout);
        vkDestroyPipeline(c.device, rpipe, nullptr);
        vkDestroyImageView(c.device, rfview, nullptr);

        // R16G16B16A16_UNORM / SNORM 8-byte block-texel views of BC1.
        for (int snorm = 0; snorm < 2; ++snorm) {
            const VkFormat bvf = snorm ? VK_FORMAT_R16G16B16A16_SNORM
                                       : VK_FORMAT_R16G16B16A16_UNORM;
            std::vector<uint8_t> braw(64 * 8, 0);
            for (size_t b = 0; b < 64; ++b) {
                uint16_t vals[4];
                if (snorm) {
                    const int16_t sv[4] = {
                        static_cast<int16_t>(-1000 - static_cast<int>(b)),
                        static_cast<int16_t>(32767 - static_cast<int>(b)),
                        static_cast<int16_t>(-32768 + static_cast<int>(b)),
                        static_cast<int16_t>(static_cast<int>(b) * 100)};
                    std::memcpy(vals, sv, 8);
                } else {
                    const uint16_t uv[4] = {
                        static_cast<uint16_t>(b * 100 + 1),
                        static_cast<uint16_t>(b * 100 + 5000),
                        static_cast<uint16_t>(65000 - b),
                        static_cast<uint16_t>(b + 1234)};
                    std::memcpy(vals, uv, 8);
                }
                std::memcpy(braw.data() + b * 8, vals, 8);
            }
            c.fill_image(big, braw);
            VkImageView bv = c.make_view(
                big.image, VK_IMAGE_VIEW_TYPE_2D, bvf,
                VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
            EXPECT(r == VK_SUCCESS,
                   snorm ? "R16G16B16A16_SNORM block-texel view created"
                         : "R16G16B16A16_UNORM block-texel view created");
            VkPipeline bpipe = make_compute(c, pl, "format_list_sample.spv");
            VkDescriptorImageInfo bfi{};
            bfi.sampler = isamp;
            bfi.imageView = bv;
            bfi.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            Buffer bout =
                c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            VkDescriptorBufferInfo bbi{bout.buffer, 0, bout.size};
            writes[0].pImageInfo = &bfi;
            writes[1].pBufferInfo = &bbi;
            vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
            c.begin();
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, bpipe);
            vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                    0, 1, &set, 0, nullptr);
            vkCmdDispatch(c.cb, 1, 1, 1);
            c.submit();
            std::vector<uint8_t> bgot = c.read_buffer(bout, 64 * 16);
            const float* bw = reinterpret_cast<const float*>(bgot.data());
            bool bok = true;
            for (size_t b = 0; b < 64; ++b) {
                for (int k = 0; k < 4; ++k) {
                    double want = 0.0;
                    if (snorm) {
                        const int32_t sv[4] = {
                            -1000 - static_cast<int32_t>(b),
                            32767 - static_cast<int32_t>(b),
                            -32768 + static_cast<int32_t>(b),
                            static_cast<int32_t>(b) * 100};
                        want = std::max(
                            static_cast<double>(sv[k]) / 32767.0, -1.0);
                    } else {
                        const uint32_t uv[4] = {
                            static_cast<uint32_t>(b * 100 + 1),
                            static_cast<uint32_t>(b * 100 + 5000),
                            static_cast<uint32_t>(65000 - b),
                            static_cast<uint32_t>(b + 1234)};
                        want = static_cast<double>(uv[k]) / 65535.0;
                    }
                    if (std::fabs(static_cast<double>(bw[b * 4 + k]) - want) >
                        1e-6) {
                        bok = false;
                    }
                }
            }
            EXPECT(bok,
                   snorm ? "R16G16B16A16_SNORM block-texel sampling exact"
                         : "R16G16B16A16_UNORM block-texel sampling exact");
            c.destroy_buffer(bout);
            vkDestroyPipeline(c.device, bpipe, nullptr);
            vkDestroyImageView(c.device, bv, nullptr);
        }

        // R32G32B32A32_SFLOAT block-texel sampling over 16-byte BC2 blocks.
        Image big16 = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC2_UNORM_BLOCK, {32, 32, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        std::vector<uint8_t> raw16(64 * 16, 0);
        for (size_t b = 0; b < 64; ++b) {
            float vals[4] = {static_cast<float>(b), static_cast<float>(b) + 1.0f,
                             static_cast<float>(b) + 2.0f,
                             static_cast<float>(b) + 3.0f};
            std::memcpy(raw16.data() + b * 16, vals, 16);
        }
        c.fill_image(big16, raw16);
        c.transition(big16.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkImageView rf16 = c.make_view(
            big16.image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
            0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "R32G32B32A32_SFLOAT block-texel sampled view");
        VkPipeline r16pipe = make_compute(c, pl, "format_list_sample.spv");
        VkDescriptorImageInfo r16fi{};
        r16fi.sampler = isamp;
        r16fi.imageView = rf16;
        r16fi.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        Buffer r16out = c.make_buffer(64 * 16,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorBufferInfo r16bi{r16out.buffer, 0, r16out.size};
        writes[0].pImageInfo = &r16fi;
        writes[1].pBufferInfo = &r16bi;
        vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, r16pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> r16got = c.read_buffer(r16out, 64 * 16);
        write_dump("maint_block_rgba32_sample.bin", r16got);
        const float* r16w = reinterpret_cast<const float*>(r16got.data());
        bool r16ok = true;
        for (size_t b = 0; b < 64; ++b)
            for (int k = 0; k < 4; ++k)
                if (std::fabs(r16w[b * 4 + k] -
                              (static_cast<float>(b) +
                               static_cast<float>(k))) > 1e-5f)
                    r16ok = false;
        EXPECT(r16ok,
               "R32G32B32A32_SFLOAT block-texel sampling decodes raw floats");
        c.destroy_buffer(r16out);
        vkDestroyPipeline(c.device, r16pipe, nullptr);
        vkDestroyImageView(c.device, rf16, nullptr);
        c.destroy_image(big16);

        // Uncompressed block-texel views stay bounded to 2D/2D_ARRAY
        // single-layer views: CUBE view types reject loudly.
        Image cube_comp = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, {8, 8, 1}, 1,
            6,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        VkResult bcube_res = VK_SUCCESS;
        VkImageView bcube_view = c.make_view(
            cube_comp.image, VK_IMAGE_VIEW_TYPE_CUBE,
            VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
            6, nullptr, &bcube_res);
        EXPECT(bcube_res != VK_SUCCESS && bcube_view == VK_NULL_HANDLE,
               "uncompressed block-texel CUBE view rejected loudly");
        if (bcube_view) vkDestroyImageView(c.device, bcube_view, nullptr);
        c.destroy_image(cube_comp);

        vkDestroySampler(c.device, isamp, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        c.destroy_image(big);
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
    // INPUT_ATTACHMENT (both RefBackend and the RTL SimBackend execute the
    // bounded depth/stencil input-attachment TLD path; unsupported formats
    // or aspects still reject loudly at descriptor/draw validation).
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
// VK_EXT_separate_stencil_usage / Vulkan 1.2 attachment, transfer and clear
// paths with combined D24S8/D32S8 depth-stencil images.
// ---------------------------------------------------------------------------
void test_separate_stencil_usage(Ctx& c) {
    const uint32_t kSize = 4;
    auto make_su_image = [&](VkFormat fmt, VkImageUsageFlags usage,
                             VkImageUsageFlags stencil, Image* out) {
        *out = Image{};
        out->format = fmt;
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = stencil;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = &su;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {kSize, kSize, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkResult r = vkCreateImage(c.device, &ii, nullptr, &out->image);
        if (r != VK_SUCCESS) {
            out->image = VK_NULL_HANDLE;
            return r;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(c.device, out->image, &req);
        out->size = req.size;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = c.mem_type(0, req.memoryTypeBits);
        VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &out->memory));
        VK_CHECK(vkBindImageMemory(c.device, out->image, out->memory, 0));
        return VK_SUCCESS;
    };

    // Render-pass clear through a combined view honors separate stencil usage.
    {
        Image img;
        EXPECT_RESULT(
            make_su_image(VK_FORMAT_D24_UNORM_S8_UINT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &img),
            VK_SUCCESS, "separate stencil usage render-pass image created");
        if (img.image) {
            VkImageView view = c.make_view(
                img.image, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_D24_UNORM_S8_UINT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                1, 0, 1);
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_D24_UNORM_S8_UINT;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference dref{
                0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                          VK_SUCCESS,
                          "separate stencil usage render pass created");
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &view;
            fbi.width = kSize;
            fbi.height = kSize;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb),
                          VK_SUCCESS,
                          "separate stencil usage framebuffer created");
            if (fb) {
                c.begin();
                VkClearValue clear{};
                clear.depthStencil.depth = 0.25f;
                clear.depthStencil.stencil = 0x5A;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {kSize, kSize}};
                rbi.clearValueCount = 1;
                rbi.pClearValues = &clear;
                vkCmdBeginRenderPass(c.cb, &rbi,
                                     VK_SUBPASS_CONTENTS_INLINE);
                vkCmdEndRenderPass(c.cb);
                c.submit();
                std::vector<uint8_t> got =
                    c.map_image(img, kSize * kSize * 4);
                bool stencil_ok = true;
                for (uint32_t i = 0; i < kSize * kSize; ++i)
                    if (got[i * 4 + 3] != 0x5A) stencil_ok = false;
                EXPECT(stencil_ok,
                       "render-pass clear writes stencil aspect with separate "
                       "usage");
                vkDestroyFramebuffer(c.device, fb, nullptr);
            }
            if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
            if (view) vkDestroyImageView(c.device, view, nullptr);
        }
        c.destroy_image(img);
    }

    // Dynamic rendering clear through combined D32S8 view.
    {
        Image img;
        EXPECT_RESULT(
            make_su_image(
                VK_FORMAT_D32_SFLOAT_S8_UINT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                &img),
            VK_SUCCESS, "separate stencil usage dynamic image created");
        if (img.image) {
            VkImageView view = c.make_view(
                img.image, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_D32_SFLOAT_S8_UINT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                1, 0, 1);
            c.begin();
            VkRenderingAttachmentInfo da{};
            da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            da.imageView = view;
            da.imageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil.depth = 0.5f;
            da.clearValue.depthStencil.stencil = 0xA5;
            VkRenderingAttachmentInfo sa = da;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {kSize, kSize}};
            ri.layerCount = 1;
            ri.pDepthAttachment = &da;
            ri.pStencilAttachment = &sa;
            vkCmdBeginRendering(c.cb, &ri);
            vkCmdEndRendering(c.cb);
            c.submit();
            std::vector<uint8_t> got =
                c.map_image(img, kSize * kSize * 8);
            bool ds_ok = true;
            for (uint32_t i = 0; i < kSize * kSize; ++i) {
                float depth = 0.0f;
                std::memcpy(&depth, got.data() + i * 8, 4);
                if (std::fabs(depth - 0.5f) > 1e-5f ||
                    got[i * 8 + 4] != 0xA5)
                    ds_ok = false;
            }
            EXPECT(ds_ok,
                   "dynamic rendering clear writes depth and stencil with "
                   "separate usage");
            if (view) vkDestroyImageView(c.device, view, nullptr);
        }
        c.destroy_image(img);
    }

    // Clear and copy the stencil aspect with per-aspect transfer usage.
    {
        Image img;
        EXPECT_RESULT(
            make_su_image(VK_FORMAT_D24_UNORM_S8_UINT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &img),
            VK_SUCCESS, "separate stencil usage transfer image created");
        Buffer buf = c.make_buffer(kSize * kSize,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (img.image) {
            c.begin();
            VkClearDepthStencilValue clear{0.25f, 0x3C};
            VkImageSubresourceRange both{
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                1, 0, 1};
            vkCmdClearDepthStencilImage(c.cb, img.image,
                                        VK_IMAGE_LAYOUT_GENERAL, &clear, 1,
                                        &both);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask =
                VK_IMAGE_ASPECT_STENCIL_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {kSize, kSize, 1};
            vkCmdCopyImageToBuffer(c.cb, img.image,
                                   VK_IMAGE_LAYOUT_GENERAL, buf.buffer, 1,
                                   &region);
            c.submit();
            std::vector<uint8_t> got = c.read_buffer(buf, kSize * kSize);
            bool ok = true;
            for (uint8_t b : got)
                if (b != 0x3C) ok = false;
            EXPECT(ok,
                   "separate stencil usage clear/copy-to-buffer stencil "
                   "aspect matches");
        }
        c.destroy_buffer(buf);
        c.destroy_image(img);
    }

    // Framebuffer rejects a combined view whose separate stencil usage
    // removes depth-stencil attachment permission from the intersection.
    {
        Image img;
        EXPECT_RESULT(make_su_image(VK_FORMAT_D24_UNORM_S8_UINT,
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &img),
                      VK_SUCCESS,
                      "transfer-only separate stencil usage image created");
        if (img.image) {
            VkImageView view = c.make_view(
                img.image, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_D24_UNORM_S8_UINT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                1, 0, 1);
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_D24_UNORM_S8_UINT;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.initialLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            att.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference dref{
                0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.pDepthStencilAttachment = &dref;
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
            fbi.width = kSize;
            fbi.height = kSize;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "framebuffer rejects view usage without DS "
                          "attachment permission");
            if (fb) vkDestroyFramebuffer(c.device, fb, nullptr);
            vkDestroyRenderPass(c.device, rp, nullptr);
            if (view) vkDestroyImageView(c.device, view, nullptr);
        }
        c.destroy_image(img);
    }
    std::printf("separate stencil usage contract PASS\n");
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

// ---------------------------------------------------------------------------
// VK_EXT_mutable_descriptor_type graphics usage (fragment sampled image)
// ---------------------------------------------------------------------------
void test_mutable_descriptor_graphics(Ctx& c) {
    Image src = c.make_image(
        VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 1}, 1, 1,
        VK_IMAGE_USAGE_SAMPLED_BIT, 0, {}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    std::vector<uint8_t> texels(4 * 4 * 4);
    for (size_t i = 0; i < 16; ++i) {
        texels[i * 4 + 0] = 0x40;
        texels[i * 4 + 1] = 0x80;
        texels[i * 4 + 2] = 0xC0;
        texels[i * 4 + 3] = 0xFF;
    }
    c.fill_image(src, texels);
    VkImageView src_view = c.make_view(
        src.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);
    VkSampler sampler = make_sampler(c);

    Image target = c.make_image(
        VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 1}, 1, 1,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        0);
    VkImageView target_view = c.make_view(
        target.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);

    VkRect2D sc{{0, 0}, {4, 4}};
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rci{};
    rci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rci.attachmentCount = 1;
    rci.pAttachments = &att;
    rci.subpassCount = 1;
    rci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(c.device, &rci, nullptr, &rp));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &target_view;
    fbi.width = 4;
    fbi.height = 4;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));

    VkDescriptorSetLayoutBinding binding0{};
    binding0.binding = 0;
    binding0.descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
    binding0.descriptorCount = 1;
    binding0.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorType allowed[2] = {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
    VkMutableDescriptorTypeListEXT list{2, allowed};
    VkMutableDescriptorTypeCreateInfoEXT mi{};
    mi.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mi.mutableDescriptorTypeListCount = 1;
    mi.pMutableDescriptorTypeLists = &list;
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.pNext = &mi;
    dli.bindingCount = 1;
    dli.pBindings = &binding0;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(c.device, &dli, nullptr, &dsl));
    VkPipelineLayout pl = c.make_layout({dsl});

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2};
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
    VkDescriptorImageInfo ii{sampler, src_view,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(c.device, 1, &w, 0, nullptr);

    struct MutableVertex {
        float pos[2];
        float uv[2];
    };
    const MutableVertex verts[4] = {
        {{-1.0f, -1.0f}, {0.0f, 0.0f}},
        {{1.0f, -1.0f}, {1.0f, 0.0f}},
        {{-1.0f, 1.0f}, {0.0f, 1.0f}},
        {{1.0f, 1.0f}, {1.0f, 1.0f}},
    };
    Buffer vb = c.make_buffer(sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    c.write_buffer(vb, verts, sizeof verts);
    VkShaderModule vs = make_module(c.device, "texture.vert.spv");
    VkShaderModule fs = make_module(c.device, "texture_sample.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1] = stages[0];
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    VkVertexInputBindingDescription vbd{0, sizeof(MutableVertex),
                                        VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vat[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, 8}};
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vbd;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions = vat;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkViewport vp{0, 0, 4, 4, 0, 1};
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
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = 2;
    gp.pStages = stages;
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
    c.begin();
    VkClearValue clear{};
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = sc;
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                            &set, 0, nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(c.cb, 4, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    c.submit();
    std::vector<uint8_t> got = c.map_image(target, 4 * 4 * 4);
    bool pixels_ok = true;
    for (size_t i = 0; i < 16; ++i) {
        if (got[i * 4 + 0] != 0x40 || got[i * 4 + 1] != 0x80 ||
            got[i * 4 + 2] != 0xC0 || got[i * 4 + 3] != 0xFF)
            pixels_ok = false;
    }
    EXPECT(pixels_ok,
           "mutable combined image sampler graphics draw samples expected "
           "pixels");

    vkDestroyPipeline(c.device, pipe, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    vkDestroyShaderModule(c.device, vs, nullptr);
    c.destroy_buffer(vb);
    vkDestroyDescriptorPool(c.device, dp, nullptr);
    vkDestroyPipelineLayout(c.device, pl, nullptr);
    vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    vkDestroyImageView(c.device, target_view, nullptr);
    vkDestroyImageView(c.device, src_view, nullptr);
    c.destroy_image(target);
    c.destroy_image(src);
    vkDestroySampler(c.device, sampler, nullptr);
    std::printf("mutable descriptor graphics usage PASS\n");
}

// ---------------------------------------------------------------------------
// VK_EXT_image_2d_view_of_3d: 2D views of flagged 3D images
// ---------------------------------------------------------------------------
void test_image_2d_view_of_3d(Ctx& c) {
    // Flag/feature gating is checked on fresh devices (extension-only and
    // extension-disabled negative probes).
    {
        VkResult r = VK_SUCCESS;
        Ctx nofeat;
        nofeat.init(false, true, false, false);
        Image bad = nofeat.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 2}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
               "2D-view image flag rejected when image2DViewOf3D is off");
        if (bad.image) nofeat.destroy_image(bad);
        nofeat.destroy();
    }
    {
        VkResult r = VK_SUCCESS;
        Ctx noext;
        noext.init(false, false, false, false);
        Image bad = noext.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 2}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
               "2D-view image flag rejected when extension is off");
        if (bad.image) noext.destroy_image(bad);
        noext.destroy();
    }
    {
        VkResult r = VK_SUCCESS;
        Image bad = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 1}, 1, 1,
            VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
               "2D-view image flag rejects 2D image type");
        if (bad.image) c.destroy_image(bad);
        bad = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 2}, 1, 1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
               "2D-view-compatible-only attachment usage rejected");
        if (bad.image) c.destroy_image(bad);
    }

    Image img = c.make_image(
        VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 4}, 1, 1,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT);
    {
        VkResult r = VK_SUCCESS;
        VkImageView v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D view of flagged 3D image accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "3D view of flagged 3D image accepted");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
            nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D_ARRAY view requires 2D_ARRAY_COMPATIBLE flag");
        v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view of 3D image rejects levelCount > 1");
        v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 4, 1, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects base layer at image depth");
        v = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2, nullptr, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects layerCount > 1");
    }

    // Both compatibility flags permit 2D and 2D_ARRAY views; attachment
    // usage accepted through the maintenance1 capability.
    {
        VkResult r = VK_SUCCESS;
        Image both = c.make_image(
            VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {4, 4, 3}, 1, 1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT);
        EXPECT(both.image != VK_NULL_HANDLE,
               "both slice flags 3D attachment image accepted");
        VkImageView v = c.make_view(
            both.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2,
            nullptr, &r);
        EXPECT(r == VK_SUCCESS,
               "both slice flags accept 2D_ARRAY view slice range");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        v = c.make_view(
            both.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "both slice flags accept 2D view");
        if (v) vkDestroyImageView(c.device, v, nullptr);
        c.destroy_image(both);
    }

    // Upload distinct slices; sample slice 2 through a 2D view.
    std::vector<uint8_t> src(8 * 8 * 4 * 4);
    for (size_t z = 0; z < 4; ++z)
        for (size_t y = 0; y < 8; ++y)
            for (size_t x = 0; x < 8; ++x) {
                uint8_t* p = src.data() + ((z * 8 + y) * 8 + x) * 4;
                p[0] = static_cast<uint8_t>(0x10 * z + x);
                p[1] = static_cast<uint8_t>(0x20 + y);
                p[2] = static_cast<uint8_t>(0x30 + z);
                p[3] = 0xEE;
            }
    c.fill_image(img, src);
    c.transition(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    {
        VkResult vr = VK_SUCCESS;
        VkImageView view = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1, nullptr, &vr);
        EXPECT(vr == VK_SUCCESS, "2D slice view created for sampling");
        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                 1, VK_SHADER_STAGE_COMPUTE_BIT),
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
        VkSampler samp = make_sampler(c, true);
        Buffer out = c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorImageInfo ii{};
        ii.sampler = samp;
        ii.imageView = view;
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
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.read_buffer(out, 64 * 16);
        write_dump("maint3d_2dview_sample.bin", got);
        bool ok = true;
        for (uint32_t i = 0; i < 64; ++i) {
            const float* f =
                reinterpret_cast<const float*>(got.data()) + i * 4;
            const uint32_t x = i & 7u, y = (i >> 3) & 7u;
            auto near = [](float a, float b) {
                return std::fabs(a - b) <= 1.0f / 255.0f + 1e-4f;
            };
            if (!near(f[0], (0x10u * 2u + x) / 255.0f) ||
                !near(f[1], (0x20u + y) / 255.0f) ||
                !near(f[2], (0x30u + 2u) / 255.0f) ||
                !near(f[3], 0xEEu / 255.0f))
                ok = false;
        }
        EXPECT(ok, "2D view of flagged 3D image samples selected z slice");
        c.destroy_buffer(out);
        vkDestroySampler(c.device, samp, nullptr);
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
    }

    // Storage access through a 2D view of the flagged 3D image copies slice 1
    // into a 2D storage target.
    {
        c.transition(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL);
        VkResult r = VK_SUCCESS;
        VkImageView slice_view = c.make_view(
            img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D storage slice view of flagged image");
        Image dst = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {8, 8, 1}, 1, 1,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0);
        std::vector<uint8_t> zero(8 * 8 * 4, 0);
        c.fill_image(dst, zero);
        c.transition(dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkImageView dst_view = c.make_view(
            dst.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr, &r);
        EXPECT(r == VK_SUCCESS, "2D storage destination view");
        VkDescriptorSetLayout dsl =
            make_dsl(c, {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT),
                         binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT)});
        VkPipelineLayout pl = c.make_layout({dsl});
        VkPipeline pipe = make_compute(c, pl, "storage_image.spv");
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2};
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
        VkDescriptorImageInfo ii[2]{};
        ii[0].imageView = slice_view;
        ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ii[1].imageView = dst_view;
        ii[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = set;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[0].pImageInfo = &ii[0];
        w[1] = w[0];
        w[1].dstBinding = 1;
        w[1].pImageInfo = &ii[1];
        vkUpdateDescriptorSets(c.device, 2, w, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> got = c.map_image(dst, zero.size());
        write_dump("maint3d_2dview_storage.bin", got);
        const uint8_t* want = src.data() + 64 * 4;
        EXPECT(got == std::vector<uint8_t>(want, want + 64 * 4),
               "STORAGE 2D view of flagged 3D image reads selected slice");
        vkDestroyDescriptorPool(c.device, dp, nullptr);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroyImageView(c.device, dst_view, nullptr);
        vkDestroyImageView(c.device, slice_view, nullptr);
        c.destroy_image(dst);
    }
    c.destroy_image(img);
    std::printf("image2dview3d contract PASS\n");
}

// VK_EXT_subpass_merge_feedback: bounded synchronous render-pass feedback.
//
// The implementation executes subpasses separately and never merges them, so
// the truthful feedback is the actual subpass count, DISALLOWED_EXT when a
// render-pass or subpass creation control disallows merging, SINGLE_SUBPASS
// for an unmerged one-subpass render pass, and UNSPECIFIED otherwise.
void test_subpass_merge_feedback(Ctx& c) {
    // Spec version 2, advertised exactly once.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n,
                                             exts.data());
        uint32_t matches = 0;
        bool spec2 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_subpass_merge_feedback") == 0) {
                ++matches;
                spec2 = e.specVersion == 2;
            }
        EXPECT(matches == 1 && spec2,
               "VK_EXT_subpass_merge_feedback advertised once at spec "
               "version 2");
    }

    struct CaseCfg {
        uint32_t nsub = 1;
        uint32_t preserve = 0;
        bool rp_ctl = false;
        VkBool32 rp_disallow = VK_FALSE;
        bool rp_fb = false;
        bool sub_ctl[3] = {false, false, false};
        VkBool32 sub_disallow[3] = {VK_FALSE, VK_FALSE, VK_FALSE};
        bool sub_fb[3] = {false, false, false};
    };
    struct CaseOut {
        VkResult result = VK_ERROR_UNKNOWN;
        VkRenderPassCreationFeedbackInfoEXT rp_fb{};
        VkRenderPassSubpassFeedbackInfoEXT sub_fb[3]{};
    };
    auto run_case = [&](const CaseCfg& cfg) -> CaseOut {
        CaseOut out{};
        for (auto& f : out.sub_fb) {
            f.subpassMergeStatus = VK_SUBPASS_MERGE_STATUS_MERGED_EXT;
            f.postMergeIndex = 0xFFFFFFFFu;
            f.description[0] = '\0';
        }
        VkAttachmentDescription2 atts[2]{};
        for (auto& a : atts) {
            a.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
            a.format = VK_FORMAT_R8G8B8A8_UNORM;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        VkAttachmentReference2 ref{};
        ref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        ref.attachment = 0;
        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        uint32_t preserve_ids[2] = {1, 1};
        VkSubpassDescription2 subs[3]{};
        VkRenderPassCreationControlEXT sub_ctl[3]{};
        VkRenderPassSubpassFeedbackCreateInfoEXT sub_fb[3]{};
        VkRenderPassSubpassFeedbackInfoEXT sub_out[3]{};
        for (uint32_t s = 0; s < cfg.nsub; ++s) {
            subs[s].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            subs[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subs[s].colorAttachmentCount = 1;
            subs[s].pColorAttachments = &ref;
            if (cfg.preserve > 0) {
                subs[s].preserveAttachmentCount = cfg.preserve;
                subs[s].pPreserveAttachments = preserve_ids;
            }
            const void* head = nullptr;
            if (cfg.sub_fb[s]) {
                sub_fb[s].sType =
                    VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT;
                sub_fb[s].pNext = head;
                sub_fb[s].pSubpassFeedback = &sub_out[s];
                head = &sub_fb[s];
            }
            if (cfg.sub_ctl[s]) {
                sub_ctl[s].sType =
                    VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
                sub_ctl[s].pNext = head;
                sub_ctl[s].disallowMerging = cfg.sub_disallow[s];
                head = &sub_ctl[s];
            }
            subs[s].pNext = head;
        }
        VkRenderPassCreationControlEXT rp_ctl{};
        VkRenderPassCreationFeedbackCreateInfoEXT rp_fb{};
        VkRenderPassCreationFeedbackInfoEXT rp_out{};
        rp_out.postMergeSubpassCount = 0xFFFFFFFFu;
        const void* rp_head = nullptr;
        if (cfg.rp_fb) {
            rp_fb.sType =
                VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT;
            rp_fb.pNext = rp_head;
            rp_fb.pRenderPassFeedback = &rp_out;
            rp_head = &rp_fb;
        }
        if (cfg.rp_ctl) {
            rp_ctl.sType =
                VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
            rp_ctl.pNext = rp_head;
            rp_ctl.disallowMerging = cfg.rp_disallow;
            rp_head = &rp_ctl;
        }
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.pNext = rp_head;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = cfg.nsub;
        rpi.pSubpasses = subs;
        VkRenderPass rp = VK_NULL_HANDLE;
        out.result = vkCreateRenderPass2(c.device, &rpi, nullptr, &rp);
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        out.rp_fb = rp_out;
        for (uint32_t s = 0; s < cfg.nsub; ++s) out.sub_fb[s] = sub_out[s];
        return out;
    };
    auto expect_reason_str = [&](const VkRenderPassSubpassFeedbackInfoEXT& fb,
                                 const char* what) {
        const void* nul = std::memchr(fb.description, '\0', sizeof fb.description);
        EXPECT(nul != nullptr && fb.description[0] != '\0',
               what);
    };

    // Single subpass: truthful count 1, SINGLE_SUBPASS, unchanged index.
    {
        CaseCfg cfg;
        cfg.nsub = 1;
        cfg.rp_fb = true;
        cfg.sub_fb[0] = true;
        CaseOut out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "single-subpass feedback render pass created");
        EXPECT(out.rp_fb.postMergeSubpassCount == 1,
               "single subpass postMergeSubpassCount is 1");
        EXPECT(out.sub_fb[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_SINGLE_SUBPASS_EXT,
               "single subpass reports NOT_MERGED_SINGLE_SUBPASS_EXT");
        EXPECT(out.sub_fb[0].postMergeIndex == 0,
               "single subpass postMergeIndex is 0");
        expect_reason_str(out.sub_fb[0],
                          "single subpass description is null-terminated "
                          "non-empty UTF-8 text");
    }
    // Multi-subpass without controls: never merged, actual count, distinct
    // indices, UNSPECIFIED reason.
    {
        CaseCfg cfg;
        cfg.nsub = 3;
        cfg.rp_fb = true;
        for (uint32_t s = 0; s < cfg.nsub; ++s) cfg.sub_fb[s] = true;
        CaseOut out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "three-subpass feedback render pass created");
        EXPECT(out.rp_fb.postMergeSubpassCount == 3,
               "unmerged render pass reports actual three-subpass count");
        for (uint32_t s = 0; s < cfg.nsub; ++s) {
            EXPECT(out.sub_fb[s].subpassMergeStatus ==
                       VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT,
                   "unmerged multi-subpass reports NOT_MERGED_UNSPECIFIED");
            EXPECT(out.sub_fb[s].postMergeIndex == s,
                   "unmerged subpass postMergeIndex equals original index");
            expect_reason_str(out.sub_fb[s],
                              "unmerged subpass description is terminated");
        }
    }
    // Render-pass-level disallowMerging sets every subpass to DISALLOWED_EXT
    // (including single-subpass and subpass-level control cases).
    {
        CaseCfg cfg;
        cfg.nsub = 3;
        cfg.rp_ctl = true;
        cfg.rp_disallow = VK_TRUE;
        cfg.rp_fb = true;
        for (uint32_t s = 0; s < cfg.nsub; ++s) cfg.sub_fb[s] = true;
        CaseOut out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "render-pass disallowMerging render pass created");
        EXPECT(out.rp_fb.postMergeSubpassCount == 3,
               "disallowed render pass still reports actual subpass count");
        for (uint32_t s = 0; s < cfg.nsub; ++s) {
            EXPECT(out.sub_fb[s].subpassMergeStatus ==
                       VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
                   "render-pass disallowMerging marks every subpass "
                   "DISALLOWED_EXT");
            EXPECT(out.sub_fb[s].postMergeIndex == s,
                   "disallowed subpass keeps original index");
        }
        cfg.nsub = 1;
        cfg.sub_fb[0] = true;
        out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "single-subpass disallowed render pass created");
        EXPECT(out.sub_fb[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
               "render-pass disallowMerging overrides single-subpass status");
    }
    // Subpass-level disallowMerging affects only that subpass.  A FALSE
    // boolean is accepted and has no effect.
    {
        CaseCfg cfg;
        cfg.nsub = 3;
        cfg.rp_ctl = true;
        cfg.rp_disallow = VK_FALSE;
        cfg.rp_fb = true;
        cfg.sub_ctl[0] = true;
        cfg.sub_ctl[1] = true;
        cfg.sub_disallow[0] = VK_TRUE;
        cfg.sub_disallow[1] = VK_FALSE;
        cfg.sub_ctl[2] = true;
        cfg.sub_disallow[2] = VK_FALSE;
        for (uint32_t s = 0; s < cfg.nsub; ++s) cfg.sub_fb[s] = true;
        CaseOut out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "subpass disallowMerging render pass created");
        EXPECT(out.sub_fb[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
               "disallowed subpass 0 reports DISALLOWED_EXT");
        EXPECT(out.sub_fb[1].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT &&
                   out.sub_fb[2].subpassMergeStatus ==
                       VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT,
               "other subpasses remain UNSPECIFIED when only subpass 0 "
               "disallows merging");
        EXPECT(out.sub_fb[0].postMergeIndex == 0 &&
                   out.sub_fb[1].postMergeIndex == 1 &&
                   out.sub_fb[2].postMergeIndex == 2,
               "subpass-level control preserves all postMergeIndex values");
        // Single subpass with subpass-level DISALLOWED takes precedence over
        // NOT_MERGED_SINGLE_SUBPASS.
        CaseCfg one;
        one.nsub = 1;
        one.sub_ctl[0] = true;
        one.sub_disallow[0] = VK_TRUE;
        one.sub_fb[0] = true;
        out = run_case(one);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "single-subpass disallowed control render pass created");
        EXPECT(out.sub_fb[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
               "subpass disallowMerging overrides single-subpass status");
    }
    // Preserve attachment lists remain accepted and feedback stays truthful.
    // (VK_EXT_subpass_merge_feedback has no separate preserve-count feedback
    // field in spec version 2; preserve attachments belong to
    // VkSubpassDescription2.)
    {
        CaseCfg cfg;
        cfg.nsub = 2;
        cfg.preserve = 1;
        cfg.rp_fb = true;
        cfg.sub_fb[0] = true;
        cfg.sub_fb[1] = true;
        CaseOut out = run_case(cfg);
        EXPECT_RESULT(out.result, VK_SUCCESS,
                      "feedback render pass with preserve attachments "
                      "created");
        EXPECT(out.rp_fb.postMergeSubpassCount == 2 &&
                   out.sub_fb[0].postMergeIndex == 0 &&
                   out.sub_fb[1].postMergeIndex == 1 &&
                   out.sub_fb[0].subpassMergeStatus ==
                       VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT &&
                   out.sub_fb[1].subpassMergeStatus ==
                       VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT,
               "preserve attachment counts do not disturb subpass feedback");
    }

    // ---- Negative pNext validation --------------------------------------
    {
        VkAttachmentDescription2 att{};
        att.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 ref{};
        ref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        ref.attachment = 0;
        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkSubpassDescription2 sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        auto try_rp2 = [&](const void* pnext, VkResult want,
                           const char* msg) {
            rpi.pNext = pnext;
            rp = VK_NULL_HANDLE;
            VkResult r = vkCreateRenderPass2(c.device, &rpi, nullptr, &rp);
            if (r != want || rp != VK_NULL_HANDLE) {
                std::fprintf(stderr, "FAIL: %s -> %d (want %d) (%s:%d)\n",
                             msg, static_cast<int>(r),
                             static_cast<int>(want), __FILE__, __LINE__);
                ++g_failures;
            }
            if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        };

        // Null feedback pointers.
        VkRenderPassCreationFeedbackCreateInfoEXT rp_fb{};
        rp_fb.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT;
        rp_fb.pRenderPassFeedback = nullptr;
        try_rp2(&rp_fb, VK_ERROR_INITIALIZATION_FAILED,
                "null pRenderPassFeedback rejected");
        VkRenderPassSubpassFeedbackCreateInfoEXT sub_fb{};
        sub_fb.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT;
        sub_fb.pSubpassFeedback = nullptr;
        sub.pNext = &sub_fb;
        try_rp2(nullptr, VK_ERROR_INITIALIZATION_FAILED,
                "null pSubpassFeedback rejected");
        sub.pNext = nullptr;

        // Non-boolean disallowMerging values.
        VkRenderPassCreationControlEXT rp_ctl{};
        rp_ctl.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
        rp_ctl.disallowMerging = static_cast<VkBool32>(2);
        try_rp2(&rp_ctl, VK_ERROR_INITIALIZATION_FAILED,
                "non-boolean render-pass disallowMerging rejected");
        VkRenderPassCreationControlEXT sub_ctl{};
        sub_ctl.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
        sub_ctl.disallowMerging = static_cast<VkBool32>(2);
        sub.pNext = &sub_ctl;
        try_rp2(nullptr, VK_ERROR_INITIALIZATION_FAILED,
                "non-boolean subpass disallowMerging rejected");
        sub.pNext = nullptr;

        // Duplicate structures in render-pass and subpass chains.
        VkRenderPassCreationControlEXT rp_ctl2 = rp_ctl;
        rp_ctl.disallowMerging = VK_FALSE;
        rp_ctl.pNext = &rp_ctl2;
        rp_ctl2.pNext = nullptr;
        try_rp2(&rp_ctl, VK_ERROR_INITIALIZATION_FAILED,
                "duplicate render-pass CreationControl rejected");
        rp_ctl.pNext = nullptr;
        VkRenderPassCreationFeedbackInfoEXT rp_out{};
        rp_fb.pRenderPassFeedback = &rp_out;
        VkRenderPassCreationFeedbackCreateInfoEXT rp_fb2 = rp_fb;
        rp_fb.pNext = &rp_fb2;
        rp_fb2.pNext = nullptr;
        try_rp2(&rp_fb, VK_ERROR_INITIALIZATION_FAILED,
                "duplicate render-pass CreationFeedbackCreateInfo rejected");
        rp_fb.pNext = nullptr;

        sub_ctl.disallowMerging = VK_FALSE;
        VkRenderPassCreationControlEXT sub_ctl2 = sub_ctl;
        sub_ctl.pNext = &sub_ctl2;
        sub_ctl2.pNext = nullptr;
        sub.pNext = &sub_ctl;
        try_rp2(nullptr, VK_ERROR_INITIALIZATION_FAILED,
                "duplicate subpass CreationControl rejected");
        sub.pNext = nullptr;
        VkRenderPassSubpassFeedbackInfoEXT sub_out{};
        sub_fb.pSubpassFeedback = &sub_out;
        VkRenderPassSubpassFeedbackCreateInfoEXT sub_fb2 = sub_fb;
        sub_fb.pNext = &sub_fb2;
        sub_fb2.pNext = nullptr;
        sub.pNext = &sub_fb;
        try_rp2(nullptr, VK_ERROR_INITIALIZATION_FAILED,
                "duplicate subpass FeedbackCreateInfo rejected");
        sub.pNext = nullptr;

        // Unknown and wrongly placed pNext structures.
        VkBaseInStructure unknown{};
        unknown.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        unknown.pNext = nullptr;
        try_rp2(&unknown, VK_ERROR_FEATURE_NOT_PRESENT,
                "unknown render-pass pNext rejected");
        try_rp2(&sub_fb, VK_ERROR_FEATURE_NOT_PRESENT,
                "subpass feedback structure misplaced on render pass "
                "rejected");
        sub_fb.pNext = nullptr;
        sub.pNext = &rp_fb;  // rp_fb has non-NULL output pointer
        try_rp2(nullptr, VK_ERROR_FEATURE_NOT_PRESENT,
                "render-pass feedback structure misplaced on subpass "
                "rejected");
        sub.pNext = nullptr;

        // VkRenderPassCreationControlEXT / feedback belong only to
        // VkRenderPassCreateInfo2; the legacy vkCreateRenderPass path
        // rejects them.
        VkSubpassDescription legacy_sub{};
        legacy_sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        legacy_sub.colorAttachmentCount = 1;
        VkAttachmentReference legacy_ref{0,
                                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        legacy_sub.pColorAttachments = &legacy_ref;
        VkAttachmentDescription legacy_att{};
        legacy_att.format = VK_FORMAT_R8G8B8A8_UNORM;
        legacy_att.samples = VK_SAMPLE_COUNT_1_BIT;
        legacy_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        legacy_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        legacy_att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        legacy_att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        legacy_att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        legacy_att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderPassCreateInfo rp1{};
        rp1.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rp1.attachmentCount = 1;
        rp1.pAttachments = &legacy_att;
        rp1.subpassCount = 1;
        rp1.pSubpasses = &legacy_sub;
        rp1.pNext = &rp_ctl;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rp1, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "vkCreateRenderPass rejects CreationControl pNext");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        rp1.pNext = &rp_fb;
        rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rp1, nullptr, &rp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "vkCreateRenderPass rejects feedback create info "
                      "pNext");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    }

    std::printf("subpass_merge_feedback contract PASS\n");
}

// VK_EXT_load_store_op_none: render-pass validation and direct-write contract
// ---------------------------------------------------------------------------
void test_load_store_op_none(Ctx& c) {
    constexpr VkAttachmentLoadOp kLoadNone =
        VK_ATTACHMENT_LOAD_OP_NONE_EXT;
    constexpr VkAttachmentStoreOp kStoreNone =
        VK_ATTACHMENT_STORE_OP_NONE_EXT;

    // Spec 1, single advertisement, no feature struct (enabled extension-only
    // in Ctx::init on this Vulkan 1.1 device).
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n,
                                             exts.data());
        uint32_t matches = 0;
        bool spec1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_load_store_op_none") == 0) {
                ++matches;
                spec1 = e.specVersion == 1;
            }
        EXPECT(matches == 1 && spec1,
               "VK_EXT_load_store_op_none advertised once at spec version 1");
    }

    auto color_desc = [&](VkAttachmentLoadOp load, VkAttachmentStoreOp store,
                          VkAttachmentLoadOp sload,
                          VkAttachmentStoreOp sstore) {
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = load;
        att.storeOp = store;
        att.stencilLoadOp = sload;
        att.stencilStoreOp = sstore;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        return att;
    };
    auto try_color_rp = [&](VkAttachmentLoadOp load,
                            VkAttachmentStoreOp store,
                            VkAttachmentLoadOp sload,
                            VkAttachmentStoreOp sstore,
                            VkImageLayout init = VK_IMAGE_LAYOUT_UNDEFINED,
                            VkImageLayout ref_layout =
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VkImageLayout final =
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        -> VkResult {
        VkAttachmentDescription att = color_desc(load, store, sload, sstore);
        att.initialLayout = init;
        att.finalLayout = final;
        VkAttachmentReference ref{0, ref_layout};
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
        VkResult r = vkCreateRenderPass(c.device, &rpi, nullptr, &rp);
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        return r;
    };

    // Positive validation matrix: color, depth/stencil aspects, input-only
    // first use, resolve attachments, and render-pass 2.
    EXPECT_RESULT(try_color_rp(kLoadNone, kStoreNone, kLoadNone, kStoreNone),
                  VK_SUCCESS,
                  "color attachment LOAD/STORE NONE_EXT accepted");
    EXPECT_RESULT(try_color_rp(VK_ATTACHMENT_LOAD_OP_CLEAR, kStoreNone,
                               kLoadNone, kStoreNone),
                  VK_SUCCESS,
                  "color attachment LOAD_OP_CLEAR + STORE_OP_NONE_EXT accepted");
    EXPECT_RESULT(try_color_rp(kLoadNone, VK_ATTACHMENT_STORE_OP_STORE,
                               kLoadNone, kStoreNone),
                  VK_SUCCESS,
                  "color attachment LOAD_OP_NONE_EXT + STORE accepted");
    EXPECT_RESULT(try_color_rp(kLoadNone, kStoreNone, kLoadNone, kStoreNone,
                               VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_GENERAL),
                  VK_SUCCESS,
                  "LOAD_OP_NONE_EXT allows initialLayout UNDEFINED with "
                  "GENERAL first use");

    // Invalid enum values in every load/store field are still rejected.
    EXPECT_RESULT(try_color_rp(static_cast<VkAttachmentLoadOp>(99),
                               kStoreNone, kLoadNone, kStoreNone),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "invalid loadOp rejected alongside NONE_EXT");
    EXPECT_RESULT(try_color_rp(kLoadNone, static_cast<VkAttachmentStoreOp>(99),
                               kLoadNone, kStoreNone),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "invalid storeOp rejected alongside NONE_EXT");
    EXPECT_RESULT(try_color_rp(kLoadNone, kStoreNone,
                               static_cast<VkAttachmentLoadOp>(99),
                               kStoreNone),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "invalid stencilLoadOp rejected alongside NONE_EXT");
    EXPECT_RESULT(try_color_rp(kLoadNone, kStoreNone, kLoadNone,
                               static_cast<VkAttachmentStoreOp>(99)),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "invalid stencilStoreOp rejected alongside NONE_EXT");

    // RenderPass2 path.
    {
        VkAttachmentDescription2 att{};
        att.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = kLoadNone;
        att.storeOp = kStoreNone;
        att.stencilLoadOp = kLoadNone;
        att.stencilStoreOp = kStoreNone;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference2 ref{};
        ref.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
        ref.attachment = 0;
        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkSubpassDescription2 sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass2(c.device, &rpi, nullptr, &rp),
                      VK_SUCCESS,
                      "vkCreateRenderPass2 accepts LOAD/STORE NONE_EXT");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    }

    // Depth/stencil combined and depth-only attachment descriptions.
    auto try_ds_rp = [&](VkFormat fmt, VkAttachmentLoadOp load,
                         VkAttachmentStoreOp store,
                         VkAttachmentLoadOp sload,
                         VkAttachmentStoreOp sstore,
                         VkImageLayout init, VkImageLayout fin) -> VkResult {
        VkAttachmentDescription att{};
        att.format = fmt;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = load;
        att.storeOp = store;
        att.stencilLoadOp = sload;
        att.stencilStoreOp = sstore;
        att.initialLayout = init;
        att.finalLayout = fin;
        VkAttachmentReference ref{0,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.pDepthStencilAttachment = &ref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkResult r = vkCreateRenderPass(c.device, &rpi, nullptr, &rp);
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
        return r;
    };
    EXPECT_RESULT(try_ds_rp(VK_FORMAT_D24_UNORM_S8_UINT, kLoadNone, kStoreNone,
                            kLoadNone, kStoreNone,
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                  VK_SUCCESS,
                  "D24S8 load/store and stencil load/store NONE_EXT accepted");
    EXPECT_RESULT(try_ds_rp(VK_FORMAT_D24_UNORM_S8_UINT, kLoadNone,
                            VK_ATTACHMENT_STORE_OP_STORE,
                            VK_ATTACHMENT_LOAD_OP_LOAD, kStoreNone,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                  VK_SUCCESS,
                  "D24S8 mixed depth NONE_EXT / stencil LOAD / depth STORE / "
                  "stencil NONE_EXT accepted");
    EXPECT_RESULT(try_ds_rp(VK_FORMAT_D32_SFLOAT, kLoadNone, kStoreNone,
                            kLoadNone, kStoreNone,
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                  VK_SUCCESS,
                  "D32 depth-only attachment accepts NONE_EXT with ignored "
                  "stencil ops");

    // Input attachment first use: LOAD_OP_NONE_EXT is accepted (only CLEAR is
    // forbidden for input-only first use), while invalid input layouts and
    // CLEAR input-only first use still reject.
    {
        auto try_input_rp = [&](VkAttachmentLoadOp load, VkImageLayout iref_layout,
                                VkImageLayout final) -> VkResult {
            VkAttachmentDescription att = color_desc(
                load, VK_ATTACHMENT_STORE_OP_STORE, kLoadNone, kStoreNone);
            att.finalLayout = final;
            VkAttachmentReference iref{0, iref_layout};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.inputAttachmentCount = 1;
            sub.pInputAttachments = &iref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            VkResult r = vkCreateRenderPass(c.device, &rpi, nullptr, &rp);
            if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
            return r;
        };
        EXPECT_RESULT(try_input_rp(kLoadNone,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                      VK_SUCCESS,
                      "input-only first use accepts LOAD_OP_NONE_EXT");
        EXPECT_RESULT(try_input_rp(kLoadNone,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input attachment layout rules still reject "
                      "COLOR_ATTACHMENT_OPTIMAL");
        EXPECT_RESULT(try_input_rp(VK_ATTACHMENT_LOAD_OP_CLEAR,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "input-only first use still rejects LOAD_OP_CLEAR");
    }

    // Resolve attachment descriptions accept NONE_EXT in all load/store
    // fields (the spec has no VUID forbidding NONE on resolve attachments),
    // while invalid enum values on the resolve attachment still reject.
    {
        VkAttachmentDescription atts[2] = {
            color_desc(kLoadNone, kStoreNone, kLoadNone, kStoreNone),
            color_desc(kLoadNone, kStoreNone, kLoadNone, kStoreNone)};
        atts[0].samples = VK_SAMPLE_COUNT_4_BIT;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        VkAttachmentReference cref{0,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference rref{1,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pResolveAttachments = &rref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_SUCCESS,
                      "MSAA color + resolve attachments accept NONE_EXT");
        if (rp) {
            vkDestroyRenderPass(c.device, rp, nullptr);
            rp = VK_NULL_HANDLE;
        }
        atts[1].storeOp = static_cast<VkAttachmentStoreOp>(99);
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "invalid resolve storeOp still rejected");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    }

    // Multi-subpass render pass accepts NONE_EXT.
    {
        VkAttachmentDescription att =
            color_desc(kLoadNone, kStoreNone, kLoadNone, kStoreNone);
        VkAttachmentReference ref{0,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subs[2]{};
        for (auto& sub : subs) {
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;
        }
        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = 1;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        VkRenderPass rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(c.device, &rpi, nullptr, &rp),
                      VK_SUCCESS,
                      "multi-subpass render pass accepts NONE_EXT");
        if (rp) vkDestroyRenderPass(c.device, rp, nullptr);
    }

    // ---- Execution: color attachment preserve/draw contract --------------
    const uint32_t W = 8, H = 8;
    std::vector<uint8_t> seed(W * H * 4);
    for (size_t i = 0; i < seed.size(); ++i)
        seed[i] = static_cast<uint8_t>((i * 37u + 0x11u) & 0xFFu);
    Image color = c.make_image(
        VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, 1, 1,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0);
    VkImageView cview = c.make_view(
        color.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);

    auto make_fb = [&](VkRenderPass rp,
                       const std::vector<VkImageView>& views) -> VkFramebuffer {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = static_cast<uint32_t>(views.size());
        fbi.pAttachments = views.data();
        fbi.width = W;
        fbi.height = H;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        return fb;
    };
    auto make_color_rp = [&](VkAttachmentLoadOp load,
                             VkAttachmentStoreOp store,
                             VkImageLayout init,
                             VkImageLayout final) -> VkRenderPass {
        VkAttachmentDescription att =
            color_desc(load, store, kLoadNone, kStoreNone);
        att.initialLayout = init;
        att.finalLayout = final;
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
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
        return rp;
    };
    auto run_no_draw_color = [&](VkAttachmentLoadOp load,
                                 VkAttachmentStoreOp store,
                                 VkImageLayout init, uint32_t clear_count,
                                 const VkClearValue* clear) {
        c.fill_image(color, seed);
        VkRenderPass rp = make_color_rp(
            load, store, init, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkFramebuffer fb = make_fb(rp, {cview});
        c.begin();
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        rbi.clearValueCount = clear_count;
        rbi.pClearValues = clear;
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        return c.map_image(color, seed.size());
    };

    {
        std::vector<uint8_t> got = run_no_draw_color(
            kLoadNone, kStoreNone, VK_IMAGE_LAYOUT_UNDEFINED, 0, nullptr);
        EXPECT(got == seed,
               "LOAD_OP_NONE_EXT + STORE_OP_NONE_EXT without draws preserves "
               "attachment bytes");
        write_dump("ls_none_color_preserve.bin", got);
    }
    {
        VkClearValue clear{};
        clear.color.float32[0] = 1.0f;
        clear.color.float32[2] = 1.0f;
        clear.color.float32[3] = 1.0f;
        std::vector<uint8_t> got = run_no_draw_color(
            kLoadNone, VK_ATTACHMENT_STORE_OP_STORE,
            VK_IMAGE_LAYOUT_UNDEFINED, 1, &clear);
        EXPECT(got == seed,
               "LOAD_OP_NONE_EXT does not clear when a clear value is "
               "supplied");
        write_dump("ls_none_color_load_preserve.bin", got);
    }
    {
        std::vector<uint8_t> got = run_no_draw_color(
            VK_ATTACHMENT_LOAD_OP_LOAD, kStoreNone,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, nullptr);
        EXPECT(got == seed,
               "STORE_OP_NONE_EXT without draws preserves loaded attachment "
               "bytes");
        write_dump("ls_none_color_store_preserve.bin", got);
    }

    // Full-screen draw with NONE load/store: direct-render contract (written
    // attachments keep the rendered values, a permitted DONT_CARE outcome for
    // STORE_OP_NONE_EXT when values were written).
    {
        VkRenderPass rp_draw = make_color_rp(
            kLoadNone, kStoreNone, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkShaderModule vs = make_module(c.device, "provoking.vert.spv");
        VkShaderModule fs = make_module(c.device, "provoking.frag.spv");
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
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
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, static_cast<float>(W),
                      static_cast<float>(H), 0, 1};
        VkRect2D sc{{0, 0}, {W, H}};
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
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = pl;
        gp.renderPass = rp_draw;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, &pipe));
        Vertex verts[6] = {
            {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{1, -1, 0, 1}, {0, 1, 0, 1}},
            {{-1, 1, 0, 1}, {0, 1, 0, 1}},  {{-1, 1, 0, 1}, {0, 1, 0, 1}},
            {{1, -1, 0, 1}, {0, 1, 0, 1}},  {{1, 1, 0, 1}, {0, 1, 0, 1}},
        };
        Buffer vb = c.make_buffer(sizeof verts,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        c.write_buffer(vb, verts, sizeof verts);
        auto run_draw = [&](VkRenderPass rp) {
            std::vector<uint8_t> blue(W * H * 4);
            for (size_t i = 0; i < W * H; ++i) {
                blue[i * 4 + 0] = 0x20;
                blue[i * 4 + 1] = 0x30;
                blue[i * 4 + 2] = 0x40;
                blue[i * 4 + 3] = 0xFF;
            }
            c.fill_image(color, blue);
            VkFramebuffer fb = make_fb(rp, {cview});
            c.begin();
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {W, H}};
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &off);
            vkCmdDraw(c.cb, 6, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            c.submit();
            vkDestroyFramebuffer(c.device, fb, nullptr);
            return c.map_image(color, blue.size());
        };
        auto is_green = [&](const std::vector<uint8_t>& got) {
            bool ok = true;
            for (size_t i = 0; i < W * H; ++i) {
                const uint8_t* p = got.data() + i * 4;
                if (p[0] != 0 || p[1] != 255 || p[2] != 0 || p[3] != 255)
                    ok = false;
            }
            return ok;
        };
        std::vector<uint8_t> got = run_draw(rp_draw);
        EXPECT(is_green(got),
               "full-screen draw with LOAD_OP_NONE_EXT + STORE_OP_NONE_EXT "
               "writes rendered values");
        write_dump("ls_none_draw.bin", got);
        VkRenderPass rp_store = make_color_rp(
            VK_ATTACHMENT_LOAD_OP_LOAD, kStoreNone,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        got = run_draw(rp_store);
        EXPECT(is_green(got),
               "full-screen draw with LOAD + STORE_OP_NONE_EXT keeps direct "
               "rendered values (DONT_CARE outcome)");
        write_dump("ls_none_store_draw.bin", got);
        vkDestroyRenderPass(c.device, rp_store, nullptr);
        c.destroy_buffer(vb);
        vkDestroyPipeline(c.device, pipe, nullptr);
        vkDestroyPipelineLayout(c.device, pl, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyRenderPass(c.device, rp_draw, nullptr);
    }

    // ---- Execution: D24S8 combined depth/stencil -------------------------
    {
        Image ds = c.make_image(
            VK_IMAGE_TYPE_2D, VK_FORMAT_D24_UNORM_S8_UINT, {W, H, 1}, 1, 1,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0);
        std::vector<uint8_t> ds_seed(W * H * 4);
        for (size_t i = 0; i < ds_seed.size(); ++i)
            ds_seed[i] = static_cast<uint8_t>((i * 29u + 0x5Du) & 0xFFu);
        VkImageView dview = c.make_view(
            ds.image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_D24_UNORM_S8_UINT,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0,
            1);
        auto run_ds = [&](VkAttachmentLoadOp load, VkAttachmentStoreOp store,
                          VkAttachmentLoadOp sload,
                          VkAttachmentStoreOp sstore, VkImageLayout init,
                          uint32_t clear_count,
                          const VkClearValue* clear) {
            c.fill_image(ds, ds_seed);
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_D24_UNORM_S8_UINT;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = load;
            att.storeOp = store;
            att.stencilLoadOp = sload;
            att.stencilStoreOp = sstore;
            att.initialLayout = init;
            att.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference dref{
                0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
            VkFramebuffer fb = make_fb(rp, {dview});
            c.begin();
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {W, H}};
            rbi.clearValueCount = clear_count;
            rbi.pClearValues = clear;
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(c.cb);
            c.submit();
            vkDestroyFramebuffer(c.device, fb, nullptr);
            vkDestroyRenderPass(c.device, rp, nullptr);
            return c.map_image(ds, ds_seed.size());
        };
        std::vector<uint8_t> got = run_ds(
            kLoadNone, kStoreNone, kLoadNone, kStoreNone,
            VK_IMAGE_LAYOUT_UNDEFINED, 0, nullptr);
        EXPECT(got == ds_seed,
               "D24S8 LOAD/STORE and stencil NONE_EXT without draws preserves "
               "both aspects");
        write_dump("ls_none_ds_preserve.bin", got);
        VkClearValue clear{};
        clear.depthStencil.depth = 0.25f;
        clear.depthStencil.stencil = 0x5A;
        got = run_ds(kLoadNone, kStoreNone, VK_ATTACHMENT_LOAD_OP_CLEAR,
                     kStoreNone,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 1,
                     &clear);
        bool ds_ok = true;
        for (size_t i = 0; i < W * H; ++i) {
            const uint8_t* p = got.data() + i * 4;
            const uint8_t* s = ds_seed.data() + i * 4;
            if (p[0] != s[0] || p[1] != s[1] || p[2] != s[2] ||
                p[3] != 0x5A)
                ds_ok = false;
        }
        EXPECT(ds_ok,
               "stencilLoadOp CLEAR with depth LOAD_OP_NONE_EXT clears only "
               "the stencil aspect");
        write_dump("ls_none_ds_stencil_clear.bin", got);
        vkDestroyImageView(c.device, dview, nullptr);
        c.destroy_image(ds);
    }

    // ---- Execution: multi-subpass preservation ---------------------------
    {
        c.fill_image(color, seed);
        VkAttachmentDescription att =
            color_desc(kLoadNone, kStoreNone, kLoadNone, kStoreNone);
        VkAttachmentReference ref{0,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subs[2]{};
        for (auto& sub : subs) {
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;
        }
        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = 1;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 2;
        rpi.pSubpasses = subs;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
        VkFramebuffer fb = make_fb(rp, {cview});
        c.begin();
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {W, H}};
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdNextSubpass(c.cb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        c.submit();
        std::vector<uint8_t> got = c.map_image(color, seed.size());
        EXPECT(got == seed,
               "multi-subpass LOAD/STORE NONE_EXT without draws preserves "
               "attachment bytes");
        write_dump("ls_none_subpass_preserve.bin", got);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
    }

    vkDestroyImageView(c.device, cview, nullptr);
    c.destroy_image(color);
    std::printf("load_store_op_none contract PASS\n");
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
    test_separate_stencil_usage(c);
    test_maintenance3(c);
    test_mutable_descriptor_graphics(c);
    test_image_2d_view_of_3d(c);
    test_load_store_op_none(c);
    test_subpass_merge_feedback(c);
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
