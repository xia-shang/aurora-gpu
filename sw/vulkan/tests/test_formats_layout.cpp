// Vulkan 1.1 promoted format/layout extensions: VK_KHR_image_format_list
// (VkImageFormatListCreateInfo, mutable-format views, extended usage and
// view usage), VK_KHR_relaxed_block_layout, and the bounded
// VK_KHR_maintenance1/2 image-view interactions on host RefBackend and the
// RTL SimBackend.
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

#include "../src/backend/astc_decode.h"
#include "../../../tests/astc_test_blocks.h"

extern "C" int aurora_icd_live_objects(void);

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

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

bool dump_enabled(std::string* dir) {
    const char* d = std::getenv("AURORA_VK_FORMATS_OUT");
    if (!d || !*d) return false;
    *dir = d;
    return true;
}

void write_dump(const std::string& dir, const char* name,
                const std::vector<uint8_t>& data) {
    if (dir.empty()) return;
    std::string path = dir + "/" + name;
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot write dump %s\n", path.c_str());
        ++g_failures;
        return;
    }
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
}

bool has_extension(const std::vector<VkExtensionProperties>& exts,
                   const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::string backend;

    bool init() {
        CHECK(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        CHECK(count == 1, "one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        const char* b = std::getenv("AURORA_VK_BACKEND");
        backend = b ? b : "ref";

        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        const char* wanted[] = {
            "VK_KHR_image_format_list",
            "VK_KHR_relaxed_block_layout",
            "VK_KHR_maintenance1",
            "VK_KHR_maintenance2",
            "VK_EXT_rgba10x6_formats",
            "VK_EXT_astc_decode_mode",
            "VK_EXT_image_compression_control",
        };
        bool all_exts = true;
        for (const char* w : wanted)
            if (!has_extension(exts, w)) {
                std::fprintf(stderr, "missing extension %s\n", w);
                all_exts = false;
            }
        CHECK(all_exts, "format/layout promoted extensions advertised");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT rgba10x6{};
        rgba10x6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        rgba10x6.formatRgba10x6WithoutYCbCrSampler = VK_TRUE;
        VkPhysicalDeviceImageCompressionControlFeaturesEXT icc_feature{};
        icc_feature.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        icc_feature.imageCompressionControl = VK_TRUE;
        rgba10x6.pNext = &icc_feature;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &rgba10x6;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount =
            static_cast<uint32_t>(sizeof(wanted) / sizeof(wanted[0]));
        dci.ppEnabledExtensionNames = wanted;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        if (!device) return false;
        vkGetDeviceQueue(device, 0, 0, &queue);
        PFN_vkVoidFunction p = vkGetDeviceProcAddr(device,
                                                    "vkTrimCommandPoolKHR");
        CHECK(p != nullptr, "maintenance1 vkTrimCommandPoolKHR resolves");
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

    VkShaderModule shader(const std::string& name) {
        std::vector<uint8_t> blob =
            read_file(std::string(AURORA_SPV_DIR) + "/" + name);
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = blob.size();
        si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        VkShaderModule m = VK_NULL_HANDLE;
        if (blob.empty() || (blob.size() % 4) != 0) {
            std::fprintf(stderr, "FAIL: missing/invalid shader %s\n",
                         name.c_str());
            ++g_failures;
            return m;
        }
        VK_CHECK(vkCreateShaderModule(device, &si, nullptr, &m));
        return m;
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
    ai.memoryTypeIndex = c.mem_type(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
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

void write_buffer(Ctx& c, Buffer& b, const void* data, size_t size) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memcpy(p, data, std::min<size_t>(size, static_cast<size_t>(b.size)));
    vkUnmapMemory(c.device, b.memory);
}

std::vector<uint8_t> read_buffer(Ctx& c, Buffer& b, size_t size) {
    std::vector<uint8_t> out(size, 0);
    void* p = nullptr;
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &p));
    std::memcpy(out.data(), p, std::min<size_t>(size, out.size()));
    vkUnmapMemory(c.device, b.memory);
    return out;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
};

VkResult try_create_image(Ctx& c, VkFormat fmt, uint32_t w, uint32_t h,
                          VkImageUsageFlags usage, VkImageCreateFlags flags,
                          const std::vector<VkFormat>& list,
                          VkImageLayout initial, Image* out,
                          uint32_t samples = 1, uint32_t mips = 1,
                          uint32_t layers = 1,
                          VkImageType type = VK_IMAGE_TYPE_2D,
                          uint32_t depth = 1) {
    *out = Image{};
    VkImageFormatListCreateInfo fl{};
    fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    fl.viewFormatCount = static_cast<uint32_t>(list.size());
    fl.pViewFormats = list.empty() ? nullptr : list.data();
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.pNext = list.empty() ? nullptr : &fl;
    ci.flags = flags;
    ci.imageType = type;
    ci.format = fmt;
    ci.extent = {w, h, depth};
    ci.mipLevels = mips;
    ci.arrayLayers = layers;
    ci.samples = samples >= 8   ? VK_SAMPLE_COUNT_8_BIT
                 : samples >= 4 ? VK_SAMPLE_COUNT_4_BIT
                                : VK_SAMPLE_COUNT_1_BIT;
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
    out->width = w;
    out->height = h;
    return VK_SUCCESS;
}

Image make_image(Ctx& c, VkFormat fmt, uint32_t w, uint32_t h,
                 VkImageUsageFlags usage, VkImageCreateFlags flags,
                 const std::vector<VkFormat>& list,
                 VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED) {
    Image im{};
    VkResult r = try_create_image(c, fmt, w, h, usage, flags, list, initial,
                                  &im);
    CHECK(r == VK_SUCCESS, "valid image creation");
    return im;
}

void destroy_image(Ctx& c, Image& im) {
    if (im.image) vkDestroyImage(c.device, im.image, nullptr);
    if (im.memory) vkFreeMemory(c.device, im.memory, nullptr);
    im = {};
}

VkResult try_create_view(Ctx& c, const Image& im, VkFormat fmt,
                         const VkImageViewUsageCreateInfo* usage_info,
                         VkImageView* out) {
    *out = VK_NULL_HANDLE;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.pNext = usage_info;
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(c.device, &vi, nullptr, out);
}

VkImageView make_view(Ctx& c, const Image& im, VkFormat fmt,
                      bool with_usage = false,
                      VkImageUsageFlags usage = 0) {
    VkImageViewUsageCreateInfo ui{};
    ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    ui.usage = usage;
    VkImageView v = VK_NULL_HANDLE;
    VkResult r = try_create_view(c, im, fmt, with_usage ? &ui : nullptr, &v);
    CHECK(r == VK_SUCCESS, "valid image view creation");
    return v;
}

void upload_image(Ctx& c, Image& im, const std::vector<uint8_t>& bytes,
                  VkImageLayout final_layout) {
    Buffer src = make_buffer(c, bytes.size(),
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    write_buffer(c, src, bytes.data(), bytes.size());
    c.begin();
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.image = im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {im.width, im.height, 1};
    vkCmdCopyBufferToImage(c.cb, src.buffer, im.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    VkImageMemoryBarrier b2 = b;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = final_layout;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                       VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b2);
    c.submit();
    destroy_buffer(c, src);
}

std::vector<uint8_t> readback_image(Ctx& c, Image& im,
                                    VkImageLayout layout) {
    const size_t bytes = static_cast<size_t>(im.width) * im.height * 4u;
    Buffer dst = make_buffer(c, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    c.begin();
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {im.width, im.height, 1};
    vkCmdCopyImageToBuffer(c.cb, im.image, layout, dst.buffer, 1, &r);
    c.submit();
    std::vector<uint8_t> out = read_buffer(c, dst, bytes);
    destroy_buffer(c, dst);
    return out;
}

struct Compute {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;

    bool create(Ctx& c, const char* shader,
                const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = static_cast<uint32_t>(bindings.size());
        li.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(c.device, &li, nullptr, &dsl));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
        VkShaderModule mod = c.shader(shader);
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VK_CHECK(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, &pipe));
        vkDestroyShaderModule(c.device, mod, nullptr);
        VkDescriptorPoolSize sizes[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        };
        // Also cover the two storage-buffer bindings used by probes.
        VkDescriptorPoolSize all[4] = {
            sizes[0], sizes[1], sizes[2],
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
        };
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 4;
        dpi.pPoolSizes = all;
        VK_CHECK(vkCreateDescriptorPool(c.device, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dai, &set));
        return pipe != VK_NULL_HANDLE;
    }

    void destroy(Ctx& c) {
        if (pool) vkDestroyDescriptorPool(c.device, pool, nullptr);
        if (pipe) vkDestroyPipeline(c.device, pipe, nullptr);
        if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        *this = {};
    }
};

VkDescriptorSetLayoutBinding binding(uint32_t b, VkDescriptorType t,
                                     VkShaderStageFlags stage) {
    VkDescriptorSetLayoutBinding x{};
    x.binding = b;
    x.descriptorType = t;
    x.descriptorCount = 1;
    x.stageFlags = stage;
    return x;
}

VkSampler make_sampler(Ctx& c) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler s = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(c.device, &si, nullptr, &s));
    return s;
}

bool clear_format_matches(Ctx& c, const char* name, VkFormat fmt,
                          uint32_t w, uint32_t h,
                          const VkClearColorValue& clear,
                          const std::vector<uint8_t>& texel,
                          VkImageUsageFlags extra_usage = 0) {
    Image im{};
    const VkResult ir = try_create_image(
        c, fmt, w, h,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            extra_usage,
        0, {}, VK_IMAGE_LAYOUT_UNDEFINED, &im);
    if (ir != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: %s create -> %d\n", name,
                     static_cast<int>(ir));
        ++g_failures;
        return false;
    }
    const uint64_t bpp = texel.size();
    Buffer dst = make_buffer(c, static_cast<VkDeviceSize>(w) * h * bpp,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    c.begin();
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.image = im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
    vkCmdClearColorImage(c.cb, im.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                         &range);
    VkImageMemoryBarrier b2 = b;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b2);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(c.cb, im.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer,
                           1, &cp);
    c.submit();
    std::vector<uint8_t> got =
        read_buffer(c, dst, static_cast<size_t>(w) * h * bpp);
    int bad = 0;
    for (uint32_t i = 0; i < w * h; ++i) {
        if (std::memcmp(got.data() + i * bpp, texel.data(), bpp) != 0) {
            if (bad == 0) {
                std::fprintf(stderr, "FAIL: %s texel %u mismatch:", name, i);
                for (uint64_t k = 0; k < bpp; ++k)
                    std::fprintf(stderr, " %02x/%02x",
                                 got[i * bpp + k], texel[k]);
                std::fprintf(stderr, "\n");
            }
            ++bad;
        }
    }
    if (bad != 0) ++g_failures;
    destroy_buffer(c, dst);
    destroy_image(c, im);
    return bad == 0;
}

void clear_image_full(Ctx& c, Image& im, const VkClearColorValue& clear,
                      VkImageLayout final_layout) {
    c.begin();
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.image = im.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
    vkCmdClearColorImage(c.cb, im.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                         &range);
    VkImageMemoryBarrier b2 = b;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = final_layout;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                       VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b2);
    c.submit();
}

std::vector<uint8_t> sample_image(Ctx& c, const Image& img, VkFormat vfmt,
                                  bool with_usage,
                                  VkImageUsageFlags view_usage,
                                  VkSampler immutable_sampler =
                                      VK_NULL_HANDLE,
                                  const VkImageViewASTCDecodeModeEXT* decode =
                                      nullptr) {
    VkImageView view = VK_NULL_HANDLE;
    if (decode) {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = decode;
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = vfmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
    } else {
        view = make_view(c, img, vfmt, with_usage, view_usage);
    }
    VkSampler sampler = immutable_sampler ? immutable_sampler
                                          : make_sampler(c);
    Buffer out = make_buffer(c, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<VkDescriptorSetLayoutBinding> binds = {
        binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_SHADER_STAGE_COMPUTE_BIT)};
    if (immutable_sampler)
        binds[0].pImmutableSamplers = &immutable_sampler;
    Compute cu;
    cu.create(c, "format_list_sample.spv", binds);
    VkDescriptorImageInfo ii{};
    ii.sampler = immutable_sampler ? VK_NULL_HANDLE : sampler;
    ii.imageView = view;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out.buffer;
    bi.offset = 0;
    bi.range = out.size;
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = cu.set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &ii;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = cu.set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);

    c.begin();
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.layout,
                            0, 1, &cu.set, 0, nullptr);
    vkCmdDispatch(c.cb, 1, 1, 1);
    c.submit();
    std::vector<uint8_t> bytes = read_buffer(c, out, 64 * 16);
    destroy_buffer(c, out);
    if (!immutable_sampler)
        vkDestroySampler(c.device, sampler, nullptr);
    vkDestroyImageView(c.device, view, nullptr);
    cu.destroy(c);
    return bytes;
}

std::vector<uint8_t> storage_r32_read(Ctx& c, const Image& img,
                                      VkFormat vfmt, bool with_usage,
                                      VkImageUsageFlags view_usage) {
    VkImageView view =
        make_view(c, img, vfmt, with_usage, view_usage);
    Buffer out = make_buffer(c, 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Compute cu;
    cu.create(c, "format_storage_r32.spv",
              {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       VK_SHADER_STAGE_COMPUTE_BIT),
               binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                       VK_SHADER_STAGE_COMPUTE_BIT)});
    VkDescriptorImageInfo ii{};
    ii.imageView = view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out.buffer;
    bi.offset = 0;
    bi.range = out.size;
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = cu.set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &ii;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = cu.set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
    c.begin();
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.layout,
                            0, 1, &cu.set, 0, nullptr);
    vkCmdDispatch(c.cb, 1, 1, 1);
    c.submit();
    std::vector<uint8_t> bytes = read_buffer(c, out, 64 * 4);
    destroy_buffer(c, out);
    vkDestroyImageView(c.device, view, nullptr);
    cu.destroy(c);
    return bytes;
}

std::vector<uint8_t> storage_rgba8_copy(Ctx& c, const Image& src,
                                        VkFormat vfmt, bool with_usage,
                                        VkImageUsageFlags view_usage) {
    Image dst = make_image(c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
                           VK_IMAGE_USAGE_STORAGE_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                           {VK_FORMAT_R8G8B8A8_UNORM},
                           VK_IMAGE_LAYOUT_GENERAL);
    VkImageView src_view =
        make_view(c, src, vfmt, with_usage, view_usage);
    VkImageView dst_view =
        make_view(c, dst, VK_FORMAT_R8G8B8A8_UNORM, true,
                  VK_IMAGE_USAGE_STORAGE_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Compute cu;
    cu.create(c, "storage_image.spv",
              {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       VK_SHADER_STAGE_COMPUTE_BIT),
               binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                       VK_SHADER_STAGE_COMPUTE_BIT)});
    VkDescriptorImageInfo ii[2]{};
    ii[0].imageView = src_view;
    ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ii[1].imageView = dst_view;
    ii[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet writes[2]{};
    for (int i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = cu.set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &ii[i];
    }
    vkUpdateDescriptorSets(c.device, 2, writes, 0, nullptr);
    c.begin();
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.layout,
                            0, 1, &cu.set, 0, nullptr);
    vkCmdDispatch(c.cb, 1, 1, 1);
    c.submit();
    std::vector<uint8_t> out =
        readback_image(c, dst, VK_IMAGE_LAYOUT_GENERAL);
    vkDestroyImageView(c.device, src_view, nullptr);
    vkDestroyImageView(c.device, dst_view, nullptr);
    cu.destroy(c);
    destroy_image(c, dst);
    return out;
}

std::vector<uint8_t> relaxed_layout_compute(Ctx& c) {
    Buffer ub = make_buffer(c, 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    Buffer sb = make_buffer(c, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer ob = make_buffer(c, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<uint8_t> uinit(64, 0), sinit(64, 0);
    auto put = [](std::vector<uint8_t>& v, size_t off, float x) {
        std::memcpy(v.data() + off, &x, 4);
    };
    // UBO/SSBO relaxed offsets: vec3s at byte offsets 4..16 and 20..32.
    for (int i = 0; i < 3; ++i) {
        put(uinit, 4 + 4 * i, 1.0f + i);
        put(uinit, 20 + 4 * i, 4.0f + i);
        put(sinit, 4 + 4 * i, 7.0f + i);
        put(sinit, 20 + 4 * i, 10.0f + i);
    }
    write_buffer(c, ub, uinit.data(), uinit.size());
    write_buffer(c, sb, sinit.data(), sinit.size());
    Compute cu;
    cu.create(c, "relaxed_layout.spv",
              {binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                       VK_SHADER_STAGE_COMPUTE_BIT),
               binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                       VK_SHADER_STAGE_COMPUTE_BIT),
               binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                       VK_SHADER_STAGE_COMPUTE_BIT)});
    VkDescriptorBufferInfo bi[3]{};
    bi[0] = {ub.buffer, 0, ub.size};
    bi[1] = {sb.buffer, 0, sb.size};
    bi[2] = {ob.buffer, 0, ob.size};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = cu.set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i == 0
                                       ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                       : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(c.device, 3, writes, 0, nullptr);
    c.begin();
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cu.layout,
                            0, 1, &cu.set, 0, nullptr);
    vkCmdDispatch(c.cb, 1, 1, 1);
    c.submit();
    std::vector<uint8_t> out = read_buffer(c, ob, 64 * 16);
    destroy_buffer(c, ub);
    destroy_buffer(c, sb);
    destroy_buffer(c, ob);
    cu.destroy(c);
    return out;
}

struct DrawResult {
    bool ok = false;
    std::vector<uint8_t> bytes;
};

DrawResult draw_to_image(Ctx& c, Image& img, VkFormat vfmt,
                         bool with_usage, VkImageUsageFlags view_usage) {
    DrawResult res;
    VkImageView view = make_view(c, img, vfmt, with_usage, view_usage);
    if (!view) return res;
    VkAttachmentDescription att{};
    att.format = vfmt;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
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
    fbi.width = img.width;
    fbi.height = img.height;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));

    VkShaderModule vs = c.shader("format_list_draw.vert.spv");
    VkShaderModule fs = c.shader("format_list_draw.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1] = stages[0];
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    VkVertexInputBindingDescription bind{0, 16,
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attr{
        0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 1;
    vi.pVertexAttributeDescriptions = &attr;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, float(img.width), float(img.height), 0, 1};
    VkRect2D sc{{0, 0}, {img.width, img.height}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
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
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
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
    gp.layout = layout;
    gp.renderPass = rp;
    gp.subpass = 0;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &gp,
                                       nullptr, &pipe));

    const float verts[6 * 4] = {
        -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 0.0f, 1.0f,
        -1.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f,
        1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f,
    };
    Buffer vb = make_buffer(c, sizeof verts,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    write_buffer(c, vb, verts, sizeof verts);
    const size_t image_bytes =
        static_cast<size_t>(img.width) * img.height * 4u;
    Buffer dst = make_buffer(c, image_bytes,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    c.begin();
    VkClearValue clear{};
    clear.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {img.width, img.height}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.buffer, &zero);
    vkCmdDraw(c.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(c.cb);
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.image = img.image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &bar);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {img.width, img.height, 1};
    vkCmdCopyImageToBuffer(c.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer,
                           1, &r);
    c.submit();
    res.bytes = read_buffer(c, dst, image_bytes);
    res.ok = true;
    destroy_buffer(c, vb);
    destroy_buffer(c, dst);
    vkDestroyPipeline(c.device, pipe, nullptr);
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyShaderModule(c.device, vs, nullptr);
    vkDestroyShaderModule(c.device, fs, nullptr);
    vkDestroyFramebuffer(c.device, fb, nullptr);
    vkDestroyRenderPass(c.device, rp, nullptr);
    vkDestroyImageView(c.device, view, nullptr);
    return res;
}

}  // namespace

int main() {
    std::string dump_dir;
    dump_enabled(&dump_dir);
    Ctx c;
    if (!c.init()) {
        std::fprintf(stderr, "FAIL: context init\n");
        return 1;
    }

    // ---- extension / query / format-property argument validation --------
    {
        const VkImageCreateFlags flags =
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        VkImageFormatProperties ifp{};
        VK_CHECK(vkGetPhysicalDeviceImageFormatProperties(
            c.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_LINEAR,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, &ifp));
        CHECK(ifp.maxExtent.width >= 4096, "mutable format query limits");
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_2D,
                  VK_IMAGE_TILING_LINEAR,
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, flags, &ifp) ==
                  VK_SUCCESS,
              "extended-usage query accepts a compatible color view");
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_2D,
                  VK_IMAGE_TILING_LINEAR,
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, flags, &ifp) !=
                  VK_SUCCESS,
              "extended-usage query rejects unsupported depth usage");

        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
        info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        VkFormat good_list[] = {VK_FORMAT_R8G8B8A8_UNORM,
                                VK_FORMAT_R8G8B8A8_SRGB};
        VkImageFormatListCreateInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        fl.viewFormatCount = 2;
        fl.pViewFormats = good_list;
        info.pNext = &fl;
        VkImageFormatProperties2 ifp2{};
        ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                            &ifp2));
        CHECK(ifp2.imageFormatProperties.maxExtent.width >= 4096,
              "format-list query accepted");
        VkFormat bad_list[] = {VK_FORMAT_D32_SFLOAT};
        fl.viewFormatCount = 1;
        fl.pViewFormats = bad_list;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) != VK_SUCCESS,
              "incompatible format-list query rejected");
        VkFormat undef_list[] = {VK_FORMAT_UNDEFINED};
        fl.pViewFormats = undef_list;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) != VK_SUCCESS,
              "undefined format-list query rejected");
        fl.viewFormatCount = 2;
        fl.pViewFormats = good_list;
        info.flags = 0;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) != VK_SUCCESS,
              "multi-format list without MUTABLE_FORMAT rejected");
        info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        fl.viewFormatCount = 1;
        fl.pViewFormats = nullptr;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) != VK_SUCCESS,
              "null format-list pointer rejected");
        fl.viewFormatCount = 2;
        fl.pViewFormats = good_list;
        VkImageFormatListCreateInfo fl2 = fl;
        fl.pNext = &fl2;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) != VK_SUCCESS,
              "duplicate format-list pNext rejected");
        fl.pNext = nullptr;
        VkBaseInStructure bad_chain{};
        bad_chain.sType = static_cast<VkStructureType>(0x7fff0001);
        info.pNext = &bad_chain;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &info,
                                                        &ifp2) ==
                  VK_ERROR_FEATURE_NOT_PRESENT,
              "unknown query pNext rejected loudly");
        info.pNext = nullptr;

        // VK_EXT_separate_stencil_usage / core 1.2 query and image create.
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        VkPhysicalDeviceImageFormatInfo2 qsi{};
        qsi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        qsi.pNext = &su;
        qsi.format = VK_FORMAT_D24_UNORM_S8_UINT;
        qsi.type = VK_IMAGE_TYPE_2D;
        qsi.tiling = VK_IMAGE_TILING_OPTIMAL;
        qsi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        VkImageFormatProperties2 qp2{};
        qp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &qsi,
                                                        &qp2) == VK_SUCCESS,
              "separate stencil usage query accepted");
        qsi.pNext = &su;
        su.stencilUsage = VK_IMAGE_USAGE_SAMPLED_BIT;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(c.phys, &qsi,
                                                        &qp2) != VK_SUCCESS,
              "separate stencil usage query rejects unsupported format bit");
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        VkImageCreateInfo sii{};
        sii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        sii.pNext = &su;
        sii.imageType = VK_IMAGE_TYPE_2D;
        sii.format = VK_FORMAT_D24_UNORM_S8_UINT;
        sii.extent = {8, 8, 1};
        sii.mipLevels = 1;
        sii.arrayLayers = 1;
        sii.samples = VK_SAMPLE_COUNT_1_BIT;
        sii.tiling = VK_IMAGE_TILING_OPTIMAL;
        sii.usage = qsi.usage;
        sii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage su_img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &sii, nullptr, &su_img) == VK_SUCCESS &&
                  su_img != VK_NULL_HANDLE,
              "separate stencil usage image created");
        if (su_img) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = su_img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &v) ==
                          VK_SUCCESS &&
                      v != VK_NULL_HANDLE,
                  "separate stencil usage stencil view created");
            if (v) vkDestroyImageView(c.device, v, nullptr);
            VkImageViewUsageCreateInfo vu{};
            vu.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            vu.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            vi.pNext = &vu;
            v = VK_NULL_HANDLE;
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &v) !=
                          VK_SUCCESS &&
                      v == VK_NULL_HANDLE,
                  "stencil view using depth-only usage rejected");
            if (v) vkDestroyImageView(c.device, v, nullptr);
            vkDestroyImage(c.device, su_img, nullptr);
        }
        sii.format = VK_FORMAT_D32_SFLOAT;
        su_img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &sii, nullptr, &su_img) != VK_SUCCESS &&
                  su_img == VK_NULL_HANDLE,
              "separate stencil usage depth-only format rejected");
        if (su_img) vkDestroyImage(c.device, su_img, nullptr);
    }
    std::printf("formats_layout extension/feature contract PASS\n");

    // ---- VK_EXT_image_compression_control query/layout2 contract ---------
    {
        VkImageFormatProperties2 ifp2{};
        ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImageCompressionFixedRateFlagsEXT none_rate =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
        VkImageCompressionControlEXT ctl{};
        ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &none_rate;
        VkImageCompressionPropertiesEXT cprop{};
        cprop.sType =
            VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
        info.pNext = &ctl;
        ifp2.pNext = &cprop;
        CHECK(vkGetPhysicalDeviceImageFormatProperties2(
                  c.phys, &info, &ifp2) == VK_SUCCESS,
              "compression-control format query accepted");
        CHECK(cprop.imageCompressionFlags ==
                      VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
                  cprop.imageCompressionFixedRateFlags ==
                      VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
              "format query reports no fixed-rate compression support");
        for (VkImageCompressionFlagsEXT flag :
             {VK_IMAGE_COMPRESSION_DEFAULT_EXT,
              VK_IMAGE_COMPRESSION_DISABLED_EXT,
              VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT}) {
            ctl.flags = flag;
            ctl.compressionControlPlaneCount = 0;
            ctl.pFixedRateFlags = nullptr;
            cprop.imageCompressionFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
            cprop.imageCompressionFixedRateFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
            CHECK(vkGetPhysicalDeviceImageFormatProperties2(
                      c.phys, &info, &ifp2) == VK_SUCCESS,
                  "compression-control format query flag accepted");
            CHECK(cprop.imageCompressionFlags ==
                          VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
                      cprop.imageCompressionFixedRateFlags ==
                          VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
                  "no fixed-rate rates reported for every query mode");
        }

        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {4, 2, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        ctl.compressionControlPlaneCount = 0;
        ctl.pFixedRateFlags = nullptr;
        ii.pNext = &ctl;
        VkImage img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &ii, nullptr, &img) == VK_SUCCESS,
              "compression-control DISABLED image created");
        if (img) {
            VkImageSubresource plain{};
            plain.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            VkSubresourceLayout layout{};
            vkGetImageSubresourceLayout(c.device, img, &plain, &layout);
            VkImageSubresource2EXT sr{};
            sr.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_EXT;
            sr.imageSubresource = plain;
            VkImageCompressionPropertiesEXT applied{};
            applied.sType =
                VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
            applied.imageCompressionFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
            applied.imageCompressionFixedRateFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_8BPC_BIT_EXT;
            VkSubresourceLayout2EXT l2{};
            l2.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_EXT;
            l2.pNext = &applied;
            vkGetImageSubresourceLayout2EXT(c.device, img, &sr, &l2);
            CHECK(l2.subresourceLayout.offset == layout.offset &&
                      l2.subresourceLayout.size == layout.size &&
                      l2.subresourceLayout.rowPitch == layout.rowPitch &&
                      l2.subresourceLayout.arrayPitch == layout.arrayPitch &&
                      l2.subresourceLayout.depthPitch ==
                          layout.depthPitch,
                  "layout2 layout fields match legacy layout");
            CHECK(applied.imageCompressionFlags ==
                          VK_IMAGE_COMPRESSION_DISABLED_EXT &&
                      applied.imageCompressionFixedRateFlags ==
                          VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
                  "layout2 reports uncompressed DISABLED/NONE properties");
            vkDestroyImage(c.device, img, nullptr);
        }
        // Explicit FIXED_RATE_NONE is spec-valid and must still succeed.
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &none_rate;
        ii.pNext = &ctl;
        img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &ii, nullptr, &img) == VK_SUCCESS,
              "explicit NONE fixed-rate request creates uncompressed image");
        if (img) vkDestroyImage(c.device, img, nullptr);
        // Fixed-rate requests cannot be honored and fail loudly.
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT;
        ctl.compressionControlPlaneCount = 0;
        ctl.pFixedRateFlags = nullptr;
        img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &ii, nullptr, &img) ==
                      VK_ERROR_COMPRESSION_EXHAUSTED_EXT &&
                  img == VK_NULL_HANDLE,
              "FIXED_RATE_DEFAULT request rejected as exhausted");
        VkImageCompressionFixedRateFlagsEXT rate =
            VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &rate;
        img = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &ii, nullptr, &img) ==
                      VK_ERROR_COMPRESSION_EXHAUSTED_EXT &&
                  img == VK_NULL_HANDLE,
              "explicit fixed-rate request rejected as exhausted");
    }
    std::printf("formats_layout image compression control contract PASS\n");

    // ---- VK_EXT_rgba10x6_formats packed 10-bit RGBA layout/transfer ----
    {
        const VkFormat kFmt =
            VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16;
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, kFmt, &fp);
        CHECK(fp.linearTilingFeatures == need &&
                  fp.optimalTilingFeatures == need &&
                  fp.bufferFeatures == 0,
              "rgba10x6 bounded feature bits exact (no attachment/storage/"
              "vertex)");
        const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageFormatProperties ifp{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                  sampled, 0, &ifp) == VK_SUCCESS &&
                  ifp.maxExtent.width == 4096 &&
                  ifp.maxExtent.height == 4096 &&
                  ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256 &&
                  (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
                  (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
              "rgba10x6 2D single-mip/256-layer 4x/8x query");
        VkImageFormatProperties cube_ifp{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                  sampled, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                  &cube_ifp) == VK_SUCCESS &&
                  cube_ifp.maxMipLevels == 1 &&
                  cube_ifp.maxArrayLayers == 60 &&
                  cube_ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
              "rgba10x6 cube query bounded 1 mip/60 faces 1x");
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, kFmt, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_LINEAR,
                  sampled, 0, &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  vkGetPhysicalDeviceImageFormatProperties(
                      c.phys, kFmt, VK_IMAGE_TYPE_3D,
                      VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  vkGetPhysicalDeviceImageFormatProperties(
                      c.phys, kFmt, VK_IMAGE_TYPE_2D,
                      VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT, 0,
                      &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  vkGetPhysicalDeviceImageFormatProperties(
                      c.phys, kFmt, VK_IMAGE_TYPE_2D,
                      VK_IMAGE_TILING_LINEAR,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
              "rgba10x6 1D/3D/storage/attachment queries rejected");

        Image im{};
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &im) == VK_SUCCESS,
              "rgba10x6 4x2 linear 2D image created");
        if (im.image) {
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(c.device, im.image, &mr);
            CHECK(mr.size == 4u * 2u * 8u && mr.alignment == 16,
                  "rgba10x6 memory requirements exact 8 bytes/texel");
            VkSubresourceLayout lay{};
            VkImageSubresource sr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
            vkGetImageSubresourceLayout(c.device, im.image, &sr, &lay);
            CHECK(lay.offset == 0 && lay.rowPitch == 4u * 8u &&
                      lay.size == 4u * 2u * 8u &&
                      lay.arrayPitch == 4u * 2u * 8u &&
                      lay.depthPitch == 4u * 2u * 8u,
                  "rgba10x6 subresource layout tightly packed 8 bytes/texel");
            std::vector<uint8_t> data(4 * 2 * 8);
            for (size_t i = 0; i < data.size(); ++i)
                data[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
            upload_image(c, im, data, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            Buffer rb = make_buffer(c, data.size(),
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            c.begin();
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 2, 1};
            vkCmdCopyImageToBuffer(c.cb, im.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.buffer, 1, &r);
            c.submit();
            const std::vector<uint8_t> got =
                read_buffer(c, rb, data.size());
            CHECK(got == data, "rgba10x6 linear transfer/readback exact");
            destroy_buffer(c, rb);

            // Blit-source role: decode the packed 10-bit UNORM texels into
            // RGBA8_UNORM destination bytes.
            Image dst8{};
            const VkImageUsageFlags bi_usage =
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            const bool blit_ok =
                try_create_image(c, VK_FORMAT_R8G8B8A8_UNORM, 4, 2, bi_usage,
                                 0, {}, VK_IMAGE_LAYOUT_GENERAL,
                                 &dst8) == VK_SUCCESS;
            if (blit_ok) {
                Buffer ob = make_buffer(c, 4 * 2 * 4,
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                c.begin();
                VkImageBlit bl{};
                bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bl.srcOffsets[1] = {4, 2, 1};
                bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bl.dstOffsets[1] = {4, 2, 1};
                vkCmdBlitImage(c.cb, im.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst8.image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                               VK_FILTER_NEAREST);
                VkBufferImageCopy br{};
                br.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                br.imageExtent = {4, 2, 1};
                vkCmdCopyImageToBuffer(c.cb, dst8.image,
                                       VK_IMAGE_LAYOUT_GENERAL, ob.buffer, 1,
                                       &br);
                c.submit();
                const std::vector<uint8_t> got8 =
                    read_buffer(c, ob, 4 * 2 * 4);
                std::vector<uint8_t> want8(4 * 2 * 4, 0);
                for (size_t px = 0; px < 8; ++px) {
                    for (size_t ch = 0; ch < 4; ++ch) {
                        const uint32_t raw =
                            (static_cast<uint32_t>(data[px * 8 + ch * 2]) |
                             (static_cast<uint32_t>(
                                  data[px * 8 + ch * 2 + 1])
                              << 8)) >>
                            6 & 0x3FFu;
                        const float f = static_cast<float>(
                            static_cast<double>(raw) / 1023.0);
                        const uint8_t code =
                            !(f > 0.0f)
                                ? 0
                                : (f >= 1.0f
                                       ? 255
                                       : static_cast<uint8_t>(
                                             std::lround(f * 255.0f)));
                        want8[px * 4 + ch] = code;
                    }
                }
                CHECK(got8 == want8,
                      "rgba10x6 blit source -> RGBA8_UNORM exact decode");
                destroy_buffer(c, ob);
            } else {
                CHECK(false, "rgba10x6 blit destination image created");
            }
            destroy_image(c, dst8);
        }
        destroy_image(c, im);

        // Shape/usage and mutable-format list compatibility negatives.
        Image tmp{};
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 2, 1) ==
                  VK_ERROR_FEATURE_NOT_PRESENT,
              "rgba10x6 mipLevels=2 rejected");
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 2) ==
                  VK_SUCCESS,
              "rgba10x6 arrayLayers=2 accepted");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_create_image(c, kFmt, 4, 4, sampled,
                               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 6) ==
                  VK_SUCCESS,
              "rgba10x6 6-face cube-compatible image accepted");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_create_image(c, kFmt, 4, 4, sampled,
                               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 12) ==
                  VK_SUCCESS,
              "rgba10x6 12-layer cube-array image accepted");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_create_image(c, kFmt, 4, 4, sampled, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 257) !=
                  VK_SUCCESS,
              "rgba10x6 arrayLayers=257 rejected");
        CHECK(try_create_image(c, kFmt, 4, 4, sampled,
                               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 5) !=
                  VK_SUCCESS,
              "rgba10x6 cube-compatible 5 layers rejected");
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp, 1, 1, 1,
                               VK_IMAGE_TYPE_3D, 1) != VK_SUCCESS,
              "rgba10x6 3D image creation rejected");
        CHECK(try_create_image(c, kFmt, 4, 2,
                               VK_IMAGE_USAGE_STORAGE_BIT, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp) != VK_SUCCESS,
              "rgba10x6 storage image rejected");
        CHECK(try_create_image(c, kFmt, 4, 2,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp) != VK_SUCCESS,
              "rgba10x6 colour attachment image rejected");
        const auto mut = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, mut,
                               {VK_FORMAT_R8G8B8A8_UNORM},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp) != VK_SUCCESS,
              "rgba10x6 incompatible 4-byte view format list rejected");
        CHECK(try_create_image(c, kFmt, 4, 2, sampled, mut,
                               {VK_FORMAT_R16G16B16A16_UNORM},
                               VK_IMAGE_LAYOUT_UNDEFINED, &tmp) == VK_SUCCESS,
              "rgba10x6 compatible 8-byte view format list accepted");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_create_image(c, VK_FORMAT_R16G16B16A16_UNORM, 4, 2, sampled,
                               mut, {kFmt}, VK_IMAGE_LAYOUT_UNDEFINED,
                               &tmp) == VK_SUCCESS,
              "64-bit image with rgba10x6 view format list accepted");
        if (tmp.image) destroy_image(c, tmp);
        VkImageView badv = VK_NULL_HANDLE;
        Image plain = make_image(c, kFmt, 4, 2, sampled, 0, {});
        CHECK(try_create_view(c, plain, VK_FORMAT_R16G16B16A16_UNORM, nullptr,
                              &badv) != VK_SUCCESS,
              "rgba10x6 non-mutable image rejects other 8-byte view format");
        destroy_image(c, plain);
    }
    std::printf("formats_layout rgba10x6 format/layout/transfer PASS\n");

    // ---- image creation format-list / mutable / extended usage matrix ---
    {
        Image tmp{};
        auto try_img = [&](VkFormat fmt, VkImageUsageFlags usage,
                           VkImageCreateFlags flags,
                           const std::vector<VkFormat>& list,
                           VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED) {
            return try_create_image(c, fmt, 8, 8, usage, flags, list, layout,
                                    &tmp);
        };
        const auto mut = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        const auto ext = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT;
        // null pViewFormats can only be built directly, not via helper.
        {
            VkImageFormatListCreateInfo fl{};
            fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
            fl.viewFormatCount = 1;
            fl.pViewFormats = nullptr;
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.pNext = &fl;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {8, 8, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_LINEAR;
            ci.usage = sampled;
            ci.flags = mut;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage out = VK_NULL_HANDLE;
            CHECK(vkCreateImage(c.device, &ci, nullptr, &out) != VK_SUCCESS,
                  "null pViewFormats rejected");
        }
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled, mut,
                      {VK_FORMAT_UNDEFINED}) != VK_SUCCESS,
              "undefined view format rejected");
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled, mut,
                      {VK_FORMAT_D32_SFLOAT}) != VK_SUCCESS,
              "incompatible view format rejected");
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled, mut,
                      {VK_FORMAT_R8G8B8A8_SNORM}) == VK_SUCCESS,
              "mandatory compatible-class SNORM view format accepted");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled, 0,
                      {VK_FORMAT_R8G8B8A8_UNORM,
                       VK_FORMAT_R8G8B8A8_SRGB}) != VK_SUCCESS,
              "multi-format list requires MUTABLE_FORMAT");
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled, mut,
                      {VK_FORMAT_R8G8B8A8_UNORM}) == VK_SUCCESS,
              "mutable format list image accepts");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_img(VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      mut, {VK_FORMAT_R32_UINT,
                            VK_FORMAT_R8G8B8A8_UNORM}) == VK_SUCCESS,
              "mandatory R32_UINT colour usage accepted without EXTENDED_USAGE");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_img(VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      mut | ext, {VK_FORMAT_R32_UINT,
                                  VK_FORMAT_R8G8B8A8_UNORM}) == VK_SUCCESS,
              "R32_UINT color usage accepted with EXTENDED_USAGE");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_img(VK_FORMAT_R8G8B8A8_SRGB,
                      VK_IMAGE_USAGE_STORAGE_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      mut | ext, {VK_FORMAT_R8G8B8A8_SRGB,
                                  VK_FORMAT_R8G8B8A8_UNORM}) == VK_SUCCESS,
              "sRGB image STORAGE accepted via compatible UNORM view");
        if (tmp.image) destroy_image(c, tmp);
        CHECK(try_img(VK_FORMAT_R8G8B8A8_SRGB,
                      VK_IMAGE_USAGE_STORAGE_BIT, mut | ext,
                      {VK_FORMAT_R8G8B8A8_SRGB}) != VK_SUCCESS,
              "extended usage still rejects no-view-format support");
        CHECK(try_img(VK_FORMAT_R8G8B8A8_UNORM, sampled,
                      mut | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT,
                      {VK_FORMAT_R8G8B8A8_UNORM}) != VK_SUCCESS,
              "block-texel-view-compatible bit rejected loudly");
        {
            VkBaseInStructure bad{};
            bad.sType = static_cast<VkStructureType>(0x7fff0002);
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.pNext = &bad;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R8G8B8A8_UNORM;
            ci.extent = {8, 8, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_LINEAR;
            ci.usage = sampled;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage out = VK_NULL_HANDLE;
            CHECK(vkCreateImage(c.device, &ci, nullptr, &out) ==
                      VK_ERROR_FEATURE_NOT_PRESENT,
                  "unknown image pNext rejected loudly");
        }
    }
    std::printf("formats_layout image format list/query validation PASS\n");

    // ---- mutable view / usage override validation -----------------------
    {
        const auto mut = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        const auto ext = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        Image plain = make_image(c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                 0, {});
        VkImageView iv = VK_NULL_HANDLE;
        CHECK(try_create_view(c, plain, VK_FORMAT_R8G8B8A8_SRGB, nullptr,
                              &iv) != VK_SUCCESS,
              "view format change without MUTABLE_FORMAT rejected");
        CHECK(try_create_view(c, plain, VK_FORMAT_R8G8B8A8_UNORM, nullptr,
                              &iv) == VK_SUCCESS,
              "matching view format accepted");
        if (iv) vkDestroyImageView(c.device, iv, nullptr);

        Image with_list = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            mut, {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB});
        CHECK(try_create_view(c, with_list, VK_FORMAT_R8G8B8A8_SRGB, nullptr,
                              &iv) == VK_SUCCESS,
              "view in explicit format list accepted");
        if (iv) vkDestroyImageView(c.device, iv, nullptr);
        CHECK(try_create_view(c, with_list, VK_FORMAT_R32_UINT, nullptr,
                              &iv) != VK_SUCCESS,
              "compatible format absent from list rejected");
        Image excl_list = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            mut, {VK_FORMAT_R8G8B8A8_SRGB});
        CHECK(try_create_view(c, excl_list, VK_FORMAT_R8G8B8A8_UNORM, nullptr,
                              &iv) != VK_SUCCESS,
              "image format omitted from format list rejected for view");
        CHECK(try_create_view(c, excl_list, VK_FORMAT_R8G8B8A8_SRGB, nullptr,
                              &iv) == VK_SUCCESS,
              "listed format view accepted");
        if (iv) vkDestroyImageView(c.device, iv, nullptr);

        Image no_list = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_STORAGE_BIT,
            mut, {});
        {
            VkImageViewUsageCreateInfo ui{};
            ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            ui.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            CHECK(try_create_view(c, no_list, VK_FORMAT_R32_UINT, &ui, &iv) ==
                      VK_SUCCESS,
                  "compatible mutable view without list accepted");
            if (iv) vkDestroyImageView(c.device, iv, nullptr);
            CHECK(try_create_view(c, no_list, VK_FORMAT_R32_UINT, nullptr,
                                  &iv) == VK_SUCCESS,
                  "mandatory R32_UINT storage view usage accepted");
            if (iv) vkDestroyImageView(c.device, iv, nullptr);
        }
        CHECK(try_create_view(c, no_list, VK_FORMAT_R16_UNORM, nullptr, &iv) !=
                  VK_SUCCESS,
              "incompatible-size mutable view rejected");
        CHECK(try_create_view(c, no_list, VK_FORMAT_D32_SFLOAT, nullptr,
                              &iv) != VK_SUCCESS,
              "depth format mutable view rejected");

        Image ext_img = make_image(
            c, VK_FORMAT_R32_UINT, 8, 8,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            mut | ext, {VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM});
        {
            VkImageViewUsageCreateInfo ui{};
            ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            ui.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            CHECK(try_create_view(c, ext_img, VK_FORMAT_R32_UINT, &ui, &iv) ==
                      VK_SUCCESS,
                  "valid view usage subset accepted");
            if (iv) vkDestroyImageView(c.device, iv, nullptr);
            ui.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            CHECK(try_create_view(c, ext_img, VK_FORMAT_R32_UINT, &ui, &iv) ==
                      VK_SUCCESS,
                  "mandatory R32_UINT colour-attachment view usage accepted");
            if (iv) vkDestroyImageView(c.device, iv, nullptr);
            ui.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            CHECK(try_create_view(c, ext_img, VK_FORMAT_R8G8B8A8_UNORM, &ui,
                                  &iv) != VK_SUCCESS,
                  "view usage absent from image usage rejected");
            ui.usage = 0;
            CHECK(try_create_view(c, ext_img, VK_FORMAT_R8G8B8A8_UNORM, &ui,
                                  &iv) != VK_SUCCESS,
                  "zero view usage rejected");
            VkImageViewUsageCreateInfo ui2 = ui;
            ui.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            ui.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            ui.pNext = &ui2;
            CHECK(try_create_view(c, ext_img, VK_FORMAT_R8G8B8A8_UNORM, &ui,
                                  &iv) != VK_SUCCESS,
                  "duplicate view usage pNext rejected");
            ui.pNext = nullptr;
            VkBaseInStructure bad{};
            bad.sType = static_cast<VkStructureType>(0x7fff0003);
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &bad;
            vi.image = ext_img.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &iv) ==
                      VK_ERROR_FEATURE_NOT_PRESENT,
                  "unknown view pNext rejected loudly");
        }
        destroy_image(c, ext_img);
        destroy_image(c, no_list);
        destroy_image(c, excl_list);
        destroy_image(c, with_list);
        destroy_image(c, plain);
    }
    {
        VkSampler null_s = VK_NULL_HANDLE;
        VkDescriptorSetLayoutBinding b =
            binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    VK_SHADER_STAGE_COMPUTE_BIT);
        b.pImmutableSamplers = &null_s;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &b;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorSetLayout(c.device, &li, nullptr, &dsl) !=
                  VK_SUCCESS,
              "null immutable sampler rejected loudly");
        VkSampler s = make_sampler(c);
        b.pImmutableSamplers = &s;
        CHECK(vkCreateDescriptorSetLayout(c.device, &li, nullptr, &dsl) ==
                  VK_SUCCESS,
              "immutable sampler descriptor layout accepted");
        if (dsl) vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        vkDestroySampler(c.device, s, nullptr);
    }
    std::printf("formats_layout mutable view/extended usage validation PASS\n");

    // ---- clear-value conversion matrix across every clearable family -----
    {
        VkClearColorValue cf{}, cu{}, cs{};
        auto chk = [&](const char* name, VkFormat fmt,
                       const VkClearColorValue& clear,
                       std::vector<uint8_t> want,
                       VkImageUsageFlags extra = 0) {
            CHECK(clear_format_matches(c, name, fmt, 2, 2, clear, want,
                                       extra),
                  name);
        };
        cf.float32[0] = 0.5f; cf.float32[1] = cf.float32[2] =
            cf.float32[3] = 0.0f;
        chk("clear R8_UNORM float", VK_FORMAT_R8_UNORM, cf, {0x80});
        cu.uint32[0] = 0xAB;
        chk("clear R8_UINT", VK_FORMAT_R8_UINT, cu, {0xAB});
        cs.int32[0] = -2;
        chk("clear R8_SINT", VK_FORMAT_R8_SINT, cs, {0xFE});
        cf.float32[0] = 0.25f; cf.float32[1] = 0.75f;
        chk("clear R8G8_UNORM", VK_FORMAT_R8G8_UNORM, cf, {0x40, 0xBF});
        cf.float32[0] = 0.5f;
        chk("clear R16_UNORM", VK_FORMAT_R16_UNORM, cf, {0x00, 0x80});
        cu.uint32[0] = 0x1234;
        chk("clear R16_UINT", VK_FORMAT_R16_UINT, cu, {0x34, 0x12});
        cs.int32[0] = -2;
        chk("clear R16_SINT", VK_FORMAT_R16_SINT, cs, {0xFE, 0xFF});
        cf.float32[0] = 1.5f;
        chk("clear R16_SFLOAT", VK_FORMAT_R16_SFLOAT, cf, {0x00, 0x3E});
        cf.float32[0] = 1.0f; cf.float32[1] = 2.0f;
        chk("clear R16G16_SFLOAT", VK_FORMAT_R16G16_SFLOAT, cf,
            {0x00, 0x3C, 0x00, 0x40});
        cu.uint32[0] = 0x1234; cu.uint32[1] = 0xABCD;
        chk("clear R16G16_UINT", VK_FORMAT_R16G16_UINT, cu,
            {0x34, 0x12, 0xCD, 0xAB});
        cs.int32[0] = -1; cs.int32[1] = -2;
        chk("clear R16G16_SINT", VK_FORMAT_R16G16_SINT, cs,
            {0xFF, 0xFF, 0xFE, 0xFF});
        cf.float32[0] = 0.5f; cf.float32[1] = 0.25f;
        cf.float32[2] = 0.75f; cf.float32[3] = 1.0f;
        chk("clear RGBA16_UNORM storage family",
            VK_FORMAT_R16G16B16A16_SFLOAT, cf,
            {0x00, 0x38, 0x00, 0x34, 0x00, 0x3A, 0x00, 0x3C});
        cf.float32[0] = 1.0f; cf.float32[1] = 2.0f;
        cf.float32[2] = 3.0f; cf.float32[3] = 4.0f;
        chk("clear RGBA16_SFLOAT",
            VK_FORMAT_R16G16B16A16_SFLOAT, cf,
            {0x00, 0x3C, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44});
        cu.uint32[0] = 1; cu.uint32[1] = 2;
        cu.uint32[2] = 3; cu.uint32[3] = 4;
        chk("clear RGBA16_UINT", VK_FORMAT_R16G16B16A16_UINT, cu,
            {1, 0, 2, 0, 3, 0, 4, 0});
        cs.int32[0] = -1; cs.int32[1] = -2;
        cs.int32[2] = -3; cs.int32[3] = -4;
        chk("clear RGBA16_SINT", VK_FORMAT_R16G16B16A16_SINT, cs,
            {0xFF, 0xFF, 0xFE, 0xFF, 0xFD, 0xFF, 0xFC, 0xFF});
        cu.uint32[0] = 0xDEADBEEFu;
        chk("clear R32_UINT", VK_FORMAT_R32_UINT, cu,
            {0xEF, 0xBE, 0xAD, 0xDE});
        cs.int32[0] = -5;
        chk("clear R32_SINT", VK_FORMAT_R32_SINT, cs,
            {0xFB, 0xFF, 0xFF, 0xFF});
        cf.float32[0] = 3.5f;
        chk("clear R32_SFLOAT", VK_FORMAT_R32_SFLOAT, cf,
            {0x00, 0x00, 0x60, 0x40});
        cf.float32[0] = 0.25f; cf.float32[1] = 0.5f;
        cf.float32[2] = 0.75f; cf.float32[3] = 1.0f;
        chk("clear RGBA8_UNORM", VK_FORMAT_R8G8B8A8_UNORM, cf,
            {0x40, 0x80, 0xBF, 0xFF});
        chk("clear BGRA8_UNORM external order", VK_FORMAT_B8G8R8A8_UNORM,
            cf, {0xBF, 0x80, 0x40, 0xFF});
        cf.float32[0] = 0.0f; cf.float32[1] = 1.0f;
        cf.float32[2] = 0.0f; cf.float32[3] = 0.5f;
        chk("clear RGBA8_SRGB", VK_FORMAT_R8G8B8A8_SRGB, cf,
            {0x00, 0xFF, 0x00, 0x80});
        cu.uint32[0] = 1; cu.uint32[1] = 2;
        cu.uint32[2] = 3; cu.uint32[3] = 4;
        chk("clear RGBA8_UINT", VK_FORMAT_R8G8B8A8_UINT, cu,
            {1, 2, 3, 4});
        cs.int32[0] = -1; cs.int32[1] = -2;
        cs.int32[2] = -3; cs.int32[3] = -4;
        chk("clear RGBA8_SINT", VK_FORMAT_R8G8B8A8_SINT, cs,
            {0xFF, 0xFE, 0xFD, 0xFC});
        cf.float32[0] = 1.25f; cf.float32[1] = -2.5f;
        cf.float32[2] = 0.5f; cf.float32[3] = 1.0f;
        chk("clear RGBA32F", VK_FORMAT_R32G32B32A32_SFLOAT, cf,
            {0x00, 0x00, 0xA0, 0x3F, 0x00, 0x00, 0x20, 0xC0,
             0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x80, 0x3F},
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    }
    std::printf("formats_layout clear format matrix PASS\n");

    // ---- multi-mip/array clears, partial-mip views, layered clearAttachments
    {
        const uint32_t W = 8, H = 8, M = 4, L = 2;
        Image im{};
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        const VkResult ir = try_create_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, W, H, usage, 0, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &im, 1, M, L);
        CHECK(ir == VK_SUCCESS, "multi-mip/layer clear image created");
        if (ir == VK_SUCCESS) {
            uint32_t mip_bytes[M] = {};
            uint32_t total = 0;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t mw = std::max(1u, W >> m);
                const uint32_t mh = std::max(1u, H >> m);
                mip_bytes[m] = mw * mh * 4u;
                total += mip_bytes[m];
            }
            Buffer dst = make_buffer(c, static_cast<VkDeviceSize>(total) * L,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkClearColorValue ca{};
            ca.float32[0] = 0.25f; ca.float32[1] = 0.5f;
            ca.float32[2] = 0.75f; ca.float32[3] = 1.0f;
            VkClearColorValue cb{};
            cb.float32[0] = 0.5f; cb.float32[1] = 0.25f;
            cb.float32[2] = 1.0f; cb.float32[3] = 1.0f;
            const VkImageSubresourceRange all{
                VK_IMAGE_ASPECT_COLOR_BIT, 0, M, 0, L};
            const VkImageSubresourceRange upper{
                VK_IMAGE_ASPECT_COLOR_BIT, 2, 2, 1, 1};
            c.begin();
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.image = im.image;
            b.subresourceRange = all;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b);
            vkCmdClearColorImage(c.cb, im.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &ca, 1, &all);
            vkCmdClearColorImage(c.cb, im.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &cb, 1, &upper);
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b);
            uint32_t off = 0;
            for (uint32_t l = 0; l < L; ++l)
                for (uint32_t m = 0; m < M; ++m) {
                    VkBufferImageCopy cp{};
                    cp.bufferOffset = off;
                    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l,
                                           1};
                    cp.imageExtent = {std::max(1u, W >> m),
                                      std::max(1u, H >> m), 1};
                    vkCmdCopyImageToBuffer(
                        c.cb, im.image,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer, 1,
                        &cp);
                    off += mip_bytes[m];
                }
            c.submit();
            std::vector<uint8_t> got =
                read_buffer(c, dst, static_cast<size_t>(total) * L);
            bool exact = true;
            const uint8_t want_a[4] = {64, 128, 191, 255};
            const uint8_t want_b[4] = {128, 64, 255, 255};
            uint32_t pos = 0;
            for (uint32_t l = 0; l < L; ++l)
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t mw = std::max(1u, W >> m);
                    const uint32_t mh = std::max(1u, H >> m);
                    const uint8_t* want =
                        (l == 1 && m >= 2) ? want_b : want_a;
                    for (uint32_t i = 0; i < mw * mh; ++i)
                        if (std::memcmp(got.data() + pos + i * 4, want,
                                        4) != 0)
                            exact = false;
                    pos += mip_bytes[m];
                }
            CHECK(exact,
                  "vkCmdClearColorImage multi-mip/array ranges exact");
            destroy_buffer(c, dst);

            // Non-sampled array views may select a partial mip range.
            VkImageView partial_view = VK_NULL_HANDLE;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = im.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, L};
            const VkResult pvr = vkCreateImageView(
                c.device, &vi, nullptr, &partial_view);
            CHECK(pvr == VK_SUCCESS,
                  "non-sampled array view with partial mip range accepted");
            if (partial_view)
                vkDestroyImageView(c.device, partial_view, nullptr);

            // Layered framebuffer clearAttachments broadcast across layers.
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_R8G8B8A8_UNORM;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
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
            VkImageView fb_view = VK_NULL_HANDLE;
            VkImageViewCreateInfo fvi{};
            fvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            fvi.image = im.image;
            fvi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            fvi.format = VK_FORMAT_R8G8B8A8_UNORM;
            fvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, L};
            VK_CHECK(vkCreateImageView(c.device, &fvi, nullptr, &fb_view));
            VkFramebuffer fb = VK_NULL_HANDLE;
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &fb_view;
            fbi.width = W;
            fbi.height = H;
            fbi.layers = L;
            VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
            VkClearAttachment clr{};
            clr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            clr.colorAttachment = 0;
            clr.clearValue.color.float32[0] = 0.125f;
            clr.clearValue.color.float32[1] = 0.375f;
            clr.clearValue.color.float32[2] = 0.625f;
            clr.clearValue.color.float32[3] = 1.0f;
            VkClearRect rect{};
            rect.rect = {{0, 0}, {W, H}};
            rect.baseArrayLayer = 0;
            rect.layerCount = L;
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {W, H}};
            VkClearValue rpcv{};
            rpcv.color.float32[3] = 1.0f;
            rbi.clearValueCount = 1;
            rbi.pClearValues = &rpcv;
            c.begin();
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdClearAttachments(c.cb, 1, &clr, 1, &rect);
            vkCmdEndRenderPass(c.cb);
            VkImageMemoryBarrier post{};
            post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post.image = im.image;
            post.subresourceRange = all;
            post.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            post.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            post.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &post);
            Buffer out = make_buffer(c, W * H * 4u * L,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkBufferImageCopy cp{};
            cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, L};
            cp.imageExtent = {W, H, 1};
            vkCmdCopyImageToBuffer(c.cb, im.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   out.buffer, 1, &cp);
            c.submit();
            std::vector<uint8_t> layer_bytes =
                read_buffer(c, out, W * H * 4u * L);
            bool layer_ok = true;
            const uint8_t want_c[4] = {32, 96, 159, 255};
            for (uint32_t l = 0; l < L; ++l)
                for (uint32_t i = 0; i < W * H; ++i)
                    if (std::memcmp(layer_bytes.data() + (l * W * H + i) * 4,
                                    want_c, 4) != 0)
                        layer_ok = false;
            CHECK(layer_ok,
                  "layered framebuffer vkCmdClearAttachments clears all layers");
            destroy_buffer(c, out);
            vkDestroyFramebuffer(c.device, fb, nullptr);
            vkDestroyImageView(c.device, fb_view, nullptr);
            vkDestroyRenderPass(c.device, rp, nullptr);
        }
        destroy_image(c, im);
    }
    std::printf("formats_layout multi-mip/layer clear and clearAttachments "
                "PASS\n");

    // ---- 3D multi-mip clear + cube-compatible view clearAttachments -----
    {
        const uint32_t W = 4, H = 4, D = 3, M = 2;
        Image im{};
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkResult ir = try_create_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, W, H, usage, 0, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &im, 1, M, 1,
            VK_IMAGE_TYPE_3D, D);
        CHECK(ir == VK_SUCCESS, "3D multi-mip clear image created");
        if (ir == VK_SUCCESS) {
            const uint32_t m0 = W * H * D * 4u;
            const uint32_t m1 = (W >> 1) * (H >> 1) * 1u * 4u;
            Buffer dst = make_buffer(c, m0 + m1,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkClearColorValue ca{};
            ca.float32[0] = 0.25f; ca.float32[1] = 0.5f;
            ca.float32[2] = 0.75f; ca.float32[3] = 1.0f;
            VkClearColorValue cb{};
            cb.float32[0] = 1.0f; cb.float32[1] = 0.25f;
            cb.float32[2] = 0.5f; cb.float32[3] = 1.0f;
            const VkImageSubresourceRange all{
                VK_IMAGE_ASPECT_COLOR_BIT, 0, M, 0, 1};
            const VkImageSubresourceRange top{
                VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1};
            c.begin();
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.image = im.image;
            b.subresourceRange = all;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b);
            vkCmdClearColorImage(c.cb, im.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &ca, 1, &all);
            vkCmdClearColorImage(c.cb, im.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &cb, 1, &top);
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b);
            VkBufferImageCopy cp0{};
            cp0.bufferOffset = 0;
            cp0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp0.imageExtent = {W, H, D};
            vkCmdCopyImageToBuffer(c.cb, im.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst.buffer, 1, &cp0);
            VkBufferImageCopy cp1{};
            cp1.bufferOffset = m0;
            cp1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
            cp1.imageExtent = {W >> 1, H >> 1, 1};
            vkCmdCopyImageToBuffer(c.cb, im.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst.buffer, 1, &cp1);
            c.submit();
            std::vector<uint8_t> got = read_buffer(c, dst, m0 + m1);
            bool ok3d = true;
            const uint8_t wa[4] = {64, 128, 191, 255};
            const uint8_t wb[4] = {255, 64, 128, 255};
            for (uint32_t i = 0; i < W * H * D; ++i)
                if (std::memcmp(got.data() + i * 4, wa, 4) != 0)
                    ok3d = false;
            for (uint32_t i = 0; i < (W >> 1) * (H >> 1); ++i)
                if (std::memcmp(got.data() + m0 + i * 4, wb, 4) != 0)
                    ok3d = false;
            CHECK(ok3d,
                  "3D multi-mip vkCmdClearColorImage clears all z slices and mips");
            destroy_buffer(c, dst);
        }
        destroy_image(c, im);

        // Cube-compatible image (6 layers) attached as a CUBE view to a
        // layered framebuffer; vkCmdClearAttachments clears every face.
        const uint32_t S = 4, L = 6;
        Image cube{};
        const VkImageUsageFlags cube_usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const VkResult cr = try_create_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, S, S, cube_usage,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, {},
            VK_IMAGE_LAYOUT_UNDEFINED, &cube, 1, 1, L);
        CHECK(cr == VK_SUCCESS, "cube-compatible 6-layer image created");
        if (cr == VK_SUCCESS) {
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_R8G8B8A8_UNORM;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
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
            VkImageView cube_view = VK_NULL_HANDLE;
            VkImageViewCreateInfo cvi{};
            cvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            cvi.image = cube.image;
            cvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            cvi.format = VK_FORMAT_R8G8B8A8_UNORM;
            cvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, L};
            const VkResult cvr = vkCreateImageView(c.device, &cvi, nullptr,
                                                   &cube_view);
            CHECK(cvr == VK_SUCCESS, "cube view accepted for clear");
            VkFramebuffer fb = VK_NULL_HANDLE;
            if (cvr == VK_SUCCESS) {
                VkFramebufferCreateInfo fbi{};
                fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbi.renderPass = rp;
                fbi.attachmentCount = 1;
                fbi.pAttachments = &cube_view;
                fbi.width = S;
                fbi.height = S;
                fbi.layers = L;
                VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
            }
            if (fb) {
                VkClearAttachment clr{};
                clr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                clr.colorAttachment = 0;
                clr.clearValue.color.float32[0] = 0.5f;
                clr.clearValue.color.float32[1] = 0.25f;
                clr.clearValue.color.float32[2] = 0.75f;
                clr.clearValue.color.float32[3] = 1.0f;
                VkClearRect rect{};
                rect.rect = {{0, 0}, {S, S}};
                rect.baseArrayLayer = 0;
                rect.layerCount = L;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = rp;
                rbi.framebuffer = fb;
                rbi.renderArea = {{0, 0}, {S, S}};
                Buffer out = make_buffer(c, S * S * 4u * L,
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                c.begin();
                vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdClearAttachments(c.cb, 1, &clr, 1, &rect);
                vkCmdEndRenderPass(c.cb);
                VkBufferImageCopy cp{};
                cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, L};
                cp.imageExtent = {S, S, 1};
                vkCmdCopyImageToBuffer(c.cb, cube.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       out.buffer, 1, &cp);
                c.submit();
                std::vector<uint8_t> got = read_buffer(c, out, S * S * 4u * L);
                bool cube_ok = true;
                const uint8_t want[4] = {128, 64, 191, 255};
                for (uint32_t l = 0; l < L; ++l)
                    for (uint32_t i = 0; i < S * S; ++i)
                        if (std::memcmp(got.data() + (l * S * S + i) * 4,
                                        want, 4) != 0)
                            cube_ok = false;
                CHECK(cube_ok,
                      "cube view layered vkCmdClearAttachments clears all 6 faces");
                destroy_buffer(c, out);
                vkDestroyFramebuffer(c.device, fb, nullptr);
            }
            if (cube_view)
                vkDestroyImageView(c.device, cube_view, nullptr);
            vkDestroyRenderPass(c.device, rp, nullptr);
        }
        destroy_image(c, cube);
    }
    std::printf("formats_layout 3D clear and cube clearAttachments PASS\n");

    // ---- mutable-format sampling compute --------------------------------
    {
        std::vector<uint8_t> raw(8 * 8 * 4);
        for (uint32_t y = 0; y < 8; ++y)
            for (uint32_t x = 0; x < 8; ++x) {
                uint8_t* p = raw.data() + (y * 8 + x) * 4;
                p[0] = static_cast<uint8_t>(128 + x * 3);
                p[1] = static_cast<uint8_t>(64 + y * 5);
                p[2] = static_cast<uint8_t>(200 - x * 2);
                p[3] = 255;
            }
        Image mut_img = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB});
        upload_image(c, mut_img, raw,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        Image native_img = make_image(
            c, VK_FORMAT_R8G8B8A8_SRGB, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0,
            {});
        upload_image(c, native_img, raw,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        std::vector<uint8_t> out_srgb_mut =
            sample_image(c, mut_img, VK_FORMAT_R8G8B8A8_SRGB, true,
                         VK_IMAGE_USAGE_SAMPLED_BIT);
        std::vector<uint8_t> out_srgb_native =
            sample_image(c, native_img, VK_FORMAT_R8G8B8A8_SRGB, false, 0);
        std::vector<uint8_t> out_unorm_mut =
            sample_image(c, mut_img, VK_FORMAT_R8G8B8A8_UNORM, false, 0);
        CHECK(out_srgb_mut == out_srgb_native,
              "mutable sRGB view sampling matches native sRGB image");
        CHECK(out_srgb_mut != out_unorm_mut,
              "mutable sRGB and UNORM views decode differently");
        float lane0[4] = {};
        std::memcpy(lane0, out_srgb_mut.data(), sizeof lane0);
        const float expect_r = std::pow(128.0f / 255.0f, 2.2f);
        CHECK(std::fabs(lane0[0] - expect_r) < 0.02f,
              "sRGB view sampled value is sRGB-decoded");
        float unorm0[4] = {};
        std::memcpy(unorm0, out_unorm_mut.data(), sizeof unorm0);
        CHECK(std::fabs(unorm0[0] - 128.0f / 255.0f) < 1e-4f,
              "UNORM view sampled value is linear");
        {
            VkSampler imm = make_sampler(c);
            std::vector<uint8_t> out_imm = sample_image(
                c, mut_img, VK_FORMAT_R8G8B8A8_UNORM, false, 0, imm);
            vkDestroySampler(c.device, imm, nullptr);
            CHECK(out_imm == out_unorm_mut,
                  "immutable sampler output matches bound sampler");
        }
        write_dump(dump_dir, "sample_srgb_mutable.bin", out_srgb_mut);
        write_dump(dump_dir, "sample_srgb_native.bin", out_srgb_native);
        write_dump(dump_dir, "sample_unorm_mutable.bin", out_unorm_mut);
        destroy_image(c, native_img);
        destroy_image(c, mut_img);
    }
    std::printf("formats_layout mutable sampling compute PASS\n");

    // ---- VK_EXT_astc_decode_mode view/decode contract --------------------
    {
        const AstcTestBlock* tb = nullptr;
        for (const AstcTestBlock& b : kAstcTestBlocks)
            if (std::strcmp(b.name, "cem8_mixed_4x4") == 0) tb = &b;
        CHECK(tb != nullptr, "ASTC decode-mode test block present");
        std::vector<uint8_t> blk(16, 0);
        if (tb) {
            auto nib = [](char ch) -> uint8_t {
                return ch >= '0' && ch <= '9' ? static_cast<uint8_t>(ch - '0')
                     : ch >= 'a' && ch <= 'f' ? static_cast<uint8_t>(ch - 'a' + 10)
                                              : 0;
            };
            for (size_t i = 0; i < 16; ++i)
                blk[i] = static_cast<uint8_t>(
                    (nib(tb->hex[i * 2]) << 4) | nib(tb->hex[i * 2 + 1]));
        }
        std::vector<uint8_t> raw;
        for (int i = 0; i < 4; ++i)
            raw.insert(raw.end(), blk.begin(), blk.end());
        Image im = make_image(c, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 8, 8,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              0, {});
        if (im.image) {
            upload_image(c, im, raw,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            std::vector<uint8_t> want(64 * 16, 0);
            for (uint32_t y = 0; y < 8; ++y)
                for (uint32_t x = 0; x < 8; ++x) {
                    aurora::tex::Rgba8 rgba{};
                    if (!aurora::tex::decode_astc(16, blk.data(), x & 3u,
                                                  y & 3u, &rgba)) {
                        CHECK(false, "ASTC decode-mode reference block");
                        continue;
                    }
                    const float f[4] = {
                        static_cast<float>(rgba.r) / 255.0f,
                        static_cast<float>(rgba.g) / 255.0f,
                        static_cast<float>(rgba.b) / 255.0f,
                        static_cast<float>(rgba.a) / 255.0f};
                    std::memcpy(want.data() + (y * 8 + x) * 16, f, 16);
                }
            for (VkFormat dm_fmt :
                 {VK_FORMAT_R8G8B8A8_UNORM,
                  VK_FORMAT_R16G16B16A16_SFLOAT}) {
                VkImageViewASTCDecodeModeEXT dm{};
                dm.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
                dm.decodeMode = dm_fmt;
                const std::vector<uint8_t> got = sample_image(
                    c, im, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, false, 0,
                    VK_NULL_HANDLE, &dm);
                CHECK(got == want,
                      dm_fmt == VK_FORMAT_R8G8B8A8_UNORM
                          ? "ASTC decodeMode R8G8B8A8 sampled floats exact"
                          : "ASTC decodeMode RGBA16F sampled floats exact");
            }
            auto try_view = [&](const Image& image, VkFormat vfmt,
                                const VkImageViewASTCDecodeModeEXT* dm)
                -> VkResult {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.pNext = dm;
                vi.image = image.image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = vfmt;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       1};
                VkImageView v = VK_NULL_HANDLE;
                VkResult r = vkCreateImageView(c.device, &vi, nullptr, &v);
                if (v) vkDestroyImageView(c.device, v, nullptr);
                return r;
            };
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            dm.decodeMode = VK_FORMAT_UNDEFINED;
            CHECK(try_view(im, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "ASTC invalid decodeMode rejected (VUID 02230)");
            dm.decodeMode = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
            CHECK(try_view(im, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm) ==
                      VK_ERROR_FEATURE_NOT_PRESENT,
                  "ASTC E5B9G9R9 decodeMode rejected (VUID 02231)");
            VkImageViewASTCDecodeModeEXT dm2 = dm;
            dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
            dm.pNext = &dm2;
            CHECK(try_view(im, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm) ==
                      VK_ERROR_INITIALIZATION_FAILED,
                  "ASTC duplicate decode-mode struct rejected");
            dm.pNext = nullptr;
            Image rgba = make_image(c, VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                                    VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                    0, {});
            if (rgba.image) {
                CHECK(try_view(rgba, VK_FORMAT_R8G8B8A8_UNORM, &dm) ==
                          VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "ASTC decode-mode on non-ASTC view rejected (VUID "
                      "04084)");
                destroy_image(c, rgba);
            }
        }
        if (im.image) destroy_image(c, im);
        Image hdr = make_image(c, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 4, 4,
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               0, {});
        if (hdr.image) {
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &dm;
            vi.image = hdr.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &v) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  v == VK_NULL_HANDLE,
                  "ASTC HDR R8G8B8A8 decodeMode rejected (VUID 02232)");
            destroy_image(c, hdr);
        }
        VkPhysicalDeviceASTCDecodeFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        feat.decodeModeSharedExponent = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &feat;
        vkGetPhysicalDeviceFeatures2(c.phys, &f2);
        CHECK(feat.decodeModeSharedExponent == VK_FALSE,
              "VK_EXT_astc_decode_mode shared-exponent false");
    }
    std::printf("formats_layout astc decode-mode contract PASS\n");

    // ---- mutable BGRA8/RGBA8 alias sampling and storage views -----------
    {
        VkClearColorValue clr{};
        clr.float32[0] = 0.25f;
        clr.float32[1] = 0.5f;
        clr.float32[2] = 0.75f;
        clr.float32[3] = 1.0f;
        Image bgra_img = make_image(
            c, VK_FORMAT_B8G8R8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM});
        clear_image_full(c, bgra_img, clr,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        std::vector<uint8_t> out = sample_image(
            c, bgra_img, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_SAMPLED_BIT);
        float lane0[4] = {};
        std::memcpy(lane0, out.data(), sizeof lane0);
        CHECK(std::fabs(lane0[0] - 191.0f / 255.0f) < 1e-4f &&
                  std::fabs(lane0[1] - 128.0f / 255.0f) < 1e-4f &&
                  std::fabs(lane0[2] - 64.0f / 255.0f) < 1e-4f &&
                  std::fabs(lane0[3] - 1.0f) < 1e-4f,
              "BGRA8 image sampled through RGBA8 view swaps R/B");
        write_dump(dump_dir, "sample_bgra_rgba_mutable.bin", out);
        destroy_image(c, bgra_img);

        std::vector<uint8_t> raw(64 * 4);
        for (uint32_t i = 0; i < raw.size(); ++i)
            raw[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
        Image bgra_store = make_image(
            c, VK_FORMAT_B8G8R8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
            {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
            VK_IMAGE_LAYOUT_GENERAL);
        upload_image(c, bgra_store, raw, VK_IMAGE_LAYOUT_GENERAL);
        std::vector<uint8_t> sraw = storage_rgba8_copy(
            c, bgra_store, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_STORAGE_BIT);
        CHECK(sraw == raw,
              "BGRA8 storage view R/B alias round-trips raw bytes");
        write_dump(dump_dir, "storage_bgra_rgba_alias.bin", sraw);
        destroy_image(c, bgra_store);
    }
    std::printf("formats_layout mutable BGRA/RGBA alias PASS\n");

    // ---- mutable-format storage image view (R32_UINT of RGBA8_UNORM) ----
    {
        std::vector<uint8_t> raw(64 * 4);
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t w = 0x11223344u + i * 0x01010101u;
            std::memcpy(raw.data() + i * 4, &w, 4);
        }
        Image im = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT},
            VK_IMAGE_LAYOUT_GENERAL);
        upload_image(c, im, raw, VK_IMAGE_LAYOUT_GENERAL);
        std::vector<uint8_t> out =
            storage_r32_read(c, im, VK_FORMAT_R32_UINT, true,
                             VK_IMAGE_USAGE_STORAGE_BIT);
        int bad = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t got = 0, want = 0;
            std::memcpy(&got, out.data() + i * 4, 4);
            std::memcpy(&want, raw.data() + i * 4, 4);
            if (got != want) ++bad;
        }
        CHECK(bad == 0, "R32_UINT mutable view sees raw RGBA8 words");
        write_dump(dump_dir, "storage_r32_view.bin", out);
        destroy_image(c, im);
    }
    std::printf("formats_layout mutable storage compute PASS\n");

    // ---- extended-usage image storage compute ---------------------------
    {
        std::vector<uint8_t> raw(64 * 4);
        for (uint32_t i = 0; i < raw.size(); ++i)
            raw[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        Image src = make_image(
            c, VK_FORMAT_R8G8B8A8_SRGB, 8, 8,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
            {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM},
            VK_IMAGE_LAYOUT_GENERAL);
        upload_image(c, src, raw, VK_IMAGE_LAYOUT_GENERAL);
        std::vector<uint8_t> out =
            storage_rgba8_copy(c, src, VK_FORMAT_R8G8B8A8_UNORM, true,
                               VK_IMAGE_USAGE_STORAGE_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        CHECK(out == raw,
              "extended-usage RGBA8_UNORM view storage copy exact");
        write_dump(dump_dir, "storage_ext_usage.bin", out);
        destroy_image(c, src);
    }
    std::printf("formats_layout extended usage compute PASS\n");

    // ---- relaxed block layout compute -----------------------------------
    {
        std::vector<uint8_t> out = relaxed_layout_compute(c);
        int bad = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            float got[4] = {};
            std::memcpy(got, out.data() + i * 16, 16);
            const float base[3] = {1.0f + 7.0f + 4.0f + 10.0f,
                                   2.0f + 8.0f + 5.0f + 11.0f,
                                   3.0f + 9.0f + 6.0f + 12.0f};
            for (int k = 0; k < 3; ++k)
                if (got[k] != base[k] + static_cast<float>(i)) ++bad;
            if (got[3] != 1.0f) ++bad;
        }
        CHECK(bad == 0, "relaxed UBO/SSBO offsets compute exact");
        write_dump(dump_dir, "relaxed_layout.bin", out);
    }
    std::printf("formats_layout relaxed layout compute PASS\n");

    // ---- mutable-format draw + extended usage draw ----------------------
    {
        const VkImageUsageFlags draw_usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        Image native_srgb = make_image(
            c, VK_FORMAT_R8G8B8A8_SRGB, 8, 8, draw_usage, 0, {});
        Image native_unorm = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, draw_usage, 0, {});
        Image mut = make_image(
            c, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, draw_usage,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB});
        Image ext_img = make_image(
            c, VK_FORMAT_R32_UINT, 8, 8, draw_usage,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
            {VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM});
        Image bgra_draw = make_image(
            c, VK_FORMAT_B8G8R8A8_UNORM, 8, 8, draw_usage,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM});

        DrawResult rs = draw_to_image(c, native_srgb, VK_FORMAT_R8G8B8A8_SRGB,
                                      false, 0);
        DrawResult ru = draw_to_image(c, native_unorm,
                                      VK_FORMAT_R8G8B8A8_UNORM, false, 0);
        DrawResult rm = draw_to_image(
            c, mut, VK_FORMAT_R8G8B8A8_SRGB, true,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        DrawResult re = draw_to_image(
            c, ext_img, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        DrawResult rb = draw_to_image(
            c, bgra_draw, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        CHECK(rs.ok && ru.ok && rm.ok && re.ok && rb.ok,
              "all draws completed");
        if (rs.ok && ru.ok && rm.ok && re.ok && rb.ok) {
            CHECK(rm.bytes == rs.bytes,
                  "mutable sRGB view draw matches native sRGB draw");
            CHECK(rm.bytes != ru.bytes,
                  "mutable sRGB view draw differs from UNORM draw");
            CHECK(re.bytes == ru.bytes,
                  "extended-usage RGBA8 view draw matches native UNORM draw");
            CHECK(rb.bytes == ru.bytes,
                  "BGRA8 base/RGBA8 view draw matches native RGBA8 draw");
            // Exact linear/sRGB encoding for the constant fragment colour.
            uint32_t px_u = 0, px_s = 0;
            std::memcpy(&px_u, ru.bytes.data(), 4);
            std::memcpy(&px_s, rs.bytes.data(), 4);
            CHECK((px_u & 0xFFu) == 64u && ((px_u >> 8) & 0xFFu) == 128u &&
                      ((px_u >> 16) & 0xFFu) == 191u,
                  "UNORM draw colour encodes linearly");
            CHECK(((px_s >> 8) & 0xFFu) > 170u,
                  "sRGB view draw colour encodes sRGB");
            write_dump(dump_dir, "draw_srgb_native.bin", rs.bytes);
            write_dump(dump_dir, "draw_unorm_native.bin", ru.bytes);
            write_dump(dump_dir, "draw_srgb_mutable.bin", rm.bytes);
            write_dump(dump_dir, "draw_ext_usage.bin", re.bytes);
            write_dump(dump_dir, "draw_bgra_alias.bin", rb.bytes);
        }
        destroy_image(c, bgra_draw);
        destroy_image(c, ext_img);
        destroy_image(c, mut);
        destroy_image(c, native_unorm);
        destroy_image(c, native_srgb);
    }
    std::printf("formats_layout mutable-format draw PASS\n");

    // ---- mutable MSAA resolve across BGRA8/RGBA8 base formats -----------
    {
        const uint32_t w = 4, h = 4;
        Image src{};
        CHECK(try_create_image(c, VK_FORMAT_R8G8B8A8_UNORM, w, h,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, {},
                               VK_IMAGE_LAYOUT_UNDEFINED, &src, 4) ==
                  VK_SUCCESS,
              "create 4x RGBA8 resolve source");
        Image dst = make_image(
            c, VK_FORMAT_B8G8R8A8_UNORM, w, h,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM});
        VkImageView src_view = make_view(
            c, src, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        VkImageView dst_view = make_view(
            c, dst, VK_FORMAT_R8G8B8A8_UNORM, true,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        VkAttachmentDescription att[2]{};
        att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[0].samples = VK_SAMPLE_COUNT_4_BIT;
        att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att[1] = att[0];
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference rref{
            1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        sub.pResolveAttachments = &rref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(c.device, &rpi, nullptr, &rp));
        VkImageView fb_views[2] = {src_view, dst_view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 2;
        fbi.pAttachments = fb_views;
        fbi.width = w;
        fbi.height = h;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        Buffer out_buf = make_buffer(c, w * h * 4,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        c.begin();
        VkClearValue cv{};
        cv.color.float32[0] = 0.25f;
        cv.color.float32[1] = 0.5f;
        cv.color.float32[2] = 0.75f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {w, h}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &cv;
        vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(c.cb);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(c.cb, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               out_buf.buffer, 1, &cp);
        c.submit();
        std::vector<uint8_t> got = read_buffer(c, out_buf, w * h * 4);
        bool exact = true;
        const uint8_t want[4] = {64, 128, 191, 255};
        for (uint32_t i = 0; i < w * h; ++i)
            if (std::memcmp(got.data() + i * 4, want, 4) != 0) exact = false;
        CHECK(exact, "BGRA8/RGBA8 mutable resolve alias bytes exact");
        write_dump(dump_dir, "resolve_bgra_alias.bin", got);
        destroy_buffer(c, out_buf);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, src_view, nullptr);
        vkDestroyImageView(c.device, dst_view, nullptr);
        destroy_image(c, dst);
        destroy_image(c, src);
    }
    std::printf("formats_layout mutable resolve alias PASS\n");
    std::printf("test_formats_layout: %s\n",
                g_failures == 0 ? "PASS" : "FAIL");

    c.destroy();
    if (g_failures) {
        std::fprintf(stderr, "test_formats_layout: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    return 0;
}
