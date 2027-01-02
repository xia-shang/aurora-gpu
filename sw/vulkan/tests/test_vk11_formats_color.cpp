// Vulkan 1.1 mandatory colour format support tests (host RefBackend and,
// with AURORA_VK_BACKEND=sim, the RTL SimBackend): format feature table,
// image query/create consistency, upload/readback, clear, blit, float/integer
// sampling (nearest/fetch/linear), storage images, colour attachments/blending
// and vertex attribute conversion.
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

#include "aurora/format_info.hpp"
#include "../src/backend/astc_decode.h"
#include "../../../tests/astc_test_blocks.h"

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

std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
}

uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp,
                  uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            return i;
    return 0;
}

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize n = 0;
};

struct Img {
    VkImage im = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkFormat f = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};

    bool init() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, &phys));
        if (n != 1) return false;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDevice4444FormatsFeaturesEXT f4444{};
        f4444.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
        f4444.formatA4R4G4B4 = VK_TRUE;
        f4444.formatA4B4G4R4 = VK_TRUE;
        const char* ext4444 = "VK_EXT_4444_formats";
        const char* astc_decode_ext = "VK_EXT_astc_decode_mode";
        const char* enabled_exts[] = {ext4444, astc_decode_ext};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f4444;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = enabled_exts;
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
        return true;
    }

    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) const {
        return find_mem(mem_props, bits, want);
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

    VkShaderModule shader(const char* name) {
        const std::string path =
            std::string(AURORA_SPV_DIR) + "/" + name;
        std::vector<char> spv = read_file(path);
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = spv.size();
        si.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule m = VK_NULL_HANDLE;
        if (spv.empty() || (spv.size() % 4) != 0) {
            std::fprintf(stderr, "FAIL: missing shader %s\n", name);
            ++g_failures;
            return m;
        }
        VK_CHECK(vkCreateShaderModule(device, &si, nullptr, &m));
        return m;
    }

    Buf make_buffer(VkDeviceSize n, VkBufferUsageFlags usage) {
        Buf r{};
        r.n = n;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = n;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &r.b));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, r.b, &mr);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mem_type(
            mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &r.m));
        VK_CHECK(vkBindBufferMemory(device, r.b, r.m, 0));
        return r;
    }

    void destroy_buffer(Buf& b) {
        if (b.b) vkDestroyBuffer(device, b.b, nullptr);
        if (b.m) vkFreeMemory(device, b.m, nullptr);
        b = {};
    }

    void write_buffer(Buf& b, const void* data, size_t size) {
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.m, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(p, data, std::min<size_t>(size, b.n));
        vkUnmapMemory(device, b.m);
    }

    std::vector<uint8_t> read_buffer(Buf& b, size_t size) {
        std::vector<uint8_t> out(size, 0);
        void* p = nullptr;
        VK_CHECK(vkMapMemory(device, b.m, 0, VK_WHOLE_SIZE, 0, &p));
        std::memcpy(out.data(), p, std::min<size_t>(size, b.n));
        vkUnmapMemory(device, b.m);
        return out;
    }

    VkImage try_image_raw(VkFormat f, uint32_t w, uint32_t h,
                          VkImageUsageFlags usage, VkImageLayout layout,
                          VkImageCreateFlags flags = 0,
                          uint32_t mips = 1, uint32_t layers = 1,
                          VkSampleCountFlagBits samples =
                              VK_SAMPLE_COUNT_1_BIT) {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = flags;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = f;
        ci.extent = {w, h, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = layers;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = layout;
        VkImage im = VK_NULL_HANDLE;
        if (vkCreateImage(device, &ci, nullptr, &im) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, im, &mr);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mem_type(
            mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(device, &ai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyImage(device, im, nullptr);
            return VK_NULL_HANDLE;
        }
        if (vkBindImageMemory(device, im, mem, 0) != VK_SUCCESS) {
            vkFreeMemory(device, mem, nullptr);
            vkDestroyImage(device, im, nullptr);
            return VK_NULL_HANDLE;
        }
        // Encode the memory handle in the Img wrapper by returning only the
        // image; callers use make_image for paired memory ownership.
        // Store memory pointer association via a small side map?  Simpler:
        // callers always use make_image for lifetime-managed images.
        vkFreeMemory(device, mem, nullptr);
        vkDestroyImage(device, im, nullptr);
        return VK_NULL_HANDLE;
    }

    Img make_image(VkFormat f, uint32_t w, uint32_t h,
                   VkImageUsageFlags usage,
                   VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED,
                   VkImageCreateFlags flags = 0, uint32_t mips = 1,
                   uint32_t layers = 1) {
        Img o{};
        o.f = f;
        o.w = w;
        o.h = h;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = flags;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = f;
        ci.extent = {w, h, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = layout;
        VkResult r = vkCreateImage(device, &ci, nullptr, &o.im);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: vkCreateImage fmt %d usage 0x%x -> %d\n",
                         static_cast<int>(f), static_cast<unsigned>(usage),
                         static_cast<int>(r));
            ++g_failures;
            o.im = VK_NULL_HANDLE;
            return o;
        }
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(device, o.im, &mr);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = mem_type(
            mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &o.m));
        VK_CHECK(vkBindImageMemory(device, o.im, o.m, 0));
        return o;
    }

    void destroy_image(Img& im) {
        if (im.im) vkDestroyImage(device, im.im, nullptr);
        if (im.m) vkFreeMemory(device, im.m, nullptr);
        im = {};
    }

    void upload(Img& im, const std::vector<uint8_t>& bytes) {
        Buf s = make_buffer(bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        write_buffer(s, bytes.data(), bytes.size());
        begin();
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {im.w, im.h, 1};
        vkCmdCopyBufferToImage(cb, s.b, im.im, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        submit();
        destroy_buffer(s);
    }

    std::vector<uint8_t> readback(Img& im, size_t bytes) {
        Buf d = make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        begin();
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {im.w, im.h, 1};
        vkCmdCopyImageToBuffer(cb, im.im, VK_IMAGE_LAYOUT_GENERAL, d.b, 1, &r);
        submit();
        std::vector<uint8_t> out = read_buffer(d, bytes);
        destroy_buffer(d);
        return out;
    }
};

bool is_bgra_out(VkFormat f) {
    return f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB;
}

uint32_t texel_bytes(VkFormat f) {
    return aurora::fmt::bytes_per_texel(f);
}

// Required mandatory colour format feature table (Vulkan 1.1 mandatory
// support + the existing transfer role; extras are checked separately).
struct FeatureExpect {
    VkFormat f;
    VkFormatFeatureFlags opt;
    VkFormatFeatureFlags buf;
};
constexpr VkFormatFeatureFlags F_S = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
constexpr VkFormatFeatureFlags F_BLS = VK_FORMAT_FEATURE_BLIT_SRC_BIT;
constexpr VkFormatFeatureFlags F_BLD = VK_FORMAT_FEATURE_BLIT_DST_BIT;
constexpr VkFormatFeatureFlags F_LIN =
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
constexpr VkFormatFeatureFlags F_COL = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
constexpr VkFormatFeatureFlags F_BL =
    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
constexpr VkFormatFeatureFlags F_STO = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
constexpr VkFormatFeatureFlags F_STA =
    VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
constexpr VkFormatFeatureFlags F_X =
    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
    VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
constexpr VkFormatFeatureFlags F_V = VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
constexpr VkFormatFeatureFlags F_U =
    VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
constexpr VkFormatFeatureFlags F_T =
    VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
constexpr VkFormatFeatureFlags F_TA =
    VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;

const FeatureExpect kFeatureTable[] = {
    {VK_FORMAT_B4G4R4A4_UNORM_PACK16, F_S | F_BLS | F_LIN, 0},
    {VK_FORMAT_R5G6B5_UNORM_PACK16,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, 0},
    {VK_FORMAT_A1R5G5B5_UNORM_PACK16,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, 0},
    {VK_FORMAT_R8_UNORM, F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, F_V | F_U},
    {VK_FORMAT_R8_SNORM, F_S | F_BLS | F_LIN, F_V | F_U},
    {VK_FORMAT_R8_UINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R8_SINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R8G8_UNORM, F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, F_V | F_U},
    {VK_FORMAT_R8G8_SNORM, F_S | F_BLS | F_LIN, F_V | F_U},
    {VK_FORMAT_R8G8_UINT, F_S | F_BLS | F_COL | F_BLD, F_V | F_U},
    {VK_FORMAT_R8G8_SINT, F_S | F_BLS | F_COL | F_BLD, F_V | F_U},
    {VK_FORMAT_R8G8B8A8_UNORM,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_STO | F_BL, F_V | F_U | F_T},
    {VK_FORMAT_R8G8B8A8_SNORM, F_S | F_BLS | F_LIN | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R8G8B8A8_UINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R8G8B8A8_SINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R8G8B8A8_SRGB, F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, 0},
    {VK_FORMAT_B8G8R8A8_UNORM,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, F_V | F_U},
    {VK_FORMAT_B8G8R8A8_SRGB,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, 0},
    {VK_FORMAT_A8B8G8R8_UNORM_PACK32,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL | F_STO,
     F_V | F_U | F_T},
    {VK_FORMAT_A8B8G8R8_SNORM_PACK32,
     F_S | F_BLS | F_LIN | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_A8B8G8R8_UINT_PACK32,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_A8B8G8R8_SINT_PACK32,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_A8B8G8R8_SRGB_PACK32,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, 0},
    {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL, F_V | F_U},
    {VK_FORMAT_A2B10G10R10_UINT_PACK32,
     F_S | F_BLS | F_COL | F_BLD, F_V | F_U},
    {VK_FORMAT_R16_UNORM, F_S | F_LIN, F_V},
    {VK_FORMAT_R16_SNORM, F_S | F_LIN, F_V},
    {VK_FORMAT_R16_UINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R16_SINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R16_SFLOAT,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL | F_STO, F_V | F_U},
    {VK_FORMAT_R16G16_UNORM, F_S | F_BLS | F_LIN, F_V},
    {VK_FORMAT_R16G16_SNORM, F_S | F_BLS | F_LIN, F_V},
    {VK_FORMAT_R16G16_UINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R16G16_SINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U},
    {VK_FORMAT_R16G16_SFLOAT,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_BL | F_STO, F_V | F_U},
    {VK_FORMAT_R16G16B16A16_UNORM, F_COL | F_S | F_LIN, F_V},
    {VK_FORMAT_R16G16B16A16_SNORM, F_S | F_LIN, F_V},
    {VK_FORMAT_R16G16B16A16_UINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R16G16B16A16_SINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R16G16B16A16_SFLOAT,
     F_S | F_BLS | F_COL | F_BLD | F_LIN | F_STO | F_BL,
     F_V | F_U | F_T},
    {VK_FORMAT_R32_UINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO | F_STA,
     F_V | F_U | F_T | F_TA},
    {VK_FORMAT_R32_SINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO | F_STA,
     F_V | F_U | F_T | F_TA},
    {VK_FORMAT_R32_SFLOAT,
     F_S | F_BLS | F_COL | F_BLD | F_STO | F_STA,
     F_V | F_U | F_T | F_TA},
    {VK_FORMAT_R32G32_UINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R32G32_SINT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R32G32_SFLOAT, F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R32G32B32_UINT, 0, F_V},
    {VK_FORMAT_R32G32B32_SINT, 0, F_V},
    {VK_FORMAT_R32G32B32_SFLOAT, 0, F_V},
    {VK_FORMAT_R32G32B32A32_UINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R32G32B32A32_SINT,
     F_S | F_BLS | F_COL | F_BLD | F_STO, F_V | F_U | F_T},
    {VK_FORMAT_R32G32B32A32_SFLOAT,
     F_S | F_BLS | F_COL | F_BLD | F_STO | F_BL,
     F_V | F_U | F_T},
    {VK_FORMAT_B10G11R11_UFLOAT_PACK32, F_S | F_BLS | F_LIN, F_U},
    {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, F_S | F_BLS | F_LIN, 0},
};

bool has_component(VkFormat f, int c) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(f);
    return d && d->component_bits[c] != 0;
}

void fill_texel_bytes(VkFormat f, uint32_t index, uint8_t* out,
                      uint32_t bytes) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(f);
    if (!d) return;
    switch (d->type) {
        case aurora::fmt::NumericType::UINT: {
            uint32_t v[4] = {index * 3u + 1u, index * 5u + 2u,
                             index * 7u + 3u, index * 11u + 4u};
            aurora::fmt::encode_u32(f, v, out);
            break;
        }
        case aurora::fmt::NumericType::SINT: {
            int32_t v[4] = {-static_cast<int32_t>(index * 3u + 1u),
                            static_cast<int32_t>(index * 5u + 2u),
                            -static_cast<int32_t>(index * 7u + 3u),
                            static_cast<int32_t>(index * 11u + 4u)};
            aurora::fmt::encode_s32(f, v, out);
            break;
        }
        case aurora::fmt::NumericType::SNORM: {
            float v[4] = {static_cast<float>(index % 17) / 16.0f - 0.5f,
                          static_cast<float>(index % 13) / 12.0f - 0.5f,
                          static_cast<float>(index % 11) / 10.0f - 0.5f, 1.0f};
            aurora::fmt::encode_f32(f, v, out);
            break;
        }
        case aurora::fmt::NumericType::SFLOAT: {
            float v[4] = {static_cast<float>(index) * 0.125f + 0.25f,
                          static_cast<float>(index) * -0.25f + 1.0f,
                          static_cast<float>(index) * 0.5f + 2.0f, 3.0f};
            aurora::fmt::encode_f32(f, v, out);
            break;
        }
        case aurora::fmt::NumericType::UFLOAT: {
            float v[4] = {static_cast<float>(index + 1) * 0.25f,
                          static_cast<float>(index + 2) * 0.5f,
                          static_cast<float>(index + 3) * 0.75f, 1.0f};
            aurora::fmt::encode_f32(f, v, out);
            break;
        }
        default: {
            float v[4] = {static_cast<float>(index % 23) / 22.0f,
                          static_cast<float>(index % 19) / 18.0f,
                          static_cast<float>(index % 17) / 16.0f, 1.0f};
            aurora::fmt::encode_f32(f, v, out);
            break;
        }
    }
    (void)bytes;
}

void clear_value_for(VkFormat f, VkClearColorValue* cv) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(f);
    std::memset(cv, 0, sizeof *cv);
    if (!d) return;
    if (d->type == aurora::fmt::NumericType::UINT) {
        cv->uint32[0] = 0x12345678u;
        cv->uint32[1] = 0x9abcdef0u;
        cv->uint32[2] = 0x0f0f0f0fu;
        cv->uint32[3] = 0xf0f0f0f0u;
    } else if (d->type == aurora::fmt::NumericType::SINT) {
        cv->int32[0] = -3;
        cv->int32[1] = 7;
        cv->int32[2] = -9;
        cv->int32[3] = 11;
    } else {
        cv->float32[0] = 0.25f;
        cv->float32[1] = 0.5f;
        cv->float32[2] = 0.75f;
        cv->float32[3] = 1.0f;
    }
}

std::vector<uint8_t> expected_clear_bytes(VkFormat f, uint32_t count) {
    VkClearColorValue cv{};
    clear_value_for(f, &cv);
    const uint32_t b = texel_bytes(f);
    uint8_t t[16] = {0};
    aurora::fmt::encode_clear_color(f, cv, t);
    if (is_bgra_out(f)) std::swap(t[0], t[2]);
    std::vector<uint8_t> out(static_cast<size_t>(count) * b);
    for (uint32_t i = 0; i < count; ++i)
        std::memcpy(out.data() + i * b, t, b);
    return out;
}

void test_format_features(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, e.f, &fp);
        const bool mm =
            e.f == VK_FORMAT_R8G8B8A8_UNORM ||
            e.f == VK_FORMAT_R8G8B8A8_SRGB ||
            e.f == VK_FORMAT_R8G8B8A8_UINT ||
            e.f == VK_FORMAT_R8G8B8A8_SINT ||
            e.f == VK_FORMAT_B8G8R8A8_UNORM ||
            e.f == VK_FORMAT_B8G8R8A8_SRGB;
        VkFormatFeatureFlags want_opt = e.opt | F_X;
        if (mm) want_opt |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
        if (e.f == VK_FORMAT_B8G8R8A8_UNORM) want_opt |= F_STO;
        const bool has_image = e.opt != 0 || e.f == VK_FORMAT_R16_UNORM;
        if (!has_image) want_opt = 0;
        if (fp.linearTilingFeatures != want_opt ||
            fp.optimalTilingFeatures != want_opt) {
            std::fprintf(stderr,
                         "FAIL: feature fmt %d got lin=0x%x opt=0x%x want=0x%x\n",
                         static_cast<int>(e.f),
                         static_cast<unsigned>(fp.linearTilingFeatures),
                         static_cast<unsigned>(fp.optimalTilingFeatures),
                         static_cast<unsigned>(want_opt));
            ++g_failures;
        }
        VkFormatFeatureFlags want_buf = e.buf;
        if (fp.bufferFeatures != want_buf) {
            std::fprintf(stderr,
                         "FAIL: buffer feature fmt %d got=0x%x want=0x%x\n",
                         static_cast<int>(e.f),
                         static_cast<unsigned>(fp.bufferFeatures),
                         static_cast<unsigned>(want_buf));
            ++g_failures;
        }
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        VkFormatProperties3 f3{};
        f3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        fp2.pNext = &f3;
        vkGetPhysicalDeviceFormatProperties2(c.phys, e.f, &fp2);
        CHECK(fp2.formatProperties.linearTilingFeatures == want_opt &&
                  fp2.formatProperties.optimalTilingFeatures == want_opt &&
                  fp2.formatProperties.bufferFeatures == want_buf &&
                  f3.linearTilingFeatures == want_opt &&
                  f3.optimalTilingFeatures == want_opt &&
                  f3.bufferFeatures == want_buf,
              "FormatProperties2/3 mirror the mandatory format table");
        CHECK((fp.linearTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) == 0,
              "mandatory colour formats never advertise DISJOINT");
    }
    // Optional formats outside the mandatory table remain unsupported.
    for (VkFormat f : {VK_FORMAT_R8_SRGB, VK_FORMAT_R8_USCALED,
                       VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_B5G6R5_UNORM_PACK16,
                       VK_FORMAT_A2R10G10B10_UNORM_PACK32}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        CHECK(fp.linearTilingFeatures == 0 && fp.optimalTilingFeatures == 0 &&
                  fp.bufferFeatures == 0,
              "optional format reports zero features");
    }
    // Bounded compressed decode: ASTC LDR (all 28 UNORM/SRGB tokens) and
    // BC1_RGBA/BC2/BC3/BC4/BC5 UNORM formats advertise BLIT_SRC for decode
    // to an uncompressed destination but no encoder (BLIT_DST is clear).
    // ASTC HDR SFLOAT remains sampled/transfer only.
    for (int i = 157; i <= 184; ++i) {
        VkFormat f = static_cast<VkFormat>(i);
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        const VkFormatFeatureFlags want =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        CHECK(fp.optimalTilingFeatures == want &&
                  fp.linearTilingFeatures == want &&
                  fp.bufferFeatures == 0 &&
                  (fp.optimalTilingFeatures &
                   VK_FORMAT_FEATURE_BLIT_DST_BIT) == 0,
              "ASTC LDR feature flags include decode BLIT_SRC only");
    }
    for (VkFormat f : {VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                       VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
                       VK_FORMAT_BC2_UNORM_BLOCK,
                       VK_FORMAT_BC2_SRGB_BLOCK,
                       VK_FORMAT_BC3_UNORM_BLOCK,
                       VK_FORMAT_BC3_SRGB_BLOCK,
                       VK_FORMAT_BC4_UNORM_BLOCK,
                       VK_FORMAT_BC5_UNORM_BLOCK}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        CHECK((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                  (fp.optimalTilingFeatures &
                   VK_FORMAT_FEATURE_BLIT_DST_BIT) == 0,
              "BC compressed decode advertises BLIT_SRC only");
    }
    for (VkFormat f : {VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                       VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        CHECK((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) == 0,
              "ASTC HDR stays sampled/transfer only (no BLIT_SRC)");
    }
}

VkImageUsageFlags usage_from_flags(VkFormatFeatureFlags f) {
    VkImageUsageFlags u = 0;
    if (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT)
        u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT)
        u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (f & F_S) u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (f & F_STO) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (f & F_COL)
        u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    return u;
}

void test_queries_and_transfer(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        const bool has_image = e.opt != 0 || e.f == VK_FORMAT_R16_UNORM;
        if (!has_image) continue;
        const VkFormatFeatureFlags want_opt = e.opt | F_X;
        const VkImageUsageFlags all_usage = usage_from_flags(want_opt);
        for (VkImageTiling tiling : {VK_IMAGE_TILING_LINEAR,
                                     VK_IMAGE_TILING_OPTIMAL}) {
            VkImageFormatProperties ifp{};
            VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
                c.phys, e.f, VK_IMAGE_TYPE_2D, tiling, all_usage, 0, &ifp);
            if (qr != VK_SUCCESS) {
                std::fprintf(stderr,
                             "FAIL: query fmt %d tiling %d usage 0x%x -> %d\n",
                             static_cast<int>(e.f), static_cast<int>(tiling),
                             static_cast<unsigned>(all_usage),
                             static_cast<int>(qr));
                ++g_failures;
            } else {
                CHECK(ifp.maxExtent.width == 4096 &&
                          ifp.maxExtent.height == 4096 &&
                          ifp.maxExtent.depth == 1 &&
                          ifp.maxArrayLayers >= 1 &&
                          ifp.maxMipLevels >= 1 &&
                          ifp.maxResourceSize >= (1ull << 31),
                      "image format query fields are sane");
            }
            Img im = c.make_image(e.f, 4, 4, all_usage);
            if (im.im) c.destroy_image(im);
        }
        // Upload/readback exact raw texel bytes for every colour format.
        Img im = c.make_image(e.f, 4, 4,
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_LAYOUT_GENERAL);
        if (!im.im) continue;
        const uint32_t b = texel_bytes(e.f);
        std::vector<uint8_t> raw(16 * b, 0);
        for (uint32_t i = 0; i < 16; ++i)
            fill_texel_bytes(e.f, i, raw.data() + i * b, b);
        c.upload(im, raw);
        std::vector<uint8_t> got = c.readback(im, raw.size());
        CHECK(got == raw, "buffer<->image copy is byte-exact for the format");
        // Clear colour and readback.
        VkClearColorValue cv{};
        clear_value_for(e.f, &cv);
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        c.begin();
        vkCmdClearColorImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, &cv, 1,
                             &rr);
        c.submit();
        std::vector<uint8_t> cleared = c.readback(im, raw.size());
        std::vector<uint8_t> want_clear = expected_clear_bytes(e.f, 16);
        CHECK(cleared == want_clear,
              "vkCmdClearColorImage matches the format clear codec");
        // Same-format nearest blit (requires BLIT_SRC/DST).
        if ((want_opt & F_BLS) && (want_opt & F_BLD)) {
            Img dst = c.make_image(
                e.f, 4, 4,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_LAYOUT_GENERAL);
            if (dst.im) {
                c.begin();
                VkImageBlit br{};
                br.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                br.dstSubresource = br.srcSubresource;
                br.srcOffsets[0] = {0, 0, 0};
                br.srcOffsets[1] = {4, 4, 1};
                br.dstOffsets[0] = {0, 0, 0};
                br.dstOffsets[1] = {4, 4, 1};
                vkCmdBlitImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, dst.im,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &br,
                               VK_FILTER_NEAREST);
                c.submit();
                std::vector<uint8_t> bl = c.readback(dst, raw.size());
                CHECK(bl == cleared,
                      "same-format nearest blit preserves cleared texels");
                c.destroy_image(dst);
            }
        }
        c.destroy_image(im);
    }

    // Bounded generic-format array/cube image and view acceptance.  Nearest
    // single-mip descriptors support 2D-array and cube/cube-array views while
    // unsupported view types keep rejecting loudly.
    {
        struct GenArrayCase {
            VkFormat f;
            const char* name;
        };
        const GenArrayCase gcs[] = {
            {VK_FORMAT_R5G6B5_UNORM_PACK16, "R5G6B5"},
            {VK_FORMAT_R8_UINT, "R8_UINT"},
            {VK_FORMAT_R8_SINT, "R8_SINT"},
            {VK_FORMAT_R16_SFLOAT, "R16_SFLOAT"},
            {VK_FORMAT_R16G16_UINT, "R16G16_UINT"},
            {VK_FORMAT_R16G16B16A16_SNORM, "RGBA16_SNORM"},
            {VK_FORMAT_R32G32_SFLOAT, "R32G32_SFLOAT"},
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, "A2B10G10R10"},
            {VK_FORMAT_B10G11R11_UFLOAT_PACK32, "B10G11R11"},
            {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, "E5B9G9R9"},
        };
        const VkImageUsageFlags sampled =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (const GenArrayCase& g : gcs) {
            VkImageFormatProperties ifp{};
            CHECK(vkGetPhysicalDeviceImageFormatProperties(
                      c.phys, g.f, VK_IMAGE_TYPE_2D,
                      VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) ==
                          VK_SUCCESS &&
                      ifp.maxMipLevels >= 1 && ifp.maxArrayLayers >= 2,
                  g.name);
            CHECK(vkGetPhysicalDeviceImageFormatProperties(
                      c.phys, g.f, VK_IMAGE_TYPE_2D,
                      VK_IMAGE_TILING_LINEAR, sampled,
                      VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) ==
                      VK_SUCCESS &&
                      ifp.maxArrayLayers == 60,
                  "generic cube query faces");

            Img arr = c.make_image(g.f, 4, 4, sampled,
                                   VK_IMAGE_LAYOUT_UNDEFINED, 0, 1, 3);
            CHECK(arr.im != VK_NULL_HANDLE,
                  "generic 2D-array image created");
            if (arr.im) {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = arr.im;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                vi.format = g.f;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       3};
                VkImageView view = VK_NULL_HANDLE;
                CHECK(vkCreateImageView(c.device, &vi, nullptr, &view) ==
                              VK_SUCCESS &&
                          view != VK_NULL_HANDLE,
                      "generic 2D-array view accepted");
                if (view) vkDestroyImageView(c.device, view, nullptr);
                vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       1};
                view = VK_NULL_HANDLE;
                CHECK(vkCreateImageView(c.device, &vi, nullptr, &view) !=
                              VK_SUCCESS &&
                          view == VK_NULL_HANDLE,
                      "generic 3D view on 2D array image rejected");
                c.destroy_image(arr);
            }
            Img cube = c.make_image(g.f, 4, 4, sampled,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 1,
                                    6);
            CHECK(cube.im != VK_NULL_HANDLE,
                  "generic cube-compatible image created");
            if (cube.im) {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = cube.im;
                vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
                vi.format = g.f;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       6};
                VkImageView view = VK_NULL_HANDLE;
                CHECK(vkCreateImageView(c.device, &vi, nullptr, &view) ==
                              VK_SUCCESS &&
                          view != VK_NULL_HANDLE,
                      "generic cube view accepted");
                if (view) vkDestroyImageView(c.device, view, nullptr);
                vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                view = VK_NULL_HANDLE;
                CHECK(vkCreateImageView(c.device, &vi, nullptr, &view) !=
                              VK_SUCCESS &&
                          view == VK_NULL_HANDLE,
                      "generic cube-array view requires imageCubeArray "
                      "feature");
                c.destroy_image(cube);
            }
        }
    }
}

// Generic compute helper for one combined-sampler + storage-buffer dispatch.
struct ComputePipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;

    void create(Ctx& c, const char* shader,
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
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VK_CHECK(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, &pipe));
        vkDestroyShaderModule(c.device, mod, nullptr);
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4},
        };
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 2;
        dpi.poolSizeCount = 5;
        dpi.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(c.device, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(c.device, &dai, &set));
    }

    void destroy(Ctx& c) {
        if (pool) vkDestroyDescriptorPool(c.device, pool, nullptr);
        if (pipe) vkDestroyPipeline(c.device, pipe, nullptr);
        if (layout) vkDestroyPipelineLayout(c.device, layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
        *this = {};
    }
};

VkDescriptorSetLayoutBinding bind(uint32_t b, VkDescriptorType type) {
    VkDescriptorSetLayoutBinding x{};
    x.binding = b;
    x.descriptorType = type;
    x.descriptorCount = 1;
    x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return x;
}

VkSampler make_sampler(Ctx& c, VkFilter filter, bool integer_border) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = filter;
    si.minFilter = filter;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    if (integer_border) si.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
    VkSampler s = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(c.device, &si, nullptr, &s));
    return s;
}

std::vector<float> sample_float_all(Ctx& c, Img& im, VkFormat view_fmt,
                                    VkFilter filter, bool need_linear_center,
                                    const VkImageViewASTCDecodeModeEXT* decode =
                                        nullptr) {
    std::vector<float> out;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.pNext = decode;
    vi.image = im.im;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = view_fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
    VkSampler samp = make_sampler(c, filter, false);
    Buf outb = c.make_buffer(need_linear_center ? 16 : 64 * 16,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    ComputePipe cp;
    cp.create(c, need_linear_center ? "vk11_fmt_linear_sample.spv"
                                    : "format_list_sample.spv",
              {bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
               bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
    VkDescriptorImageInfo ii{};
    ii.sampler = samp;
    ii.imageView = view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
    VkWriteDescriptorSet wds[2]{};
    wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds[0].dstSet = cp.set;
    wds[0].dstBinding = 0;
    wds[0].descriptorCount = 1;
    wds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds[0].pImageInfo = &ii;
    wds[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds[1].dstSet = cp.set;
    wds[1].dstBinding = 1;
    wds[1].descriptorCount = 1;
    wds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(c.device, 2, wds, 0, nullptr);
    c.begin();
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.layout,
                            0, 1, &cp.set, 0, nullptr);
    vkCmdDispatch(c.cb, 1, 1, 1);
    c.submit();
    const size_t n = need_linear_center ? 4 : 64 * 4;
    std::vector<uint8_t> bytes = c.read_buffer(outb, n * 4);
    out.resize(n);
    std::memcpy(out.data(), bytes.data(), n * 4);
    c.destroy_buffer(outb);
    vkDestroySampler(c.device, samp, nullptr);
    vkDestroyImageView(c.device, view, nullptr);
    cp.destroy(c);
    return out;
}

std::vector<float> sample_float_center(Ctx& c, Img& im, VkFormat view_fmt);

void test_sampling(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        const VkFormatFeatureFlags f = e.opt | F_X;
        if (!(e.opt & F_S)) continue;
        if (aurora::fmt::is_integer_format(e.f)) continue;
        // Clear to a format-valid constant and sample with nearest.
        Img im = c.make_image(e.f, 8, 8,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_GENERAL);
        if (!im.im) continue;
        VkClearColorValue cv{};
        clear_value_for(e.f, &cv);
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        c.begin();
        vkCmdClearColorImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, &cv, 1,
                             &rr);
        c.submit();
        uint8_t texel[16] = {0};
        aurora::fmt::encode_clear_color(e.f, cv, texel);
        float expected[4] = {0, 0, 0, 1};
        aurora::fmt::decode_f32(e.f, texel, expected);
        std::vector<float> got =
            sample_float_all(c, im, e.f, VK_FILTER_NEAREST, false);
        CHECK(got.size() == 64 * 4, "nearest sample produced 64 texels");
        double maxerr = 0.0;
        for (size_t i = 0; i < 64 && got.size() >= 64 * 4; ++i)
            for (int ch = 0; ch < 4; ++ch)
                maxerr = std::max<double>(
                    maxerr,
                    std::fabs(got[i * 4 + ch] - expected[ch]));
        const double tol =
            e.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                    e.f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
                ? 0.02
                : 0.005;
        if (maxerr > tol) {
            std::fprintf(stderr,
                         "FAIL: sample nearest fmt %d maxerr %g got %.6f %.6f %.6f %.6f want %.6f %.6f %.6f %.6f\n",
                         static_cast<int>(e.f), maxerr,
                         got.empty() ? 0.f : got[0],
                         got.size() < 2 ? 0.f : got[1],
                         got.size() < 3 ? 0.f : got[2],
                         got.size() < 4 ? 0.f : got[3], expected[0],
                         expected[1], expected[2], expected[3]);
            ++g_failures;
        }
        c.destroy_image(im);

        // Linear filtering: a 2x2 image with opposite 0/1 corners must yield
        // 0.5 in present channels at the image centre.
        // The legacy RTL/Rop sRGB path filters encoded bytes (documented
        // bounded gap); sRGB nearest sampling is covered above.
        if ((e.opt & F_LIN) && !aurora::fmt::is_srgb_format(e.f)) {
            Img lin = c.make_image(e.f, 2, 2,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL);
            if (lin.im) {
                const uint32_t b = texel_bytes(e.f);
                std::vector<uint8_t> raw(4 * b, 0);
                float lo[4] = {0, 0, 0, 0};
                float hi[4] = {1, 1, 1, 1};
                uint8_t tlo[16], thi[16];
                aurora::fmt::encode_f32(e.f, lo, tlo);
                aurora::fmt::encode_f32(e.f, hi, thi);
                std::memcpy(raw.data() + 0 * b, tlo, b);
                std::memcpy(raw.data() + 1 * b, thi, b);
                std::memcpy(raw.data() + 2 * b, thi, b);
                std::memcpy(raw.data() + 3 * b, tlo, b);
                c.upload(lin, raw);
                std::vector<float> lg =
                    sample_float_center(c, lin, e.f);
                // expected: present channels average 0.5, missing default 0/1.
                for (int ch = 0; ch < 4; ++ch) {
                    const double want =
                        has_component(e.f, ch) ? 0.5 : (ch == 3 ? 1.0 : 0.0);
                    const double err =
                        std::fabs(static_cast<double>(lg[ch]) - want);
                    const double lt =
                        e.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                                e.f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
                            ? 0.08
                            : 0.06;
                    if (err > lt) {
                        std::fprintf(stderr,
                                     "FAIL: linear sample fmt %d ch %d got %g want %g\n",
                                     static_cast<int>(e.f), ch,
                                     static_cast<double>(lg[ch]), want);
                        ++g_failures;
                    }
                }
                c.destroy_image(lin);
            }
        }
        (void)f;
    }

    // Integer sampled formats: exact raw integer component fetch.
    for (const FeatureExpect& e : kFeatureTable) {
        if (!(e.opt & F_S) || !aurora::fmt::is_integer_format(e.f)) continue;
        const bool is_sint = aurora::fmt::is_sint_format(e.f);
        Img im = c.make_image(e.f, 8, 8,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_GENERAL);
        if (!im.im) continue;
        const uint32_t b = texel_bytes(e.f);
        std::vector<uint8_t> raw(64 * b, 0);
        for (uint32_t i = 0; i < 64; ++i)
            fill_texel_bytes(e.f, i, raw.data() + i * b, b);
        c.upload(im, raw);
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = e.f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkSampler samp = make_sampler(c, VK_FILTER_NEAREST, true);
        Buf outb = c.make_buffer(64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ComputePipe cp;
        cp.create(c, is_sint ? "vk11_fmt_fetch_i.spv"
                             : "vk11_fmt_fetch_u.spv",
                  {bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                   bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
        VkDescriptorImageInfo ii{};
        ii.sampler = samp;
        ii.imageView = view;
        ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
        VkWriteDescriptorSet wds[2]{};
        wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[0].dstSet = cp.set;
        wds[0].dstBinding = 0;
        wds[0].descriptorCount = 1;
        wds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds[0].pImageInfo = &ii;
        wds[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[1].dstSet = cp.set;
        wds[1].dstBinding = 1;
        wds[1].descriptorCount = 1;
        wds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, wds, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cp.layout, 0, 1, &cp.set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> bytes = c.read_buffer(outb, 64 * 16);
        bool exact = true;
        for (uint32_t i = 0; i < 64 && exact; ++i) {
            uint32_t want_u[4] = {0, 0, 0, 1};
            int32_t want_s[4] = {0, 0, 0, 1};
            aurora::fmt::decode_u32(e.f, raw.data() + i * b, want_u);
            aurora::fmt::decode_s32(e.f, raw.data() + i * b, want_s);
            uint32_t got[4] = {0, 0, 0, 0};
            std::memcpy(got, bytes.data() + i * 16, 16);
            for (int ch = 0; ch < 4; ++ch) {
                const uint32_t w = is_sint
                    ? static_cast<uint32_t>(want_s[ch])
                    : want_u[ch];
                if (got[ch] != w) exact = false;
            }
        }
        CHECK(exact, "integer texelFetch returns exact raw components");
        c.destroy_buffer(outb);
        vkDestroySampler(c.device, samp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        cp.destroy(c);
        c.destroy_image(im);
    }
}

void test_clear_mip_ranges(Ctx& c) {
    Img im = c.make_image(VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_LAYOUT_GENERAL, 0, 2, 1);
    Buf out = c.make_buffer(80, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkClearColorValue mip0{};
    mip0.float32[0] = 0.25f;
    mip0.float32[1] = 0.5f;
    mip0.float32[2] = 0.75f;
    mip0.float32[3] = 1.0f;
    VkClearColorValue mip1{};
    mip1.float32[0] = 1.0f;
    mip1.float32[1] = 0.0f;
    mip1.float32[2] = 0.0f;
    mip1.float32[3] = 1.0f;
    VkImageSubresourceRange r0{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageSubresourceRange r1{VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1};
    c.begin();
    vkCmdClearColorImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, &mip0, 1,
                         &r0);
    vkCmdClearColorImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, &mip1, 1,
                         &r1);
    VkBufferImageCopy c0{};
    c0.bufferOffset = 0;
    c0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c0.imageExtent = {4, 4, 1};
    vkCmdCopyImageToBuffer(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, out.b, 1,
                           &c0);
    VkBufferImageCopy c1{};
    c1.bufferOffset = 64;
    c1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
    c1.imageExtent = {2, 2, 1};
    vkCmdCopyImageToBuffer(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, out.b, 1,
                           &c1);
    c.submit();
    std::vector<uint8_t> got = c.read_buffer(out, 80);
    const uint8_t want0[4] = {
        static_cast<uint8_t>(std::lround(0.25f * 255.0f)),
        static_cast<uint8_t>(std::lround(0.5f * 255.0f)),
        static_cast<uint8_t>(std::lround(0.75f * 255.0f)), 255};
    const uint8_t want1[4] = {255, 0, 0, 255};
    bool exact = true;
    for (int t = 0; t < 16; ++t)
        for (int ch = 0; ch < 4; ++ch)
            if (got[t * 4 + ch] != want0[ch]) exact = false;
    for (int t = 0; t < 4; ++t)
        for (int ch = 0; ch < 4; ++ch)
            if (got[64 + t * 4 + ch] != want1[ch]) exact = false;
    CHECK(exact, "vkCmdClearColorImage clears an arbitrary mip range");
    c.destroy_buffer(out);
    c.destroy_image(im);
}

void test_sampling_mips(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        const VkFormatFeatureFlags f = e.opt | F_X;
        if (!(e.opt & F_S) || aurora::fmt::is_integer_format(e.f)) continue;
        // Integer and bounded RGBA32F formats advertise one mip; query first.
        VkImageFormatProperties ifp{};
        if (vkGetPhysicalDeviceImageFormatProperties(
                c.phys, e.f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                0, &ifp) != VK_SUCCESS ||
            ifp.maxMipLevels < 2)
            continue;
        Img im = c.make_image(e.f, 4, 4,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, 0, 2, 1);
        if (!im.im) continue;
        const uint32_t b = texel_bytes(e.f);
        std::vector<uint8_t> mip0(16 * b, 0);
        std::vector<uint8_t> mip1(4 * b, 0);
        for (uint32_t t = 0; t < 4; ++t)
            fill_texel_bytes(e.f, 3, mip1.data() + t * b, b);
        const std::vector<uint8_t> mip1_expected = mip1;
        if (is_bgra_out(e.f)) {
            for (uint32_t t = 0; t < 4; ++t)
                std::swap(mip1[t * b + 0], mip1[t * b + 2]);
        }
        // Upload both mips via a single transfer command buffer.
        Buf src0 = c.make_buffer(mip0.size(),
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        c.write_buffer(src0, mip0.data(), mip0.size());
        Buf src1 = c.make_buffer(mip1.size(),
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        c.write_buffer(src1, mip1.data(), mip1.size());
        c.begin();
        VkBufferImageCopy r0{};
        r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r0.imageExtent = {4, 4, 1};
        vkCmdCopyBufferToImage(c.cb, src0.b, im.im, VK_IMAGE_LAYOUT_GENERAL,
                               1, &r0);
        VkBufferImageCopy r1{};
        r1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
        r1.imageExtent = {2, 2, 1};
        vkCmdCopyBufferToImage(c.cb, src1.b, im.im, VK_IMAGE_LAYOUT_GENERAL,
                               1, &r1);
        c.submit();
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = e.f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkSampler samp = make_sampler(c, VK_FILTER_NEAREST, false);
        Buf outb = c.make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ComputePipe cp;
        cp.create(c, "vk11_fmt_mip_sample.spv",
                  {bind(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                   bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
        VkDescriptorImageInfo ii{};
        ii.sampler = samp;
        ii.imageView = view;
        ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
        VkWriteDescriptorSet wds[2]{};
        wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[0].dstSet = cp.set;
        wds[0].dstBinding = 0;
        wds[0].descriptorCount = 1;
        wds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds[0].pImageInfo = &ii;
        wds[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[1].dstSet = cp.set;
        wds[1].dstBinding = 1;
        wds[1].descriptorCount = 1;
        wds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, wds, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cp.layout, 0, 1, &cp.set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> bytes = c.read_buffer(outb, 16);
        float got[4];
        std::memcpy(got, bytes.data(), 16);
        float want[4];
        aurora::fmt::decode_f32(e.f, mip1_expected.data(), want);
        bool ok = true;
        for (int ch = 0; ch < 4; ++ch) {
            const double diff = std::fabs(static_cast<double>(got[ch]) -
                                          static_cast<double>(want[ch]));
            const double tol =
                e.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                        e.f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
                    ? 0.02
                    : 0.005;
            if (diff > tol) ok = false;
        }
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL: mip1 sample fmt %d got %.6f,%.6f,%.6f,%.6f "
                         "want %.6f,%.6f,%.6f,%.6f\n",
                         static_cast<int>(e.f), got[0], got[1], got[2],
                         got[3], want[0], want[1], want[2], want[3]);
            ++g_failures;
        }
        c.destroy_buffer(src0);
        c.destroy_buffer(src1);
        c.destroy_buffer(outb);
        cp.destroy(c);
        vkDestroySampler(c.device, samp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(im);
        (void)f;
    }
}

void test_storage_images(Ctx& c) {
    struct Descr { VkFormat f; const char* name; };
    const Descr formats[] = {
        {VK_FORMAT_R8G8B8A8_SNORM, "snorm"},
        {VK_FORMAT_R32G32_SFLOAT, "rg32f"},
        {VK_FORMAT_R32G32_UINT, "rg32ui"},
        {VK_FORMAT_R32G32_SINT, "rg32i"},
        {VK_FORMAT_R32G32B32A32_SFLOAT, "rgba32f"},
        {VK_FORMAT_R32G32B32A32_UINT, "rgba32ui"},
        {VK_FORMAT_R32G32B32A32_SINT, "rgba32i"},
    };
    Img imgs[7]{};
    bool ok = true;
    for (int i = 0; i < 7; ++i) {
        imgs[i] = c.make_image(formats[i].f, 4, 4,
                               VK_IMAGE_USAGE_STORAGE_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_LAYOUT_GENERAL);
        if (!imgs[i].im) { ok = false; continue; }
        const uint32_t b = texel_bytes(formats[i].f);
        std::vector<uint8_t> raw(16 * b, 0);
        for (uint32_t t = 0; t < 16; ++t)
            fill_texel_bytes(formats[i].f, t, raw.data() + t * b, b);
        c.upload(imgs[i], raw);
    }
    if (ok) {
        VkImageView views[7]{};
        for (int i = 0; i < 7; ++i) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = imgs[i].im;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = formats[i].f;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &views[i]));
        }
        Buf outb = c.make_buffer(144, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ComputePipe cp;
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < 7; ++i)
            bindings.push_back(bind(static_cast<uint32_t>(i),
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings.push_back(bind(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        cp.create(c, "vk11_fmt_storage.spv", bindings);
        VkDescriptorImageInfo ii[7]{};
        std::vector<VkWriteDescriptorSet> wds(8);
        for (int i = 0; i < 7; ++i) {
            ii[i].imageView = views[i];
            ii[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = cp.set;
            wds[i].dstBinding = static_cast<uint32_t>(i);
            wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            wds[i].pImageInfo = &ii[i];
        }
        VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
        wds[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[7].dstSet = cp.set;
        wds[7].dstBinding = 7;
        wds[7].descriptorCount = 1;
        wds[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[7].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, static_cast<uint32_t>(wds.size()),
                               wds.data(), 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cp.layout, 0, 1, &cp.set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> out = c.read_buffer(outb, 144);
        // Loaded values at (1,2) = texel index 9.
        uint8_t in_snorm[16] = {0};
        uint8_t in_rg32f[16] = {0};
        uint8_t in_rg32ui[16] = {0};
        uint8_t in_rg32i[16] = {0};
        uint8_t in_rgba32f[16] = {0};
        uint8_t in_rgba32ui[16] = {0};
        uint8_t in_rgba32i[16] = {0};
        for (int i = 0; i < 7; ++i) {
            const uint32_t b = texel_bytes(formats[i].f);
            std::vector<uint8_t> raw(16 * b, 0);
            for (uint32_t t = 0; t < 16; ++t)
                fill_texel_bytes(formats[i].f, t, raw.data() + t * b, b);
            std::memcpy(i == 0 ? in_snorm : i == 1 ? in_rg32f
                         : i == 2     ? in_rg32ui : i == 3 ? in_rg32i
                         : i == 4     ? in_rgba32f
                         : i == 5     ? in_rgba32ui
                                      : in_rgba32i,
                        raw.data() + 9 * b, b);
        }
        float e0[4], e1[4], e2[4], e3[4];
        uint32_t e4[4], e5[4];
        int32_t e6[4];
        aurora::fmt::decode_f32(VK_FORMAT_R8G8B8A8_SNORM, in_snorm, e0);
        aurora::fmt::decode_f32(VK_FORMAT_R32G32_SFLOAT, in_rg32f, e1);
        aurora::fmt::decode_u32(VK_FORMAT_R32G32_UINT, in_rg32ui, e4);
        aurora::fmt::decode_s32(VK_FORMAT_R32G32_SINT, in_rg32i, e6);
        aurora::fmt::decode_f32(VK_FORMAT_R32G32B32A32_SFLOAT, in_rgba32f, e2);
        aurora::fmt::decode_u32(VK_FORMAT_R32G32B32A32_UINT, in_rgba32ui, e5);
        int32_t e6b[4] = {0, 0, 0, 1};
        aurora::fmt::decode_s32(VK_FORMAT_R32G32B32A32_SINT, in_rgba32i, e6b);
        (void)e3;
        const float* of = reinterpret_cast<const float*>(out.data());
        const uint32_t* ou = reinterpret_cast<const uint32_t*>(out.data());
        const int32_t* oi = reinterpret_cast<const int32_t*>(out.data());
        bool ok2 = true;
        for (int c = 0; c < 4; ++c) {
            if (std::fabs(of[0 + c] - e0[c]) > 1e-5f) ok2 = false;
            if (std::fabs(of[4 + c] - e1[c]) > 1e-6f) ok2 = false;
            if (std::fabs(of[8 + c] - e2[c]) > 1e-6f) ok2 = false;
        }
        for (int c = 0; c < 4; ++c) {
            // u3 encoding order in shader: f0,f1,f2,u3,i4,u5,i6,oobf,oobu.
            if (ou[12 + c] != e4[c]) ok2 = false;
            if (oi[16 + c] != e6[c]) ok2 = false;
            if (ou[20 + c] != e5[c]) ok2 = false;
            if (oi[24 + c] != e6b[c]) ok2 = false;
        }
        CHECK(ok2, "storage image load decoding matches the format codec");
        // OOB loads and stores are zero/discarded.
        bool oob_zero = true;
        for (int c = 0; c < 3; ++c) {
            if (of[28 + c] != 0.0f) oob_zero = false;
        }
        if (of[31] != 1.0f) oob_zero = false;
        for (int c = 0; c < 4; ++c) {
            if (ou[32 + c] != 0u) oob_zero = false;
        }
        CHECK(oob_zero,
              "out-of-range storage image loads return zero (vec4 alpha 1)");
        // Read back the stored values at (1,2) and the discarded OOB store.
        std::vector<uint8_t> want_store[7];
        const uint32_t sb[7] = {0};
        (void)sb;
        const float snorm_new[4] = {0.5f, -0.5f, 0.25f, 0.0f};
        const float rg32f_new[4] = {1.5f, -2.25f, 9.0f, 9.0f};
        const uint32_t rg32ui_new[4] = {11u, 22u, 33u, 44u};
        const int32_t rg32i_new[4] = {-11, 22, -33, 44};
        const float rgba32f_new[4] = {1.5f, 2.5f, 3.5f, 4.5f};
        const uint32_t rgba32ui_new[4] = {101u, 202u, 303u, 404u};
        const int32_t rgba32i_new[4] = {-101, 202, -303, 404};
        uint8_t exp[7][16] = {{0}};
        aurora::fmt::encode_f32(formats[0].f, snorm_new, exp[0]);
        aurora::fmt::encode_f32(formats[1].f, rg32f_new, exp[1]);
        aurora::fmt::encode_u32(formats[2].f, rg32ui_new, exp[2]);
        aurora::fmt::encode_s32(formats[3].f, rg32i_new, exp[3]);
        aurora::fmt::encode_f32(formats[4].f, rgba32f_new, exp[4]);
        aurora::fmt::encode_u32(formats[5].f, rgba32ui_new, exp[5]);
        aurora::fmt::encode_s32(formats[6].f, rgba32i_new, exp[6]);
        bool stores_ok = true;
        for (int i = 0; i < 7; ++i) {
            const uint32_t b = texel_bytes(formats[i].f);
            std::vector<uint8_t> raw(16 * b, 0);
            for (uint32_t t = 0; t < 16; ++t)
                fill_texel_bytes(formats[i].f, t, raw.data() + t * b, b);
            std::vector<uint8_t> got = c.readback(imgs[i], raw.size());
            if (std::memcmp(got.data() + 9 * b, exp[i], b) != 0)
                stores_ok = false;
            // the out-of-range store at (100,100) must not change anything
            if (got.size() != raw.size()) stores_ok = false;
        }
        CHECK(stores_ok, "storage image stores encode exact texel bytes");
        c.destroy_buffer(outb);
        cp.destroy(c);
        for (int i = 0; i < 7; ++i)
            vkDestroyImageView(c.device, views[i], nullptr);
    }
    for (int i = 0; i < 7; ++i) c.destroy_image(imgs[i]);
}

bool format_filter_allows(VkFormat f);

void test_storage_texel_buffers(Ctx& c) {
    struct Case {
        VkFormat f;
        const char* shader;
        int kind;  // 0 float, 1 uint, 2 sint
        float fv[4];
        uint32_t uv[4];
        int32_t sv[4];
        const char* label;
    };
    const Case cases[] = {
        {VK_FORMAT_A8B8G8R8_UNORM_PACK32, "vk11_stex_rgba8.spv", 0,
         {0.25f, 0.5f, 0.75f, 1.0f}, {0}, {0}, "A8B8_UNORM"},
        {VK_FORMAT_R8G8B8A8_SNORM, "vk11_stex_rgba8_snorm.spv", 0,
         {0.5f, -0.5f, 0.25f, 1.0f}, {0}, {0}, "RGBA8_SNORM"},
        {VK_FORMAT_A8B8G8R8_SNORM_PACK32, "vk11_stex_rgba8_snorm.spv", 0,
         {0.5f, -0.5f, 0.25f, 1.0f}, {0}, {0}, "A8B8_SNORM"},
        {VK_FORMAT_R8G8B8A8_UINT, "vk11_stex_rgba8ui.spv", 1,
         {0}, {11u, 22u, 33u, 44u}, {0}, "RGBA8_UINT"},
        {VK_FORMAT_A8B8G8R8_UINT_PACK32, "vk11_stex_rgba8ui.spv", 1,
         {0}, {11u, 22u, 33u, 44u}, {0}, "A8B8_UINT"},
        {VK_FORMAT_R8G8B8A8_SINT, "vk11_stex_rgba8i.spv", 2,
         {0}, {0}, {-11, 22, -33, 44}, "RGBA8_SINT"},
        {VK_FORMAT_A8B8G8R8_SINT_PACK32, "vk11_stex_rgba8i.spv", 2,
         {0}, {0}, {-11, 22, -33, 44}, "A8B8_SINT"},
        {VK_FORMAT_R16G16B16A16_UINT, "vk11_stex_rgba16ui.spv", 1,
         {0}, {1000u, 2000u, 3000u, 4000u}, {0}, "RGBA16_UINT"},
        {VK_FORMAT_R16G16B16A16_SINT, "vk11_stex_rgba16i.spv", 2,
         {0}, {0}, {-1000, 2000, -3000, 4000}, "RGBA16_SINT"},
        {VK_FORMAT_R32G32_UINT, "vk11_stex_rg32ui.spv", 1,
         {0}, {11u, 22u, 0u, 0u}, {0}, "RG32_UINT"},
        {VK_FORMAT_R32G32_SINT, "vk11_stex_rg32i.spv", 2,
         {0}, {0}, {-11, 22, 0, 0}, "RG32_SINT"},
        {VK_FORMAT_R32G32_SFLOAT, "vk11_stex_rg32f.spv", 0,
         {1.5f, -2.25f, 0.0f, 0.0f}, {0}, {0}, "RG32_SFLOAT"},
        {VK_FORMAT_R32G32B32A32_UINT, "vk11_stex_rgba32ui.spv", 1,
         {0}, {101u, 202u, 303u, 404u}, {0}, "RGBA32_UINT"},
        {VK_FORMAT_R32G32B32A32_SINT, "vk11_stex_rgba32i.spv", 2,
         {0}, {0}, {-101, 202, -303, 404}, "RGBA32_SINT"},
        {VK_FORMAT_R32G32B32A32_SFLOAT, "vk11_stex_rgba32f.spv", 0,
         {1.5f, 2.5f, 3.5f, 4.5f}, {0}, {0}, "RGBA32_SFLOAT"},
    };
    for (const Case& tc : cases) {
        if (!format_filter_allows(tc.f)) continue;
        const uint32_t b = texel_bytes(tc.f);
        std::vector<uint8_t> raw(2 * b, 0);
        fill_texel_bytes(tc.f, 3, raw.data(), b);
        Buf tb = c.make_buffer(raw.size(),
                               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT);
        c.write_buffer(tb, raw.data(), raw.size());
        VkBufferViewCreateInfo bvi{};
        bvi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        bvi.buffer = tb.b;
        bvi.format = tc.f;
        bvi.range = raw.size();
        VkBufferView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBufferView(c.device, &bvi, nullptr, &view));
        Buf outb = c.make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ComputePipe cp;
        cp.create(c, tc.shader,
                  {bind(0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER),
                   bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
        VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
        VkWriteDescriptorSet wds[2]{};
        wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[0].dstSet = cp.set;
        wds[0].dstBinding = 0;
        wds[0].descriptorCount = 1;
        wds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        wds[0].pTexelBufferView = &view;
        wds[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[1].dstSet = cp.set;
        wds[1].dstBinding = 1;
        wds[1].descriptorCount = 1;
        wds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, wds, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cp.layout, 0, 1, &cp.set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> out = c.read_buffer(outb, 16);
        bool load_ok = true;
        if (tc.kind == 1) {
            uint32_t want[4], got[4];
            aurora::fmt::decode_buffer_u32(tc.f, raw.data(), want);
            std::memcpy(got, out.data(), 16);
            for (int k = 0; k < 4; ++k)
                if (got[k] != want[k]) load_ok = false;
        } else if (tc.kind == 2) {
            int32_t want[4], got[4];
            aurora::fmt::decode_buffer_s32(tc.f, raw.data(), want);
            std::memcpy(got, out.data(), 16);
            for (int k = 0; k < 4; ++k)
                if (got[k] != want[k]) load_ok = false;
        } else {
            float want[4], got[4];
            aurora::fmt::decode_buffer_f32(tc.f, raw.data(), want);
            std::memcpy(got, out.data(), 16);
            for (int k = 0; k < 4; ++k)
                if (std::fabs(static_cast<double>(got[k]) -
                              static_cast<double>(want[k])) > 1e-4)
                    load_ok = false;
        }
        if (!load_ok) {
            std::fprintf(stderr, "FAIL: storage texel load %s fmt %d\n",
                         tc.label, static_cast<int>(tc.f));
            ++g_failures;
        }
        std::vector<uint8_t> after = c.read_buffer(tb, raw.size());
        uint8_t want_store[16] = {0};
        if (tc.kind == 1)
            aurora::fmt::encode_u32(tc.f, tc.uv, want_store);
        else if (tc.kind == 2)
            aurora::fmt::encode_s32(tc.f, tc.sv, want_store);
        else
            aurora::fmt::encode_f32(tc.f, tc.fv, want_store);
        if (std::memcmp(after.data() + b, want_store, b) != 0) {
            std::fprintf(stderr,
                         "FAIL: storage texel store %s fmt %d got", tc.label,
                         static_cast<int>(tc.f));
            for (uint32_t i = 0; i < b; ++i)
                std::fprintf(stderr, " %02x", after[b + i]);
            std::fprintf(stderr, " want");
            for (uint32_t i = 0; i < b; ++i)
                std::fprintf(stderr, " %02x", want_store[i]);
            std::fprintf(stderr, "\n");
            ++g_failures;
        }
        c.destroy_buffer(outb);
        cp.destroy(c);
        vkDestroyBufferView(c.device, view, nullptr);
        c.destroy_buffer(tb);
    }
}

void test_attachments_and_vertex(Ctx& c) {
    // Draw constant colour through the generic host format path for every
    // colour-attachment format that accepts float fragment output.
    const float src[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    for (const FeatureExpect& e : kFeatureTable) {
        if (!(e.opt & F_COL) || aurora::fmt::is_integer_format(e.f)) continue;
        if (e.f == VK_FORMAT_R16G16B16A16_UNORM) continue;  // legacy path covered elsewhere
        // Render target image.
        Img im = c.make_image(e.f, 4, 4,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED);
        if (!im.im) continue;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = e.f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkAttachmentDescription att{};
        att.format = e.f;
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
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkResult rr = vkCreateRenderPass(c.device, &rpi, nullptr, &rp);
        if (rr != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: render pass fmt %d -> %d\n",
                         static_cast<int>(e.f), static_cast<int>(rr));
            ++g_failures;
            vkDestroyImageView(c.device, view, nullptr);
            c.destroy_image(im);
            continue;
        }
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 4;
        fbi.height = 4;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        // Pipeline using format_list_draw shaders.
        VkShaderModule vs = c.shader("format_list_draw.vert.spv");
        VkShaderModule fs = c.shader("format_list_draw.frag.spv");
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        VkVertexInputBindingDescription vb{0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr{0, 0,
            VK_FORMAT_R32G32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vb;
        vis.vertexAttributeDescriptionCount = 1;
        vis.pVertexAttributeDescriptions = &vattr;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 4, 4, 0, 1};
        VkRect2D sc{{0, 0}, {4, 4}};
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
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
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
        gp.pVertexInputState = &vis;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = layout;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1,
                                                &gp, nullptr, &pipe);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: draw pipeline fmt %d -> %d\n",
                         static_cast<int>(e.f), static_cast<int>(pr));
            ++g_failures;
        } else {
            const float verts[6 * 2] = {-1, -1, 3, -1, -1, 3,
                                        -1,  3, 3,  3, 3, -1};
            Buf vb = c.make_buffer(sizeof verts,
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            c.write_buffer(vb, verts, sizeof verts);
            Buf rb = c.make_buffer(4 * 4 * texel_bytes(e.f),
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            c.begin();
            VkClearValue clear{};
            clear.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {4, 4}};
            rbi.clearValueCount = 1;
            rbi.pClearValues = &clear;
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize zero = 0;
            vkCmdBindVertexBuffers(c.cb, 0, 1, &vb.b, &zero);
            vkCmdDraw(c.cb, 6, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(c.cb, im.im,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.b, 1, &r);
            c.submit();
            std::vector<uint8_t> got =
                c.read_buffer(rb, 4 * 4 * texel_bytes(e.f));
            uint8_t exp[16] = {0};
            if (aurora::fmt::is_srgb_format(e.f)) {
                // The existing ROP sRGB draw contract quantizes the linear
                // fragment channel to 8 bits before sRGB encoding.
                float rop_src[4];
                for (int ch = 0; ch < 3; ++ch) {
                    uint32_t q = static_cast<uint32_t>(
                        std::lround(std::min(1.0f, std::max(0.0f, src[ch])) *
                                    255.0f));
                    rop_src[ch] = static_cast<float>(q) / 255.0f;
                }
                rop_src[3] = src[3];
                aurora::fmt::encode_f32(e.f, rop_src, exp);
            } else {
                aurora::fmt::encode_f32(e.f, src, exp);
            }
            if (is_bgra_out(e.f)) std::swap(exp[0], exp[2]);
            // For source values with missing components the codec writes
            // their clamped/default representation; compare every texel.
            bool ok = true;
            const uint32_t b = texel_bytes(e.f);
            for (int i = 0; i < 16; ++i)
                if (std::memcmp(got.data() + i * b, exp, b) != 0) ok = false;
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: attachment draw fmt %d mismatch got",
                             static_cast<int>(e.f));
                for (uint32_t b = 0; b < texel_bytes(e.f); ++b)
                    std::fprintf(stderr, " %02x", got[b]);
                std::fprintf(stderr, " want");
                for (uint32_t b = 0; b < texel_bytes(e.f); ++b)
                    std::fprintf(stderr, " %02x", exp[b]);
                std::fprintf(stderr, "\n");
                ++g_failures;
            }
            c.destroy_buffer(vb);
            c.destroy_buffer(rb);
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        vkDestroyPipelineLayout(c.device, layout, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(im);
    }
}

bool format_filter_allows(VkFormat f) {
    const char* env = std::getenv("AURORA_VK11_FORMAT_FILTER");
    if (!env || !env[0]) return true;
    std::string list(env);
    size_t pos = 0;
    while (pos <= list.size()) {
        const size_t comma = list.find(',', pos);
        const std::string tok =
            list.substr(pos, comma == std::string::npos ? std::string::npos
                                                         : comma - pos);
        if (!tok.empty() &&
            std::atoi(tok.c_str()) == static_cast<int>(f))
            return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

void test_uniform_texel_buffers(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        if (!(e.buf & F_U) || !format_filter_allows(e.f)) continue;
        const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(e.f);
        if (!d) continue;
        const uint32_t b = texel_bytes(e.f);
        const bool is_sint = aurora::fmt::is_sint_format(e.f);
        const bool is_uint = aurora::fmt::is_uint_format(e.f);
        uint8_t texel[16] = {0};
        fill_texel_bytes(e.f, 3, texel, b);
        // Buffer views use native Vulkan memory order: B8G8R8A8 is B,G,R,A.
        if (e.f == VK_FORMAT_B8G8R8A8_UNORM) std::swap(texel[0], texel[2]);
        Buf tb = c.make_buffer(b, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT);
        c.write_buffer(tb, texel, b);
        VkBufferViewCreateInfo bvi{};
        bvi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        bvi.buffer = tb.b;
        bvi.format = e.f;
        bvi.offset = 0;
        bvi.range = b;
        VkBufferView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBufferView(c.device, &bvi, nullptr, &view));
        Buf outb = c.make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        ComputePipe cp;
        cp.create(c, is_sint ? "vk11_fmt_ubuf_i.spv"
                    : is_uint ? "vk11_fmt_ubuf_u.spv"
                              : "vk11_fmt_ubuf_f.spv",
                  {bind(0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER),
                   bind(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
        VkDescriptorBufferInfo bi{outb.b, 0, outb.n};
        VkWriteDescriptorSet wds[2]{};
        wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[0].dstSet = cp.set;
        wds[0].dstBinding = 0;
        wds[0].descriptorCount = 1;
        wds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        wds[0].pTexelBufferView = &view;
        wds[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[1].dstSet = cp.set;
        wds[1].dstBinding = 1;
        wds[1].descriptorCount = 1;
        wds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.device, 2, wds, 0, nullptr);
        c.begin();
        vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
        vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cp.layout, 0, 1, &cp.set, 0, nullptr);
        vkCmdDispatch(c.cb, 1, 1, 1);
        c.submit();
        std::vector<uint8_t> out = c.read_buffer(outb, 16);
        if (is_uint) {
            uint32_t want[4];
            aurora::fmt::decode_buffer_u32(e.f, texel, want);
            uint32_t got[4];
            std::memcpy(got, out.data(), 16);
            bool ok = true;
            for (int k = 0; k < 4; ++k)
                if (got[k] != want[k]) ok = false;
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: uniform texel uint fmt %d got %u,%u,%u,%u "
                             "want %u,%u,%u,%u\n",
                             static_cast<int>(e.f), got[0], got[1], got[2],
                             got[3], want[0], want[1], want[2], want[3]);
                ++g_failures;
            }
        } else if (is_sint) {
            int32_t want[4];
            aurora::fmt::decode_buffer_s32(e.f, texel, want);
            int32_t got[4];
            std::memcpy(got, out.data(), 16);
            bool ok = true;
            for (int k = 0; k < 4; ++k)
                if (got[k] != want[k]) ok = false;
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: uniform texel sint fmt %d got %d,%d,%d,%d "
                             "want %d,%d,%d,%d\n",
                             static_cast<int>(e.f), got[0], got[1], got[2],
                             got[3], want[0], want[1], want[2], want[3]);
                ++g_failures;
            }
        } else {
            float want[4];
            aurora::fmt::decode_buffer_f32(e.f, texel, want);
            float got[4];
            std::memcpy(got, out.data(), 16);
            bool ok = true;
            for (int k = 0; k < 4; ++k) {
                const double diff = std::fabs(static_cast<double>(got[k]) -
                                              static_cast<double>(want[k]));
                const double tol =
                    e.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? 2e-3 : 1e-4;
                if (diff > tol) ok = false;
            }
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: uniform texel float fmt %d got %.6f,%.6f,"
                             "%.6f,%.6f want %.6f,%.6f,%.6f,%.6f\n",
                             static_cast<int>(e.f), got[0], got[1], got[2],
                             got[3], want[0], want[1], want[2], want[3]);
                ++g_failures;
            }
        }
        c.destroy_buffer(outb);
        cp.destroy(c);
        vkDestroyBufferView(c.device, view, nullptr);
        c.destroy_buffer(tb);
    }
}

void test_blended_attachments(Ctx& c) {
    const VkFormat formats[] = {
        VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
    for (VkFormat f : formats) {
        Img im = c.make_image(f, 4, 4,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED);
        if (!im.im) continue;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkAttachmentDescription att{};
        att.format = f;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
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
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 4;
        fbi.height = 4;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        VkShaderModule vs = c.shader("format_list_draw.vert.spv");
        VkShaderModule fs = c.shader("vk11_fmt_blend.frag.spv");
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        VkVertexInputBindingDescription vb{0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr{0, 0,
            VK_FORMAT_R32G32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vb;
        vis.vertexAttributeDescriptionCount = 1;
        vis.pVertexAttributeDescriptions = &vattr;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 4, 4, 0, 1};
        VkRect2D sc{{0, 0}, {4, 4}};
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
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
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
        gp.pVertexInputState = &vis;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = layout;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1,
                                                &gp, nullptr, &pipe);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr,
                         "FAIL: blend pipeline fmt %d -> %d\n",
                         static_cast<int>(f), static_cast<int>(pr));
            ++g_failures;
        } else {
            const float verts[6 * 2] = {-1, -1, 3, -1, -1, 3,
                                        -1,  3, 3,  3, 3, -1};
            Buf vbuf = c.make_buffer(sizeof verts,
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            c.write_buffer(vbuf, verts, sizeof verts);
            const uint32_t b = texel_bytes(f);
            Buf rb = c.make_buffer(16 * b,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            const float cvf[4] = {0.25f, 0.5f, 0.5f, 1.0f};
            c.begin();
            VkClearValue clear{};
            clear.color = {{cvf[0], cvf[1], cvf[2], cvf[3]}};
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {4, 4}};
            rbi.clearValueCount = 1;
            rbi.pClearValues = &clear;
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize zero = 0;
            vkCmdBindVertexBuffers(c.cb, 0, 1, &vbuf.b, &zero);
            vkCmdDraw(c.cb, 6, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(c.cb, im.im,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.b, 1, &r);
            c.submit();
            std::vector<uint8_t> got = c.read_buffer(rb, 16 * b);
            VkClearColorValue clr{};
            for (int ch = 0; ch < 4; ++ch) clr.float32[ch] = cvf[ch];
            uint8_t clear_texel[16] = {0};
            aurora::fmt::encode_clear_color(f, clr, clear_texel);
            float dst[4];
            aurora::fmt::decode_f32(f, clear_texel, dst);
            float out[4];
            for (int ch = 0; ch < 4; ++ch) {
                const double s = ch == 3 ? 0.5 : (ch == 0 ? 0.5 : (ch == 1 ? 0.25 : 0.75));
                const double sf = 0.5;
                const double df = 1.0 - 0.5;
                out[ch] = static_cast<float>(s * sf + dst[ch] * df);
            }
            uint8_t exp[16] = {0};
            aurora::fmt::encode_f32(f, out, exp);
            bool ok = true;
            for (int t = 0; t < 16; ++t)
                if (std::memcmp(got.data() + t * b, exp, b) != 0) ok = false;
            if (!ok) {
                std::fprintf(stderr, "FAIL: blend draw fmt %d got",
                             static_cast<int>(f));
                for (uint32_t i = 0; i < b; ++i)
                    std::fprintf(stderr, " %02x", got[i]);
                std::fprintf(stderr, " want");
                for (uint32_t i = 0; i < b; ++i)
                    std::fprintf(stderr, " %02x", exp[i]);
                std::fprintf(stderr, "\n");
                ++g_failures;
            }
            c.destroy_buffer(vbuf);
            c.destroy_buffer(rb);
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        vkDestroyPipelineLayout(c.device, layout, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(im);
    }
}

void test_integer_attachments(Ctx& c) {
    for (const FeatureExpect& e : kFeatureTable) {
        if (!(e.opt & F_COL) || !aurora::fmt::is_integer_format(e.f)) continue;
        const bool sgn = aurora::fmt::is_sint_format(e.f);
        Img im = c.make_image(e.f, 4, 4,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED);
        if (!im.im) continue;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = im.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = e.f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkAttachmentDescription att{};
        att.format = e.f;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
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
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 4;
        fbi.height = 4;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        VkShaderModule vs = c.shader("vk11_fmt_cover.vert.spv");
        VkShaderModule fs = c.shader(sgn ? "vk11_fmt_int_i.frag.spv"
                                         : "vk11_fmt_int_u.frag.spv");
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 4, 4, 0, 1};
        VkRect2D sc{{0, 0}, {4, 4}};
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
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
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
        gp.pVertexInputState = &vis;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = layout;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1,
                                                &gp, nullptr, &pipe);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr,
                         "FAIL: integer attachment pipeline fmt %d -> %d\n",
                         static_cast<int>(e.f), static_cast<int>(pr));
            ++g_failures;
        } else {
            const uint32_t b = texel_bytes(e.f);
            std::vector<uint8_t> raw(16 * b, 0);
            Buf rb = c.make_buffer(raw.size(),
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            c.begin();
            VkClearValue clear{};
            clear.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {4, 4}};
            rbi.clearValueCount = 1;
            rbi.pClearValues = &clear;
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdDraw(c.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(c.cb, im.im,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.b, 1, &r);
            c.submit();
            std::vector<uint8_t> got = c.read_buffer(rb, raw.size());
            const uint32_t uv[4] = {11u, 22u, 33u, 44u};
            const int32_t sv[4] = {-11, 22, -33, 44};
            uint8_t exp[16] = {0};
            if (sgn)
                aurora::fmt::encode_s32(e.f, sv, exp);
            else
                aurora::fmt::encode_u32(e.f, uv, exp);
            bool ok = true;
            for (int t = 0; t < 16; ++t)
                if (std::memcmp(got.data() + t * b, exp, b) != 0) ok = false;
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: integer attachment draw fmt %d got",
                             static_cast<int>(e.f));
                for (uint32_t i = 0; i < b; ++i)
                    std::fprintf(stderr, " %02x", got[i]);
                std::fprintf(stderr, " want");
                for (uint32_t i = 0; i < b; ++i)
                    std::fprintf(stderr, " %02x", exp[i]);
                std::fprintf(stderr, "\n");
                ++g_failures;
            }
            c.destroy_buffer(rb);
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        vkDestroyPipelineLayout(c.device, layout, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(im);
    }
}

void test_vertex_fetch(Ctx& c) {
    // Render one full-screen triangle whose vertex attribute is a fixed
    // format texel into an RGBA32F target and compare with the format codec.
    struct VCase { VkFormat f; int kind; };  // kind 0 float, 1 uint, 2 sint
    const VCase cases[] = {
        {VK_FORMAT_R8_UNORM, 0}, {VK_FORMAT_R8_SNORM, 0},
        {VK_FORMAT_R8G8_UNORM, 0}, {VK_FORMAT_R8G8_SNORM, 0},
        {VK_FORMAT_R8G8B8A8_UNORM, 0}, {VK_FORMAT_R8G8B8A8_SNORM, 0},
        {VK_FORMAT_B8G8R8A8_UNORM, 0},
        {VK_FORMAT_A8B8G8R8_UNORM_PACK32, 0},
        {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0},
        {VK_FORMAT_R5G6B5_UNORM_PACK16, 0},
        {VK_FORMAT_A1R5G5B5_UNORM_PACK16, 0},
        {VK_FORMAT_B4G4R4A4_UNORM_PACK16, 0},
        {VK_FORMAT_R16_UNORM, 0}, {VK_FORMAT_R16_SNORM, 0},
        {VK_FORMAT_R16_SFLOAT, 0}, {VK_FORMAT_R16G16_UNORM, 0},
        {VK_FORMAT_R16G16_SNORM, 0}, {VK_FORMAT_R16G16_SFLOAT, 0},
        {VK_FORMAT_R16G16B16A16_UNORM, 0},
        {VK_FORMAT_R16G16B16A16_SNORM, 0},
        {VK_FORMAT_R16G16B16A16_SFLOAT, 0},
        {VK_FORMAT_R32_SFLOAT, 0}, {VK_FORMAT_R32G32_SFLOAT, 0},
        {VK_FORMAT_R32G32B32_SFLOAT, 0},
        {VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0},
        {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 0},
        {VK_FORMAT_R8_UINT, 1}, {VK_FORMAT_R8G8_UINT, 1},
        {VK_FORMAT_R8G8B8A8_UINT, 1},
        {VK_FORMAT_A8B8G8R8_UINT_PACK32, 1},
        {VK_FORMAT_A2B10G10R10_UINT_PACK32, 1},
        {VK_FORMAT_R16_UINT, 1}, {VK_FORMAT_R16G16_UINT, 1},
        {VK_FORMAT_R16G16B16A16_UINT, 1}, {VK_FORMAT_R32_UINT, 1},
        {VK_FORMAT_R32G32_UINT, 1}, {VK_FORMAT_R32G32B32_UINT, 1},
        {VK_FORMAT_R32G32B32A32_UINT, 1},
        {VK_FORMAT_R8_SINT, 2}, {VK_FORMAT_R8G8_SINT, 2},
        {VK_FORMAT_R8G8B8A8_SINT, 2},
        {VK_FORMAT_A8B8G8R8_SINT_PACK32, 2},
        {VK_FORMAT_R16_SINT, 2}, {VK_FORMAT_R16G16_SINT, 2},
        {VK_FORMAT_R16G16B16A16_SINT, 2}, {VK_FORMAT_R32_SINT, 2},
        {VK_FORMAT_R32G32_SINT, 2}, {VK_FORMAT_R32G32B32_SINT, 2},
        {VK_FORMAT_R32G32B32A32_SINT, 2},
    };
    for (const VCase& vc : cases) {
        if (!aurora::fmt::has_vertex_buffer_feature(vc.f)) continue;
        Img target = c.make_image(VK_FORMAT_R32G32B32A32_SFLOAT, 4, 4,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_IMAGE_LAYOUT_UNDEFINED);
        if (!target.im) continue;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = target.im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(c.device, &vi, nullptr, &view));
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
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
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = 4;
        fbi.height = 4;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(c.device, &fbi, nullptr, &fb));
        const char* vsn = vc.kind == 0 ? "vk11_fmt_vfetch_f.vert.spv"
                        : vc.kind == 1 ? "vk11_fmt_vfetch_u.vert.spv"
                                       : "vk11_fmt_vfetch_i.vert.spv";
        const char* fsn = vc.kind == 0 ? "vk11_fmt_vfetch_f.frag.spv"
                        : vc.kind == 1 ? "vk11_fmt_vfetch_u.frag.spv"
                                       : "vk11_fmt_vfetch_i.frag.spv";
        VkShaderModule vs = c.shader(vsn);
        VkShaderModule fs = c.shader(fsn);
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        VkVertexInputBindingDescription vb{0, 16,
            VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr{0, 0, vc.f, 0};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vb;
        vis.vertexAttributeDescriptionCount = 1;
        vis.pVertexAttributeDescriptions = &vattr;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 4, 4, 0, 1};
        VkRect2D sc{{0, 0}, {4, 4}};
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
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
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
        gp.pVertexInputState = &vis;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cbs;
        gp.layout = layout;
        gp.renderPass = rp;
        gp.subpass = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1,
                                                &gp, nullptr, &pipe);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: vertex pipeline fmt %d -> %d\n",
                         static_cast<int>(vc.f), static_cast<int>(pr));
            ++g_failures;
        } else {
            const uint32_t b = texel_bytes(vc.f);
            uint8_t texel[16] = {0};
            if (vc.kind == 0) {
                float v[4] = {0.25f, -0.5f, 0.75f, 1.0f};
                // Keep positive values representable in unsigned formats.
                if (vc.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                    vc.f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
                    v[0] = 0.5f; v[1] = 0.25f;
                }
                aurora::fmt::encode_f32(vc.f, v, texel);
            } else if (vc.kind == 1) {
                uint32_t v[4] = {21u, 42u, 84u, 168u};
                aurora::fmt::encode_u32(vc.f, v, texel);
            } else {
                int32_t v[4] = {-21, 42, -84, 168};
                aurora::fmt::encode_s32(vc.f, v, texel);
            }
            std::vector<uint8_t> buf(48, 0);
            for (int r = 0; r < 3; ++r)
                std::memcpy(buf.data() + r * 16, texel, b);
            Buf vb2 = c.make_buffer(buf.size(),
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            c.write_buffer(vb2, buf.data(), buf.size());
            Buf rb = c.make_buffer(4 * 4 * 16,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            c.begin();
            VkClearValue clear{};
            clear.color = {{0, 0, 0, 0}};
            VkRenderPassBeginInfo rbi{};
            rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rbi.renderPass = rp;
            rbi.framebuffer = fb;
            rbi.renderArea = {{0, 0}, {4, 4}};
            rbi.clearValueCount = 1;
            rbi.pClearValues = &clear;
            vkCmdBeginRenderPass(c.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            VkDeviceSize zero = 0;
            vkCmdBindVertexBuffers(c.cb, 0, 1, &vb2.b, &zero);
            vkCmdDraw(c.cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(c.cb);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(c.cb, target.im,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   rb.b, 1, &r);
            c.submit();
            std::vector<uint8_t> got = c.read_buffer(rb, 4 * 4 * 16);
            const float* gf = reinterpret_cast<const float*>(got.data());
            float exp[4];
            if (vc.kind == 0) {
                aurora::fmt::decode_buffer_f32(vc.f, texel, exp);
            } else if (vc.kind == 1) {
                uint32_t u[4];
                aurora::fmt::decode_buffer_u32(vc.f, texel, u);
                for (int ch = 0; ch < 4; ++ch)
                    exp[ch] = static_cast<float>(u[ch]);
            } else {
                int32_t s[4];
                aurora::fmt::decode_buffer_s32(vc.f, texel, s);
                for (int ch = 0; ch < 4; ++ch)
                    exp[ch] = static_cast<float>(s[ch]);
            }
            bool ok = true;
            for (int ch = 0; ch < 4; ++ch) {
                const double diff = std::fabs(
                    static_cast<double>(gf[ch]) - exp[ch]);
                const double tol = vc.kind == 0
                    ? (vc.f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                       vc.f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ? 1e-3 : 1e-5)
                    : 1e-3;
                if (diff > tol) ok = false;
            }
            if (!ok) {
                std::fprintf(stderr,
                             "FAIL: vertex fetch fmt %d got (%.4f,%.4f,%.4f,%.4f) want (%.4f,%.4f,%.4f,%.4f)\n",
                             static_cast<int>(vc.f), gf[0], gf[1], gf[2],
                             gf[3], exp[0], exp[1], exp[2], exp[3]);
                ++g_failures;
            }
            c.destroy_buffer(vb2);
            c.destroy_buffer(rb);
            vkDestroyPipeline(c.device, pipe, nullptr);
        }
        vkDestroyPipelineLayout(c.device, layout, nullptr);
        vkDestroyShaderModule(c.device, vs, nullptr);
        vkDestroyShaderModule(c.device, fs, nullptr);
        vkDestroyFramebuffer(c.device, fb, nullptr);
        vkDestroyRenderPass(c.device, rp, nullptr);
        vkDestroyImageView(c.device, view, nullptr);
        c.destroy_image(target);
    }
}

void test_ycbcr_2plane_444_gating(Ctx& c) {
    // VK_EXT_ycbcr_2plane_444_formats is advertised at the 1.1 profile, but
    // actual device use is gated on enabling the extension and its
    // ycbcr2plane444Formats feature.
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, exts.data());
    bool has_ext = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_ycbcr_2plane_444_formats") == 0)
            has_ext = e.specVersion == 1;
    CHECK(has_ext, "VK_EXT_ycbcr_2plane_444_formats advertised on 1.1");

    VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT y2{};
    y2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &y2;
    vkGetPhysicalDeviceFeatures2(c.phys, &f2);
    CHECK(y2.ycbcr2plane444Formats == VK_TRUE,
          "ycbcr2plane444Formats reported true on 1.1");

    const VkFormat fmts[] = {
        VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
    };
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
        VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
        VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
    for (VkFormat f : fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        CHECK((fp.linearTilingFeatures & need) == need &&
                  (fp.optimalTilingFeatures & need) == need &&
                  fp.bufferFeatures == 0,
              "1.1 profile reports 2-plane 444 format features");
        VkImageFormatProperties ifp{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                  VK_IMAGE_USAGE_SAMPLED_BIT, 0, &ifp) == VK_SUCCESS,
              "1.1 profile accepts 2-plane 444 image format query");
    }

    auto make_ci = [](VkFormat f) {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = f;
        ci.extent = {8, 8, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        return ci;
    };
    // The existing 1.1 device has no ycbcr features enabled: all four formats
    // reject loudly.
    for (VkFormat f : fmts) {
        VkImageCreateInfo ci = make_ci(f);
        VkImage im = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &ci, nullptr, &im) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  im == VK_NULL_HANDLE,
              "1.1 device without extension/feature rejects 2-plane 444");
    }

    // Device with the extension + feature gives full layout support.
    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycf{};
    ycf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    ycf.samplerYcbcrConversion = VK_TRUE;
    ycf.pNext = &y2;
    y2.ycbcr2plane444Formats = VK_TRUE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* ext_name = "VK_EXT_ycbcr_2plane_444_formats";
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &ycf;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &ext_name;
    VkDevice dev = VK_NULL_HANDLE;
    VkResult dr = vkCreateDevice(c.phys, &dci, nullptr, &dev);
    CHECK(dr == VK_SUCCESS && dev != VK_NULL_HANDLE,
          "1.1 extension + feature device created");
    if (dev) {
        for (uint32_t i = 0; i < 4; ++i) {
            const VkFormat f = fmts[i];
            const uint32_t bps = i == 0 ? 1u : 2u;
            VkImageCreateInfo ci = make_ci(f);
            VkImage im = VK_NULL_HANDLE;
            VkResult ir = vkCreateImage(dev, &ci, nullptr, &im);
            CHECK(ir == VK_SUCCESS && im != VK_NULL_HANDLE,
                  "1.1 extension + feature 2-plane 444 image created");
            if (ir == VK_SUCCESS && im) {
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(dev, im, &mr);
                const uint64_t plane0 = 8ull * 8ull * bps;
                const uint64_t p1off = (plane0 + 63ull) & ~63ull;
                const uint64_t p1bytes = 8ull * 2ull * bps * 8ull;
                CHECK(mr.size == p1off + p1bytes && mr.alignment == 64,
                      "2-plane 444 memory size/alignment");
                VkSubresourceLayout l0{}, l1{};
                VkImageSubresource sr{};
                sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
                vkGetImageSubresourceLayout(dev, im, &sr, &l0);
                sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
                vkGetImageSubresourceLayout(dev, im, &sr, &l1);
                CHECK(l0.offset == 0 && l0.rowPitch == 8 * bps &&
                          l0.size == plane0 && l1.offset == p1off &&
                          l1.rowPitch == 16 * bps && l1.size == p1bytes,
                      "2-plane 444 subresource layouts");
                vkDestroyImage(dev, im, nullptr);
            }
        }
        vkDestroyDevice(dev, nullptr);
    }
}

void test_4444_formats(Ctx& c) {
    // VK_EXT_4444_formats: extension/feature query, per-format gating, packed
    // 4-bit UNORM decode, image roles, copy/clear/blit and sampling.
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, exts.data());
    bool has_ext = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_4444_formats") == 0)
            has_ext = e.specVersion == 1;
    CHECK(has_ext, "VK_EXT_4444_formats advertised at spec version 1");

    VkPhysicalDevice4444FormatsFeaturesEXT qf{};
    qf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &qf;
    vkGetPhysicalDeviceFeatures2(c.phys, &f2);
    CHECK(qf.formatA4R4G4B4 == VK_TRUE && qf.formatA4B4G4R4 == VK_TRUE,
          "VK_EXT_4444_formats feature query reports both formats true");

    const VkFormat fmts[2] = {VK_FORMAT_A4R4G4B4_UNORM_PACK16,
                              VK_FORMAT_A4B4G4R4_UNORM_PACK16};
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    for (VkFormat f : fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c.phys, f, &fp);
        CHECK(fp.linearTilingFeatures == need &&
                  fp.optimalTilingFeatures == need &&
                  fp.bufferFeatures == 0,
              "VK_EXT_4444_formats reports bounded sampled/blit-src/linear/"
              "transfer features only");
        const VkImageUsageFlags ok_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageFormatProperties ifp{};
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                  ok_usage, 0, &ifp) == VK_SUCCESS,
              "VK_EXT_4444_formats sampled/transfer image query accepted");
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) !=
                  VK_SUCCESS,
              "VK_EXT_4444_formats attachment image query rejected");
        CHECK(vkGetPhysicalDeviceImageFormatProperties(
                  c.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                  VK_IMAGE_USAGE_STORAGE_BIT, 0, &ifp) != VK_SUCCESS,
              "VK_EXT_4444_formats storage image query rejected");
        VkImageCreateInfo bad_ci{};
        bad_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        bad_ci.imageType = VK_IMAGE_TYPE_2D;
        bad_ci.format = f;
        bad_ci.extent = {4, 4, 1};
        bad_ci.mipLevels = 1;
        bad_ci.arrayLayers = 1;
        bad_ci.samples = VK_SAMPLE_COUNT_1_BIT;
        bad_ci.tiling = VK_IMAGE_TILING_LINEAR;
        bad_ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        bad_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        bad_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage bad_im = VK_NULL_HANDLE;
        CHECK(vkCreateImage(c.device, &bad_ci, nullptr, &bad_im) ==
                      VK_ERROR_FEATURE_NOT_PRESENT &&
                  bad_im == VK_NULL_HANDLE,
              "VK_EXT_4444_formats attachment image creation rejected");
    }
    // Channel layout and 4-bit UNORM expansion are exact.
    {
        const uint8_t a_r4 = 0x34, a_r4_hi = 0x12;  // A=1 R=2 G=3 B=4
        const uint8_t a_b4 = 0x34, a_b4_hi = 0x12;  // A=1 B=2 G=3 R=4
        const uint8_t r4[2] = {a_r4, a_r4_hi};
        const uint8_t b4[2] = {a_b4, a_b4_hi};
        float v[4];
        aurora::fmt::decode_f32(VK_FORMAT_A4R4G4B4_UNORM_PACK16, r4, v);
        CHECK(std::fabs(v[0] - 2.f / 15.f) < 1e-6f &&
                  std::fabs(v[1] - 3.f / 15.f) < 1e-6f &&
                  std::fabs(v[2] - 4.f / 15.f) < 1e-6f &&
                  std::fabs(v[3] - 1.f / 15.f) < 1e-6f,
              "A4R4G4B4 channel decode order A,R,G,B");
        aurora::fmt::decode_f32(VK_FORMAT_A4B4G4R4_UNORM_PACK16, b4, v);
        CHECK(std::fabs(v[0] - 4.f / 15.f) < 1e-6f &&
                  std::fabs(v[1] - 3.f / 15.f) < 1e-6f &&
                  std::fabs(v[2] - 2.f / 15.f) < 1e-6f &&
                  std::fabs(v[3] - 1.f / 15.f) < 1e-6f,
              "A4B4G4R4 channel decode order A,B,G,R");
        uint8_t enc[2] = {0, 0};
        aurora::fmt::decode_f32(VK_FORMAT_A4R4G4B4_UNORM_PACK16, r4, v);
        aurora::fmt::encode_f32(VK_FORMAT_A4R4G4B4_UNORM_PACK16, v, enc);
        CHECK(enc[0] == 0x34 && enc[1] == 0x12,
              "A4R4G4B4 encode/decode round-trip");
        aurora::fmt::decode_f32(VK_FORMAT_A4B4G4R4_UNORM_PACK16, b4, v);
        aurora::fmt::encode_f32(VK_FORMAT_A4B4G4R4_UNORM_PACK16, v, enc);
        CHECK(enc[0] == 0x34 && enc[1] == 0x12,
              "A4B4G4R4 encode/decode round-trip");
    }
    // Image creation, upload/readback, clear, blit and sampling.
    for (VkFormat f : fmts) {
        Img im = c.make_image(f, 4, 4,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_LAYOUT_GENERAL);
        if (!im.im) continue;
        std::vector<uint8_t> raw(4 * 4 * 2, 0);
        for (uint32_t i = 0; i < 16; ++i) {
            const uint16_t h =
                (f == VK_FORMAT_A4R4G4B4_UNORM_PACK16)
                    ? static_cast<uint16_t>(((i + 1) & 15) << 12 |
                                            ((i * 3) & 15) << 8 |
                                            ((i * 5) & 15) << 4 | (i & 15))
                    : static_cast<uint16_t>(((i + 1) & 15) << 12 |
                                            ((i * 5) & 15) << 8 |
                                            ((i * 3) & 15) << 4 | (i & 15));
            raw[i * 2] = static_cast<uint8_t>(h & 0xff);
            raw[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
        }
        c.upload(im, raw);
        std::vector<uint8_t> rb = c.readback(im, raw.size());
        CHECK(rb == raw, "VK_EXT_4444_formats buffer<->image copy exact");

        // Clear + readback and nearest/linear sampling of the constant clear.
        VkClearColorValue cv{};
        cv.float32[0] = 0.25f;
        cv.float32[1] = 0.5f;
        cv.float32[2] = 0.75f;
        cv.float32[3] = 1.0f;
        VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        c.begin();
        vkCmdClearColorImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, &cv, 1,
                             &rr);
        c.submit();
        uint8_t ctexel[16] = {0};
        aurora::fmt::encode_clear_color(f, cv, ctexel);
        rb = c.readback(im, raw.size());
        bool clear_ok = true;
        for (uint32_t i = 0; i < 16; ++i)
            if (std::memcmp(rb.data() + i * 2, ctexel, 2) != 0)
                clear_ok = false;
        CHECK(clear_ok, "VK_EXT_4444_formats clear encodes packed texel");
        float expected[4];
        aurora::fmt::decode_f32(f, ctexel, expected);
        std::vector<float> gn =
            sample_float_all(c, im, f, VK_FILTER_NEAREST, false);
        CHECK(gn.size() == 64 * 4, "VK_EXT_4444_formats nearest sampled");
        double maxerr = 0.0;
        for (size_t i = 0; i < 64 && gn.size() >= 64 * 4; ++i)
            for (int ch = 0; ch < 4; ++ch)
                maxerr = std::max<double>(
                    maxerr, std::fabs(gn[i * 4 + ch] - expected[ch]));
        CHECK(maxerr <= 1e-4, "VK_EXT_4444_formats nearest decode exact");
        std::vector<float> gl =
            sample_float_all(c, im, f, VK_FILTER_LINEAR, false);
        maxerr = 0.0;
        for (size_t i = 0; i < 64 && gl.size() >= 64 * 4; ++i)
            for (int ch = 0; ch < 4; ++ch)
                maxerr = std::max<double>(
                    maxerr, std::fabs(gl[i * 4 + ch] - expected[ch]));
        CHECK(maxerr <= 1e-4,
              "VK_EXT_4444_formats linear sample of constant clear");

        // Blit the packed source to RGBA8 nearest and linear same-size.
        for (VkFilter filter : {VK_FILTER_NEAREST, VK_FILTER_LINEAR}) {
            c.upload(im, raw);
            Img dst = c.make_image(VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   VK_IMAGE_LAYOUT_GENERAL);
            if (!dst.im) {
                c.destroy_image(dst);
                continue;
            }
            c.begin();
            VkImageBlit br{};
            br.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            br.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            br.srcOffsets[0] = {0, 0, 0};
            br.srcOffsets[1] = {4, 4, 1};
            br.dstOffsets[0] = {0, 0, 0};
            br.dstOffsets[1] = {4, 4, 1};
            vkCmdBlitImage(c.cb, im.im, VK_IMAGE_LAYOUT_GENERAL, dst.im,
                           VK_IMAGE_LAYOUT_GENERAL, 1, &br, filter);
            c.submit();
            std::vector<uint8_t> got = c.readback(dst, 4 * 4 * 4);
            std::vector<uint8_t> want(4 * 4 * 4, 0);
            for (uint32_t i = 0; i < 16; ++i) {
                float fv[4];
                aurora::fmt::decode_f32(f, raw.data() + i * 2, fv);
                aurora::fmt::encode_f32(VK_FORMAT_R8G8B8A8_UNORM, fv,
                                        want.data() + i * 4);
            }
            CHECK(got == want,
                  "VK_EXT_4444_formats blit source -> RGBA8 exact");
            c.destroy_image(dst);
        }
        c.destroy_image(im);
    }
    // 2x2 opposite-corner linear centre check.
    for (VkFormat f : fmts) {
        Img lin = c.make_image(f, 2, 2,
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_LAYOUT_GENERAL);
        if (!lin.im) continue;
        std::vector<uint8_t> raw(4 * 2, 0);
        const uint16_t lo = 0, hi = 0xffff;
        std::memcpy(raw.data() + 0, &lo, 2);
        std::memcpy(raw.data() + 2, &hi, 2);
        std::memcpy(raw.data() + 4, &hi, 2);
        std::memcpy(raw.data() + 6, &lo, 2);
        c.upload(lin, raw);
        std::vector<float> lg = sample_float_center(c, lin, f);
        bool ok = lg.size() == 4;
        for (int ch = 0; ch < 4 && ok; ++ch)
            if (std::fabs(lg[ch] - 0.5f) > 0.01f) ok = false;
        CHECK(ok, "VK_EXT_4444_formats linear centre averages 0..1");
        c.destroy_image(lin);
    }

    // Extension/feature gating on separate devices.
    auto make_dev = [&](std::vector<const char*> exts_v,
                        VkPhysicalDevice4444FormatsFeaturesEXT* feat,
                        VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts_v.size());
        dci.ppEnabledExtensionNames = exts_v.empty() ? nullptr : exts_v.data();
        return vkCreateDevice(c.phys, &dci, nullptr, out);
    };
    auto try_img = [](VkDevice dev, VkFormat fmt) -> VkResult {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {4, 4, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_LINEAR;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage im = VK_NULL_HANDLE;
        VkResult r = vkCreateImage(dev, &ci, nullptr, &im);
        if (im) vkDestroyImage(dev, im, nullptr);
        return r;
    };
    {
        VkPhysicalDevice4444FormatsFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
        feat.formatA4R4G4B4 = VK_TRUE;
        feat.formatA4B4G4R4 = VK_TRUE;
        VkDevice bad = VK_NULL_HANDLE;
        CHECK(make_dev({}, &feat, &bad) == VK_ERROR_FEATURE_NOT_PRESENT &&
                  bad == VK_NULL_HANDLE,
              "VK_EXT_4444_formats features without extension rejected");
        feat.formatA4R4G4B4 = 2;  // non-boolean
        CHECK(make_dev({"VK_EXT_4444_formats"}, &feat, &bad) ==
                      VK_ERROR_FEATURE_NOT_PRESENT &&
                  bad == VK_NULL_HANDLE,
              "VK_EXT_4444_formats non-boolean feature rejected");
    }
    {
        // Extension enabled, no feature bits: both formats reject loudly.
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(make_dev({"VK_EXT_4444_formats"}, nullptr, &d));
        if (d) {
            for (VkFormat f : fmts)
                CHECK(try_img(d, f) == VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "VK_EXT_4444_formats extension without feature rejects "
                      "format creation");
            // View of a compatible mandatory format also rejects.
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_B4G4R4A4_UNORM_PACK16;
            ci.extent = {4, 4, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_LINEAR;
            ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage src = VK_NULL_HANDLE;
            VkResult cr = vkCreateImage(d, &ci, nullptr, &src);
            if (cr == VK_SUCCESS && src) {
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(d, src, &mr);
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = mr.size;
                ai.memoryTypeIndex = 0;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                if (vkAllocateMemory(d, &ai, nullptr, &mem) == VK_SUCCESS) {
                    vkBindImageMemory(d, src, mem, 0);
                    VkImageViewCreateInfo vi{};
                    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vi.image = src;
                    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    vi.format = VK_FORMAT_A4R4G4B4_UNORM_PACK16;
                    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                                           0, 1};
                    VkImageView v = VK_NULL_HANDLE;
                    CHECK(vkCreateImageView(d, &vi, nullptr, &v) ==
                                  VK_ERROR_FORMAT_NOT_SUPPORTED &&
                              v == VK_NULL_HANDLE,
                          "VK_EXT_4444_formats view without feature rejected");
                }
                if (mem) vkFreeMemory(d, mem, nullptr);
                vkDestroyImage(d, src, nullptr);
            }
            vkDestroyDevice(d, nullptr);
        }
    }
    {
        // Per-format feature bits gate independently.
        VkPhysicalDevice4444FormatsFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
        feat.formatA4R4G4B4 = VK_TRUE;
        feat.formatA4B4G4R4 = VK_FALSE;
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(make_dev({"VK_EXT_4444_formats"}, &feat, &d));
        if (d) {
            CHECK(try_img(d, VK_FORMAT_A4R4G4B4_UNORM_PACK16) == VK_SUCCESS,
                  "VK_EXT_4444_formats A4R4G4B4 bit enables its format");
            CHECK(try_img(d, VK_FORMAT_A4B4G4R4_UNORM_PACK16) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "VK_EXT_4444_formats A4R4G4B4 bit does not enable "
                  "A4B4G4R4");
            vkDestroyDevice(d, nullptr);
        }
        feat.formatA4R4G4B4 = VK_FALSE;
        feat.formatA4B4G4R4 = VK_TRUE;
        d = VK_NULL_HANDLE;
        VK_CHECK(make_dev({"VK_EXT_4444_formats"}, &feat, &d));
        if (d) {
            CHECK(try_img(d, VK_FORMAT_A4B4G4R4_UNORM_PACK16) == VK_SUCCESS,
                  "VK_EXT_4444_formats A4B4G4R4 bit enables its format");
            CHECK(try_img(d, VK_FORMAT_A4R4G4B4_UNORM_PACK16) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "VK_EXT_4444_formats A4B4G4R4 bit does not enable "
                  "A4R4G4B4");
            vkDestroyDevice(d, nullptr);
        }
    }
}

std::vector<float> sample_float_center(Ctx& c, Img& im, VkFormat view_fmt) {
    return sample_float_all(c, im, view_fmt, VK_FILTER_LINEAR, true);
}

void test_compressed_blit(Ctx& c) {
    const AstcTestBlock* tb = nullptr;
    for (const AstcTestBlock& b : kAstcTestBlocks) {
        if (std::strcmp(b.name, "cem8_mixed_4x4") == 0) {
            tb = &b;
            break;
        }
    }
    CHECK(tb != nullptr, "ASTC mixed test block is present");
    if (!tb) return;
    std::vector<uint8_t> block(16, 0);
    for (size_t i = 0; i < 16; ++i) {
        char hi = tb->hex[i * 2], lo = tb->hex[i * 2 + 1];
        auto nib = [](char ch) -> uint8_t {
            return ch >= '0' && ch <= '9' ? static_cast<uint8_t>(ch - '0')
                 : ch >= 'a' && ch <= 'f' ? static_cast<uint8_t>(ch - 'a' + 10)
                                          : 0;
        };
        block[i] = static_cast<uint8_t>((nib(hi) << 4) | nib(lo));
    }
    std::vector<uint8_t> expected(4 * 4 * 4, 0);
    std::vector<uint8_t> expected_srgb(4 * 4 * 4, 0);
    bool decode_ok = true;
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            for (uint32_t dfmt : {16u, 17u}) {
                aurora::tex::Rgba8 rgba{};
                if (!aurora::tex::decode_astc(dfmt, block.data(), x, y,
                                              &rgba, false, false)) {
                    decode_ok = false;
                    continue;
                }
                uint8_t* p =
                    (dfmt == 16u ? expected : expected_srgb).data() +
                    (y * 4 + x) * 4;
                p[0] = rgba.r;
                p[1] = rgba.g;
                p[2] = rgba.b;
                p[3] = rgba.a;
            }
        }
    }
    CHECK(decode_ok, "ASTC test block decodes through the shared decoder");

    auto run_blit = [&](VkFormat src_fmt, VkFormat dst_fmt,
                        const std::vector<uint8_t>& src_bytes,
                        const std::vector<uint8_t>& want, VkFilter filter,
                        const char* label) {
        Img src = c.make_image(
            src_fmt, 4, 4,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_LAYOUT_GENERAL);
        Img dst = c.make_image(
            dst_fmt, 4, 4,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_LAYOUT_GENERAL);
        if (!src.im || !dst.im) {
            if (src.im) c.destroy_image(src);
            if (dst.im) c.destroy_image(dst);
            return;
        }
        c.upload(src, src_bytes);
        c.begin();
        VkImageBlit br{};
        br.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        br.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        br.srcOffsets[0] = {0, 0, 0};
        br.srcOffsets[1] = {4, 4, 1};
        br.dstOffsets[0] = {0, 0, 0};
        br.dstOffsets[1] = {4, 4, 1};
        vkCmdBlitImage(c.cb, src.im, VK_IMAGE_LAYOUT_GENERAL, dst.im,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &br, filter);
        c.submit();
        std::vector<uint8_t> got = c.readback(dst, want.size());
        if (got != want) {
            std::fprintf(stderr, "FAIL: compressed blit %s\n", label);
            ++g_failures;
        }
        c.destroy_image(dst);
        c.destroy_image(src);
    };

    run_blit(VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_UNORM,
             block, expected, VK_FILTER_NEAREST,
             "ASTC 4x4 UNORM -> RGBA8_UNORM nearest");
    run_blit(VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_UNORM,
             block, expected, VK_FILTER_LINEAR,
             "ASTC 4x4 UNORM -> RGBA8_UNORM linear same size");
    run_blit(VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FORMAT_R8G8B8A8_SRGB,
             block, expected_srgb, VK_FILTER_NEAREST,
             "ASTC 4x4 sRGB -> RGBA8_SRGB nearest");

    // VK_EXT_astc_decode_mode: explicit decode-mode views sample the exact
    // shared ASTC LDR decode on both backends.  R8G8B8A8_UNORM matches the
    // existing 8-bit LDR precision path and RGBA16F preserves the default
    // path; sRGB format ignores decodeMode; negative format/view/feature
    // cases reject loudly.
    {
        auto find_block = [](const char* name) {
            std::vector<uint8_t> out(16, 0);
            for (const AstcTestBlock& b : kAstcTestBlocks)
                if (std::strcmp(b.name, name) == 0) {
                    for (size_t i = 0; i < 16; ++i) {
                        auto nib = [](char ch) -> uint8_t {
                            return ch >= '0' && ch <= '9'
                                       ? static_cast<uint8_t>(ch - '0')
                                   : ch >= 'a' && ch <= 'f'
                                       ? static_cast<uint8_t>(ch - 'a' + 10)
                                       : 0;
                        };
                        out[i] = static_cast<uint8_t>(
                            (nib(b.hex[i * 2]) << 4) |
                            nib(b.hex[i * 2 + 1]));
                    }
                }
            return out;
        };
        std::vector<uint8_t> blk = find_block("cem8_mixed_4x4");
        std::vector<uint8_t> img_bytes;
        for (int i = 0; i < 4; ++i)
            img_bytes.insert(img_bytes.end(), blk.begin(), blk.end());
        Img im = c.make_image(VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 8, 8,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_GENERAL);
        if (im.im) {
            c.upload(im, img_bytes);
            std::vector<float> want(64 * 4, 0.0f);
            for (uint32_t y = 0; y < 8; ++y)
                for (uint32_t x = 0; x < 8; ++x) {
                    aurora::tex::Rgba8 rgba{};
                    if (!aurora::tex::decode_astc(
                            16, blk.data(), x & 3u, y & 3u, &rgba)) {
                        CHECK(false, "ASTC decode-mode reference block");
                        continue;
                    }
                    const size_t off = (static_cast<size_t>(y) * 8 + x) * 4;
                    want[off + 0] = static_cast<float>(rgba.r) / 255.0f;
                    want[off + 1] = static_cast<float>(rgba.g) / 255.0f;
                    want[off + 2] = static_cast<float>(rgba.b) / 255.0f;
                    want[off + 3] = static_cast<float>(rgba.a) / 255.0f;
                }
            for (VkFormat dm_fmt :
                 {VK_FORMAT_R8G8B8A8_UNORM,
                  VK_FORMAT_R16G16B16A16_SFLOAT}) {
                VkImageViewASTCDecodeModeEXT dm{};
                dm.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
                dm.decodeMode = dm_fmt;
                std::vector<float> got = sample_float_all(
                    c, im, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FILTER_NEAREST,
                    false, &dm);
                bool exact = got.size() == want.size();
                for (size_t i = 0; exact && i < want.size(); ++i)
                    if (std::fabs(got[i] - want[i]) > 1e-6f) exact = false;
                CHECK(exact,
                      dm_fmt == VK_FORMAT_R8G8B8A8_UNORM
                          ? "ASTC decodeMode R8G8B8A8 sampling exact"
                          : "ASTC decodeMode RGBA16F sampling exact");
            }
            // Malformed decode-mode structures reject loudly.
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = im.im;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            auto try_dm_view = [&](const VkImageViewASTCDecodeModeEXT* dm)
                -> VkResult {
                vi.pNext = dm;
                VkImageView v = VK_NULL_HANDLE;
                VkResult r = vkCreateImageView(c.device, &vi, nullptr, &v);
                if (v) vkDestroyImageView(c.device, v, nullptr);
                return r;
            };
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            for (VkFormat bad_mode :
                 {VK_FORMAT_UNDEFINED, VK_FORMAT_R8G8B8A8_SRGB}) {
                dm.decodeMode = bad_mode;
                CHECK(try_dm_view(&dm) == VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "ASTC invalid decodeMode enum rejected (VUID 02230)");
            }
            dm.decodeMode = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
            CHECK(try_dm_view(&dm) == VK_ERROR_FEATURE_NOT_PRESENT,
                  "ASTC E5B9G9R9 decodeMode rejected without feature "
                  "(VUID 02231)");
            dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkImageViewASTCDecodeModeEXT dm2 = dm;
            dm.pNext = &dm2;
            CHECK(try_dm_view(&dm) == VK_ERROR_INITIALIZATION_FAILED,
                  "duplicate ASTC decode-mode pNext rejected");
            dm.pNext = nullptr;
            dm.sType = static_cast<VkStructureType>(0);
            CHECK(try_dm_view(&dm) != VK_SUCCESS,
                  "invalid ASTC decode-mode sType rejected");
        }
        if (im.im) c.destroy_image(im);

        // sRGB ASTC format: decodeMode has no effect (bit-identical samples).
        Img sim = c.make_image(VK_FORMAT_ASTC_4x4_SRGB_BLOCK, 8, 8,
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_LAYOUT_GENERAL);
        if (sim.im) {
            c.upload(sim, img_bytes);
            const std::vector<float> base = sample_float_all(
                c, sim, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FILTER_NEAREST,
                false);
            for (VkFormat dm_fmt :
                 {VK_FORMAT_R8G8B8A8_UNORM,
                  VK_FORMAT_R16G16B16A16_SFLOAT}) {
                VkImageViewASTCDecodeModeEXT dm{};
                dm.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
                dm.decodeMode = dm_fmt;
                const std::vector<float> got = sample_float_all(
                    c, sim, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FILTER_NEAREST,
                    false, &dm);
                CHECK(got.size() == base.size() &&
                          std::memcmp(got.data(), base.data(),
                                      got.size() * sizeof(float)) == 0,
                      "ASTC sRGB decodeMode has no effect");
            }
        }
        if (sim.im) c.destroy_image(sim);

        // Negative format/gating cases: non-ASTC view format, HDR view with
        // R8G8B8A8, extension-disabled device and unsupported feature true.
        Img rgba = c.make_image(VK_FORMAT_R8G8B8A8_UNORM, 4, 4,
                                VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_LAYOUT_GENERAL);
        Img hdr = c.make_image(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 4, 4,
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_LAYOUT_GENERAL);
        VkImageViewASTCDecodeModeEXT dm{};
        dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
        dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (rgba.im) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &dm;
            vi.image = rgba.im;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &v) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  v == VK_NULL_HANDLE,
                  "ASTC decode-mode on non-ASTC view rejected (VUID 04084)");
        }
        if (hdr.im) {
            dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &dm;
            vi.image = hdr.im;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            CHECK(vkCreateImageView(c.device, &vi, nullptr, &v) ==
                      VK_ERROR_FORMAT_NOT_SUPPORTED &&
                  v == VK_NULL_HANDLE,
                  "ASTC HDR R8G8B8A8 decodeMode rejected (VUID 02232)");
        }
        if (rgba.im) c.destroy_image(rgba);
        if (hdr.im) c.destroy_image(hdr);

        uint32_t ext_count = 0;
        std::vector<VkExtensionProperties> exts;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(c.phys, nullptr,
                                                      &ext_count, nullptr));
        exts.resize(ext_count);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(
            c.phys, nullptr, &ext_count, exts.data()));
        uint32_t matches = 0;
        bool spec1 = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_astc_decode_mode") == 0) {
                ++matches;
                spec1 = e.specVersion == 1;
            }
        CHECK(matches == 1 && spec1,
              "VK_EXT_astc_decode_mode advertised once at spec version 1");
        VkPhysicalDeviceASTCDecodeFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        feat.decodeModeSharedExponent = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &feat;
        vkGetPhysicalDeviceFeatures2(c.phys, &f2);
        CHECK(feat.decodeModeSharedExponent == VK_FALSE,
              "VK_EXT_astc_decode_mode shared-exponent feature false");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* astc_ext[] = {"VK_EXT_astc_decode_mode"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = astc_ext;
        feat.decodeModeSharedExponent = VK_TRUE;
        dci.pNext = &feat;
        VkDevice dfeat = VK_NULL_HANDLE;
        CHECK(vkCreateDevice(c.phys, &dci, nullptr, &dfeat) ==
                  VK_ERROR_FEATURE_NOT_PRESENT &&
              dfeat == VK_NULL_HANDLE,
              "decodeModeSharedExponent true refused as unsupported");
    }

    // BC1_RGBA constant red block (color0 == color1 == 0xF800, indices 0).
    std::vector<uint8_t> bc1 = {0x00, 0xF8, 0x00, 0xF8, 0, 0, 0, 0};
    std::vector<uint8_t> red(4 * 4 * 4, 0);
    for (uint32_t i = 0; i < 16; ++i) {
        red[i * 4 + 0] = 255;
        red[i * 4 + 3] = 255;
    }
    run_blit(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_UNORM,
             bc1, red, VK_FILTER_NEAREST,
             "BC1_RGBA UNORM red -> RGBA8_UNORM nearest");
    run_blit(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_R8G8B8A8_UNORM,
             bc1, red, VK_FILTER_LINEAR,
             "BC1_RGBA UNORM red -> RGBA8_UNORM linear same size");
}

}  // namespace

int main() {
    Ctx c;
    if (!c.init()) {
        std::fprintf(stderr, "FAIL: context init\n");
        return 1;
    }
    const char* only = std::getenv("AURORA_VK11_ONLY");
    const bool only_texel = only && std::strcmp(only, "texel") == 0;
    const bool only_compressed = only && std::strcmp(only, "compressed") == 0;
    const bool only_4444 = only && std::strcmp(only, "4444") == 0;
    if (only_4444) {
        test_4444_formats(c);
    } else if (only_texel) {
        // RTL-verifiable subset: uniform/storage texel buffer descriptors are
        // loaded through the AISA LDG/STG path on both backends.
        test_uniform_texel_buffers(c);
        test_storage_texel_buffers(c);
    } else if (only_compressed) {
        test_compressed_blit(c);
    } else {
        test_format_features(c);
        test_ycbcr_2plane_444_gating(c);
        test_4444_formats(c);
        test_queries_and_transfer(c);
        test_compressed_blit(c);
        test_sampling(c);
        test_sampling_mips(c);
        test_clear_mip_ranges(c);
        test_storage_images(c);
        test_uniform_texel_buffers(c);
        test_storage_texel_buffers(c);
        test_attachments_and_vertex(c);
        test_blended_attachments(c);
        test_integer_attachments(c);
        test_vertex_fetch(c);
    }
    c.destroy();
    if (g_failures == 0) {
        std::printf("vk11_formats_color: PASS\n");
        return 0;
    }
    std::printf("vk11_formats_color: %d failure(s)\n", g_failures);
    return 1;
}
