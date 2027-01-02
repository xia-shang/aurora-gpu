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

#include "spirv13_modules.hpp"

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

// Inline SPIR-V compute probe for arrayed YCbCr sampling: 64 invocations
// sample a sampler2DArray at the same 8x8 normalized coordinate grid as
// ycbcr_sample.comp, always selecting the requested constant F32 layer
// coordinate, and store the vec4 result to the binding-1 storage buffer.
std::vector<uint8_t> make_ycbcr_array_sample_module(float layer) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t float_t = nid();
    const uint32_t v3uint_t = nid();
    const uint32_t v3float_t = nid();
    const uint32_t v4float_t = nid();
    const uint32_t arr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_v4_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t ptr_gid_t = nid();
    const uint32_t tex_var = nid();
    const uint32_t out_var = nid();
    const uint32_t gid_var = nid();
    const uint32_t c0u = nid();
    const uint32_t c3u = nid();
    const uint32_t c7u = nid();
    const uint32_t c_zero = nid();
    const uint32_t c_half = nid();
    const uint32_t c_quarter = nid();
    const uint32_t c_layer = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    uint32_t layer_bits = 0;
    std::memcpy(&layer_bits, &layer, 4);
    const uint32_t gid_val = nid();
    const uint32_t idx = nid();
    const uint32_t x = nid();
    const uint32_t sh = nid();
    const uint32_t y = nid();
    const uint32_t fx = nid();
    const uint32_t fy = nid();
    const uint32_t dx = nid();
    const uint32_t dy = nid();
    const uint32_t u = nid();
    const uint32_t v = nid();
    const uint32_t coord = nid();
    const uint32_t sampv = nid();
    const uint32_t res = nid();
    const uint32_t ptr = nid();

    m.ins(17, {1});  // OpCapability Shader
    m.ins(14, {0, 1});
    m.entry_point_vec(5, mainf, "main", {tex_var, out_var, gid_var});
    m.ins(16, {mainf, 17, 64, 1, 1});  // LocalSize 64 1 1
    m.ins(71, {block_t, 2});           // Block
    m.ins(72, {block_t, 0, 35, 0});    // member 0 Offset 0
    m.ins(71, {arr_t, 6, 16});         // ArrayStride 16
    m.ins(71, {tex_var, 34, 0});       // DescriptorSet 0
    m.ins(71, {tex_var, 33, 0});       // Binding 0
    m.ins(71, {out_var, 34, 0});       // DescriptorSet 0
    m.ins(71, {out_var, 33, 1});       // Binding 1
    m.ins(71, {gid_var, 11, 28});      // BuiltIn GlobalInvocationId
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(21, {uint_t, 32, 0});
    m.ins(22, {float_t, 32});
    m.ins(23, {v3uint_t, uint_t, 3});
    m.ins(23, {v3float_t, float_t, 3});
    m.ins(23, {v4float_t, float_t, 4});
    m.ins(29, {arr_t, v4float_t});     // OpTypeRuntimeArray v4float
    m.ins(30, {block_t, arr_t});
    m.ins(25, {img_t, float_t, 1u, 0u, 1u, 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_v4_t, 12, v4float_t});
    m.ins(32, {ptr_gid_t, 1, v3uint_t});
    m.ins(43, {uint_t, c0u, 0});
    m.ins(43, {uint_t, c3u, 3});
    m.ins(43, {uint_t, c7u, 7});
    m.ins(43, {float_t, c_zero, 0u});
    m.ins(43, {float_t, c_half, 0x3f000000u});
    m.ins(43, {float_t, c_quarter, 0x3e800000u});
    m.ins(43, {float_t, c_layer, layer_bits});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    m.ins(59, {ptr_gid_t, gid_var, 1});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {v3uint_t, gid_val, gid_var});
    m.ins(81, {uint_t, idx, gid_val, 0});
    m.ins(199, {uint_t, x, idx, c7u});
    m.ins(194, {uint_t, sh, idx, c3u});
    m.ins(199, {uint_t, y, sh, c7u});
    m.ins(112, {float_t, fx, x});
    m.ins(112, {float_t, fy, y});
    m.ins(131, {float_t, dx, fx, c_half});   // OpFSub
    m.ins(131, {float_t, dy, fy, c_half});
    m.ins(133, {float_t, u, dx, c_quarter});  // OpFMul
    m.ins(133, {float_t, v, dy, c_quarter});
    m.ins(80, {v3float_t, coord, u, v, c_layer});  // OpCompositeConstruct
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(88, {v4float_t, res, sampv, coord, 0x2u, c_zero});
    m.ins(65, {ptr_v4_t, ptr, out_var, c0u, idx});
    m.ins(62, {ptr, res});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

bool fmt_packed(VkFormat f) {
    switch (f) {
        case VK_FORMAT_G8B8G8R8_422_UNORM:
        case VK_FORMAT_B8G8R8G8_422_UNORM:
        case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
        case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
        case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
        case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
        case VK_FORMAT_G16B16G16R16_422_UNORM:
        case VK_FORMAT_B16G16R16G16_422_UNORM:
            return true;
        default:
            return false;
    }
}
bool fmt_packed_b(VkFormat f) {
    return f == VK_FORMAT_B8G8R8G8_422_UNORM ||
           f == VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16 ||
           f == VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16 ||
           f == VK_FORMAT_B16G16R16G16_422_UNORM;
}
bool fmt_is_3plane(VkFormat f) {
    switch (f) {
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return true;
        default:
            return false;
    }
}
bool fmt_xsub(VkFormat f) {
    if (fmt_packed(f)) return true;
    switch (f) {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
            return true;
        default:
            return false;
    }
}
bool fmt_ysub(VkFormat f) {
    switch (f) {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
            return true;
        default:
            return false;
    }
}
uint32_t fmt_bits(VkFormat f) {
    switch (f) {
        case VK_FORMAT_G8B8G8R8_422_UNORM:
        case VK_FORMAT_B8G8R8G8_422_UNORM:
            return 8;
        case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
        case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
            return 10;
        case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
        case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
            return 12;
        case VK_FORMAT_G16B16G16R16_422_UNORM:
        case VK_FORMAT_B16G16R16G16_422_UNORM:
            return 16;
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
            return 10;
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
            return 12;
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_444_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return 16;
        default:
            return 8;
    }
}
uint32_t fmt_bps(VkFormat f) { return fmt_bits(f) == 8 ? 1 : 2; }
uint32_t plane_w(VkFormat f, uint32_t plane, uint32_t w) {
    return plane == 0 || !fmt_xsub(f) ? w : w / 2;
}
uint32_t plane_h(VkFormat f, uint32_t plane, uint32_t h) {
    return plane == 0 || !fmt_ysub(f) ? h : h / 2;
}
uint32_t plane_bpp(VkFormat f, uint32_t plane) {
    const uint32_t bps = fmt_bps(f);
    return plane == 0 || fmt_is_3plane(f) ? bps : 2 * bps;
}
uint32_t chroma_height(VkFormat f, uint32_t h) { return plane_h(f, 1, h); }
uint32_t plane_row_pitch(VkFormat f, uint32_t plane, uint32_t w) {
    const uint32_t bps = fmt_bps(f);
    if (plane == 0 || fmt_is_3plane(f))
        return plane_w(f, plane, w) * bps;
    return plane_w(f, plane, w) * 2u * bps;
}
VkFormat plane_compat_format(VkFormat f, uint32_t plane) {
    const uint32_t bits = fmt_bits(f);
    if (plane == 1 && !fmt_is_3plane(f)) {
        if (bits == 8) return VK_FORMAT_R8G8_UNORM;
        if (bits == 10) return VK_FORMAT_R10X6G10X6_UNORM_2PACK16;
        if (bits == 12) return VK_FORMAT_R12X4G12X4_UNORM_2PACK16;
        return VK_FORMAT_R16G16_UNORM;
    }
    if (bits == 8) return VK_FORMAT_R8_UNORM;
    if (bits == 10) return VK_FORMAT_R10X6_UNORM_PACK16;
    if (bits == 12) return VK_FORMAT_R12X4_UNORM_PACK16;
    return VK_FORMAT_R16_UNORM;
}

uint64_t plane1_offset(uint32_t w, uint32_t h) {
    const uint64_t luma = uint64_t(w) * h;
    return (luma + 63ull) & ~63ull;
}
uint64_t luma_plane1_offset(VkFormat f, uint32_t w, uint32_t h) {
    const uint64_t luma = uint64_t(w) * fmt_bps(f) * h;
    return (luma + 63ull) & ~63ull;
}
uint64_t plane_offset(VkFormat f, uint32_t w, uint32_t h, uint32_t plane) {
    if (plane == 0) return 0;
    const uint64_t p1 = luma_plane1_offset(f, w, h);
    if (!fmt_is_3plane(f) || plane == 1) return p1;
    const uint64_t p1_bytes = uint64_t(plane_w(f, 1, w)) *
                              plane_bpp(f, 1) * plane_h(f, 1, h);
    return (p1 + p1_bytes + 63ull) & ~63ull;
}
uint64_t plane_bytes(VkFormat f, uint32_t w, uint32_t h, uint32_t plane) {
    return uint64_t(plane_w(f, plane, w)) * plane_bpp(f, plane) *
           plane_h(f, plane, h);
}
uint64_t total_bytes(VkFormat f, uint32_t w, uint32_t h) {
    const uint32_t last = fmt_is_3plane(f) ? 2 : 1;
    return plane_offset(f, w, h, last) + plane_bytes(f, w, h, last);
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
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
        yia.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        yia.ycbcrImageArrays = VK_TRUE;
        v11.pNext = &yia;
        const char* exts[] = {"VK_KHR_sampler_ycbcr_conversion",
                              "VK_EXT_ycbcr_image_arrays"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = exts;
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
                        VkImageUsageFlags usage, Image* out,
                        uint32_t array_layers = 1) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = array_layers;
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
    bool include_conv = true, uint32_t base_layer = 0,
    uint32_t layer_count = 1) {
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
    vi.subresourceRange = {aspect, 0, 1, base_layer, layer_count};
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
                  bool use_copy2 = false, uint32_t base_layer = 0) {
    const bool packed = fmt_packed(fmt);
    const uint32_t pw = packed ? w : plane_w(fmt, plane, w);
    const uint32_t ph = packed ? h : plane_h(fmt, plane, h);
    const VkImageAspectFlagBits aspect =
        packed ? VK_IMAGE_ASPECT_COLOR_BIT
               : (plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                    : (plane == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                                  : VK_IMAGE_ASPECT_PLANE_2_BIT));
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
    r.imageSubresource.baseArrayLayer = base_layer;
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
                    bool use_copy2 = false, uint32_t base_layer = 0) {
    const bool packed = fmt_packed(fmt);
    const uint32_t pw = packed ? w : plane_w(fmt, plane, w);
    const uint32_t ph = packed ? h : plane_h(fmt, plane, h);
    const size_t bytes = packed
        ? size_t(pw / 2) * 4 * fmt_bps(fmt) * ph
        : size_t(pw) * ph * plane_bpp(fmt, plane);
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
        packed ? VK_IMAGE_ASPECT_COLOR_BIT
               : (plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                    : (plane == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                                  : VK_IMAGE_ASPECT_PLANE_2_BIT));
    r.imageSubresource.mipLevel = 0;
    r.imageSubresource.baseArrayLayer = base_layer;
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

int64_t floor_shr(int64_t x, int shift) {
    const int64_t mask = (1ll << shift) - 1ll;
    if (x >= 0) return x >> shift;
    return -(((-x) + mask) >> shift);
}

uint32_t bilin_q16(uint32_t a00, uint32_t a10, uint32_t a01,
                   uint32_t a11, uint32_t tx, uint32_t ty, uint32_t bits) {
    const uint64_t invx = 65536 - tx;
    const uint64_t invy = 65536 - ty;
    const uint64_t h0 = uint64_t(a00) * invx + uint64_t(a10) * tx;
    const uint64_t h1 = uint64_t(a01) * invx + uint64_t(a11) * tx;
    const uint64_t v = h0 * invy + h1 * ty;
    if (bits == 8) {
        // Pinned 8-bit contract: round to an integer raw sample then scale.
        return uint32_t((v + (1ull << 31)) >> 32) << 16;
    }
    // 10/12/16-bit retain 16 fractional raw bits.
    return uint32_t((v + (1ull << 15)) >> 16);
}

// Fixed-point CPU reference for the shared YCbCr contract: raw N-bit plane
// samples are swizzled, range-expanded and model-converted in Q16 fixed point;
// outputs are IEEE-754 binary32 bits.
uint32_t u8_f32_bits_ref(uint8_t v) {
    return f32_bits(float(v) / 255.0f);
}

uint32_t unorm_f32_bits_q16_ref(uint32_t v_q16, uint32_t bits) {
    const uint32_t maxv = bits >= 16 ? 65535u : ((1u << bits) - 1u);
    const uint64_t den = uint64_t(maxv) << 16;
    if (v_q16 == 0) return 0u;
    if (uint64_t(v_q16) >= den) return 0x3f800000u;
    auto msb64 = [](uint64_t x) {
        int m = 63;
        for (uint64_t t = x; (t & 0x8000000000000000ull) == 0; t <<= 1)
            --m;
        return m;
    };
    const int mv = msb64(v_q16), md = msb64(den);
    int k = 23 + md - mv;
    uint64_t num = uint64_t(v_q16) << k;
    if (num < (den << 23)) { num <<= 1; ++k; }
    uint64_t q = num / den;
    const uint64_t rem = num % den;
    if (rem * 2 > den || (rem * 2 == den && (q & 1))) ++q;
    uint32_t exp = uint32_t(150 - k);
    if (q >= (1ull << 24)) { q >>= 1; ++exp; }
    return (exp << 23) | (uint32_t(q) & 0x7fffffu);
}

uint32_t unorm_f32_bits_ref(uint32_t v, uint32_t bits) {
    return unorm_f32_bits_q16_ref((v & 0xffffu) << 16, bits);
}

uint32_t q16_f32_bits_ref(int32_t q) {
    const uint32_t sign = q < 0 ? 0x80000000u : 0u;
    const uint32_t mag =
        q < 0 ? uint32_t(-int64_t(q)) : uint32_t(q);
    if (mag == 0) return 0u;
    int msb = 31;
    for (uint32_t t = mag; (t & 0x80000000u) == 0; t <<= 1) --msb;
    const uint32_t exp = uint32_t(127 + msb - 16);
    const uint32_t frac =
        uint32_t((uint64_t(mag) << (23 - msb)) & 0x7fffffu);
    return sign | (exp << 23) | frac;
}

struct RefCase {
    const char* name;
    VkFormat fmt;
    VkSamplerYcbcrModelConversion model;
    VkSamplerYcbcrRange range;
    VkChromaLocation xloc;
    VkChromaLocation yloc;
    VkFilter filter;
    VkComponentMapping comps;
};

uint32_t config_word_ref(const RefCase& c) {
    uint32_t cw = uint32_t(c.model) & 0x7u;
    if (c.range == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW) cw |= 1u << 3;
    if (c.xloc == VK_CHROMA_LOCATION_COSITED_EVEN) cw |= 1u << 4;
    if (c.yloc == VK_CHROMA_LOCATION_COSITED_EVEN) cw |= 1u << 5;
    if (c.filter == VK_FILTER_LINEAR) cw |= 1u << 6;
    if (c.comps.a == VK_COMPONENT_SWIZZLE_ZERO) cw |= 1u << 7;
    cw |= (uint32_t(c.comps.r) & 7u) << 8;
    cw |= (uint32_t(c.comps.g) & 7u) << 11;
    cw |= (uint32_t(c.comps.b) & 7u) << 14;
    cw |= (uint32_t(c.comps.a) & 7u) << 17;
    return cw;
}

void ycbcr_convert_bits_q16_ref(uint32_t config, uint32_t bits,
                                uint32_t yQ, uint32_t cbQ, uint32_t crQ,
                                uint32_t out[4]) {
    const uint32_t maxv = bits >= 16 ? 65535u : ((1u << bits) - 1u);
    const uint32_t maxQ = maxv << 16;
    const uint32_t model = config & 0x7u;
    const bool narrow = (config & (1u << 3)) != 0;
    const uint32_t raw[4] = {crQ, yQ, cbQ, maxQ};
    auto swz = [&](uint32_t shift, uint32_t ident) -> uint32_t {
        const uint32_t code = (config >> shift) & 7u;
        if (code == 0) return raw[ident];
        switch (code) {
            case 1: return 0;
            case 2: return maxQ;
            case 3: return raw[0];
            case 4: return raw[1];
            case 5: return raw[2];
            case 6: return raw[3];
            default: return 0;
        }
    };
    uint32_t code_a = (config >> 17) & 7u;
    if (code_a == 0 && (config & (1u << 7)) != 0) code_a = 1;
    const uint32_t sr = swz(8, 0);
    const uint32_t sg = swz(11, 1);
    const uint32_t sb = swz(14, 2);
    const uint32_t sa = [&](uint32_t code) -> uint32_t {
        if (code == 0) return maxQ;
        switch (code) {
            case 1: return 0;
            case 2: return maxQ;
            case 3: return raw[0];
            case 4: return raw[1];
            case 5: return raw[2];
            case 6: return raw[3];
            default: return 0;
        }
    }(code_a);
    if (model == 0) {
        out[0] = unorm_f32_bits_q16_ref(sr, bits);
        out[1] = unorm_f32_bits_q16_ref(sg, bits);
        out[2] = unorm_f32_bits_q16_ref(sb, bits);
        out[3] = unorm_f32_bits_q16_ref(sa, bits);
        return;
    }
    auto clamp = [](int64_t v, int64_t lo, int64_t hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    const uint32_t scale = 1u << (bits - 8);
    const int64_t full_span = int64_t((1ull << bits) - 1ull);
    const int64_t span_y = narrow ? 219ll * scale : full_span;
    const int64_t span_c = narrow ? 224ll * scale : full_span;
    const int64_t k_y = int64_t(0x100000000ull / uint64_t(span_y));
    const int64_t k_c = int64_t(0x100000000ull / uint64_t(span_c));
    const int64_t off_y = narrow ? 16ll * scale : 0ll;
    const int64_t off_c = 1ll << (bits - 1);
    auto expand = [&](uint32_t s, int64_t off, int64_t k) -> int64_t {
        return ((int64_t(s) - (off << 16)) * k) >> 32;
    };
    int64_t yq = clamp(expand(sg, off_y, k_y), 0, 65536);
    int64_t cbq = clamp(expand(sb, off_c, k_c), -32768, 32768);
    int64_t crq = clamp(expand(sr, off_c, k_c), -32768, 32768);
    if (model == 1) {
        out[0] = q16_f32_bits_ref(int32_t(crq));
        out[1] = q16_f32_bits_ref(int32_t(yq));
        out[2] = q16_f32_bits_ref(int32_t(cbq));
        out[3] = unorm_f32_bits_q16_ref(sa, bits);
        return;
    }
    int64_t rcr = 0, gcb = 0, gcr = 0, bcb = 0;
    if (model == 3) {
        rcr = 91881; gcb = -22553; gcr = -46802; bcb = 116130;
    } else if (model == 2) {
        rcr = 103206; gcb = -12276; gcr = -30679; bcb = 121609;
    } else if (model == 4) {
        rcr = 96639; gcb = -10784; gcr = -37444; bcb = 123299;
    }
    const int64_t rq = yq + ((rcr * crq) >> 16);
    const int64_t gq = yq + ((gcb * cbq) >> 16) + ((gcr * crq) >> 16);
    const int64_t bq = yq + ((bcb * cbq) >> 16);
    out[0] = q16_f32_bits_ref(int32_t(clamp(rq, 0, 65536)));
    out[1] = q16_f32_bits_ref(int32_t(clamp(gq, 0, 65536)));
    out[2] = q16_f32_bits_ref(int32_t(clamp(bq, 0, 65536)));
    out[3] = unorm_f32_bits_q16_ref(sa, bits);
}

void ycbcr_convert_bits_ref(uint32_t config, uint32_t bits, uint32_t y,
                            uint32_t cb, uint32_t cr, uint32_t out[4]) {
    ycbcr_convert_bits_q16_ref(config, bits, y << 16, cb << 16, cr << 16,
                               out);
}

uint32_t q16_clamp_ref(uint32_t bits, bool round_half = false) {
    float x = 0.0f;
    std::memcpy(&x, &bits, 4);
    if (std::isnan(x) || x <= 0.0f) return 0u;
    if (x >= 1.0f) return 65536u;
    const double v = double(x) * 65536.0;
    if (round_half) {
        const double r = std::floor(v + 0.5);
        return uint32_t(r > 65536.0 ? 65536.0 : r);
    }
    return uint32_t(std::floor(v));
}

std::array<uint32_t, 4> sample_ycbcr_ref(
    const std::vector<uint16_t>& luma,
    const std::vector<std::array<uint16_t, 2>>& chroma, uint32_t w,
    uint32_t h, const RefCase& c, uint32_t ub, uint32_t vb) {
    const bool xsub = fmt_xsub(c.fmt);
    const bool ysub = fmt_ysub(c.fmt);
    const uint32_t bits = fmt_bits(c.fmt);
    const uint32_t cw = xsub ? w / 2 : w;
    const uint32_t ch = ysub ? h / 2 : h;
    auto clamp_idx = [](int64_t i, uint32_t n) {
        if (i < 0) i = 0;
        if (uint64_t(i) >= n) i = n - 1;
        return uint32_t(i);
    };
    const uint32_t qu = q16_clamp_ref(ub, bits != 8);
    const uint32_t qv = q16_clamp_ref(vb, bits != 8);
    const uint64_t luma_u = uint64_t(qu) * w;
    const uint64_t luma_v = uint64_t(qv) * h;
    const bool lin = c.filter == VK_FILTER_LINEAR;
    uint32_t yraw = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(luma_u >> 16), w);
        const uint32_t y = clamp_idx(int64_t(luma_v >> 16), h);
        yraw = uint32_t(luma[y * w + x]) << 16;
    } else {
        const int64_t fx = int64_t(luma_u) - 32768;
        const int64_t fy = int64_t(luma_v) - 32768;
        const int64_t x0 = floor_shr(fx, 16), y0 = floor_shr(fy, 16);
        const uint32_t tx = uint32_t(fx) & 0xffffu;
        const uint32_t ty = uint32_t(fy) & 0xffffu;
        const uint32_t ix0 = clamp_idx(x0, w), ix1 = clamp_idx(x0 + 1, w);
        const uint32_t iy0 = clamp_idx(y0, h), iy1 = clamp_idx(y0 + 1, h);
        yraw = bilin_q16(luma[iy0 * w + ix0], luma[iy0 * w + ix1],
                         luma[iy1 * w + ix0], luma[iy1 * w + ix1], tx, ty,
                         bits);
    }
    const bool xcos = c.xloc == VK_CHROMA_LOCATION_COSITED_EVEN;
    const bool ycos = c.yloc == VK_CHROMA_LOCATION_COSITED_EVEN;
    const uint64_t cu = xsub ? ((luma_u + (xcos ? 32768ull : 0ull)) >> 1)
                             : luma_u;
    const uint64_t cv = ysub ? ((luma_v + (ycos ? 32768ull : 0ull)) >> 1)
                             : luma_v;
    auto ch_at = [&](uint32_t x, uint32_t y) { return chroma[y * cw + x]; };
    uint32_t cbraw = 0, crraw = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(cu >> 16), cw);
        const uint32_t y = clamp_idx(int64_t(cv >> 16), ch);
        const auto p = ch_at(x, y);
        cbraw = uint32_t(p[0]) << 16;
        crraw = uint32_t(p[1]) << 16;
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
        cbraw = bilin_q16(p00[0], p10[0], p01[0], p11[0], tx, ty, bits);
        crraw = bilin_q16(p00[1], p10[1], p01[1], p11[1], tx, ty, bits);
    }
    uint32_t out[4];
    ycbcr_convert_bits_q16_ref(config_word_ref(c), bits, yraw, cbraw, crraw,
                               out);
    return {out[0], out[1], out[2], out[3]};
}

std::array<uint32_t, 4> sample_ycbcr_packed_ref(
    VkFormat fmt, const std::vector<uint8_t>& packed, uint32_t w, uint32_t h,
    const RefCase& c, uint32_t ub, uint32_t vb) {
    const uint32_t bits = fmt_bits(fmt);
    const uint32_t bps = fmt_bps(fmt);
    const uint32_t shift = (bits == 8 || bits >= 16) ? 0 : 16 - bits;
    const uint32_t mask = (1u << bits) - 1u;
    const bool b_style = fmt_packed_b(fmt);
    const uint32_t block_bytes = 4u * bps;
    const uint32_t row_pitch = (w / 2u) * block_bytes;
    const uint32_t cw = w / 2u;
    const uint32_t ch = h;
    auto readWord = [&](uint64_t off) -> uint32_t {
        uint32_t raw = packed[size_t(off)];
        if (bps == 2) raw |= uint32_t(packed[size_t(off + 1)]) << 8;
        return (raw >> shift) & mask;
    };
    auto lumaAt = [&](uint32_t x, uint32_t y) -> uint32_t {
        const uint32_t widx = ((x & 1u) ? 2u : 0u) + (b_style ? 1u : 0u);
        const uint64_t off = uint64_t(y) * row_pitch +
                             uint64_t(x >> 1) * block_bytes +
                             uint64_t(widx) * bps;
        return readWord(off);
    };
    auto chromaAt = [&](uint32_t x, uint32_t y,
                        uint32_t* cb, uint32_t* cr) {
        const uint64_t base = uint64_t(y) * row_pitch +
                              uint64_t(x) * block_bytes;
        const uint32_t cb_idx = b_style ? 0u : 1u;
        const uint32_t cr_idx = b_style ? 2u : 3u;
        *cb = readWord(base + uint64_t(cb_idx) * bps);
        *cr = readWord(base + uint64_t(cr_idx) * bps);
    };
    auto clamp_idx = [](int64_t i, uint32_t n) {
        if (i < 0) i = 0;
        if (uint64_t(i) >= n) i = n - 1;
        return uint32_t(i);
    };
    const uint32_t qu = q16_clamp_ref(ub, bits != 8);
    const uint32_t qv = q16_clamp_ref(vb, bits != 8);
    const uint64_t luma_u = uint64_t(qu) * w;
    const uint64_t luma_v = uint64_t(qv) * h;
    const bool lin = c.filter == VK_FILTER_LINEAR;
    uint32_t yraw = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(luma_u >> 16), w);
        const uint32_t y = clamp_idx(int64_t(luma_v >> 16), h);
        yraw = lumaAt(x, y) << 16;
    } else {
        const int64_t fx = int64_t(luma_u) - 32768;
        const int64_t fy = int64_t(luma_v) - 32768;
        const int64_t x0 = floor_shr(fx, 16), y0 = floor_shr(fy, 16);
        const uint32_t tx = uint32_t(fx) & 0xffffu;
        const uint32_t ty = uint32_t(fy) & 0xffffu;
        const uint32_t ix0 = clamp_idx(x0, w), ix1 = clamp_idx(x0 + 1, w);
        const uint32_t iy0 = clamp_idx(y0, h), iy1 = clamp_idx(y0 + 1, h);
        yraw = bilin_q16(lumaAt(ix0, iy0), lumaAt(ix1, iy0),
                         lumaAt(ix0, iy1), lumaAt(ix1, iy1), tx, ty, bits);
    }
    const bool xcos = c.xloc == VK_CHROMA_LOCATION_COSITED_EVEN;
    const uint64_t cu = (luma_u + (xcos ? 32768ull : 0ull)) >> 1;
    const uint64_t cv = luma_v;
    uint32_t cbraw = 0, crraw = 0;
    if (!lin) {
        const uint32_t x = clamp_idx(int64_t(cu >> 16), cw);
        const uint32_t y = clamp_idx(int64_t(cv >> 16), ch);
        uint32_t cb = 0, cr = 0;
        chromaAt(x, y, &cb, &cr);
        cbraw = cb << 16;
        crraw = cr << 16;
    } else {
        const int64_t fx = int64_t(cu) - 32768;
        const int64_t fy = int64_t(cv) - 32768;
        const int64_t x0 = floor_shr(fx, 16), y0 = floor_shr(fy, 16);
        const uint32_t tx = uint32_t(fx) & 0xffffu;
        const uint32_t ty = uint32_t(fy) & 0xffffu;
        const uint32_t ix0 = clamp_idx(x0, cw), ix1 = clamp_idx(x0 + 1, cw);
        const uint32_t iy0 = clamp_idx(y0, ch), iy1 = clamp_idx(y0 + 1, ch);
        uint32_t cb00, cr00, cb10, cr10, cb01, cr01, cb11, cr11;
        chromaAt(ix0, iy0, &cb00, &cr00);
        chromaAt(ix1, iy0, &cb10, &cr10);
        chromaAt(ix0, iy1, &cb01, &cr01);
        chromaAt(ix1, iy1, &cb11, &cr11);
        cbraw = bilin_q16(cb00, cb10, cb01, cb11, tx, ty, bits);
        crraw = bilin_q16(cr00, cr10, cr01, cr11, tx, ty, bits);
    }
    uint32_t out[4];
    ycbcr_convert_bits_q16_ref(config_word_ref(c), bits, yraw, cbraw, crraw,
                               out);
    return {out[0], out[1], out[2], out[3]};
}

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

bool create_pipeline(Ctx& ctx, Pipeline* p,
                     const std::vector<uint8_t>* spv_override = nullptr) {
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
    const std::vector<uint8_t> file_blob =
        spv_override ? std::vector<uint8_t>{}
                     : read_file(std::string(AURORA_SPV_DIR) +
                                 "/ycbcr_sample.spv");
    const std::vector<uint8_t>& blob =
        spv_override ? *spv_override : file_blob;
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
// VK_EXT_ycbcr_image_arrays creation/view/transfer validation.
// ---------------------------------------------------------------------------
bool test_ycbcr_image_arrays(Ctx& ctx) {
    const int failures_before = g_failures;
    const VkFormat kFmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    const VkComponentMapping ident = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const uint64_t raw_layer = total_bytes(kFmt, 8, 8);
    const uint64_t layer_stride = (raw_layer + 63ull) & ~63ull;
    EXPECT(layer_stride == 128, "2-plane 420 8x8 aligned layer stride");

    Image img;
    if (!create_ycbcr_image(ctx, kFmt, 8, 8, usage, &img, 3)) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, img.image, &req);
    EXPECT(req.size == layer_stride * 3 && req.alignment == 64,
           "arrayed YCbCr memory size/alignment uses aligned layer pitch");
    {
        VkSubresourceLayout lay{};
        VkImageSubresource sr{};
        sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
        sr.mipLevel = 0;
        sr.arrayLayer = 2;
        vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &lay);
        EXPECT(lay.offset == 2 * layer_stride && lay.rowPitch == 8 &&
                   lay.size == 64 && lay.arrayPitch == layer_stride,
               "arrayed YCbCr plane0 layer2 subresource layout");
        sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &lay);
        EXPECT(lay.offset == 2 * layer_stride + plane1_offset(8, 8) &&
                   lay.rowPitch == 8 && lay.size == 32 &&
                   lay.arrayPitch == layer_stride,
               "arrayed YCbCr plane1 layer2 subresource layout");
        sr.arrayLayer = 3;
        VkSubresourceLayout bad{};
        vkGetImageSubresourceLayout(ctx.device, img.image, &sr, &bad);
        EXPECT(bad.size == 0, "arrayed YCbCr layout rejects layer 3");
    }

    // Per-layer transfer upload/download and image-to-image copy across
    // layers 1..2.
    std::vector<uint8_t> luma[3], chroma[3];
    for (uint32_t l = 0; l < 3; ++l) {
        luma[l].resize(64);
        chroma[l].resize(32);
        for (size_t i = 0; i < luma[l].size(); ++i)
            luma[l][i] = uint8_t((l * 61u + i * 7u + 19u) & 0xFFu);
        for (size_t i = 0; i < chroma[l].size(); ++i)
            chroma[l][i] = uint8_t((l * 29u + i * 13u + 5u) & 0xFFu);
    }
    bool ok = upload_plane(ctx, img, kFmt, 0, 8, 8, luma[0], false, 0) &&
              upload_plane(ctx, img, kFmt, 1, 8, 8, chroma[0], false, 0) &&
              upload_plane(ctx, img, kFmt, 0, 8, 8, luma[1], true, 1) &&
              upload_plane(ctx, img, kFmt, 1, 8, 8, chroma[1], true, 1) &&
              upload_plane(ctx, img, kFmt, 0, 8, 8, luma[2], false, 2) &&
              upload_plane(ctx, img, kFmt, 1, 8, 8, chroma[2], false, 2);
    for (uint32_t l = 0; l < 3 && ok; ++l) {
        std::vector<uint8_t> g0, g1;
        ok = download_plane(ctx, img, kFmt, 0, 8, 8, &g0, l == 1, l) &&
             download_plane(ctx, img, kFmt, 1, 8, 8, &g1, l == 2, l) &&
             g0 == luma[l] && g1 == chroma[l];
    }
    EXPECT(ok, "arrayed YCbCr per-layer upload/download byte-exact");
    {
        Image dst;
        bool cok = create_ycbcr_image(ctx, kFmt, 8, 8, usage, &dst, 3);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VkImageCopy regions[2]{};
        for (int pl = 0; pl < 2; ++pl) {
            regions[pl].srcSubresource.aspectMask =
                pl == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                        : VK_IMAGE_ASPECT_PLANE_1_BIT;
            regions[pl].dstSubresource = regions[pl].srcSubresource;
            regions[pl].srcSubresource.layerCount = 2;
            regions[pl].dstSubresource.layerCount = 2;
            regions[pl].srcSubresource.baseArrayLayer = 1;
            regions[pl].dstSubresource.baseArrayLayer = 1;
            regions[pl].extent = {pl == 0 ? 8u : 4u, pl == 0 ? 8u : 4u, 1};
        }
        cok = cok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
        vkCmdCopyImage(ctx.cb, img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, regions);
        cok = cok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
              submit_cb(ctx);
        for (uint32_t l = 1; l < 3 && cok; ++l) {
            std::vector<uint8_t> g0, g1;
            cok = download_plane(ctx, dst, kFmt, 0, 8, 8, &g0, false, l) &&
                  download_plane(ctx, dst, kFmt, 1, 8, 8, &g1, false, l) &&
                  g0 == luma[l] && g1 == chroma[l];
        }
        EXPECT(cok, "arrayed YCbCr image-to-image copy preserves layers 1..2");
        destroy_image(ctx, &dst);
    }

    // View validation on the 3-layer image.
    VkSamplerYcbcrConversion conv = create_conversion(
        ctx, kFmt, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
        VK_SAMPLER_YCBCR_RANGE_ITU_FULL, VK_CHROMA_LOCATION_COSITED_EVEN,
        VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
    EXPECT(conv != VK_NULL_HANDLE, "array conversion created");
    if (conv) {
        auto try_view = [&](const char* msg, VkImageViewType vt,
                            VkImageAspectFlags aspect, VkFormat fmt,
                            VkSamplerYcbcrConversion cv, bool expect_ok,
                            uint32_t base, uint32_t count) {
            Image v = img;
            v.view = VK_NULL_HANDLE;
            const bool r = create_ycbcr_view(ctx, v, fmt, cv, vt, aspect,
                                             ident, cv != VK_NULL_HANDLE,
                                             base, count);
            EXPECT(r == expect_ok, msg);
            if (v.view) vkDestroyImageView(ctx.device, v.view, nullptr);
        };
        try_view("YCbCr 2D_ARRAY full 3-layer view positive",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, true, 0, 3);
        try_view("YCbCr 2D_ARRAY subset 1..2 view positive",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, true, 1, 2);
        try_view("YCbCr 2D view baseArrayLayer=1 positive",
                 VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, kFmt, conv,
                 true, 1, 1);
        try_view("YCbCr plane 2D baseArrayLayer=1 positive",
                 VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_PLANE_0_BIT,
                 VK_FORMAT_R8_UNORM, VK_NULL_HANDLE, true, 1, 1);
        try_view("YCbCr 2D_ARRAY plane aspect rejected",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_PLANE_0_BIT,
                 VK_FORMAT_R8_UNORM, VK_NULL_HANDLE, false, 0, 3);
        try_view("YCbCr 2D_ARRAY layer range overrun rejected",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, false, 2, 2);
        try_view("YCbCr 2D_ARRAY base layer out of range rejected",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, false, 3, 1);
        try_view("YCbCr 2D_ARRAY zero layer count rejected",
                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, false, 0, 0);
        try_view("YCbCr CUBE view rejected",
                 VK_IMAGE_VIEW_TYPE_CUBE, VK_IMAGE_ASPECT_COLOR_BIT, kFmt,
                 conv, false, 0, 1);
        // 2D_ARRAY view on a 1-layer image is legal once the feature is on.
        Image one;
        if (create_ycbcr_image(ctx, kFmt, 8, 8, usage, &one, 1)) {
            Image v = one;
            v.view = VK_NULL_HANDLE;
            EXPECT(create_ycbcr_view(ctx, v, kFmt, conv,
                                     VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                     VK_IMAGE_ASPECT_COLOR_BIT, ident, true,
                                     0, 1),
                   "YCbCr 2D_ARRAY 1-layer view positive with feature");
            if (v.view) {
                vkDestroyImageView(ctx.device, v.view, nullptr);
                v.view = VK_NULL_HANDLE;
            }
            {
                Image v2 = one;
                v2.view = VK_NULL_HANDLE;
                EXPECT(!create_ycbcr_view(ctx, v2, kFmt, conv,
                                          VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                          VK_IMAGE_ASPECT_COLOR_BIT, ident,
                                          true, 0, 2),
                       "YCbCr 2D_ARRAY view layerCount overrun on 1-layer "
                       "image rejected");
                if (v2.view)
                    vkDestroyImageView(ctx.device, v2.view, nullptr);
            }
            destroy_image(ctx, &one);
        }
        vkDestroySamplerYcbcrConversion(ctx.device, conv, nullptr);
    }

    // Malformed/unsupported creation negatives with the feature enabled.
    auto bad_create = [&](const char* msg, VkFormat fmt, VkImageType type,
                          uint32_t w, uint32_t h, uint32_t mips,
                          uint32_t layers, VkSampleCountFlagBits samples,
                          VkImageCreateFlags flags,
                          VkImageUsageFlags u) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = type;
        ii.format = fmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = u;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.flags = flags;
        VkImage im = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &im) != VK_SUCCESS &&
                   im == VK_NULL_HANDLE,
               msg);
    };
    bad_create("arrayed YCbCr cube-compatible image rejected", kFmt,
               VK_IMAGE_TYPE_2D, 8, 8, 1, 6, VK_SAMPLE_COUNT_1_BIT,
               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, usage);
    bad_create("arrayed YCbCr mips>1 rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8,
               2, 2, VK_SAMPLE_COUNT_1_BIT, 0, usage);
    bad_create("arrayed YCbCr 4x rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 1,
               2, VK_SAMPLE_COUNT_4_BIT, 0, usage);
    bad_create("arrayed YCbCr disjoint rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8,
               1, 2, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_DISJOINT_BIT,
               usage);
    bad_create("arrayed YCbCr 3D rejected", kFmt, VK_IMAGE_TYPE_3D, 8, 8, 1, 1,
               VK_SAMPLE_COUNT_1_BIT, 0, usage);
    bad_create("arrayed YCbCr arrayLayers 257 rejected", kFmt,
               VK_IMAGE_TYPE_2D, 8, 8, 1, 257, VK_SAMPLE_COUNT_1_BIT, 0,
               usage);
    bad_create("arrayed YCbCr storage usage rejected", kFmt,
               VK_IMAGE_TYPE_2D, 8, 8, 1, 2, VK_SAMPLE_COUNT_1_BIT, 0,
               VK_IMAGE_USAGE_STORAGE_BIT);
    bad_create("arrayed packed 422 cube flag rejected",
               VK_FORMAT_G8B8G8R8_422_UNORM, VK_IMAGE_TYPE_2D, 8, 8, 1, 6,
               VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
               usage);
    {
        Image packed{};
        bool pok = create_ycbcr_image(
            ctx, VK_FORMAT_G8B8G8R8_422_UNORM, 8, 8, usage, &packed, 2);
        VkMemoryRequirements preq{};
        if (pok)
            vkGetImageMemoryRequirements(ctx.device, packed.image, &preq);
        EXPECT(pok && preq.size == 2 * 128 && preq.alignment == 64,
               "arrayed packed 422 image memory layout");
        if (pok) destroy_image(ctx, &packed);
    }
    destroy_image(ctx, &img);
    if (g_failures == failures_before)
        std::printf("ok   ycbcr image arrays validation\n");
    return g_failures == failures_before;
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
    bool found_2plane444 = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_ycbcr_2plane_444_formats") == 0) {
            found_2plane444 = true;
            EXPECT(e.specVersion == 1,
                   "VK_EXT_ycbcr_2plane_444_formats spec version 1");
        }
    }
    EXPECT(found_2plane444,
           "VK_EXT_ycbcr_2plane_444_formats enumerated");
    bool found_image_arrays = false;
    uint32_t image_arrays_count = 0;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_ycbcr_image_arrays") == 0) {
            found_image_arrays = true;
            ++image_arrays_count;
            EXPECT(e.specVersion == 1,
                   "VK_EXT_ycbcr_image_arrays spec version 1");
        }
    }
    EXPECT(found_image_arrays && image_arrays_count == 1 &&
               VK_EXT_YCBCR_IMAGE_ARRAYS_SPEC_VERSION == 1 &&
               std::strcmp(VK_EXT_YCBCR_IMAGE_ARRAYS_EXTENSION_NAME,
                           "VK_EXT_ycbcr_image_arrays") == 0,
           "VK_EXT_ycbcr_image_arrays enumerated once at spec version 1");

    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures yc{};
    yc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT y444{};
    y444.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT;
    VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
    yia.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
    v11.pNext = &yc;
    yc.pNext = &y444;
    y444.pNext = &yia;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v11;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(v11.samplerYcbcrConversion == VK_TRUE,
           "Vulkan11Features samplerYcbcrConversion advertised");
    EXPECT(yc.samplerYcbcrConversion == VK_TRUE,
           "SamplerYcbcrConversionFeatures advertised");
    EXPECT(y444.ycbcr2plane444Formats == VK_TRUE,
           "Ycbcr2Plane444FormatsFeaturesEXT advertised");
    EXPECT(yia.ycbcrImageArrays == VK_TRUE,
           "YcbcrImageArraysFeaturesEXT ycbcrImageArrays advertised");

    const std::vector<VkFormat> kSupported = {
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
        VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
        VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
        VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,
        VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16,
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16,
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16,
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16,
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16,
        VK_FORMAT_G16_B16R16_2PLANE_420_UNORM,
        VK_FORMAT_G16_B16R16_2PLANE_422_UNORM,
        VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
        VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM,
        VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM,
        VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM,
        VK_FORMAT_G8B8G8R8_422_UNORM,
        VK_FORMAT_B8G8R8G8_422_UNORM,
        VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16,
        VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16,
        VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16,
        VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16,
        VK_FORMAT_G16B16G16R16_422_UNORM,
        VK_FORMAT_B16G16R16G16_422_UNORM,
    };
    for (VkFormat fmt : kSupported) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        EXPECT((fp.linearTilingFeatures & need) == need,
               "YCbCr linearTilingFeatures required bits");
        EXPECT((fp.optimalTilingFeatures & need) == need,
               "YCbCr optimalTilingFeatures required bits");
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) == 0,
               "YCbCr disjoint not advertised");
        EXPECT((fp.linearTilingFeatures &
                (VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_BIT |
                 VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_FORCEABLE_BIT)) == 0,
               "YCbCr explicit reconstruction not advertised");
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
                   ifp.imageFormatProperties.maxArrayLayers == 256 &&
                   ifp.imageFormatProperties.sampleCounts ==
                       VK_SAMPLE_COUNT_1_BIT,
               "YCbCr bounded image format properties (256 array layers with "
               "ycbcrImageArrays)");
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
    for (VkFormat unsupported : {
             VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16}) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, unsupported, &fp);
        EXPECT(fp.linearTilingFeatures == 0 && fp.optimalTilingFeatures == 0 &&
                   fp.bufferFeatures == 0,
               "unadvertised multi-planar/422 format has zero feature bits");
    }
    // VK_EXT_rgba10x6_formats exposes the packed 10-bit RGBA format for
    // sampled/transfer roles (never attachment/storage/vertex); it remains a
    // non-planar format so YCbCr conversion creation rejects it below.
    {
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(
            ctx.phys, VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16, &fp);
        EXPECT(fp.linearTilingFeatures == need &&
                   fp.optimalTilingFeatures == need &&
                   fp.bufferFeatures == 0,
               "VK_EXT_rgba10x6_formats packed format bounded feature bits");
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

    // VK_EXT_ycbcr_image_arrays feature gating: direct/nested feature
    // requests require the extension, non-boolean values are refused, and
    // extension-only devices are accepted but leave ycbcrImageArrays off.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto make_dev = [&](bool enable_ext, const void* pnext,
                            VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            const char* names[] = {"VK_EXT_ycbcr_image_arrays"};
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = enable_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = enable_ext ? names : nullptr;
            dci.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia_feat{};
        yia_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        yia_feat.ycbcrImageArrays = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &yia_feat;
            const void* chain =
                nested ? static_cast<void*>(&wrap)
                       : static_cast<void*>(&yia_feat);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(false, chain, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested ycbcrImageArrays requires the extension"
                          : "direct ycbcrImageArrays requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            EXPECT(make_dev(true, chain, &okay) == VK_SUCCESS &&
                       okay != VK_NULL_HANDLE,
                   nested ? "nested ycbcrImageArrays extension+feature "
                            "device created"
                          : "direct ycbcrImageArrays extension+feature "
                            "device created");
            if (okay) vkDestroyDevice(okay, nullptr);
        }
        yia_feat.ycbcrImageArrays = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &yia_feat;
            const void* chain =
                nested ? static_cast<void*>(&wrap)
                       : static_cast<void*>(&yia_feat);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(true, chain, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean ycbcrImageArrays refused"
                          : "direct non-boolean ycbcrImageArrays refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(true, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_ycbcr_image_arrays extension-only device created");
        if (ext_only) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 2;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage im = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ext_only, &ii, nullptr, &im) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       im == VK_NULL_HANDLE,
                   "extension-only device rejects multi-layer YCbCr image");
            if (im) vkDestroyImage(ext_only, im, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
    }

    // Conversion create positives: all five models/ranges and the valid
    // component swizzles (R/B chroma swap for 420/422, alpha ONE/ZERO).
    const VkComponentMapping ident = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    VkComponentMapping swap = ident;
    swap.r = VK_COMPONENT_SWIZZLE_B;
    swap.b = VK_COMPONENT_SWIZZLE_R;
    VkComponentMapping a_one = ident;
    a_one.a = VK_COMPONENT_SWIZZLE_ONE;
    VkComponentMapping a_zero = ident;
    a_zero.a = VK_COMPONENT_SWIZZLE_ZERO;
    VkComponentMapping implicit_ident = {
        VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
        VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    for (VkFormat fmt : kSupported) {
        for (auto model : {VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                           VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020}) {
            for (auto range : {VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                               VK_SAMPLER_YCBCR_RANGE_ITU_NARROW}) {
                for (const VkComponentMapping& cm :
                     {ident, implicit_ident, a_one, a_zero}) {
                    VkSamplerYcbcrConversion c = create_conversion(
                        ctx, fmt, model, range,
                        VK_CHROMA_LOCATION_COSITED_EVEN,
                        VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR, cm);
                    EXPECT(c != VK_NULL_HANDLE,
                           "conversion create model/range/offset/filter/"
                           "swizzle positive");
                    if (c) vkDestroySamplerYcbcrConversion(ctx.device, c,
                                                           nullptr);
                }
            }
        }
        VkSamplerYcbcrConversion c = create_conversion(
            ctx, fmt, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
            VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
            VK_CHROMA_LOCATION_COSITED_EVEN,
            VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, swap);
        EXPECT(c != VK_NULL_HANDLE,
               "conversion R/B chroma swap swizzle positive");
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
    const VkFormat k420 = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
    const VkFormat k444 = VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM;
    bad_conversion("invalid YCbCr model rejected", k420,
                   static_cast<VkSamplerYcbcrModelConversion>(5),
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    bad_conversion("forceExplicitReconstruction rejected (not advertised)",
                   k420, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_TRUE);
    VkComponentMapping bad_g = ident;
    bad_g.g = VK_COMPONENT_SWIZZLE_B;
    bad_conversion("420 non-identity G swizzle rejected", k420,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_g,
                   VK_FALSE);
    VkComponentMapping bad_half_swap = ident;
    bad_half_swap.r = VK_COMPONENT_SWIZZLE_B;
    bad_conversion("420 partial R/B swap rejected", k420,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST,
                   bad_half_swap, VK_FALSE);
    VkComponentMapping bad_a = ident;
    bad_a.a = VK_COMPONENT_SWIZZLE_R;
    bad_conversion("420 alpha R swizzle rejected", k420,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_a,
                   VK_FALSE);
    VkComponentMapping bad_z = ident;
    bad_z.r = VK_COMPONENT_SWIZZLE_ZERO;
    bad_conversion("non-identity model ZERO swizzle rejected", k444,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_z,
                   VK_FALSE);
    bad_conversion("narrow range ZERO swizzle rejected", k444,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
                   VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_z,
                   VK_FALSE);
    bad_conversion("unsupported single-plane format rejected",
                   VK_FORMAT_R8_UNORM,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    const VkFormat kPacked = VK_FORMAT_G8B8G8R8_422_UNORM;
    bad_conversion("packed 422 non-identity G swizzle rejected", kPacked,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_g,
                   VK_FALSE);
    bad_conversion("packed 422 partial R/B swap rejected", kPacked,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST,
                   bad_half_swap, VK_FALSE);
    bad_conversion("packed 422 alpha R swizzle rejected", kPacked,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, bad_a,
                   VK_FALSE);
    bad_conversion("packed 422 forceExplicitReconstruction rejected",
                   kPacked,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_MIDPOINT,
                   VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR, ident,
                   VK_TRUE);
    bad_conversion("packed RGBA12X4 format is not YCbCr",
                   VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    bad_conversion("packed RGBA10X6 format is non-planar for YCbCr conversion",
                   VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16,
                   VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                   VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                   VK_CHROMA_LOCATION_COSITED_EVEN,
                   VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident,
                   VK_FALSE);
    if (found && v11.samplerYcbcrConversion == VK_TRUE &&
        yc.samplerYcbcrConversion == VK_TRUE)
        std::printf("ok   ycbcr extension/feature/format/conversion\n");
    return g_failures == 0;
}

// ---------------------------------------------------------------------------
// Vulkan 1.0/1.1/1.2 extension gating vs core 1.3 optional support.
// ---------------------------------------------------------------------------
struct ApiInstance {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;

    bool init(uint32_t api, const std::vector<const char*>& exts) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = api;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return false;
        uint32_t n = 1;
        if (vkEnumeratePhysicalDevices(instance, &n, &phys) != VK_SUCCESS ||
            n != 1)
            return false;
        return true;
    }
    void destroy() {
        if (instance) vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
        phys = VK_NULL_HANDLE;
    }
};

VkResult create_device_ext(
    VkPhysicalDevice phys, const std::vector<const char*>& exts,
    bool sampler_ycbcr_feature, bool plane444_struct, bool plane444_bit,
    VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures yc{};
    yc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    yc.samplerYcbcrConversion = sampler_ycbcr_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT y2{};
    y2.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT;
    y2.ycbcr2plane444Formats = plane444_bit ? VK_TRUE : VK_FALSE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    if (plane444_struct) {
        yc.pNext = &y2;
        dci.pNext = &yc;
    } else if (sampler_ycbcr_feature) {
        dci.pNext = &yc;
    }
    return vkCreateDevice(phys, &dci, nullptr, out);
}

VkResult create_image_raw(VkDevice device, VkFormat fmt, uint32_t w,
                          uint32_t h, VkImage* out) {
    *out = VK_NULL_HANDLE;
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return vkCreateImage(device, &ii, nullptr, out);
}

VkResult create_conversion_raw(VkDevice device, VkFormat fmt,
                               VkSamplerYcbcrConversion* out) {
    *out = VK_NULL_HANDLE;
    VkSamplerYcbcrConversionCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
    ci.format = fmt;
    ci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
    ci.ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
    ci.components = {VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY};
    ci.xChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
    ci.yChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
    ci.chromaFilter = VK_FILTER_NEAREST;
    return vkCreateSamplerYcbcrConversion(device, &ci, nullptr, out);
}

bool test_api_version_gating() {
    const VkFormat k444Formats[] = {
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

    for (uint32_t api : {VK_API_VERSION_1_0, VK_API_VERSION_1_1,
                         VK_API_VERSION_1_2, VK_API_VERSION_1_3}) {
        ApiInstance ai;
        std::vector<const char*> iexts;
        if (api < VK_API_VERSION_1_1)
            iexts.push_back("VK_KHR_get_physical_device_properties2");
        EXPECT(ai.init(api, iexts), "api gating instance created");
        if (!ai.instance) {
            ai.destroy();
            continue;
        }
        // The extension is advertised on every API profile; all four formats
        // report their feature bits and image-format query support.
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ai.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ai.phys, nullptr, &n,
                                             exts.data());
        bool has_ext = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_ycbcr_2plane_444_formats") == 0)
                has_ext = e.specVersion == 1;
        EXPECT(has_ext, "2-plane 444 extension advertised across API versions");
        for (VkFormat f : k444Formats) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(ai.phys, f, &fp);
            EXPECT((fp.linearTilingFeatures & need) == need &&
                       (fp.optimalTilingFeatures & need) == need,
                   "2-plane 444 format properties across API versions");
            VkImageFormatProperties ifp{};
            EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                       ai.phys, f, VK_IMAGE_TYPE_2D,
                       VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                       &ifp) == VK_SUCCESS,
                   "2-plane 444 image format query across API versions");
        }
        if (api < VK_API_VERSION_1_3) {
            const std::vector<const char*> khr_only =
                api >= VK_API_VERSION_1_1
                    ? std::vector<const char*>{}
                    : std::vector<const char*>{
                          "VK_KHR_sampler_ycbcr_conversion",
                          "VK_KHR_maintenance1", "VK_KHR_bind_memory2",
                          "VK_KHR_get_memory_requirements2"};
            const std::vector<const char*> khr_with_ext =
                api >= VK_API_VERSION_1_1
                    ? std::vector<const char*>{
                          "VK_EXT_ycbcr_2plane_444_formats"}
                    : std::vector<const char*>{
                          "VK_EXT_ycbcr_2plane_444_formats",
                          "VK_KHR_sampler_ycbcr_conversion",
                          "VK_KHR_maintenance1", "VK_KHR_bind_memory2",
                          "VK_KHR_get_memory_requirements2"};
            // Without the extension/feature the formats reject loudly.
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(create_device_ext(ai.phys, khr_only, true, false, false,
                                     &d) == VK_SUCCESS,
                   "pre-1.3 device without 2-plane 444 extension created");
            if (d) {
                for (VkFormat f : k444Formats) {
                    VkImage im = VK_NULL_HANDLE;
                    EXPECT(create_image_raw(d, f, 8, 8, &im) ==
                                   VK_ERROR_FORMAT_NOT_SUPPORTED &&
                               im == VK_NULL_HANDLE,
                           "pre-1.3 rejects 2-plane 444 image without feature");
                    VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
                    EXPECT(create_conversion_raw(d, f, &conv) ==
                                   VK_ERROR_FORMAT_NOT_SUPPORTED &&
                               conv == VK_NULL_HANDLE,
                           "pre-1.3 rejects 2-plane 444 conversion without "
                           "feature");
                }
                vkDestroyDevice(d, nullptr);
            }
            // Feature true without enabling the extension is rejected at
            // device creation.
            d = VK_NULL_HANDLE;
            EXPECT(create_device_ext(ai.phys, khr_only, true, true, true,
                                     &d) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   "pre-1.3 ycbcr2plane444Formats requires extension enable");
            // Extension enabled without the feature bit still rejects use.
            d = VK_NULL_HANDLE;
            EXPECT(create_device_ext(ai.phys, khr_with_ext, true, false, false,
                                     &d) == VK_SUCCESS,
                   "pre-1.3 extension-only device created");
            if (d) {
                VkImage im = VK_NULL_HANDLE;
                EXPECT(create_image_raw(d, k444Formats[1], 8, 8, &im) ==
                               VK_ERROR_FORMAT_NOT_SUPPORTED &&
                           im == VK_NULL_HANDLE,
                       "pre-1.3 extension without feature rejects format");
                vkDestroyDevice(d, nullptr);
            }
            // Positive extension + feature path.
            d = VK_NULL_HANDLE;
            EXPECT(create_device_ext(ai.phys, khr_with_ext, true, true, true,
                                     &d) == VK_SUCCESS,
                   "pre-1.3 extension + feature device created");
            if (d) {
                for (VkFormat f : k444Formats) {
                    VkImage im = VK_NULL_HANDLE;
                    EXPECT(create_image_raw(d, f, 8, 8, &im) == VK_SUCCESS &&
                               im != VK_NULL_HANDLE,
                           "pre-1.3 extension + feature image positive");
                    if (im) vkDestroyImage(d, im, nullptr);
                    VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
                    EXPECT(create_conversion_raw(d, f, &conv) ==
                                   VK_SUCCESS &&
                               conv != VK_NULL_HANDLE,
                           "pre-1.3 extension + feature conversion positive");
                    if (conv)
                        vkDestroySamplerYcbcrConversion(d, conv, nullptr);
                }
                vkDestroyDevice(d, nullptr);
            }
            if (api == VK_API_VERSION_1_0) {
                // The extension dependency on VK_KHR_sampler_ycbcr_conversion
                // is enforced on a Vulkan 1.0 instance.
                VkDevice bad = VK_NULL_HANDLE;
                EXPECT(create_device_ext(
                           ai.phys, {"VK_EXT_ycbcr_2plane_444_formats"}, true,
                           true, true, &bad) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           bad == VK_NULL_HANDLE,
                       "1.0 extension dependency on sampler_ycbcr enforced");
            }
        } else {
            // Vulkan 1.3 core optional support: no extension or feature
            // struct is needed for the four formats.
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(create_device_ext(ai.phys, {}, true, false, false, &d) ==
                       VK_SUCCESS,
                   "1.3 core device without 2-plane 444 extension created");
            if (d) {
                for (VkFormat f : k444Formats) {
                    VkImage im = VK_NULL_HANDLE;
                    EXPECT(create_image_raw(d, f, 8, 8, &im) == VK_SUCCESS &&
                               im != VK_NULL_HANDLE,
                           "1.3 core 2-plane 444 image positive");
                    if (im) vkDestroyImage(d, im, nullptr);
                    VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
                    EXPECT(create_conversion_raw(d, f, &conv) == VK_SUCCESS &&
                               conv != VK_NULL_HANDLE,
                           "1.3 core 2-plane 444 conversion positive");
                    if (conv)
                        vkDestroySamplerYcbcrConversion(d, conv, nullptr);
                }
                vkDestroyDevice(d, nullptr);
            }
        }
        ai.destroy();
    }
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
    // Feature-off gating on a dedicated device that enables core Vulkan 1.1
    // samplerYcbcrConversion but neither VK_EXT_ycbcr_image_arrays nor its
    // feature: multi-layer images and 2D_ARRAY YCbCr views must reject
    // loudly, while the legacy single-layer 2D view remains valid.
    {
        VkDevice noarr = VK_NULL_HANDLE;
        EXPECT(create_device_with(ctx, false, false, false, true, true,
                                  &noarr),
               "feature-off ycbcr device created");
        if (noarr) {
            Ctx off = ctx;
            off.device = noarr;
            off.queue = VK_NULL_HANDLE;
            off.pool = VK_NULL_HANDLE;
            off.cb = VK_NULL_HANDLE;
            VkImageCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            li.imageType = VK_IMAGE_TYPE_2D;
            li.format = kFmt;
            li.extent = {8, 8, 1};
            li.mipLevels = 1;
            li.arrayLayers = 2;
            li.samples = VK_SAMPLE_COUNT_1_BIT;
            li.tiling = VK_IMAGE_TILING_LINEAR;
            li.usage = st;
            li.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            li.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage arr_img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(noarr, &li, nullptr, &arr_img) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       arr_img == VK_NULL_HANDLE,
                   "feature-off device rejects multi-layer YCbCr image");
            if (arr_img) vkDestroyImage(noarr, arr_img, nullptr);
            Image off_img;
            bool ok_off = create_ycbcr_image(
                off, kFmt, 8, 8, st, &off_img);
            if (ok_off) {
                VkSamplerYcbcrConversion off_conv = create_conversion(
                    off, kFmt,
                    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                    VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                    VK_CHROMA_LOCATION_COSITED_EVEN,
                    VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
                Image ov = off_img;
                ov.view = VK_NULL_HANDLE;
                EXPECT(!create_ycbcr_view(off, ov, kFmt, off_conv,
                                          VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                          VK_IMAGE_ASPECT_COLOR_BIT),
                       "feature-off device rejects YCbCr 2D_ARRAY view");
                if (ov.view) vkDestroyImageView(noarr, ov.view, nullptr);
                ov.view = VK_NULL_HANDLE;
                EXPECT(create_ycbcr_view(off, ov, kFmt, off_conv,
                                         VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT),
                       "feature-off device keeps YCbCr 2D view positive");
                if (ov.view) vkDestroyImageView(noarr, ov.view, nullptr);
                if (off_conv)
                    vkDestroySamplerYcbcrConversion(noarr, off_conv,
                                                    nullptr);
                destroy_image(off, &off_img);
            }
            vkDestroyDevice(noarr, nullptr);
        }
    }
    bad_image("YCbCr odd width rejected", kFmt, VK_IMAGE_TYPE_2D, 7, 8, 1,
              1, VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("420 odd height rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 7, 1, 1,
              VK_SAMPLE_COUNT_1_BIT, 0, st);
    bad_image("YCbCr mips>1 rejected", kFmt, VK_IMAGE_TYPE_2D, 8, 8, 2, 1,
              VK_SAMPLE_COUNT_1_BIT, 0, st);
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
    {
        const VkComponentMapping rgb_identity_alias = {
            VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
            VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
        Image av = img;
        av.view = VK_NULL_HANDLE;
        EXPECT(create_ycbcr_view(ctx, av, kFmt, conv, VK_IMAGE_VIEW_TYPE_2D,
                                 VK_IMAGE_ASPECT_COLOR_BIT,
                                 rgb_identity_alias),
               "YCbCr view explicit R/G/B/A identity mapping positive");
        if (av.view) vkDestroyImageView(ctx.device, av.view, nullptr);
    }
    EXPECT(create_ycbcr_view(ctx, img, kFmt, conv), "YCbCr view positive");
    {
        Image pv = img;
        pv.view = VK_NULL_HANDLE;
        EXPECT(create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM, VK_NULL_HANDLE,
                                 VK_IMAGE_VIEW_TYPE_2D,
                                 VK_IMAGE_ASPECT_PLANE_0_BIT, ident, false),
               "YCbCr plane 0 view (R8_UNORM + PLANE_0) positive");
        if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        pv.view = VK_NULL_HANDLE;
        EXPECT(!create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM, conv,
                                  VK_IMAGE_VIEW_TYPE_2D,
                                  VK_IMAGE_ASPECT_PLANE_0_BIT, ident, true),
               "YCbCr plane view with conversion info rejected");
        if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        // Compatible format-class plane views (8-bit R8_UINT/R8_SINT on
        // plane 0; 16-bit R8G8_UINT/R16_UNORM/R16_UINT/R16_SINT on plane 1).
        for (VkFormat pf : {VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT}) {
            pv.view = VK_NULL_HANDLE;
            EXPECT(create_ycbcr_view(ctx, pv, pf, VK_NULL_HANDLE,
                                     VK_IMAGE_VIEW_TYPE_2D,
                                     VK_IMAGE_ASPECT_PLANE_0_BIT, ident,
                                     false),
                   "YCbCr plane 0 compatible format-class view positive");
            if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        }
        for (VkFormat pf : {VK_FORMAT_R8G8_UINT, VK_FORMAT_R16_UNORM,
                            VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT}) {
            pv.view = VK_NULL_HANDLE;
            EXPECT(create_ycbcr_view(ctx, pv, pf, VK_NULL_HANDLE,
                                     VK_IMAGE_VIEW_TYPE_2D,
                                     VK_IMAGE_ASPECT_PLANE_1_BIT, ident,
                                     false),
                   "YCbCr plane 1 compatible format-class view positive");
            if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        }
        pv.view = VK_NULL_HANDLE;
        EXPECT(!create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM, VK_NULL_HANDLE,
                                  VK_IMAGE_VIEW_TYPE_2D,
                                  VK_IMAGE_ASPECT_PLANE_1_BIT, ident, false),
               "YCbCr plane 1 format-incompatible view rejected");
        if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
    }

    // Sampler validation.
    VkSampler smp = create_ycbcr_sampler(ctx, conv, VK_FILTER_NEAREST);
    EXPECT(smp != VK_NULL_HANDLE, "YCbCr nearest sampler positive");
    VkSampler smp_lin = create_ycbcr_sampler(ctx, conv, VK_FILTER_LINEAR);
    EXPECT(smp_lin != VK_NULL_HANDLE,
           "nearest chroma + linear sampler positive (separate filter bit)");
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

    // 3-plane 4:2:0 layout/memory/copy/layout validation.  Separate planes:
    // plane 0 (G) at 0, plane 1 (B) at align64(64)=64 (4x4=16 bytes), plane 2
    // (R) at align64(64+16)=128.
    {
        const VkFormat k3 = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
        Image img3;
        bool c3 = create_ycbcr_image(
            ctx, k3, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &img3);
        VkMemoryRequirements req{};
        if (c3) vkGetImageMemoryRequirements(ctx.device, img3.image, &req);
        EXPECT(c3 && req.size == 144 && req.alignment == 64,
               "3-plane 420 memory size/alignment");
        if (c3) {
            VkSubresourceLayout l0{}, l1{}, l2{};
            VkImageSubresource sr{};
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
            vkGetImageSubresourceLayout(ctx.device, img3.image, &sr, &l0);
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
            vkGetImageSubresourceLayout(ctx.device, img3.image, &sr, &l1);
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_2_BIT;
            vkGetImageSubresourceLayout(ctx.device, img3.image, &sr, &l2);
            EXPECT(l0.offset == 0 && l0.rowPitch == 8 && l0.size == 64 &&
                       l1.offset == 64 && l1.rowPitch == 4 &&
                       l1.size == 16 && l2.offset == 128 &&
                       l2.rowPitch == 4 && l2.size == 16,
                   "3-plane 420 subresource layouts");
            std::vector<uint8_t> y(64), cb(16), cr(16);
            for (size_t i = 0; i < y.size(); ++i) y[i] = uint8_t(17 + i * 3);
            for (size_t i = 0; i < cb.size(); ++i) {
                cb[i] = uint8_t(31 + i * 5);
                cr[i] = uint8_t(211 - i * 7);
            }
            bool coy = upload_plane(ctx, img3, k3, 0, 8, 8, y) &&
                       upload_plane(ctx, img3, k3, 1, 8, 8, cb) &&
                       upload_plane(ctx, img3, k3, 2, 8, 8, cr);
            std::vector<uint8_t> gy, gcb, gcr;
            coy = coy && download_plane(ctx, img3, k3, 0, 8, 8, &gy) &&
                  download_plane(ctx, img3, k3, 1, 8, 8, &gcb) &&
                  download_plane(ctx, img3, k3, 2, 8, 8, &gcr);
            EXPECT(coy && gy == y && gcb == cb && gcr == cr,
                   "3-plane 420 plane upload/download byte-exact");
            coy = upload_plane(ctx, img3, k3, 0, 8, 8, y, true) &&
                  upload_plane(ctx, img3, k3, 1, 8, 8, cb, true) &&
                  upload_plane(ctx, img3, k3, 2, 8, 8, cr, true);
            gy.clear(); gcb.clear(); gcr.clear();
            coy = coy && download_plane(ctx, img3, k3, 0, 8, 8, &gy, true) &&
                  download_plane(ctx, img3, k3, 1, 8, 8, &gcb, true) &&
                  download_plane(ctx, img3, k3, 2, 8, 8, &gcr, true);
            EXPECT(coy && gy == y && gcb == cb && gcr == cr,
                   "3-plane 420 copy2 plane upload/download byte-exact");

            // YCbCr plane views for all three R8 planes.
            VkSamplerYcbcrConversion conv3 = create_conversion(
                ctx, k3, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
                VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                VK_CHROMA_LOCATION_COSITED_EVEN,
                VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST);
            EXPECT(conv3 != VK_NULL_HANDLE, "3-plane conversion positive");
            if (conv3) {
                Image pv{};
                pv.image = img3.image;
                for (uint32_t plane = 0; plane < 3; ++plane) {
                    const VkImageAspectFlagBits aspect =
                        plane == 0   ? VK_IMAGE_ASPECT_PLANE_0_BIT
                        : plane == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                                     : VK_IMAGE_ASPECT_PLANE_2_BIT;
                    EXPECT(create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM,
                                             VK_NULL_HANDLE,
                                             VK_IMAGE_VIEW_TYPE_2D, aspect,
                                             ident, false),
                           "3-plane R8 plane view positive");
                    if (pv.view) {
                        vkDestroyImageView(ctx.device, pv.view, nullptr);
                        pv.view = VK_NULL_HANDLE;
                    }
                }
                vkDestroySamplerYcbcrConversion(ctx.device, conv3, nullptr);
            }
        }
        destroy_image(ctx, &img3);
    }

    // 2-plane 4:4:4 layout/memory/copy/plane-view validation: luma 64 bytes,
    // full-size interleaved Cb,Cr plane 128 bytes (row pitch 2*width).
    {
        const VkFormat k2444 = VK_FORMAT_G8_B8R8_2PLANE_444_UNORM;
        Image img444;
        bool c4 = create_ycbcr_image(
            ctx, k2444, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &img444);
        VkMemoryRequirements req{};
        if (c4)
            vkGetImageMemoryRequirements(ctx.device, img444.image, &req);
        EXPECT(c4 && req.size == 192 && req.alignment == 64,
               "2-plane 444 memory size/alignment");
        if (c4) {
            VkSubresourceLayout l0{}, l1{};
            VkImageSubresource sr{};
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
            vkGetImageSubresourceLayout(ctx.device, img444.image, &sr, &l0);
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
            vkGetImageSubresourceLayout(ctx.device, img444.image, &sr, &l1);
            EXPECT(l0.offset == 0 && l0.rowPitch == 8 && l0.size == 64 &&
                       l1.offset == 64 && l1.rowPitch == 16 &&
                       l1.size == 128,
                   "2-plane 444 subresource layouts");
            std::vector<uint8_t> y(64), c(128);
            for (size_t i = 0; i < y.size(); ++i) y[i] = uint8_t(9 + i * 3);
            for (size_t i = 0; i < c.size(); ++i)
                c[i] = uint8_t((i * 29 + 5) & 0xFF);
            bool cok = upload_plane(ctx, img444, k2444, 0, 8, 8, y) &&
                       upload_plane(ctx, img444, k2444, 1, 8, 8, c);
            std::vector<uint8_t> gy, gc;
            cok = cok && download_plane(ctx, img444, k2444, 0, 8, 8, &gy) &&
                  download_plane(ctx, img444, k2444, 1, 8, 8, &gc);
            EXPECT(cok && gy == y && gc == c,
                   "2-plane 444 plane upload/download byte-exact");
            cok = upload_plane(ctx, img444, k2444, 0, 8, 8, y, true) &&
                  upload_plane(ctx, img444, k2444, 1, 8, 8, c, true);
            gy.clear();
            gc.clear();
            cok = cok &&
                  download_plane(ctx, img444, k2444, 0, 8, 8, &gy, true) &&
                  download_plane(ctx, img444, k2444, 1, 8, 8, &gc, true);
            EXPECT(cok && gy == y && gc == c,
                   "2-plane 444 copy2 plane upload/download byte-exact");
            Image pv{};
            pv.image = img444.image;
            EXPECT(create_ycbcr_view(ctx, pv, VK_FORMAT_R8G8_UNORM,
                                     VK_NULL_HANDLE, VK_IMAGE_VIEW_TYPE_2D,
                                     VK_IMAGE_ASPECT_PLANE_1_BIT, ident,
                                     false),
                   "2-plane 444 R8G8_UNORM plane 1 view positive");
            if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
            pv.view = VK_NULL_HANDLE;
            EXPECT(create_ycbcr_view(ctx, pv, VK_FORMAT_R16_UNORM,
                                     VK_NULL_HANDLE, VK_IMAGE_VIEW_TYPE_2D,
                                     VK_IMAGE_ASPECT_PLANE_1_BIT, ident,
                                     false),
                   "2-plane 444 R16_UNORM compatible plane 1 view positive");
            if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        }
        destroy_image(ctx, &img444);
    }

    // Image-to-image copy between 2-plane YCbCr chroma plane 1 and
    // compatible single-plane formats R8G8_UNORM / R16_UNORM.
    for (VkFormat compat : {VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16_UNORM}) {
        Image s{};
        Image d{};
        bool cok = create_ycbcr_image(
            ctx, compat, 8, 8,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &s);
        cok = cok && create_ycbcr_image(
            ctx, kFmt, 8, 8,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            &d);
        const uint32_t sbpp = 2u;  // R8G8_UNORM / R16_UNORM are 2 B/texel
        std::vector<uint8_t> src_data(8 * 8 * sbpp);
        for (size_t i = 0; i < src_data.size(); ++i)
            src_data[i] = uint8_t((i * 37 + 11) & 0xFF);
        void* mapped = nullptr;
        if (cok && vkMapMemory(ctx.device, s.memory, 0, VK_WHOLE_SIZE, 0,
                               &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, src_data.data(), src_data.size());
            vkUnmapMemory(ctx.device, s.memory);
        } else {
            cok = false;
        }
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cok = cok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
        VkImageCopy cp{};
        cp.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        cp.srcSubresource.layerCount = 1;
        cp.dstSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        cp.dstSubresource.layerCount = 1;
        cp.srcOffset = {1, 1, 0};
        cp.dstOffset = {0, 0, 0};
        cp.extent = {4, 4, 1};
        vkCmdCopyImage(ctx.cb, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        cok = cok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
              submit_cb(ctx);
        std::vector<uint8_t> got;
        cok = cok && download_plane(ctx, d, kFmt, 1, 8, 8, &got);
        std::vector<uint8_t> want(4 * 4 * 2, 0);
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 4; ++x)
                for (uint32_t k = 0; k < 2; ++k)
                    want[(y * 4 + x) * 2 + k] =
                        src_data[((y + 1) * 8 + (x + 1)) * 2 + k];
        EXPECT(cok && got == want,
               compat == VK_FORMAT_R8G8_UNORM
                   ? "R8G8_UNORM <-> 2-plane YCbCr plane 1 copy byte-exact"
                   : "R16_UNORM <-> 2-plane YCbCr plane 1 copy byte-exact");
        destroy_image(ctx, &s);
        destroy_image(ctx, &d);
    }

    // High-bit (10/12/16-bit) multi-planar image/layout/copy/plane-view
    // validation across all fifteen core Vulkan 1.1 formats.
    {
        const std::vector<VkFormat> kHighBit = {
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16,
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16,
            VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16,
            VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G16_B16R16_2PLANE_420_UNORM,
            VK_FORMAT_G16_B16R16_2PLANE_422_UNORM,
            VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
            VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM,
            VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM,
            VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM,
        };
        for (VkFormat hf : kHighBit) {
            const uint32_t w = 8, h = 8;
            const uint32_t nplanes = fmt_is_3plane(hf) ? 3u : 2u;
            Image himg;
            bool cok = create_ycbcr_image(
                ctx, hf, w, h,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &himg);
            VkMemoryRequirements req{};
            if (cok) vkGetImageMemoryRequirements(ctx.device, himg.image, &req);
            EXPECT(cok && req.size == total_bytes(hf, w, h) &&
                       req.alignment == 64,
                   "high-bit YCbCr memory size/alignment");
            VkSubresourceLayout layouts[3]{};
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                VkImageSubresource sr{};
                sr.aspectMask = p == 0   ? VK_IMAGE_ASPECT_PLANE_0_BIT
                                : p == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                                         : VK_IMAGE_ASPECT_PLANE_2_BIT;
                vkGetImageSubresourceLayout(ctx.device, himg.image, &sr,
                                            &layouts[p]);
                EXPECT(layouts[p].offset == plane_offset(hf, w, h, p) &&
                           layouts[p].rowPitch ==
                               plane_row_pitch(hf, p, w) &&
                           layouts[p].size == plane_bytes(hf, w, h, p),
                       "high-bit YCbCr subresource layout");
            }
            std::vector<std::vector<uint8_t>> pdata(nplanes);
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                pdata[p].resize(size_t(plane_bytes(hf, w, h, p)));
                for (size_t i = 0; i < pdata[p].size(); ++i)
                    pdata[p][i] = uint8_t((p * 97u + i * 29u + 13u) & 0xFFu);
                cok = upload_plane(ctx, himg, hf, p, w, h, pdata[p]);
            }
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                std::vector<uint8_t> got;
                cok = download_plane(ctx, himg, hf, p, w, h, &got) &&
                      got == pdata[p];
            }
            EXPECT(cok, "high-bit YCbCr plane upload/download byte-exact");
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                cok = upload_plane(ctx, himg, hf, p, w, h, pdata[p], true);
                std::vector<uint8_t> got;
                cok = cok &&
                      download_plane(ctx, himg, hf, p, w, h, &got, true) &&
                      got == pdata[p];
            }
            EXPECT(cok, "high-bit YCbCr copy2 plane upload/download byte-exact");
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                Image pv{};
                pv.image = himg.image;
                const VkImageAspectFlagBits aspect =
                    p == 0   ? VK_IMAGE_ASPECT_PLANE_0_BIT
                    : p == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                             : VK_IMAGE_ASPECT_PLANE_2_BIT;
                const VkFormat pf = plane_compat_format(hf, p);
                EXPECT(create_ycbcr_view(ctx, pv, pf, VK_NULL_HANDLE,
                                         VK_IMAGE_VIEW_TYPE_2D, aspect, ident,
                                         false),
                       "high-bit YCbCr compatible plane view positive");
                if (pv.view) {
                    vkDestroyImageView(ctx.device, pv.view, nullptr);
                    pv.view = VK_NULL_HANDLE;
                }
                EXPECT(!create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM,
                                          VK_NULL_HANDLE,
                                          VK_IMAGE_VIEW_TYPE_2D, aspect, ident,
                                          false),
                       "high-bit YCbCr incompatible plane view rejected");
                if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
            }
            if (cok && !fmt_is_3plane(hf)) {
                // PLANE_2 aspect on a 2-plane format must reject.
                Image pv{};
                pv.image = himg.image;
                EXPECT(!create_ycbcr_view(
                           ctx, pv, plane_compat_format(hf, 0), VK_NULL_HANDLE,
                           VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_PLANE_2_BIT,
                           ident, false),
                       "high-bit 2-plane PLANE_2 view rejected");
                if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
            }
            destroy_image(ctx, &himg);
        }
        // High-bit image-to-image per-plane copy (copy and copy2) including
        // copy2 on a 3-plane 16-bit image.
        for (VkFormat hf : {VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                            VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM}) {
            const uint32_t w = 8, h = 8;
            const uint32_t nplanes = fmt_is_3plane(hf) ? 3u : 2u;
            Image src{}, dst{};
            bool cok = create_ycbcr_image(
                ctx, hf, w, h,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &src);
            cok = cok && create_ycbcr_image(
                ctx, hf, w, h,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &dst);
            std::vector<std::vector<uint8_t>> data(nplanes);
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                data[p].resize(size_t(plane_bytes(hf, w, h, p)));
                for (size_t i = 0; i < data[p].size(); ++i)
                    data[p][i] = uint8_t((p * 53u + i * 17u + 7u) & 0xFFu);
                cok = upload_plane(ctx, src, hf, p, w, h, data[p]);
            }
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VkImageCopy regions[3]{};
            for (uint32_t p = 0; p < nplanes; ++p) {
                const VkImageAspectFlagBits aspect =
                    p == 0   ? VK_IMAGE_ASPECT_PLANE_0_BIT
                    : p == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                             : VK_IMAGE_ASPECT_PLANE_2_BIT;
                regions[p].srcSubresource.aspectMask = aspect;
                regions[p].dstSubresource.aspectMask = aspect;
                regions[p].srcSubresource.layerCount = 1;
                regions[p].dstSubresource.layerCount = 1;
                regions[p].extent = {plane_w(hf, p, w), plane_h(hf, p, h), 1};
            }
            cok = cok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            vkCmdCopyImage(ctx.cb, src.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nplanes,
                           regions);
            cok = cok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                  submit_cb(ctx);
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                std::vector<uint8_t> got;
                cok = download_plane(ctx, dst, hf, p, w, h, &got) &&
                      got == data[p];
            }
            EXPECT(cok, "high-bit YCbCr image-to-image copy per plane");
            // copy2
            VkImageCopy2 r2[3]{};
            for (uint32_t p = 0; p < nplanes; ++p) {
                r2[p].sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
                r2[p].srcSubresource = regions[p].srcSubresource;
                r2[p].dstSubresource = regions[p].dstSubresource;
                r2[p].extent = regions[p].extent;
            }
            VkCopyImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ci.srcImage = src.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ci.dstImage = dst.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ci.regionCount = nplanes;
            ci.pRegions = r2;
            cok = cok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            vkCmdCopyImage2(ctx.cb, &ci);
            cok = cok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                  submit_cb(ctx);
            for (uint32_t p = 0; p < nplanes && cok; ++p) {
                std::vector<uint8_t> got;
                cok = download_plane(ctx, dst, hf, p, w, h, &got) &&
                      got == data[p];
            }
            EXPECT(cok, "high-bit YCbCr image-to-image copy2 per plane");
            destroy_image(ctx, &src);
            destroy_image(ctx, &dst);
        }
        // Compatible single-plane <-> high-bit 2-plane chroma plane 1 copy
        // (including 4-byte plane class R10X6G10X6/R16G16).
        for (VkFormat compat :
             {VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
              VK_FORMAT_R12X4G12X4_UNORM_2PACK16,
              VK_FORMAT_R16G16_UNORM}) {
            const VkFormat hf =
                compat == VK_FORMAT_R10X6G10X6_UNORM_2PACK16
                    ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
                    : (compat == VK_FORMAT_R12X4G12X4_UNORM_2PACK16
                           ? VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16
                           : VK_FORMAT_G16_B16R16_2PLANE_420_UNORM);
            Image s{}, d{};
            const uint32_t w = 8, h = 8;
            bool cok = create_ycbcr_image(
                ctx, compat, 4, 4,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &s);
            cok = cok && create_ycbcr_image(
                ctx, hf, w, h,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &d);
            std::vector<uint8_t> sd(4 * 4 * 4);
            for (size_t i = 0; i < sd.size(); ++i)
                sd[i] = uint8_t((i * 37 + 11) & 0xFF);
            void* mapped = nullptr;
            if (cok && vkMapMemory(ctx.device, s.memory, 0, VK_WHOLE_SIZE, 0,
                                   &mapped) == VK_SUCCESS) {
                std::memcpy(mapped, sd.data(), sd.size());
                vkUnmapMemory(ctx.device, s.memory);
            } else {
                cok = false;
            }
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cok = cok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            VkImageCopy cp{};
            cp.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            cp.srcSubresource.layerCount = 1;
            cp.dstSubresource.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
            cp.dstSubresource.layerCount = 1;
            cp.srcOffset = {1, 1, 0};
            cp.extent = {2, 2, 1};
            vkCmdCopyImage(ctx.cb, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &cp);
            cok = cok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                  submit_cb(ctx);
            std::vector<uint8_t> got;
            cok = cok && download_plane(ctx, d, hf, 1, w, h, &got);
            std::vector<uint8_t> want(
                size_t(plane_bytes(hf, w, h, 1)), 0);
            for (uint32_t y = 0; y < 2; ++y)
                for (uint32_t x = 0; x < 2; ++x)
                    for (uint32_t k = 0; k < 4; ++k)
                        want[(y * 4 + x) * 4 + k] =
                            sd[((y + 1) * 4 + (x + 1)) * 4 + k];
            EXPECT(cok && got == want,
                   "high-bit compatible 4-byte plane 1 copy byte-exact");
            destroy_image(ctx, &s);
            destroy_image(ctx, &d);
        }
        // Negative high-bit image/copy rules.
        {
            const VkFormat h420 =
                VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
            const VkFormat h444 =
                VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = h420;
            ii.extent = {7, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage im = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &im) != VK_SUCCESS &&
                       im == VK_NULL_HANDLE,
                   "high-bit 420 odd width rejected");
            // 4:4:4 allows odd extents (3-plane and 2-plane optional).
            ii.format = h444;
            ii.extent = {7, 5, 1};
            im = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &im) == VK_SUCCESS &&
                       im != VK_NULL_HANDLE,
                   "high-bit 3-plane 444 odd extent allowed");
            if (im) vkDestroyImage(ctx.device, im, nullptr);
            for (VkFormat opt :
                 {VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
                  VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
                  VK_FORMAT_G16_B16R16_2PLANE_444_UNORM}) {
                ii.format = opt;
                ii.extent = {7, 5, 1};
                im = VK_NULL_HANDLE;
                EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &im) ==
                               VK_SUCCESS &&
                           im != VK_NULL_HANDLE,
                       "high-bit 2-plane 444 odd extent allowed");
                if (im) vkDestroyImage(ctx.device, im, nullptr);
            }
            // Misaligned bufferOffset for a high-bit 2-plane chroma plane
            // (block size 4) must reject loudly without modifying the image.
            Image hb;
            bool cok = create_ycbcr_image(
                ctx, h420, 8, 8,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &hb);
            std::vector<uint8_t> p0(size_t(plane_bytes(h420, 8, 8, 0)), 0x11);
            std::vector<uint8_t> p1(size_t(plane_bytes(h420, 8, 8, 1)), 0x22);
            cok = cok && upload_plane(ctx, hb, h420, 0, 8, 8, p0) &&
                  upload_plane(ctx, hb, h420, 1, 8, 8, p1);
            if (cok) {
                std::vector<uint8_t> bad(p1.size() + 8, 0xA5);
                VkDeviceMemory sm = VK_NULL_HANDLE;
                VkBuffer sb = make_buffer(ctx, bad.size(),
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
                void* mp = nullptr;
                if (sb && vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                      &mp) == VK_SUCCESS) {
                    std::memcpy(mp, bad.data(), bad.size());
                    vkUnmapMemory(ctx.device, sm);
                }
                if (sb) {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    vkBeginCommandBuffer(ctx.cb, &bi);
                    VkBufferImageCopy r{};
                    r.bufferOffset = 2;  // not 4-byte aligned for plane 1
                    r.imageSubresource.aspectMask =
                        VK_IMAGE_ASPECT_PLANE_1_BIT;
                    r.imageSubresource.layerCount = 1;
                    r.imageExtent = {4, 4, 1};
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, hb.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                    vkEndCommandBuffer(ctx.cb);
                    submit_cb(ctx);
                }
                destroy_buffer(ctx, sb, sm);
                std::vector<uint8_t> g0, g1;
                cok = cok && download_plane(ctx, hb, h420, 0, 8, 8, &g0) &&
                      download_plane(ctx, hb, h420, 1, 8, 8, &g1) &&
                      g0 == p0 && g1 == p1;
            }
            EXPECT(cok, "high-bit misaligned copy rejects without modifying");
            destroy_image(ctx, &hb);
        }
    }

    // Single-plane packed 4:2:2 YCbCr formats.
    {
        const VkFormat kPacked[] = {
            VK_FORMAT_G8B8G8R8_422_UNORM,
            VK_FORMAT_B8G8R8G8_422_UNORM,
            VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16,
            VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16,
            VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16,
            VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16,
            VK_FORMAT_G16B16G16R16_422_UNORM,
            VK_FORMAT_B16G16R16G16_422_UNORM,
        };
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        for (VkFormat pf : kPacked) {
            const uint32_t bits = fmt_bits(pf);
            const uint32_t bps = fmt_bps(pf);
            const uint32_t block_bytes = 4u * bps;
            const uint32_t w = 8, h = 8;
            const uint32_t pitch = (w / 2u) * block_bytes;
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(ctx.phys, pf, &fp);
            EXPECT(fp.linearTilingFeatures == need &&
                       fp.optimalTilingFeatures == need &&
                       fp.bufferFeatures == 0,
                   "packed 422 format properties exact feature set");
            EXPECT((fp.linearTilingFeatures &
                    (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                     VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                     VK_FORMAT_FEATURE_DISJOINT_BIT |
                     VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                     VK_FORMAT_FEATURE_BLIT_DST_BIT)) == 0,
                   "packed 422 reports no attachment/storage/disjoint/blit");
            VkPhysicalDeviceImageFormatInfo2 ifi{};
            ifi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
            ifi.format = pf;
            ifi.type = VK_IMAGE_TYPE_2D;
            ifi.tiling = VK_IMAGE_TILING_LINEAR;
            ifi.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            VkSamplerYcbcrConversionImageFormatProperties yifp{};
            yifp.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES;
            VkImageFormatProperties2 ifp{};
            ifp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
            ifp.pNext = &yifp;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_SUCCESS &&
                       ifp.imageFormatProperties.maxExtent.width == 4096 &&
                       ifp.imageFormatProperties.maxExtent.height == 4096 &&
                       ifp.imageFormatProperties.maxMipLevels == 1 &&
                       ifp.imageFormatProperties.maxArrayLayers == 256 &&
                       ifp.imageFormatProperties.sampleCounts ==
                           VK_SAMPLE_COUNT_1_BIT &&
                       yifp.combinedImageSamplerDescriptorCount == 1,
                   "packed 422 image format properties2/count");
            ifi.type = VK_IMAGE_TYPE_1D;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 1D query rejected");
            ifi.type = VK_IMAGE_TYPE_3D;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 3D query rejected");
            ifi.type = VK_IMAGE_TYPE_2D;
            ifi.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 cube query rejected");
            ifi.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                        VK_IMAGE_CREATE_ALIAS_BIT;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_SUCCESS,
                   "packed 422 mutable/alias query accepted");
            ifi.flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 extended usage query rejected");
            ifi.flags = 0;
            ifi.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 storage query rejected");
            ifi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            EXPECT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                             &ifp) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "packed 422 attachment query rejected");

            bad_image("packed 422 odd width rejected", pf,
                      VK_IMAGE_TYPE_2D, 7, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                      st);
            bad_image("packed 422 mips>1 rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 2, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                      st);
            bad_image("packed 422 arrayLayers 257 rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 257, VK_SAMPLE_COUNT_1_BIT,
                      0, st);
            bad_image("packed 422 MSAA rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1,
                      VK_SAMPLE_COUNT_4_BIT, 0, st);
            bad_image("packed 422 cube rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                      VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, st);
            bad_image("packed 422 3D rejected", pf, VK_IMAGE_TYPE_3D, 8, 8,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, 0, st);
            bad_image("packed 422 1D rejected", pf, VK_IMAGE_TYPE_1D, 8, 1,
                      1, 1, VK_SAMPLE_COUNT_1_BIT, 0, st);
            bad_image("packed 422 disjoint rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                      VK_IMAGE_CREATE_DISJOINT_BIT, st);
            bad_image("packed 422 extended usage rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                      VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, st);
            bad_image("packed 422 storage rejected", pf, VK_IMAGE_TYPE_2D, 8,
                      8, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                      VK_IMAGE_USAGE_STORAGE_BIT);
            bad_image("packed 422 attachment rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            bad_image("packed 422 input attachment rejected", pf,
                      VK_IMAGE_TYPE_2D, 8, 8, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
            {
                Image oh;
                const bool ohok = create_ycbcr_image(
                    ctx, pf, 8, 5,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &oh);
                EXPECT(ohok, "packed 422 odd height allowed (no y subsampling)");
                if (ohok) destroy_image(ctx, &oh);
            }

            Image pimg;
            bool cok = create_ycbcr_image(
                ctx, pf, w, h,
                VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &pimg);
            VkMemoryRequirements preq{};
            if (cok) vkGetImageMemoryRequirements(ctx.device, pimg.image, &preq);
            EXPECT(cok && preq.size == uint64_t(pitch) * h &&
                       preq.alignment == 64,
                   "packed 422 memory size/alignment");
            VkImageSubresource sr{};
            sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            VkSubresourceLayout play{};
            if (cok)
                vkGetImageSubresourceLayout(ctx.device, pimg.image, &sr,
                                            &play);
            EXPECT(cok && play.offset == 0 && play.rowPitch == pitch &&
                       play.size == uint64_t(pitch) * h &&
                       play.arrayPitch == uint64_t(pitch) * h &&
                       play.depthPitch == uint64_t(pitch) * h,
                   "packed 422 COLOR subresource layout");
            VkSubresourceLayout plane_lay{};
            sr.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
            if (cok)
                vkGetImageSubresourceLayout(ctx.device, pimg.image, &sr,
                                            &plane_lay);
            EXPECT(cok && plane_lay.size == 0,
                   "packed 422 PLANE_0 layout rejected");
            std::vector<uint8_t> raw(size_t(pitch) * h);
            for (size_t i = 0; i < raw.size(); ++i)
                raw[i] = uint8_t((i * 37u + 11u + bits) & 0xFFu);
            if (cok) {
                cok = upload_plane(ctx, pimg, pf, 0, w, h, raw);
                std::vector<uint8_t> got;
                cok = cok &&
                      download_plane(ctx, pimg, pf, 0, w, h, &got) &&
                      got == raw;
                EXPECT(cok, "packed 422 upload/download byte-exact");
            }
            if (cok) {
                cok = upload_plane(ctx, pimg, pf, 0, w, h, raw, true);
                std::vector<uint8_t> got;
                cok = cok &&
                      download_plane(ctx, pimg, pf, 0, w, h, &got, true) &&
                      got == raw;
                EXPECT(cok, "packed 422 copy2 upload/download byte-exact");
            }
            // Partial buffer<->image copy: block-aligned offset and extents.
            if (cok) {
                const uint32_t ox = 2, oy = 1, ew = 4, eh = 2;
                std::vector<uint8_t> srcbuf(size_t(ew / 2u) * block_bytes * eh);
                for (size_t i = 0; i < srcbuf.size(); ++i)
                    srcbuf[i] = uint8_t((i * 53u + 7u) & 0xFFu);
                VkDeviceMemory sm = VK_NULL_HANDLE, dm = VK_NULL_HANDLE;
                VkBuffer sb = make_buffer(ctx, srcbuf.size(),
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          &sm);
                const size_t full_bytes = size_t(pitch) * h;
                VkBuffer db = make_buffer(ctx, full_bytes,
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          &dm);
                bool pok = sb && db;
                if (pok) {
                    void* map = nullptr;
                    if (vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                    &map) == VK_SUCCESS) {
                        std::memcpy(map, srcbuf.data(), srcbuf.size());
                        vkUnmapMemory(ctx.device, sm);
                    } else pok = false;
                }
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VkBufferImageCopy r{};
                r.bufferOffset = 0;
                r.bufferRowLength = ew;
                r.bufferImageHeight = eh;
                r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                r.imageSubresource.layerCount = 1;
                r.imageOffset = {int32_t(ox), int32_t(oy), 0};
                r.imageExtent = {ew, eh, 1};
                pok = pok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
                vkCmdCopyBufferToImage(ctx.cb, sb, pimg.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
                pok = pok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                      submit_cb(ctx);
                VkBufferImageCopy r2 = r;
                r2.imageExtent = {8, 8, 1};
                r2.imageOffset = {0, 0, 0};
                r2.bufferRowLength = w;
                r2.bufferImageHeight = h;
                pok = pok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
                vkCmdCopyImageToBuffer(ctx.cb, pimg.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       db, 1, &r2);
                pok = pok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                      submit_cb(ctx);
                std::vector<uint8_t> got(size_t(pitch) * h, 0);
                void* map = nullptr;
                if (pok && vkMapMemory(ctx.device, dm, 0, VK_WHOLE_SIZE, 0,
                                       &map) == VK_SUCCESS) {
                    std::memcpy(got.data(), map, got.size());
                    vkUnmapMemory(ctx.device, dm);
                } else pok = false;
                std::vector<uint8_t> want = raw;
                const uint32_t row_bytes = (ew / 2u) * block_bytes;
                for (uint32_t y = 0; y < eh; ++y)
                    std::memcpy(want.data() + (oy + y) * pitch + ox / 2u * block_bytes,
                                srcbuf.data() + y * row_bytes, row_bytes);
                EXPECT(pok && got == want,
                       "packed 422 partial buffer/image block copy exact");
                destroy_buffer(ctx, sb, sm);
                destroy_buffer(ctx, db, dm);
            }
            // Loud copy negatives: reject without modifying the image.
            if (cok) {
                std::vector<uint8_t> before, after;
                cok = download_plane(ctx, pimg, pf, 0, w, h, &before);
                VkDeviceMemory sm = VK_NULL_HANDLE;
                VkBuffer sb = make_buffer(ctx, 64,
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          &sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bool nok = sb != VK_NULL_HANDLE;
                if (nok)
                    nok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
                if (nok) {
                    VkBufferImageCopy r{};
                    r.bufferRowLength = w;
                    r.bufferImageHeight = h;
                    r.imageSubresource.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    r.imageSubresource.layerCount = 1;
                    r.imageExtent = {8, 8, 1};
                    VkBufferImageCopy badr = r;
                    badr.imageOffset = {1, 0, 0};
                    badr.imageExtent = {4, 1, 1};
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, pimg.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &badr);
                    badr = r;
                    badr.imageOffset = {0, 0, 0};
                    badr.imageExtent = {3, 1, 1};
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, pimg.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &badr);
                    badr = r;
                    badr.bufferOffset = 1;
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, pimg.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &badr);
                    badr = r;
                    badr.bufferRowLength = 7;
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, pimg.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &badr);
                    badr = r;
                    badr.imageSubresource.aspectMask =
                        VK_IMAGE_ASPECT_PLANE_0_BIT;
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, pimg.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &badr);
                    nok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                          submit_cb(ctx);
                }
                if (cok && nok)
                    cok = download_plane(ctx, pimg, pf, 0, w, h, &after) &&
                          before == after;
                else
                    cok = false;
                EXPECT(cok, "packed 422 malformed copies reject without write");
                destroy_buffer(ctx, sb, sm);
            }
            // Restore the original packed bytes before the image-to-image copy
            // check (the partial copy above modified the upper-left region).
            if (cok) cok = upload_plane(ctx, pimg, pf, 0, w, h, raw);
            // Image-to-image block copy (same format) plus view conversion rules.
            if (cok) {
                Image dimg;
                bool iok = create_ycbcr_image(
                    ctx, pf, w, h,
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT, &dimg);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                iok = iok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
                VkImageCopy cp{};
                cp.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                cp.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                cp.srcSubresource.layerCount = 1;
                cp.dstSubresource.layerCount = 1;
                cp.extent = {w, h, 1};
                vkCmdCopyImage(ctx.cb, pimg.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dimg.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
                iok = iok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS &&
                      submit_cb(ctx);
                std::vector<uint8_t> got;
                iok = iok &&
                      download_plane(ctx, dimg, pf, 0, w, h, &got) &&
                      got == raw;
                EXPECT(iok, "packed 422 image-to-image copy byte-exact");
                destroy_image(ctx, &dimg);
            }
            VkSamplerYcbcrConversion pconv = create_conversion(
                ctx, pf, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                VK_CHROMA_LOCATION_MIDPOINT,
                VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR);
            EXPECT(pconv != VK_NULL_HANDLE, "packed 422 conversion created");
            if (pconv) {
                Image pv = pimg;
                pv.view = VK_NULL_HANDLE;
                EXPECT(!create_ycbcr_view(ctx, pv, pf, pconv,
                                          VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_COLOR_BIT, ident,
                                          false),
                       "packed 422 sampled view without conversion rejected");
                pv.view = VK_NULL_HANDLE;
                EXPECT(create_ycbcr_view(ctx, pv, pf, pconv),
                       "packed 422 view positive");
                if (pv.view)
                    vkDestroyImageView(ctx.device, pv.view, nullptr);
                pv.view = VK_NULL_HANDLE;
                EXPECT(create_ycbcr_view(ctx, pv, pf, pconv,
                                         VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                         VK_IMAGE_ASPECT_COLOR_BIT, ident,
                                         true),
                       "packed 422 2D_ARRAY view positive with "
                       "ycbcrImageArrays");
                if (pv.view)
                    vkDestroyImageView(ctx.device, pv.view, nullptr);
                pv.view = VK_NULL_HANDLE;
                EXPECT(!create_ycbcr_view(ctx, pv, pf, pconv,
                                          VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_PLANE_0_BIT, ident,
                                          true),
                       "packed 422 plane aspect view rejected");
                if (pv.view)
                    vkDestroyImageView(ctx.device, pv.view, nullptr);
                VkComponentMapping bad_view = ident;
                bad_view.r = VK_COMPONENT_SWIZZLE_B;
                pv.view = VK_NULL_HANDLE;
                EXPECT(!create_ycbcr_view(ctx, pv, pf, pconv,
                                          VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_COLOR_BIT,
                                          bad_view, true),
                       "packed 422 non-identity view components rejected");
                if (pv.view)
                    vkDestroyImageView(ctx.device, pv.view, nullptr);
                VkSampler psmp = create_ycbcr_sampler(ctx, pconv,
                                                      VK_FILTER_LINEAR);
                EXPECT(psmp != VK_NULL_HANDLE,
                       "packed 422 linear sampler created");
                if (psmp) vkDestroySampler(ctx.device, psmp, nullptr);
                bad_sampler("packed 422 repeat address rejected", pconv,
                            VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_FALSE,
                            VK_FALSE,
                            VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
                bad_sampler("packed 422 border address rejected", pconv,
                            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_FALSE,
                            VK_FALSE,
                            VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
                VkSamplerYcbcrConversion badconv = create_conversion(
                    ctx, pf, VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
                    VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
                    VK_CHROMA_LOCATION_MIDPOINT,
                    VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR, bad_view);
                EXPECT(badconv == VK_NULL_HANDLE,
                       "packed 422 invalid view-style conversion rejected");
                if (badconv)
                    vkDestroySamplerYcbcrConversion(ctx.device, badconv,
                                                    nullptr);
                vkDestroySamplerYcbcrConversion(ctx.device, pconv, nullptr);
            }
            destroy_image(ctx, &pimg);
        }
    }

    // Descriptor layout immutable combined-image-sampler (used by plane/whole
    // view sampling and CTS sampler arrays).
    {
        VkDescriptorSetLayoutBinding bind{};
        bind.binding = 0;
        bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bind.descriptorCount = 1;
        bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bind.pImmutableSamplers = &smp;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &bind;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &layout) ==
                   VK_SUCCESS &&
                   layout != VK_NULL_HANDLE,
               "YCbCr immutable sampler layout positive");
        if (layout) {
            // pImmutableSamplers is ignored for non-sampler descriptor
            // types per VkDescriptorSetLayoutBinding.
            VkDescriptorSetLayoutBinding badbind = bind;
            badbind.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            VkDescriptorSetLayout badlayout = VK_NULL_HANDLE;
            VkDescriptorSetLayoutCreateInfo bli = li;
            bli.pBindings = &badbind;
            EXPECT(vkCreateDescriptorSetLayout(ctx.device, &bli, nullptr,
                                               &badlayout) == VK_SUCCESS &&
                       badlayout != VK_NULL_HANDLE,
                   "immutable samplers ignored on uniform buffer binding");
            if (badlayout)
                vkDestroyDescriptorSetLayout(ctx.device, badlayout, nullptr);
            // A SAMPLER binding cannot carry a YCbCr-conversion sampler:
            // immutable samplers reject the layout loudly (VUID 12215).
            VkDescriptorSetLayoutBinding sbad = bind;
            sbad.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            sbad.pImmutableSamplers = &smp;
            VkDescriptorSetLayout sbadlayout = VK_NULL_HANDLE;
            VkDescriptorSetLayoutCreateInfo sli = li;
            sli.pBindings = &sbad;
            EXPECT(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                               &sbadlayout) != VK_SUCCESS &&
                       sbadlayout == VK_NULL_HANDLE,
                   "YCbCr SAMPLER immutable layout rejected loudly");
            if (sbadlayout)
                vkDestroyDescriptorSetLayout(ctx.device, sbadlayout, nullptr);
            vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
        }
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
    constexpr uint32_t kCases = 34;
    constexpr uint32_t kPlaneViewCases = 3;
    constexpr uint32_t kLanes = 64;
    constexpr uint32_t kOutBytes = kLanes * 16;
    const VkComponentMapping ident = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    VkComponentMapping swap = ident;
    swap.r = VK_COMPONENT_SWIZZLE_B;
    swap.b = VK_COMPONENT_SWIZZLE_R;
    VkComponentMapping a_zero = ident;
    a_zero.a = VK_COMPONENT_SWIZZLE_ZERO;
    VkComponentMapping a_one = ident;
    a_one.a = VK_COMPONENT_SWIZZLE_ONE;
    const RefCase cases[kCases] = {
        {"rgb_identity_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"bt601_full_cosited_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"bt709_full_midpoint_nearest", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, ident},
        {"bt2020_narrow_midpoint_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"bt601_narrow_cosited_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, ident},
        {"bt709_full_mixed_offsets_linear", VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_FILTER_LINEAR, ident},
        {"422_bt601_full_cosited_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_NEAREST, ident},
        {"422_bt709_narrow_midpoint_linear",
         VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_FILTER_LINEAR, ident},
        {"rgb_identity_alpha_zero_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, a_zero},
        {"ycbcr_identity_full_cosited_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"ycbcr_identity_narrow_midpoint_linear",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"601_full_swap_chroma_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, swap},
        {"709_alpha_one_midpoint_nearest",
         VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, a_one},
        {"3plane_420_601_full_cosited_linear",
         VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, ident},
        {"3plane_422_709_narrow_midpoint_nearest",
         VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, ident},
        {"3plane_444_2020_full_cosited_nearest",
         VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"2plane_444_601_full_cosited_linear",
         VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, ident},
        {"10bit_2plane_420_601_full_cosited_nearest",
         VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"10bit_3plane_444_709_narrow_midpoint_linear",
         VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"12bit_2plane_422_2020_full_midpoint_linear",
         VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"12bit_3plane_420_601_narrow_cosited_nearest",
         VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"16bit_2plane_420_rgb_identity_alpha_zero_nearest",
         VK_FORMAT_G16_B16R16_2PLANE_420_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, a_zero},
        {"16bit_3plane_422_709_full_cosited_linear",
         VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, ident},
        {"10bit_2plane_444_709_narrow_midpoint_linear",
         VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"12bit_2plane_444_2020_full_cosited_nearest",
         VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"16bit_2plane_444_601_full_cosited_linear",
         VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, ident},
        {"packed_8bit_g422_601_full_cosited_nearest",
         VK_FORMAT_G8B8G8R8_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"packed_8bit_b422_709_narrow_midpoint_linear",
         VK_FORMAT_B8G8R8G8_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"packed_10bit_g422_2020_full_midpoint_linear",
         VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_LINEAR, ident},
        {"packed_10bit_b422_601_narrow_cosited_nearest",
         VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident},
        {"packed_12bit_g422_709_narrow_linear",
         VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
         VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_MIDPOINT, VK_FILTER_LINEAR,
         a_zero},
        {"packed_12bit_b422_2020_full_nearest_swap",
         VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, swap},
        {"packed_16bit_g422_rgb_identity_alpha_zero",
         VK_FORMAT_G16B16G16R16_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_MIDPOINT, VK_CHROMA_LOCATION_MIDPOINT,
         VK_FILTER_NEAREST, a_zero},
        {"packed_16bit_b422_601_alpha_one_linear",
         VK_FORMAT_B16G16R16G16_422_UNORM,
         VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
         VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
         VK_CHROMA_LOCATION_COSITED_EVEN,
         VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_LINEAR, a_one},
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
        const bool xsub = fmt_xsub(c.fmt);
        const bool ysub = fmt_ysub(c.fmt);
        const uint32_t w = 8, h = 8;
        const uint32_t cw = xsub ? w / 2 : w;
        const uint32_t ch = ysub ? h / 2 : h;
        const uint32_t bits = fmt_bits(c.fmt);
        const uint32_t bps = fmt_bps(c.fmt);
        const uint32_t shift = bits >= 16 ? 0 : 16 - bits;
        const uint32_t mask = (1u << bits) - 1u;
        const uint32_t resid_mask = bits >= 16 ? 0u : ((1u << shift) - 1u);
        auto enc = [&](uint32_t raw, uint32_t resid) -> uint32_t {
            if (bps == 1) return raw & 0xffu;
            return (raw << shift) | (resid & resid_mask);
        };
        auto putLE = [&](std::vector<uint8_t>& v, size_t off, uint32_t word) {
            v[off] = uint8_t(word & 0xffu);
            if (bps == 2) v[off + 1] = uint8_t((word >> 8) & 0xffu);
        };
        const bool packed_fmt = fmt_packed(c.fmt);
        const bool packed_b = fmt_packed_b(c.fmt);
        const uint32_t block_bytes = 4u * bps;
        const uint32_t packed_pitch = (w / 2u) * block_bytes;
        std::vector<uint16_t> luma(w * h);
        std::vector<std::array<uint16_t, 2>> chroma(cw * ch);
        std::vector<uint8_t> luma_bytes(w * h * bps);
        std::vector<uint8_t> packed_bytes;
        std::vector<uint8_t> cbytes(cw * ch * 2 * bps);
        std::vector<uint8_t> cb_plane(cw * ch * bps);
        std::vector<uint8_t> cr_plane(cw * ch * bps);
        if (packed_fmt) {
            packed_bytes.assign(size_t(packed_pitch) * h, 0);
            const uint32_t cb_idx = packed_b ? 0u : 1u;
            const uint32_t cr_idx = packed_b ? 2u : 3u;
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t xb = 0; xb < cw; ++xb) {
                    const uint64_t a = uint64_t(y) * packed_pitch +
                                       uint64_t(xb) * block_bytes;
                    const uint32_t cbraw =
                        (xb * 61u + y * 29u + 91u) & mask;
                    const uint32_t crraw =
                        (xb * 23u + y * 71u + 141u) & mask;
                    putLE(packed_bytes, a + uint64_t(cb_idx) * bps,
                          enc(cbraw, xb * 5u + y * 11u + 1u));
                    putLE(packed_bytes, a + uint64_t(cr_idx) * bps,
                          enc(crraw, xb * 7u + y * 3u + 9u));
                    for (uint32_t k = 0; k < 2; ++k) {
                        const uint32_t x = xb * 2u + k;
                        const uint32_t raw =
                            (x * 37u + y * 53u + 17u) & mask;
                        const uint32_t widx =
                            (k ? 2u : 0u) + (packed_b ? 1u : 0u);
                        putLE(packed_bytes, a + uint64_t(widx) * bps,
                              enc(raw, x * 13u + y * 7u + 3u));
                    }
                }
        } else {
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t raw = (x * 37u + y * 53u + 17u) & mask;
                luma[y * w + x] = uint16_t(raw);
                putLE(luma_bytes, (y * w + x) * bps,
                      enc(raw, x * 13u + y * 7u + 3u));
            }
        for (uint32_t y = 0; y < ch; ++y)
            for (uint32_t x = 0; x < cw; ++x) {
                const uint32_t cbraw = (x * 61u + y * 29u + 91u) & mask;
                const uint32_t crraw = (x * 23u + y * 71u + 141u) & mask;
                chroma[y * cw + x][0] = uint16_t(cbraw);
                chroma[y * cw + x][1] = uint16_t(crraw);
            }
        for (uint32_t i = 0; i < cw * ch; ++i) {
            const uint32_t x = i % cw, y = i / cw;
            putLE(cbytes, i * 2 * bps,
                  enc(chroma[i][0], x * 5u + y * 11u + 1u));
            putLE(cbytes, i * 2 * bps + bps,
                  enc(chroma[i][1], x * 7u + y * 3u + 9u));
        }
        for (uint32_t i = 0; i < cw * ch; ++i) {
            const uint32_t x = i % cw, y = i / cw;
            putLE(cb_plane, i * bps,
                  enc(chroma[i][0], x * 5u + y * 11u + 1u));
            putLE(cr_plane, i * bps,
                  enc(chroma[i][1], x * 7u + y * 3u + 9u));
        }
        }
        Image img;
        if (!create_ycbcr_image(ctx, c.fmt, w, h,
                                VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT, &img))
            return false;
        VkSamplerYcbcrConversion conv = create_conversion(
            ctx, c.fmt, c.model, c.range, c.xloc, c.yloc, c.filter, c.comps);
        if (!conv || !create_ycbcr_view(ctx, img, c.fmt, conv)) {
            destroy_image(ctx, &img);
            return false;
        }
        VkSampler smp = create_ycbcr_sampler(ctx, conv, c.filter);
        bool ok = smp != VK_NULL_HANDLE &&
                  upload_plane(ctx, img, c.fmt, 0, w, h,
                               packed_fmt ? packed_bytes : luma_bytes);
        if (ok && !packed_fmt) {
            if (fmt_is_3plane(c.fmt)) {
                ok = upload_plane(ctx, img, c.fmt, 1, w, h, cb_plane) &&
                     upload_plane(ctx, img, c.fmt, 2, w, h, cr_plane);
            } else {
                ok = upload_plane(ctx, img, c.fmt, 1, w, h, cbytes);
            }
        }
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
                const auto px = packed_fmt
                    ? sample_ycbcr_packed_ref(c.fmt, packed_bytes, w, h, c,
                                              f32_bits(u), f32_bits(v))
                    : sample_ycbcr_ref(luma, chroma, w, h, c, f32_bits(u),
                                       f32_bits(v));
                for (int ch_i = 0; ch_i < 4; ++ch_i) {
                    const uint32_t bits = px[ch_i];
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

    // Plane-view differential: sample each R8 plane view of a 3-plane 4:2:0
    // image through a normal nearest sampler bound as a combined image
    // sampler (no YCbCr conversion on the plane view).
    {
        const VkFormat k3 = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
        const uint32_t w = 8, h = 8;
        std::vector<uint8_t> planes[3];
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t pw = plane_w(k3, p, w), ph = plane_h(k3, p, h);
            planes[p].resize(pw * ph);
            for (uint32_t i = 0; i < pw * ph; ++i)
                planes[p][i] = uint8_t((p * 71 + i * 13 + 5) & 0xFF);
        }
        Image img;
        bool pok = create_ycbcr_image(
            ctx, k3, w, h,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT, &img);
        for (uint32_t p = 0; p < 3 && pok; ++p)
            pok = upload_plane(ctx, img, k3, p, w, h, planes[p]);
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.0f;
        VkSampler psmp = VK_NULL_HANDLE;
        if (pok)
            pok = vkCreateSampler(ctx.device, &si, nullptr, &psmp) ==
                  VK_SUCCESS;
        for (uint32_t p = 0; p < 3 && pok; ++p) {
            Image pv{};
            pv.image = img.image;
            const VkImageAspectFlagBits aspect =
                p == 0   ? VK_IMAGE_ASPECT_PLANE_0_BIT
                : p == 1 ? VK_IMAGE_ASPECT_PLANE_1_BIT
                         : VK_IMAGE_ASPECT_PLANE_2_BIT;
            if (!create_ycbcr_view(ctx, pv, VK_FORMAT_R8_UNORM,
                                   VK_NULL_HANDLE, VK_IMAGE_VIEW_TYPE_2D,
                                   aspect, ident, false)) {
                pok = false;
                break;
            }
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            update_desc(ctx, pipe, pv.view, psmp, out_buf, kOutBytes);
            VkResult r = VK_SUCCESS;
            pok = dispatch(ctx, pipe, &r) && r == VK_SUCCESS;
            std::vector<uint8_t> want(kOutBytes, 0);
            const uint32_t pw = plane_w(k3, p, w), ph = plane_h(k3, p, h);
            for (uint32_t i = 0; i < kLanes; ++i) {
                const int lx = int(i & 7u), ly = int((i >> 3) & 7u);
                const float u = (float(lx) - 0.5f) * 0.25f;
                const float v = (float(ly) - 0.5f) * 0.25f;
                int px = int(u * float(pw));
                int py = int(v * float(ph));
                if (px < 0) px = 0;
                if (px >= int(pw)) px = int(pw) - 1;
                if (py < 0) py = 0;
                if (py >= int(ph)) py = int(ph) - 1;
                const uint8_t val = planes[p][py * pw + px];
                const uint32_t bits[4] = {u8_f32_bits_ref(val), 0u, 0u,
                                          u8_f32_bits_ref(255)};
                for (int c = 0; c < 4; ++c)
                    std::memcpy(want.data() + i * 16 + c * 4, &bits[c], 4);
            }
            std::vector<uint8_t> got(kOutBytes, 0);
            if (pok &&
                vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memcpy(got.data(), mapped, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            if (pok && got != want) {
                size_t first = 0;
                while (first < got.size() && got[first] == want[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: ycbcr plane_view %u mismatch at byte %zu "
                             "got=%02x want=%02x\n",
                             p, first, got[first], want[first]);
                ++g_failures;
                pok = false;
            }
            if (pok) {
                dump.insert(dump.end(), got.begin(), got.end());
                std::printf("ok   ycbcr plane_view %u R8_plane_%u\n", p, p);
            }
            if (pv.view) vkDestroyImageView(ctx.device, pv.view, nullptr);
        }
        if (psmp) vkDestroySampler(ctx.device, psmp, nullptr);
        destroy_image(ctx, &img);
        ok = pok && ok;
    }

    // Arrayed YCbCr sampling differential: 3-layer 2-plane 4:2:0 image
    // sampled through a full 2D_ARRAY view (layer 1), a subset view starting
    // at layer 1 (relative layer 1 -> underlying layer 2), and a 2D view
    // selecting baseArrayLayer 1 through the existing 2D shader.
    {
        const VkFormat afmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        const uint32_t w = 8, h = 8, cw = 4, ch = 4;
        constexpr uint32_t layers = 3;
        const RefCase ac = {
            "arrayed_2d_420_601_nearest", afmt,
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601,
            VK_SAMPLER_YCBCR_RANGE_ITU_FULL,
            VK_CHROMA_LOCATION_COSITED_EVEN,
            VK_CHROMA_LOCATION_COSITED_EVEN, VK_FILTER_NEAREST, ident};
        std::vector<uint16_t> aluma[layers];
        std::vector<std::array<uint16_t, 2>> achroma[layers];
        std::vector<uint8_t> alb[layers], acb[layers];
        for (uint32_t l = 0; l < layers; ++l) {
            aluma[l].resize(w * h);
            achroma[l].resize(cw * ch);
            alb[l].resize(w * h);
            acb[l].resize(cw * ch * 2);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const uint32_t raw =
                        (x * 37u + y * 53u + 17u + l * 23u) & 0xffu;
                    aluma[l][y * w + x] = uint16_t(raw);
                    alb[l][y * w + x] = uint8_t(raw);
                }
            for (uint32_t y = 0; y < ch; ++y)
                for (uint32_t x = 0; x < cw; ++x) {
                    const uint32_t cb =
                        (x * 61u + y * 29u + 91u + l * 17u) & 0xffu;
                    const uint32_t cr =
                        (x * 23u + y * 71u + 141u + l * 31u) & 0xffu;
                    achroma[l][y * cw + x] = {uint16_t(cb), uint16_t(cr)};
                    acb[l][(y * cw + x) * 2] = uint8_t(cb);
                    acb[l][(y * cw + x) * 2 + 1] = uint8_t(cr);
                }
        }
        Image aimg;
        const VkImageUsageFlags ausage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        bool aok = create_ycbcr_image(ctx, afmt, w, h, ausage, &aimg, layers);
        for (uint32_t l = 0; l < layers && aok; ++l)
            aok = upload_plane(ctx, aimg, afmt, 0, w, h, alb[l], l == 1, l) &&
                  upload_plane(ctx, aimg, afmt, 1, w, h, acb[l], l == 2, l);
        VkSamplerYcbcrConversion aconv = create_conversion(
            ctx, afmt, ac.model, ac.range, ac.xloc, ac.yloc, ac.filter,
            ac.comps);
        VkSampler asmp = create_ycbcr_sampler(ctx, aconv, ac.filter);
        Image vfull = aimg, vsub = aimg, v2d = aimg;
        vfull.view = vsub.view = v2d.view = VK_NULL_HANDLE;
        aok = aok && aconv && asmp &&
              create_ycbcr_view(ctx, vfull, afmt, aconv,
                                VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                VK_IMAGE_ASPECT_COLOR_BIT, ident, true, 0,
                                layers) &&
              create_ycbcr_view(ctx, vsub, afmt, aconv,
                                VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                VK_IMAGE_ASPECT_COLOR_BIT, ident, true, 1,
                                2) &&
              create_ycbcr_view(ctx, v2d, afmt, aconv,
                                VK_IMAGE_VIEW_TYPE_2D,
                                VK_IMAGE_ASPECT_COLOR_BIT, ident, true, 1,
                                1);
        std::vector<uint8_t> arr_spv =
            make_ycbcr_array_sample_module(1.0f);
        Pipeline arr_pipe{};
        bool arr_pipe_ok = aok && create_pipeline(ctx, &arr_pipe, &arr_spv);
        auto run_array_probe = [&](const char* name, uint32_t index,
                                   Pipeline& p, VkImageView view,
                                   uint32_t expected_layer) -> bool {
            if (!view || !p.pipeline) return false;
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memset(mapped, 0, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            update_desc(ctx, p, view, asmp, out_buf, kOutBytes);
            VkResult r = VK_SUCCESS;
            bool pok = dispatch(ctx, p, &r) && r == VK_SUCCESS;
            std::vector<uint8_t> want(kOutBytes, 0);
            for (uint32_t i = 0; i < kLanes; ++i) {
                const int x = int(i & 7u), y = int((i >> 3) & 7u);
                const float u = (float(x) - 0.5f) * 0.25f;
                const float v = (float(y) - 0.5f) * 0.25f;
                const auto px = sample_ycbcr_ref(
                    aluma[expected_layer], achroma[expected_layer], w, h, ac,
                    f32_bits(u), f32_bits(v));
                for (int c = 0; c < 4; ++c) {
                    const uint32_t bits = px[c];
                    std::memcpy(want.data() + i * 16 + c * 4, &bits, 4);
                }
            }
            std::vector<uint8_t> got(kOutBytes, 0);
            if (pok &&
                vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memcpy(got.data(), mapped, kOutBytes);
                vkUnmapMemory(ctx.device, out_mem);
            }
            if (pok && got != want) {
                size_t first = 0;
                while (first < got.size() && got[first] == want[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: ycbcr array %u (%s) mismatch at byte %zu "
                             "got=%02x want=%02x\n",
                             index, name, first, got[first], want[first]);
                ++g_failures;
                pok = false;
            }
            if (pok) {
                dump.insert(dump.end(), got.begin(), got.end());
                std::printf("ok   ycbcr array %u %s\n", index, name);
            }
            return pok;
        };
        if (arr_pipe_ok) {
            aok = run_array_probe("two_layer_2d_array_layer1", 0, arr_pipe,
                                  vfull.view, 1) &&
                  run_array_probe("subset_2d_array_layer2", 1, arr_pipe,
                                  vsub.view, 2) &&
                  run_array_probe("2d_view_base_layer1", 2, pipe, v2d.view,
                                  1) &&
                  aok;
        } else {
            EXPECT(false, "create arrayed YCbCr sample pipeline");
            aok = false;
        }
        if (vfull.view)
            vkDestroyImageView(ctx.device, vfull.view, nullptr);
        if (vsub.view)
            vkDestroyImageView(ctx.device, vsub.view, nullptr);
        if (v2d.view) vkDestroyImageView(ctx.device, v2d.view, nullptr);
        destroy_pipeline(ctx, &arr_pipe);
        if (asmp) vkDestroySampler(ctx.device, asmp, nullptr);
        if (aconv)
            vkDestroySamplerYcbcrConversion(ctx.device, aconv, nullptr);
        if (aimg.image) destroy_image(ctx, &aimg);
        ok = aok && ok;
    }

    if (f) {
        if (!dump.empty()) std::fwrite(dump.data(), 1, dump.size(), f);
        std::fclose(f);
    }
    destroy_buffer(ctx, out_buf, out_mem);
    destroy_pipeline(ctx, &pipe);
    (void)kPlaneViewCases;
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
    test_api_version_gating();
    test_image_view_sampler_copies(ctx);
    test_ycbcr_image_arrays(ctx);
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
