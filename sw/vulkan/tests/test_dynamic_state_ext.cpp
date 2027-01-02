// VK_EXT_extended_dynamic_state / VK_EXT_extended_dynamic_state2 host and
// RefBackend-vs-RTL contract.
//
// Covers extension/feature advertisement and device-create gating, the EXT
// entry-point aliases, pipeline creation acceptance/duplicate/unsupported
// state rejection, RenderPass + dynamic-rendering + static-fallback output
// equivalence, invalid/missing setters, and output-changing checks for cull /
// front face, depth test/write/compare/bounds/bias, stencil test/op/masks/ref,
// rasterizer discard, logic op, topology/restart, vertex stride and
// viewport/scissor-with-count.  Stable full-screen images are dumped when
// AURORA_VK_DYNSTATE_EXT_OUT is set for the RefBackend-vs-RTL differential.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);    \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL: %s -> %d (line %d)\n", #expr,       \
                         static_cast<int>(_r), __LINE__);                   \
            ++g_failures;                                                   \
            return false;                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 4;
constexpr size_t kImageBytes = static_cast<size_t>(kW) * kH * 4;
constexpr const char* kExtEd = "VK_EXT_extended_dynamic_state";
constexpr const char* kExtEd2 = "VK_EXT_extended_dynamic_state2";
constexpr const char* kExtEd3 = "VK_EXT_extended_dynamic_state3";
constexpr const char* kExtCw = "VK_EXT_color_write_enable";
constexpr const char* kExtVi = "VK_EXT_vertex_input_dynamic_state";
constexpr const char* kExtLegacy = "VK_EXT_legacy_vertex_attributes";
constexpr const char* kExtDbc = "VK_EXT_depth_bias_control";
constexpr const char* kExtDr = "VK_EXT_discard_rectangles";

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

std::vector<uint8_t> clear_bytes() {
    std::vector<uint8_t> clear(kImageBytes);
    for (size_t i = 0; i < clear.size(); i += 4) {
        clear[i] = 32;
        clear[i + 1] = 64;
        clear[i + 2] = 96;
        clear[i + 3] = 128;
    }
    return clear;
}

bool all_pixels_are(const std::vector<uint8_t>& img, uint8_t r, uint8_t g,
                    uint8_t b, uint8_t a) {
    if (img.size() != kImageBytes) return false;
    for (size_t i = 0; i < img.size(); i += 4)
        if (img[i] != r || img[i + 1] != g || img[i + 2] != b ||
            img[i + 3] != a)
            return false;
    return true;
}

const char* out_dir() {
    const char* d = std::getenv("AURORA_VK_DYNSTATE_EXT_OUT");
    return d && d[0] ? d : nullptr;
}

bool rtl_subset() {
    const char* e = std::getenv("AURORA_VK_DYNSTATE_EXT_RTL");
    return e && *e;
}

void dump_image(const char* name, const std::vector<uint8_t>& bytes) {
    const char* dir = out_dir();
    if (!dir) return;
    std::ofstream f(std::string(dir) + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    size_t bytes = 0;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct Target {
    Image color;
    Image depth;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    bool has_depth = false;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
};

enum class Mode { RenderPass, DynamicRendering };

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool create_instance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        EXPECT(count == 1, "exactly one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        return true;
    }

    bool create_device(bool eds_ext, bool eds2_ext,
                       bool eds1_feature, bool eds2_feature,
                       bool eds2_logic_feature, bool eds2_patch_feature,
                       bool direct_chain = false,
                       bool legacy_feature = false) {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.depthClamp = VK_TRUE;
        feat.depthBiasClamp = VK_TRUE;
        feat.fillModeNonSolid = VK_TRUE;
        feat.largePoints = VK_TRUE;
        feat.independentBlend = VK_TRUE;
        feat.dualSrcBlend = VK_TRUE;
        feat.logicOp = VK_TRUE;
        feat.multiViewport = VK_TRUE;
        feat.wideLines = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features = feat;
        VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ed{};
        ed.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
        ed.extendedDynamicState = eds1_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceExtendedDynamicState2FeaturesEXT ed2{};
        ed2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
        ed2.extendedDynamicState2 = eds2_feature ? VK_TRUE : VK_FALSE;
        ed2.extendedDynamicState2LogicOp =
            eds2_logic_feature ? VK_TRUE : VK_FALSE;
        ed2.extendedDynamicState2PatchControlPoints =
            eds2_patch_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT ed3{};
        ed3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
        ed3.extendedDynamicState3DepthClampEnable = VK_TRUE;
        ed3.extendedDynamicState3PolygonMode = VK_TRUE;
        ed3.extendedDynamicState3SampleMask = VK_TRUE;
        ed3.extendedDynamicState3AlphaToCoverageEnable = VK_TRUE;
        ed3.extendedDynamicState3AlphaToOneEnable = VK_TRUE;
        ed3.extendedDynamicState3LogicOpEnable = VK_TRUE;
        ed3.extendedDynamicState3ColorBlendEnable = VK_TRUE;
        ed3.extendedDynamicState3ColorBlendEquation = VK_TRUE;
        ed3.extendedDynamicState3ColorWriteMask = VK_TRUE;
        ed3.extendedDynamicState3ProvokingVertexMode = VK_TRUE;
        VkPhysicalDeviceColorWriteEnableFeaturesEXT cw{};
        cw.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
        cw.colorWriteEnable = VK_TRUE;
        VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
        vi.vertexInputDynamicState = VK_TRUE;
        VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT legacy{};
        legacy.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
        legacy.legacyVertexAttributes = legacy_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
        dbc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        dbc.depthBiasControl = VK_TRUE;
        dbc.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        dbc.floatRepresentation = VK_TRUE;
        dbc.depthBiasExact = VK_TRUE;
        std::vector<const char*> exts;
        if (eds_ext) exts.push_back(kExtEd);
        if (eds2_ext) exts.push_back(kExtEd2);
        exts.push_back(kExtEd3);
        exts.push_back(kExtCw);
        exts.push_back(kExtVi);
        if (legacy_feature) exts.push_back(kExtLegacy);
        exts.push_back(kExtDbc);
        exts.push_back(kExtDr);
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        ed2.pNext = &ed3;
        ed3.pNext = &cw;
        cw.pNext = &vi;
        vi.pNext = &dbc;
        dbc.pNext = legacy_feature ? &legacy : nullptr;
        if (direct_chain) {
            if (eds1_feature) {
                ed.pNext = &ed2;
                dci.pNext = &ed;
            } else {
                ed2.pNext = &ed3;
                dci.pNext = &ed2;
            }
        } else {
            ed.pNext = &ed2;
            f2.pNext = &ed;
            dci.pNext = &f2;
        }
        VkDevice dev = VK_NULL_HANDLE;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
        if (r != VK_SUCCESS) return false;
        if (!device) {
            device = dev;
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
        } else {
            vkDestroyDevice(dev, nullptr);
        }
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

struct ProbeResult {
    VkResult result = VK_SUCCESS;
};

VkResult probe_device(VkPhysicalDevice phys, const std::vector<const char*>& exts,
                      bool eds1_feature, bool eds2_feature,
                      bool eds2_logic, bool eds2_patch,
                      bool direct_chain = false,
                      bool features2_wrapper = true,
                      bool vi_feature = false) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ed{};
    ed.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
    ed.extendedDynamicState = eds1_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT ed2{};
    ed2.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
    ed2.extendedDynamicState2 = eds2_feature ? VK_TRUE : VK_FALSE;
    ed2.extendedDynamicState2LogicOp = eds2_logic ? VK_TRUE : VK_FALSE;
    ed2.extendedDynamicState2PatchControlPoints =
        eds2_patch ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi{};
    vi.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
    vi.vertexInputDynamicState = vi_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    const bool want_ed = eds1_feature;
    const bool want_ed2 = eds2_feature || eds2_logic || eds2_patch;
    if (features2_wrapper) {
        ed.pNext = &ed2;
        ed2.pNext = vi_feature ? &vi : nullptr;
        f2.pNext = &ed;
        dci.pNext = (want_ed || want_ed2 || vi_feature)
                        ? static_cast<void*>(&f2)
                        : nullptr;
    } else if (direct_chain) {
        if (want_ed) {
            if (want_ed2) ed2.pNext = vi_feature ? &vi : nullptr;
            ed.pNext = want_ed2
                           ? static_cast<void*>(&ed2)
                           : (vi_feature ? static_cast<void*>(&vi) : nullptr);
            dci.pNext = &ed;
        } else if (want_ed2) {
            ed2.pNext = vi_feature ? &vi : nullptr;
            dci.pNext = &ed2;
        } else if (vi_feature) {
            dci.pNext = &vi;
        }
    } else if (want_ed || want_ed2 || vi_feature) {
        // Feature struct with all false bits is still a valid chain entry.
        if (want_ed) {
            ed.pNext = want_ed2
                           ? static_cast<void*>(&ed2)
                           : (vi_feature ? static_cast<void*>(&vi) : nullptr);
            dci.pNext = &ed;
        } else if (want_ed2) {
            ed2.pNext = vi_feature ? &vi : nullptr;
            dci.pNext = &ed2;
        } else {
            dci.pNext = &vi;
        }
    }
    VkDevice dev = VK_NULL_HANDLE;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (r == VK_SUCCESS) {
        // Confirm the returned object is destroyable cleanly.
        vkDestroyDevice(dev, nullptr);
    }
    return r;
}

bool create_image(Ctx& ctx, VkFormat format, VkImageAspectFlags aspect,
                  Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = format == VK_FORMAT_R8G8B8A8_UNORM
                   ? (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                   : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->bytes = req.size;
    return true;
}

void destroy_image(Ctx& ctx, Image* out) {
    if (out->view) vkDestroyImageView(ctx.device, out->view, nullptr);
    if (out->image) vkDestroyImage(ctx.device, out->image, nullptr);
    if (out->memory) vkFreeMemory(ctx.device, out->memory, nullptr);
    *out = Image{};
}

std::vector<uint8_t> read_image(Ctx& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(kImageBytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, kImageBytes, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, kImageBytes);
        vkUnmapMemory(ctx.device, img.memory);
    } else {
        EXPECT(false, "map image memory");
    }
    return out;
}

Buffer make_buffer(Ctx& ctx, const void* data, size_t bytes,
                   VkBufferUsageFlags usage, VkDeviceSize allocation_bytes = 0) {
    Buffer b;
    b.size = allocation_bytes ? allocation_bytes : bytes;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = b.size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(ctx.device, &bi, nullptr, &b.buffer);
    if (r != VK_SUCCESS) {
        ++g_failures;
        return b;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, b.buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &b.memory) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, b.buffer, b.memory, 0) != VK_SUCCESS) {
        ++g_failures;
        return b;
    }
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, b.memory, 0, b.size, 0, &mapped) !=
        VK_SUCCESS) {
        ++g_failures;
        return b;
    }
    std::memset(mapped, 0, static_cast<size_t>(b.size));
    if (bytes) std::memcpy(mapped, data, bytes);
    vkUnmapMemory(ctx.device, b.memory);
    return b;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

bool make_quad(Ctx& ctx, float z, float r, float g, float b, Buffer* out) {
    Vertex3 v[6]{};
    const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                           {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        v[i].pos[0] = q[i][0];
        v[i].pos[1] = q[i][1];
        v[i].pos[2] = z;
        v[i].color[0] = r;
        v[i].color[1] = g;
        v[i].color[2] = b;
    }
    *out = make_buffer(ctx, v, sizeof v, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    return out->buffer != VK_NULL_HANDLE;
}

bool make_halves(Ctx& ctx, float left_z, float right_z, float r, float g,
                 float b, Buffer* out) {
    Vertex3 v[12]{};
    auto add_quad = [&](int base, float x0, float x1, float z) {
        const float p[6][2] = {{x0, -1}, {x1, -1}, {x1, 1},
                               {x0, -1}, {x1, 1},  {x0, 1}};
        for (int i = 0; i < 6; ++i) {
            v[base + i].pos[0] = p[i][0];
            v[base + i].pos[1] = p[i][1];
            v[base + i].pos[2] = z;
            v[base + i].color[0] = r;
            v[base + i].color[1] = g;
            v[base + i].color[2] = b;
        }
    };
    add_quad(0, -1.0f, 0.0f, left_z);
    add_quad(6, 0.0f, 1.0f, right_z);
    *out = make_buffer(ctx, v, sizeof v, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    return out->buffer != VK_NULL_HANDLE;
}

bool make_left_half(Ctx& ctx, float z, float r, float g, float b, Buffer* out) {
    Vertex3 v[6]{};
    const float p[6][2] = {{-1, -1}, {0, -1}, {0, 1},
                           {-1, -1}, {0, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        v[i].pos[0] = p[i][0];
        v[i].pos[1] = p[i][1];
        v[i].pos[2] = z;
        v[i].color[0] = r;
        v[i].color[1] = g;
        v[i].color[2] = b;
    }
    *out = make_buffer(ctx, v, sizeof v, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    return out->buffer != VK_NULL_HANDLE;
}

VkShaderModule module(Ctx& ctx, const char* name) {
    auto blob = read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    VkShaderModule m = VK_NULL_HANDLE;
    if (blob.empty()) {
        ++g_failures;
        return m;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

bool create_target(Ctx& ctx, Mode mode, VkFormat depth_format,
                   bool has_stencil, Target* t) {
    *t = Target{};
    if (!create_image(ctx, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_ASPECT_COLOR_BIT, &t->color))
        return false;
    if (depth_format != VK_FORMAT_UNDEFINED) {
        if (!create_image(ctx, depth_format, VK_IMAGE_ASPECT_DEPTH_BIT,
                          &t->depth))
            return false;
        t->has_depth = true;
        t->depth_format = depth_format;
    }
    if (mode == Mode::RenderPass) {
        std::vector<VkAttachmentDescription> atts;
        VkAttachmentDescription ca{};
        ca.format = VK_FORMAT_R8G8B8A8_UNORM;
        ca.samples = VK_SAMPLE_COUNT_1_BIT;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ca.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        atts.push_back(ca);
        VkAttachmentReference cref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        if (t->has_depth) {
            VkAttachmentDescription da{};
            da.format = depth_format;
            da.samples = VK_SAMPLE_COUNT_1_BIT;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.stencilLoadOp = has_stencil
                                   ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                   : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            da.stencilStoreOp = has_stencil
                                    ? VK_ATTACHMENT_STORE_OP_STORE
                                    : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            da.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            da.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            atts.push_back(da);
        }
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &cref;
        if (t->has_depth) sub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = static_cast<uint32_t>(atts.size());
        rpi.pAttachments = atts.data();
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &t->rp));
        std::vector<VkImageView> views;
        views.push_back(t->color.view);
        if (t->has_depth) views.push_back(t->depth.view);
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = t->rp;
        fbi.attachmentCount = static_cast<uint32_t>(views.size());
        fbi.pAttachments = views.data();
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &t->fb));
    }
    return true;
}

void destroy_target(Ctx& ctx, Target* t) {
    if (t->fb) vkDestroyFramebuffer(ctx.device, t->fb, nullptr);
    if (t->rp) vkDestroyRenderPass(ctx.device, t->rp, nullptr);
    destroy_image(ctx, &t->color);
    destroy_image(ctx, &t->depth);
    *t = Target{};
}

void begin_rendering_mode(Ctx& ctx, Target& t, Mode mode,
                          bool clear_stencil, float depth_clear,
                          uint32_t stencil_clear,
                          VkRenderingAttachmentInfo* ca,
                          VkRenderingAttachmentInfo* da,
                          VkRenderingAttachmentInfo* sa,
                          VkRenderingInfo* ri,
                          const float* color_clear = nullptr) {
    const float default_clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    const float* cc = color_clear ? color_clear : default_clear;
    if (mode == Mode::RenderPass) {
        VkClearValue clears[2]{};
        for (int k = 0; k < 4; ++k) clears[0].color.float32[k] = cc[k];
        clears[1].depthStencil.depth = depth_clear;
        clears[1].depthStencil.stencil = stencil_clear;
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = t.rp;
        bi.framebuffer = t.fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = t.has_depth ? 2u : 1u;
        bi.pClearValues = clears;
        vkCmdBeginRenderPass(ctx.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
        return;
    }
    *ca = VkRenderingAttachmentInfo{};
    ca->sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca->imageView = t.color.view;
    ca->imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    for (int k = 0; k < 4; ++k) ca->clearValue.color.float32[k] = cc[k];
    *ri = VkRenderingInfo{};
    ri->sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri->renderArea = {{0, 0}, {kW, kH}};
    ri->layerCount = 1;
    ri->colorAttachmentCount = 1;
    ri->pColorAttachments = ca;
    if (t.has_depth) {
        *da = VkRenderingAttachmentInfo{};
        da->sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        da->imageView = t.depth.view;
        da->imageLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da->loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da->clearValue.depthStencil.depth = depth_clear;
        da->clearValue.depthStencil.stencil = stencil_clear;
        ri->pDepthAttachment = da;
        if (clear_stencil) {
            *sa = *da;
            ri->pStencilAttachment = sa;
        }
    }
    vkCmdBeginRendering(ctx.cb, ri);
}

void end_rendering_mode(Ctx& ctx, Mode mode) {
    if (mode == Mode::RenderPass)
        vkCmdEndRenderPass(ctx.cb);
    else
        vkCmdEndRendering(ctx.cb);
}

struct PipeSpec {
    const char* vert = "depth_tri.vert.spv";
    const char* frag = "depth_tri.frag.spv";
    std::vector<VkDynamicState> dyn;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    uint32_t viewport_count = 1;
    uint32_t scissor_count = 1;
    bool null_state_arrays = false;
    float line_width = 1.0f;
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool primitive_restart = false;
    uint32_t binding_stride = sizeof(Vertex3);
    bool use_ds = false;
    VkPipelineDepthStencilStateCreateInfo ds{};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format = VK_FORMAT_UNDEFINED;
    bool depth_clamp_enable = false;
    bool depth_bias_enable = false;
    float depth_bias_constant = 0.0f;
    float depth_bias_clamp = 0.0f;
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_COPY;
    bool null_vertex_input = false;
    bool conflicting_vertex_input = false;
    VkFormat attr0_format = VK_FORMAT_R32G32B32_SFLOAT;
    VkFormat attr1_format = VK_FORMAT_R32G32B32_SFLOAT;
    bool blend_enable = false;
    VkBlendOp blend_op = VK_BLEND_OP_ADD;
    VkBlendFactor src_color = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_color = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor src_alpha = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_alpha = VK_BLEND_FACTOR_ZERO;
    float blend_constants[4] = {0, 0, 0, 0};
    bool has_discard = false;
    VkDiscardRectangleModeEXT discard_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    uint32_t discard_count = 0;
    const VkRect2D* discard_rects = nullptr;
};

VkResult create_pipe(Ctx& ctx, const PipeSpec& spec, VkRenderPass rp,
                     VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = module(ctx, spec.vert);
    VkShaderModule fs = module(ctx, spec.frag);
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
    if (r != VK_SUCCESS) return r;
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = fs;
    st[1].pName = "main";
    VkVertexInputBindingDescription binding{
        0, spec.binding_stride, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, spec.attr0_format, 0};
    attrs[1] = {1, 0, spec.attr1_format, 12};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = spec.topology;
    ias.primitiveRestartEnable =
        spec.primitive_restart ? VK_TRUE : VK_FALSE;
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = spec.viewport_count;
    vps.scissorCount = spec.scissor_count;
    if (!spec.null_state_arrays) {
        vps.pViewports = &spec.vp;
        vps.pScissors = &spec.sc;
    }
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = spec.cull_mode;
    rs.frontFace = spec.front_face;
    rs.lineWidth = spec.line_width;
    rs.depthClampEnable = spec.depth_clamp_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasEnable = spec.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = spec.depth_bias_constant;
    rs.depthBiasClamp = spec.depth_bias_clamp;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    if (spec.conflicting_vertex_input) {
        // Valid static layout that reads the position float3 as the colour
        // attribute; dynamic vertex input state must override it.
        attrs[1].offset = 0;
    }
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = spec.blend_enable ? VK_TRUE : VK_FALSE;
    cba.colorBlendOp = spec.blend_op;
    cba.alphaBlendOp = spec.blend_op;
    cba.srcColorBlendFactor = spec.src_color;
    cba.dstColorBlendFactor = spec.dst_color;
    cba.srcAlphaBlendFactor = spec.src_alpha;
    cba.dstAlphaBlendFactor = spec.dst_alpha;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.logicOpEnable = spec.logic_op_enable ? VK_TRUE : VK_FALSE;
    cbs.logicOp = spec.logic_op;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    for (int k = 0; k < 4; ++k) cbs.blendConstants[k] = spec.blend_constants[k];
    VkPipelineDepthStencilStateCreateInfo dsi = spec.ds;
    dsi.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = static_cast<uint32_t>(spec.dyn.size());
    dyn.pDynamicStates = spec.dyn.empty() ? nullptr : spec.dyn.data();
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
    pri.pColorAttachmentFormats = &cfmt;
    pri.depthAttachmentFormat = spec.depth_format;
    pri.stencilAttachmentFormat = spec.stencil_format;
    VkPipelineDiscardRectangleStateCreateInfoEXT discard_ci{};
    discard_ci.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT;
    discard_ci.discardRectangleMode = spec.discard_mode;
    discard_ci.discardRectangleCount = spec.discard_count;
    discard_ci.pDiscardRectangles = spec.discard_rects;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = st;
    ci.pVertexInputState = spec.null_vertex_input ? nullptr : &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = spec.use_ds ? &dsi : nullptr;
    ci.pColorBlendState = &cbs;
    ci.pDynamicState = spec.dyn.empty() ? nullptr : &dyn;
    ci.layout = layout;
    if (rp != VK_NULL_HANDLE) {
        ci.renderPass = rp;
    } else {
        ci.renderPass = VK_NULL_HANDLE;
    }
    if (spec.has_discard) {
        if (rp == VK_NULL_HANDLE) discard_ci.pNext = &pri;
        ci.pNext = &discard_ci;
    } else if (rp == VK_NULL_HANDLE) {
        ci.pNext = &pri;
    }
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r;
}

bool submit(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    return true;
}

bool begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

// -----------------------------------------------------------------------------
// Contract / gating
// -----------------------------------------------------------------------------
bool test_contract(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    auto find_ext = [&](const char* name) -> const VkExtensionProperties* {
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, name) == 0) return &e;
        return nullptr;
    };
    const auto* e1 = find_ext(kExtEd);
    const auto* e2 = find_ext(kExtEd2);
    const auto* e3 = find_ext(kExtEd3);
    const auto* ecw = find_ext(kExtCw);
    const auto* evi = find_ext(kExtVi);
    const auto* edr = find_ext(kExtDr);
    EXPECT(e1 && e1->specVersion == 1, "VK_EXT_extended_dynamic_state spec 1");
    EXPECT(e2 && e2->specVersion == 1, "VK_EXT_extended_dynamic_state2 spec 1");
    EXPECT(e3 && e3->specVersion == 2, "VK_EXT_extended_dynamic_state3 spec 2");
    EXPECT(ecw && ecw->specVersion == 1,
           "VK_EXT_color_write_enable spec 1");
    EXPECT(evi && evi->specVersion == 2,
           "VK_EXT_vertex_input_dynamic_state spec 2");
    EXPECT(edr && edr->specVersion == 2,
           "VK_EXT_discard_rectangles spec 2");
    {
        VkPhysicalDeviceDiscardRectanglePropertiesEXT drp{};
        drp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 dp2{};
        dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        dp2.pNext = &drp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &dp2);
        EXPECT(drp.maxDiscardRectangles == 4,
               "maxDiscardRectangles reports the bounded limit 4");
    }

    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT f1{};
    f1.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
    f1.extendedDynamicState = VK_FALSE;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT f2{};
    f2.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
    f2.extendedDynamicState2 = VK_FALSE;
    f2.extendedDynamicState2LogicOp = VK_TRUE;
    f2.extendedDynamicState2PatchControlPoints = VK_TRUE;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f3{};
    f3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    VkPhysicalDeviceColorWriteEnableFeaturesEXT fcw{};
    fcw.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT fvi{};
    fvi.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 q{};
    q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f1.pNext = &f2;
    f2.pNext = &f3;
    f3.pNext = &fcw;
    fcw.pNext = &fvi;
    q.pNext = &f1;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &q);
    EXPECT(f1.extendedDynamicState == VK_TRUE,
           "extendedDynamicState feature advertised truthfully");
    EXPECT(f2.extendedDynamicState2 == VK_TRUE &&
               f2.extendedDynamicState2LogicOp == VK_TRUE &&
               f2.extendedDynamicState2PatchControlPoints == VK_FALSE,
           "EDS2 feature bits truthful (dynamicState2 + logicOp, no patch)");
    EXPECT(f3.extendedDynamicState3DepthClampEnable == VK_TRUE &&
               f3.extendedDynamicState3PolygonMode == VK_TRUE &&
               f3.extendedDynamicState3SampleMask == VK_TRUE &&
               f3.extendedDynamicState3AlphaToCoverageEnable == VK_TRUE &&
               f3.extendedDynamicState3AlphaToOneEnable == VK_TRUE &&
               f3.extendedDynamicState3LogicOpEnable == VK_TRUE &&
               f3.extendedDynamicState3ColorBlendEnable == VK_TRUE &&
               f3.extendedDynamicState3ColorBlendEquation == VK_TRUE &&
               f3.extendedDynamicState3ColorWriteMask == VK_TRUE &&
               f3.extendedDynamicState3ProvokingVertexMode == VK_TRUE,
           "bounded EDS3 feature bits advertised truthfully");
    EXPECT(f3.extendedDynamicState3TessellationDomainOrigin == VK_FALSE &&
               f3.extendedDynamicState3RasterizationSamples == VK_FALSE &&
               f3.extendedDynamicState3ConservativeRasterizationMode ==
                   VK_FALSE &&
               f3.extendedDynamicState3ExtraPrimitiveOverestimationSize ==
                   VK_FALSE &&
               f3.extendedDynamicState3ColorBlendAdvanced == VK_FALSE &&
               f3.extendedDynamicState3LineRasterizationMode == VK_FALSE &&
               f3.extendedDynamicState3ShadingRateImageEnable == VK_FALSE,
           "unsupported EDS3 features advertised false");
    EXPECT(fcw.colorWriteEnable == VK_TRUE,
           "colorWriteEnable feature advertised truthfully");
    EXPECT(fvi.vertexInputDynamicState == VK_TRUE,
           "vertexInputDynamicState feature advertised truthfully");

    // All core and EXT entry points are resolvable, including the loud-reject
    // patch-control-points setter; unsupported EDS3/color-write commands are
    // not provided.
    const char* present[] = {
        "vkCmdSetCullMode",          "vkCmdSetCullModeEXT",
        "vkCmdSetFrontFace",         "vkCmdSetFrontFaceEXT",
        "vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT",
        "vkCmdSetViewportWithCount", "vkCmdSetViewportWithCountEXT",
        "vkCmdSetScissorWithCount",  "vkCmdSetScissorWithCountEXT",
        "vkCmdBindVertexBuffers2",   "vkCmdBindVertexBuffers2EXT",
        "vkCmdSetDepthTestEnable",   "vkCmdSetDepthTestEnableEXT",
        "vkCmdSetDepthWriteEnable",  "vkCmdSetDepthWriteEnableEXT",
        "vkCmdSetDepthCompareOp",    "vkCmdSetDepthCompareOpEXT",
        "vkCmdSetDepthBoundsTestEnable",
        "vkCmdSetDepthBoundsTestEnableEXT",
        "vkCmdSetStencilTestEnable", "vkCmdSetStencilTestEnableEXT",
        "vkCmdSetStencilOp",         "vkCmdSetStencilOpEXT",
        "vkCmdSetRasterizerDiscardEnable",
        "vkCmdSetRasterizerDiscardEnableEXT",
        "vkCmdSetDepthBiasEnable",   "vkCmdSetDepthBiasEnableEXT",
        "vkCmdSetLogicOpEXT",
        "vkCmdSetPrimitiveRestartEnable",
        "vkCmdSetPrimitiveRestartEnableEXT",
        "vkCmdSetPatchControlPointsEXT",
        "vkCmdSetDepthClampEnableEXT",
        "vkCmdSetPolygonModeEXT",
        "vkCmdSetSampleMaskEXT",
        "vkCmdSetAlphaToCoverageEnableEXT",
        "vkCmdSetAlphaToOneEnableEXT",
        "vkCmdSetLogicOpEnableEXT",
        "vkCmdSetColorBlendEnableEXT",
        "vkCmdSetColorBlendEquationEXT",
        "vkCmdSetColorWriteMaskEXT",
        "vkCmdSetColorWriteEnableEXT",
        "vkCmdSetRasterizationSamplesEXT",
        "vkCmdSetTessellationDomainOriginEXT",
        "vkCmdSetConservativeRasterizationModeEXT",
        "vkCmdSetExtraPrimitiveOverestimationSizeEXT",
        "vkCmdSetDepthClipEnableEXT",
        "vkCmdSetColorBlendAdvancedEXT",
        "vkCmdSetVertexInputEXT",
        "vkCmdSetDiscardRectangleEXT",
        "vkCmdSetDiscardRectangleEnableEXT",
        "vkCmdSetDiscardRectangleModeEXT",
    };
    for (const char* name : present) {
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("present entry point: ") + name).c_str());
    }
    const char* absent_fns[] = {
        "vkCmdSetViewportWScalingEnableNV",
    };
    for (const char* name : absent_fns) {
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) == nullptr,
               (std::string("unadvertised extension command unavailable: ") +
                name)
                   .c_str());
    }

    // Device-create feature/extension gating.
    EXPECT(probe_device(ctx.phys, {}, true, false, false, false) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "extendedDynamicState without extension refused");
    EXPECT(probe_device(ctx.phys, {}, false, true, false, false) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "extendedDynamicState2 without extension refused");
    EXPECT(probe_device(ctx.phys, {kExtEd}, false, true, false, false) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "EDS2 feature with only EDS1 extension refused");
    EXPECT(probe_device(ctx.phys, {kExtEd}, false, false, false, false) ==
               VK_SUCCESS,
           "EDS1 extension with feature absent accepted");
    EXPECT(probe_device(ctx.phys, {kExtEd}, true, false, false, false) ==
               VK_SUCCESS,
           "EDS1 feature with extension accepted");
    EXPECT(probe_device(ctx.phys, {kExtEd}, false, false, false, false, false,
                        false) == VK_SUCCESS,
           "false feature bits do not require an extension");
    {
        std::vector<const char*> both{kExtEd, kExtEd2};
        EXPECT(probe_device(ctx.phys, both, true, false, false, false) ==
                   VK_SUCCESS,
               "EDS1 feature with both extensions accepted");
    }
    EXPECT(probe_device(ctx.phys, {kExtEd2}, false, true, true, false) ==
               VK_SUCCESS,
           "EDS2 dynamicState2+logicOp accepted with extension");
    EXPECT(probe_device(ctx.phys, {kExtEd2}, false, true, false, false) ==
               VK_SUCCESS,
           "EDS2 dynamicState2 alone accepted");
    EXPECT(probe_device(ctx.phys, {kExtEd2}, false, false, true, false) ==
               VK_SUCCESS,
           "EDS2 logicOp feature alone accepted with extension");
    EXPECT(probe_device(ctx.phys, {kExtEd2}, false, true, true, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "EDS2 patchControlPoints feature refused");
    EXPECT(probe_device(ctx.phys, {kExtEd, kExtEd2}, true, true, true, false,
                        true) == VK_SUCCESS,
           "direct pNext feature chain accepted");
    EXPECT(probe_device(ctx.phys, {kExtEd, kExtEd2}, true, true, true, false,
                        false, true) == VK_SUCCESS,
           "both EDS feature structs through Vulkan12-free chain accepted");
    EXPECT(probe_device(ctx.phys, {}, false, false, false, false, false, true,
                        true) == VK_ERROR_FEATURE_NOT_PRESENT,
           "vertexInputDynamicState requires its extension");
    EXPECT(probe_device(ctx.phys, {kExtVi}, false, false, false, false, false,
                        true, true) == VK_SUCCESS,
           "vertexInputDynamicState with extension accepted");
    EXPECT(probe_device(ctx.phys, {kExtVi}, false, false, false, false) ==
               VK_SUCCESS,
           "vertex input extension with feature absent accepted");
    {
        // Unsupported extensions must be refused loudly.
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* bad[] = {"VK_EXT_conservative_rasterization"};
        for (const char* ext : bad) {
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                       VK_ERROR_EXTENSION_NOT_PRESENT,
                   (std::string("unsupported extension refused: ") + ext)
                       .c_str());
        }
    }
    // VK_EXT_legacy_vertex_attributes: spec-1 metadata, standalone
    // feature/property queries, dependency/boolean gating and extension-only
    // devices.
    {
        const auto* e = find_ext(kExtLegacy);
        EXPECT(e && e->specVersion == 1 &&
                   VK_EXT_LEGACY_VERTEX_ATTRIBUTES_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_LEGACY_VERTEX_ATTRIBUTES_EXTENSION_NAME,
                               "VK_EXT_legacy_vertex_attributes") == 0,
               "VK_EXT_legacy_vertex_attributes advertised once at spec 1");
        VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT lp{};
        lp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &lp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(lp.nativeUnalignedPerformance == VK_FALSE,
               "nativeUnalignedPerformance truthfully reports false");
        VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT lf{};
        lf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &lf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(lf.legacyVertexAttributes == VK_TRUE,
               "legacyVertexAttributes standalone query true");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto probe_legacy = [&](const std::vector<const char*>& exts,
                                bool include_feature, VkBool32 value,
                                bool nested, VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
            f.legacyVertexAttributes = value;
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &f;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount =
                static_cast<uint32_t>(exts.size());
            dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
            if (include_feature)
                dci.pNext = nested ? static_cast<void*>(&wrap)
                                   : static_cast<void*>(&f);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        for (bool nested : {false, true}) {
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(probe_legacy({kExtLegacy, kExtVi}, true, VK_TRUE, nested,
                                &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes with dependency "
                            "accepted"
                          : "direct legacyVertexAttributes with dependency "
                            "accepted");
            if (d) vkDestroyDevice(d, nullptr);
            d = VK_NULL_HANDLE;
            EXPECT(probe_legacy({}, true, VK_TRUE, nested, &d) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes requires extension"
                          : "direct legacyVertexAttributes requires "
                            "extension");
            d = VK_NULL_HANDLE;
            EXPECT(probe_legacy({kExtLegacy}, true, VK_TRUE, nested, &d) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes requires dynamic "
                            "vertex input dependency extension"
                          : "direct legacyVertexAttributes requires dynamic "
                            "vertex input dependency extension");
            d = VK_NULL_HANDLE;
            EXPECT(probe_legacy({kExtLegacy, kExtVi}, true,
                                static_cast<VkBool32>(2), nested, &d) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested non-boolean legacyVertexAttributes "
                            "rejected"
                          : "direct non-boolean legacyVertexAttributes "
                            "rejected");
        }
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(probe_legacy({kExtLegacy}, false, VK_FALSE, false, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
               "legacy extension without dynamic vertex input dependency "
               "rejected");
        d = VK_NULL_HANDLE;
        EXPECT(probe_legacy({kExtLegacy, kExtVi}, false, VK_FALSE, false,
                            &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "legacy extension-only device accepted");
        if (d) vkDestroyDevice(d, nullptr);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Pipeline creation matrix, duplicates, unsupported states
// -----------------------------------------------------------------------------
const std::vector<VkDynamicState> kAllDynamicStates = {
    VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
    VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
    VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
    VK_DYNAMIC_STATE_LINE_WIDTH,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    VK_DYNAMIC_STATE_CULL_MODE,
    VK_DYNAMIC_STATE_FRONT_FACE,
    VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS,
    VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
    VK_DYNAMIC_STATE_DEPTH_BIAS,
    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
    VK_DYNAMIC_STATE_STENCIL_OP,
    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
    VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
    VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
    VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
    VK_DYNAMIC_STATE_LOGIC_OP_EXT,
    VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
    VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
    VK_DYNAMIC_STATE_SAMPLE_MASK_EXT,
    VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
    VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT,
    VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT,
    VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
    VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
    VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
    VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT,
    VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
};

bool test_pipeline_matrix(Ctx& ctx) {
    for (VkDynamicState state : kAllDynamicStates) {
        PipeSpec spec;
        spec.dyn = {state};
        if (state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT) {
            spec.viewport_count = 0;
            spec.vp = {0, 0, float(kW), float(kH), 0, 1};
        } else if (state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT) {
            spec.scissor_count = 0;
            spec.sc = {{0, 0}, {kW, kH}};
        }
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               ("dynamic state accepted: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec dup = spec;
        dup.dyn.push_back(state);
        VkPipeline pd = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, dup, VK_NULL_HANDLE, &pd) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   pd == VK_NULL_HANDLE,
               ("duplicate dynamic state rejected: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
    }
    // Legacy core state spellings still accepted, including explicit
    // viewport/scissor and count 0 on dynamic-count pipelines.
    {
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "legacy VIEWPORT/SCISSOR dynamic states accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec zero;
        zero.dyn = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                    VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        zero.viewport_count = 0;
        zero.scissor_count = 0;
        zero.null_state_arrays = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, zero, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "spec-required zero viewport/scissor counts accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec mixed = zero;
        mixed.dyn = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                     VK_DYNAMIC_STATE_SCISSOR};
        mixed.viewport_count = 0;
        mixed.scissor_count = 1;
        mixed.null_state_arrays = false;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, mixed, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "mixed dynamic viewport-count and static scissor accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec bad_count = zero;
        bad_count.viewport_count = 17;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad_count, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "viewport count 17 rejected");
    }
    const std::vector<VkDynamicState> unsupported = {
        VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT,
        VK_DYNAMIC_STATE_TESSELLATION_DOMAIN_ORIGIN_EXT,
        VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT,
        VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT,
        VK_DYNAMIC_STATE_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT,
        VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
        VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT,
    };
    for (VkDynamicState state : unsupported) {
        PipeSpec spec;
        spec.dyn = {state};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               ("unsupported dynamic state rejected: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
    }
    // Null/malformed dynamic-state create info.
    {
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_CULL_MODE};
        VkShaderModule vs = module(ctx, "depth_tri.vert.spv");
        VkShaderModule fs = module(ctx, "depth_tri.frag.spv");
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        VkVertexInputBindingDescription binding{0, sizeof(Vertex3),
                                                VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[2]{};
        attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
        attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &binding;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.scissorCount = 1;
        vps.pViewports = &spec.vp;
        vps.pScissors = &spec.sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.lineWidth = 1.0f;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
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
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
        pri.pColorAttachmentFormats = &fmt;
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 1;
        VkPipelineDynamicStateCreateInfo bad_dyn = dyn;
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.stageCount = 2;
        ci.pStages = st;
        ci.pVertexInputState = &vis;
        ci.pInputAssemblyState = &ias;
        ci.pViewportState = &vps;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pColorBlendState = &cbs;
        ci.layout = layout;
        ci.pNext = &pri;
        ci.pDynamicState = &dyn;
        VkPipeline p = VK_NULL_HANDLE;
        // Null array with count 1.
        dyn.pDynamicStates = nullptr;
        EXPECT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                         nullptr, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "null dynamic-state array rejected");
        // Bad sType.
        bad_dyn.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        VkDynamicState stt = VK_DYNAMIC_STATE_CULL_MODE;
        bad_dyn.pDynamicStates = &stt;
        ci.pDynamicState = &bad_dyn;
        p = VK_NULL_HANDLE;
        EXPECT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                         nullptr, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "bad dynamic-state sType rejected");
        // Bad flags.
        bad_dyn.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        bad_dyn.flags = 1;
        p = VK_NULL_HANDLE;
        EXPECT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                         nullptr, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "unsupported dynamic-state flags rejected");
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
    }
    // LOGIC_OP_EXT requires extendedDynamicState2LogicOp; create a core-only
    // device to verify both the feature gate and that core 1.3 dynamic states
    // still work without any extension/feature.
    {
        Ctx core;
        core.instance = ctx.instance;
        core.phys = ctx.phys;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.logicOp = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &feat;
        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(ctx.phys, &dci, nullptr, &dev) == VK_SUCCESS) {
            core.device = dev;
            vkGetDeviceQueue(dev, 0, 0, &core.queue);
            VkCommandPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pci.queueFamilyIndex = 0;
            VK_CHECK(vkCreateCommandPool(dev, &pci, nullptr, &core.pool));
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = core.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &core.cb));
            PipeSpec spec;
            spec.dyn = {VK_DYNAMIC_STATE_CULL_MODE,
                        VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
                        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
                        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_pipe(core, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                       p != VK_NULL_HANDLE,
                   "core 1.3 EDS1/EDS2 states work without extensions");
            if (p) vkDestroyPipeline(core.device, p, nullptr);

            PipeSpec logic;
            logic.dyn = {VK_DYNAMIC_STATE_LOGIC_OP_EXT};
            p = VK_NULL_HANDLE;
            EXPECT(create_pipe(core, logic, VK_NULL_HANDLE, &p) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   "LOGIC_OP_EXT rejected without EDS2 logicOp feature");
            core.destroy();
        } else {
            EXPECT(false, "core-only probe device created");
        }
        core.device = VK_NULL_HANDLE;
        core.instance = VK_NULL_HANDLE;
        core.phys = VK_NULL_HANDLE;
    }
    return true;
}

bool test_missing_per_state(Ctx& ctx) {
    Target target;
    if (!create_target(ctx, Mode::DynamicRendering, VK_FORMAT_UNDEFINED, false,
                       &target))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) {
        destroy_target(ctx, &target);
        return false;
    }
    for (VkDynamicState state : kAllDynamicStates) {
        PipeSpec spec;
        spec.dyn = {state};
        if (state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
            spec.viewport_count = 0;
        else if (state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
            spec.scissor_count = 0;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &pipe) != VK_SUCCESS ||
            pipe == VK_NULL_HANDLE) {
            EXPECT(false, ("missing-state pipeline created: " +
                           std::to_string(static_cast<int>(state)))
                              .c_str());
            if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
            continue;
        }
        if (!begin_cb(ctx)) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            destroy_buffer(ctx, &vb);
            destroy_target(ctx, &target);
            return false;
        }
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, target, Mode::DynamicRendering, false, 1.0f,
                             0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, Mode::DynamicRendering);
        if (!submit(ctx)) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            destroy_buffer(ctx, &vb);
            destroy_target(ctx, &target);
            return false;
        }
        EXPECT(read_image(ctx, target.color) == clear_bytes(),
               ("missing dynamic state rejects draw: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
        vkDestroyPipeline(ctx.device, pipe, nullptr);
    }
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &target);
    return true;
}

// -----------------------------------------------------------------------------
// Helpers to call all dynamic-state setters
// -----------------------------------------------------------------------------
void set_equivalence_dynamic_state(Ctx& ctx, Buffer& vb) {
    VkCommandBuffer cb = ctx.cb;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    vkCmdSetViewportWithCountEXT(cb, 1, &vp);
    vkCmdSetScissorWithCountEXT(cb, 1, &sc);
    VkDeviceSize off = 0;
    VkDeviceSize stride = sizeof(Vertex3);
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, &vb.buffer, &off, nullptr, &stride);
    vkCmdSetLineWidth(cb, 1.0f);
    const float bc[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    vkCmdSetBlendConstants(cb, bc);
    vkCmdSetCullModeEXT(cb, VK_CULL_MODE_FRONT_BIT);
    vkCmdSetFrontFaceEXT(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetPrimitiveTopologyEXT(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetDepthTestEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthWriteEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthCompareOpEXT(cb, VK_COMPARE_OP_ALWAYS);
    vkCmdSetDepthBoundsTestEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthBounds(cb, 0.0f, 1.0f);
    vkCmdSetDepthBiasEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthBias(cb, 0.0f, 0.0f, 0.0f);
    vkCmdSetStencilTestEnableEXT(cb, VK_FALSE);
    vkCmdSetStencilOpEXT(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                         VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                         VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    vkCmdSetPrimitiveRestartEnableEXT(cb, VK_FALSE);
    vkCmdSetRasterizerDiscardEnableEXT(cb, VK_FALSE);
    vkCmdSetLogicOpEXT(cb, VK_LOGIC_OP_COPY);
    vkCmdSetDepthClampEnableEXT(cb, VK_FALSE);
    vkCmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
    VkSampleMask sample_mask = 1;
    vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, &sample_mask);
    vkCmdSetAlphaToCoverageEnableEXT(cb, VK_FALSE);
    vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
    vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
    VkBool32 blend_enable = VK_FALSE;
    vkCmdSetColorBlendEnableEXT(cb, 0, 1, &blend_enable);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.colorBlendOp = VK_BLEND_OP_ADD;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(cb, 0, 1, &eq);
    VkColorComponentFlags write_mask = 0xF;
    vkCmdSetColorWriteMaskEXT(cb, 0, 1, &write_mask);
    VkBool32 write_enable = VK_TRUE;
    vkCmdSetColorWriteEnableEXT(cb, 1, &write_enable);
    VkVertexInputBindingDescription2EXT vib{};
    vib.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
    vib.binding = 0;
    vib.stride = sizeof(Vertex3);
    vib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    vib.divisor = 1;
    VkVertexInputAttributeDescription2EXT via[2]{};
    via[0].sType =
        VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
    via[0].location = 0;
    via[0].binding = 0;
    via[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    via[0].offset = 0;
    via[1].sType =
        VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
    via[1].location = 1;
    via[1].binding = 0;
    via[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    via[1].offset = 12;
    vkCmdSetVertexInputEXT(cb, 1, &vib, 2, via);
}

void inject_invalid_setters(Ctx& ctx, Buffer& vb) {
    VkCommandBuffer cb = ctx.cb;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkViewport vps[2] = {vp, vp};
    VkRect2D scs[2] = {sc, sc};
    vkCmdSetViewportWithCountEXT(cb, 0, vps);
    vkCmdSetViewportWithCountEXT(cb, 17, vps);
    vkCmdSetViewportWithCountEXT(cb, 1, nullptr);
    VkViewport bad_vp = vp;
    bad_vp.width = -1.0f;
    vkCmdSetViewportWithCountEXT(cb, 1, &bad_vp);
    vkCmdSetScissorWithCountEXT(cb, 0, scs);
    vkCmdSetScissorWithCountEXT(cb, 17, scs);
    vkCmdSetScissorWithCountEXT(cb, 1, nullptr);
    VkRect2D bad_sc = sc;
    bad_sc.extent = {0, 0};
    vkCmdSetScissorWithCountEXT(cb, 1, &bad_sc);
    vkCmdSetCullModeEXT(cb, static_cast<VkCullModeFlags>(0x10));
    vkCmdSetFrontFaceEXT(cb, static_cast<VkFrontFace>(7));
    vkCmdSetPrimitiveTopologyEXT(cb,
                                 VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
    vkCmdSetDepthCompareOpEXT(cb, static_cast<VkCompareOp>(99));
    vkCmdSetDepthBounds(cb, 0.9f, 0.2f);
    vkCmdSetDepthBounds(cb, -1.0f, 2.0f);
    vkCmdSetDepthBounds(cb, std::nanf(""), 1.0f);
    vkCmdSetDepthBias(cb, 1.0f, 0.0f, 1.0f);
    vkCmdSetDepthBias(cb, 1.0f, -1.0f, 0.0f);
    vkCmdSetDepthBias(cb, std::nanf(""), 0.0f, 0.0f);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      static_cast<VkStencilOp>(99), VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, static_cast<VkCompareOp>(99));
    vkCmdSetStencilOp(cb, static_cast<VkStencilFaceFlags>(0),
                      VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilCompareMask(cb, static_cast<VkStencilFaceFlags>(0), 0);
    vkCmdSetStencilWriteMask(cb, static_cast<VkStencilFaceFlags>(0x4), 0);
    vkCmdSetStencilReference(cb, static_cast<VkStencilFaceFlags>(0), 0);
    vkCmdSetLineWidth(cb, 0.5f);
    vkCmdSetLineWidth(cb, 9.0f);
    vkCmdSetLineWidth(cb, std::nanf(""));
    vkCmdSetBlendConstants(cb, nullptr);
    vkCmdSetLogicOpEXT(cb, static_cast<VkLogicOp>(99));
    VkSampleMask bad_mask = 0;
    vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, nullptr);
    vkCmdSetSampleMaskEXT(cb, static_cast<VkSampleCountFlagBits>(0),
                          &bad_mask);
    VkPolygonMode bad_poly = static_cast<VkPolygonMode>(99);
    vkCmdSetPolygonModeEXT(cb, bad_poly);
    VkBool32 blend_enable = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(cb, 0, 1, nullptr);
    vkCmdSetColorBlendEnableEXT(cb, 4, 1, &blend_enable);
    vkCmdSetColorBlendEnableEXT(cb, 3, 2, &blend_enable);
    VkColorBlendEquationEXT bad_eq{};
    bad_eq.srcColorBlendFactor = static_cast<VkBlendFactor>(99);
    bad_eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    bad_eq.colorBlendOp = VK_BLEND_OP_ADD;
    bad_eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    bad_eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    bad_eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(cb, 0, 1, &bad_eq);
    vkCmdSetColorBlendEquationEXT(cb, 0, 1, nullptr);
    VkColorComponentFlags bad_write_mask = 0x1F;
    vkCmdSetColorWriteMaskEXT(cb, 0, 1, &bad_write_mask);
    vkCmdSetColorWriteMaskEXT(cb, 0, 1, nullptr);
    VkBool32 bad_write_enables[5] = {VK_TRUE, VK_TRUE, VK_TRUE, VK_TRUE,
                                     VK_TRUE};
    vkCmdSetColorWriteEnableEXT(cb, 5, bad_write_enables);
    vkCmdSetColorWriteEnableEXT(cb, 1, nullptr);
    VkRect2D bad_plain_sc = sc;
    bad_plain_sc.offset.x = -1;
    vkCmdSetViewport(cb, 0, 1, &bad_vp);
    vkCmdSetScissor(cb, 0, 1, &bad_plain_sc);

    VkDeviceSize off = 0;
    VkDeviceSize bad_strides[2] = {0, 2049};
    VkDeviceSize good_stride = sizeof(Vertex3);
    VkDeviceSize stride0 = 0;
    VkDeviceSize stride2049 = 2049;
    VkDeviceSize size = VK_WHOLE_SIZE;
    // Invalid pStrides/pSizes/binding arrays must not corrupt the valid
    // binding and stride set earlier.
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, &vb.buffer, &off, nullptr, &stride0);
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, &vb.buffer, &off, nullptr,
                               &stride2049);
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, &vb.buffer, &off, &size,
                               &good_stride);
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, nullptr, &off, nullptr,
                               &good_stride);
    vkCmdBindVertexBuffers2EXT(cb, 0, 1, &vb.buffer, nullptr, nullptr,
                               &good_stride);
    vkCmdBindVertexBuffers2EXT(cb, 4, 1, &vb.buffer, &off, nullptr,
                               &good_stride);
    vkCmdBindVertexBuffers2EXT(cb, 0, 5, &vb.buffer, &off, nullptr,
                               bad_strides);
}

// -----------------------------------------------------------------------------
// Equivalence across RenderPass/dynamic rendering + static fallback
// -----------------------------------------------------------------------------
bool test_equivalence(Ctx& ctx, Mode mode, const char* prefix) {
    Target target;
    if (!create_target(ctx, mode, VK_FORMAT_D24_UNORM_S8_UINT, true,
                       &target))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.4f, 0.0f, 1.0f, 0.0f, &vb)) return false;

    PipeSpec ref_spec;
    ref_spec.use_ds = true;
    ref_spec.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    ref_spec.stencil_format = VK_FORMAT_D24_UNORM_S8_UINT;
    VkPipeline ref_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, ref_spec, target.rp, &ref_pipe) != VK_SUCCESS) {
        EXPECT(false, "static reference pipeline created");
        return false;
    }

    PipeSpec dyn_spec;
    dyn_spec.dyn = kAllDynamicStates;
    dyn_spec.viewport_count = 0;
    dyn_spec.scissor_count = 0;
    dyn_spec.null_state_arrays = true;
    dyn_spec.binding_stride = 32;
    dyn_spec.line_width = 2.0f;
    dyn_spec.cull_mode =
        static_cast<VkCullModeFlags>(VK_CULL_MODE_FRONT_BIT |
                                     VK_CULL_MODE_BACK_BIT);
    dyn_spec.front_face = VK_FRONT_FACE_CLOCKWISE;
    dyn_spec.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    dyn_spec.primitive_restart = true;
    dyn_spec.depth_bias_enable = true;
    dyn_spec.depth_bias_constant = -1000000.0f;
    dyn_spec.use_ds = true;
    dyn_spec.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    dyn_spec.stencil_format = VK_FORMAT_D24_UNORM_S8_UINT;
    dyn_spec.ds.depthTestEnable = VK_TRUE;
    dyn_spec.ds.depthWriteEnable = VK_TRUE;
    dyn_spec.ds.depthCompareOp = VK_COMPARE_OP_NEVER;
    dyn_spec.ds.depthBoundsTestEnable = VK_TRUE;
    dyn_spec.ds.minDepthBounds = 0.8f;
    dyn_spec.ds.maxDepthBounds = 0.9f;
    dyn_spec.ds.stencilTestEnable = VK_TRUE;
    dyn_spec.ds.front.compareOp = VK_COMPARE_OP_NEVER;
    dyn_spec.ds.front.compareMask = 0xFF;
    dyn_spec.ds.front.writeMask = 0xFF;
    dyn_spec.ds.back = dyn_spec.ds.front;
    VkPipeline dyn_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, dyn_spec, target.rp, &dyn_pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic equivalence pipeline created");
        return false;
    }

    auto record_draw = [&](VkPipeline pipe, Buffer& buf, bool is_dynamic) {
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, target, mode, true, 0.5f, 0x00, &ca, &da,
                             &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        if (is_dynamic) {
            set_equivalence_dynamic_state(ctx, buf);
            inject_invalid_setters(ctx, buf);
        } else {
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &buf.buffer, &off);
        }
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
    };

    if (!begin_cb(ctx)) return false;
    record_draw(ref_pipe, vb, false);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> ref_img = read_image(ctx, target.color);
    EXPECT(all_pixels_are(ref_img, 0, 255, 0, 255),
           "static reference renders full green quad");
    dump_image((std::string(prefix) + "_static.bin").c_str(), ref_img);

    if (!begin_cb(ctx)) return false;
    record_draw(dyn_pipe, vb, true);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> dyn_img = read_image(ctx, target.color);
    EXPECT(all_pixels_are(dyn_img, 0, 255, 0, 255),
           "dynamic pipeline renders full green quad with conflicting static "
           "values");
    EXPECT(dyn_img == ref_img,
           "dynamic state snapshot matches the static reference byte-exact");
    dump_image((std::string(prefix) + "_dynamic.bin").c_str(), dyn_img);

    if (!rtl_subset()) {
        // Missing required dynamic state rejects the draw and leaves clear.
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, target, mode, true, 0.5f, 0x00, &ca, &da,
                             &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(read_image(ctx, target.color) == clear_bytes(),
               "missing dynamic state rejects the draw leaving clear");
    }

    vkDestroyPipeline(ctx.device, ref_pipe, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &target);
    return true;
}

// -----------------------------------------------------------------------------
// Cull mode + front face
// -----------------------------------------------------------------------------
bool test_cull_front(Ctx& ctx, Mode mode, bool dump) {
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    Target target;
    if (!create_target(ctx, mode, VK_FORMAT_UNDEFINED, false, &target))
        return false;
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, target.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic cull/front pipeline created");
        destroy_target(ctx, &target);
        destroy_buffer(ctx, &vb);
        return false;
    }
    auto draw_case = [&](VkCullModeFlags cull, VkFrontFace face,
                         std::vector<uint8_t>* img, const char* dump_name) {
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, target, mode, false, 1.0f, 0, &ca, &da, &sa,
                             &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdSetCullModeEXT(ctx.cb, cull);
        vkCmdSetFrontFaceEXT(ctx.cb, face);
        if (dump) {
            // Invalid setter values must be ignored and preserve valid state.
            vkCmdSetCullModeEXT(ctx.cb, static_cast<VkCullModeFlags>(0x10));
            vkCmdSetFrontFaceEXT(ctx.cb, static_cast<VkFrontFace>(7));
        }
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        *img = read_image(ctx, target.color);
        if (dump) dump_image(dump_name, *img);
        return true;
    };
    std::vector<uint8_t> front_ccw, front_cw;
    if (!draw_case(VK_CULL_MODE_FRONT_BIT,
                   VK_FRONT_FACE_COUNTER_CLOCKWISE, &front_ccw,
                   "cull_front_ccw.bin")) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_target(ctx, &target);
        destroy_buffer(ctx, &vb);
        return false;
    }
    // The quad triangles are back-facing under the CCW convention used by
    // the bounded rasterizer; cull FRONT keeps them initially.
    EXPECT(all_pixels_are(front_ccw, 0, 255, 0, 255),
           "dynamic cull FRONT + CCW front face keeps the quad");
    // Swap front face to CW so the same triangles become front-facing and
    // cull FRONT removes them.
    if (!draw_case(VK_CULL_MODE_FRONT_BIT, VK_FRONT_FACE_CLOCKWISE, &front_cw,
                   "cull_front_cw.bin")) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_target(ctx, &target);
        destroy_buffer(ctx, &vb);
        return false;
    }
    EXPECT(front_cw == clear_bytes(),
           "dynamic front face CLOCKWISE makes the quad cullable by FRONT");
    EXPECT(front_ccw != front_cw,
           "dynamic cull/front-face changes the rendered output");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_target(ctx, &target);
    destroy_buffer(ctx, &vb);
    return true;
}

// -----------------------------------------------------------------------------
// Depth test/write/compare/bounds (+ bias enable/values)
// -----------------------------------------------------------------------------
bool test_depth_dynamic(Ctx& ctx, Mode mode, bool dump) {
    Target target;
    if (!create_target(ctx, mode, VK_FORMAT_D32_SFLOAT, false, &target))
        return false;
    Buffer halves, blue_half;
    if (!make_halves(ctx, 0.4f, 0.6f, 0.0f, 1.0f, 0.0f, &halves) ||
        !make_left_half(ctx, 0.45f, 0.0f, 0.0f, 1.0f, &blue_half))
        return false;
    PipeSpec spec;
    spec.dyn = {
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    spec.use_ds = true;
    spec.depth_format = VK_FORMAT_D32_SFLOAT;
    // Conflicting static depth state: if any dynamic setter is not applied
    // the draw writes nothing.
    spec.ds.depthTestEnable = VK_FALSE;
    spec.ds.depthWriteEnable = VK_FALSE;
    spec.ds.depthCompareOp = VK_COMPARE_OP_NEVER;
    spec.ds.depthBoundsTestEnable = VK_TRUE;
    spec.ds.minDepthBounds = 0.8f;
    spec.ds.maxDepthBounds = 0.9f;
    spec.depth_bias_enable = true;
    spec.depth_bias_constant = -1000000.0f;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, target.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth pipeline created");
        return false;
    }
    if (!begin_cb(ctx)) return false;
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    begin_rendering_mode(ctx, target, mode, false, 0.9f, 0, &ca, &da, &sa,
                         &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    auto set_common = [&](VkBool32 write_enable) {
        vkCmdSetDepthTestEnableEXT(ctx.cb, VK_TRUE);
        vkCmdSetDepthWriteEnableEXT(ctx.cb, write_enable);
        vkCmdSetDepthCompareOpEXT(ctx.cb, VK_COMPARE_OP_LESS);
        vkCmdSetDepthBoundsTestEnableEXT(ctx.cb, VK_TRUE);
        vkCmdSetDepthBounds(ctx.cb, 0.3f, 0.5f);
        vkCmdSetDepthBiasEnableEXT(ctx.cb, VK_FALSE);
        vkCmdSetDepthBias(ctx.cb, 0.0f, 0.0f, 0.0f);
        if (dump) {
            vkCmdSetDepthCompareOpEXT(ctx.cb,
                                      static_cast<VkCompareOp>(99));
            vkCmdSetDepthBounds(ctx.cb, 0.9f, 0.2f);
            vkCmdSetDepthBias(ctx.cb, 1.0f, 0.0f, 1.0f);
            vkCmdSetDepthBias(ctx.cb, 1.0f, -1.0f, 0.0f);
        }
    };
    set_common(VK_TRUE);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &halves.buffer, &off);
    // Left z=0.4 passes compare+bounds and writes depth; right z=0.6 fails
    // bounds (but would pass compare against clear 0.9).
    vkCmdDraw(ctx.cb, 12, 1, 0, 0);
    // Blue left z=0.45 is rejected by the stored 0.4 depth when write worked.
    set_common(VK_FALSE);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &blue_half.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    end_rendering_mode(ctx, mode);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> img = read_image(ctx, target.color);
    bool ok = true;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const uint8_t* p = &img[(static_cast<size_t>(y) * kW + x) * 4];
            if (x < kW / 2) {
                if (p[0] != 0 || p[1] != 255 || p[2] != 0 || p[3] != 255)
                    ok = false;
            } else {
                const auto clear = clear_bytes();
                if (std::memcmp(p, &clear[0], 4) != 0) ok = false;
            }
        }
    }
    EXPECT(ok, "dynamic depth test/write/compare/bounds produce left green / "
               "right clear");
    if (dump) dump_image("depth_dynamic.bin", img);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &halves);
    destroy_buffer(ctx, &blue_half);
    destroy_target(ctx, &target);
    return true;
}

bool test_depth_bias_dynamic(Ctx& ctx, Mode mode) {
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_D32_SFLOAT, false, &t)) return false;
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
                VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
                VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
                VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
                VK_DYNAMIC_STATE_DEPTH_BIAS};
    spec.use_ds = true;
    spec.depth_format = VK_FORMAT_D32_SFLOAT;
    spec.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, t.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth bias pipeline created");
        destroy_target(ctx, &t);
        destroy_buffer(ctx, &vb);
        return false;
    }
    auto run = [&](bool bias_enable, std::vector<uint8_t>* out) -> bool {
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 0.49f, 0, &ca, &da, &sa,
                             &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdSetDepthTestEnableEXT(ctx.cb, VK_TRUE);
        vkCmdSetDepthWriteEnableEXT(ctx.cb, VK_FALSE);
        vkCmdSetDepthCompareOpEXT(ctx.cb, VK_COMPARE_OP_LESS);
        vkCmdSetDepthBiasEnableEXT(ctx.cb, bias_enable ? VK_TRUE : VK_FALSE);
        vkCmdSetDepthBias(ctx.cb, -1000000.0f, 0.0f, 0.0f);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        *out = read_image(ctx, t.color);
        return true;
    };
    std::vector<uint8_t> biased, unbiased;
    bool ok = run(true, &biased) && run(false, &unbiased);
    if (ok) {
        EXPECT(all_pixels_are(biased, 0, 255, 0, 255),
               "dynamic depth bias enable+constant makes z=0.5 pass LESS");
        EXPECT(unbiased == clear_bytes(),
               "dynamic depth bias disable restores unbiased compare failure");
    }
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_target(ctx, &t);
    destroy_buffer(ctx, &vb);
    return ok;
}

bool test_depth_bias_control_dynamic(Ctx& ctx, Mode mode) {
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_D32_SFLOAT, false, &t)) return false;
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
                VK_DYNAMIC_STATE_DEPTH_BIAS};
    spec.use_ds = true;
    spec.depth_format = VK_FORMAT_D32_SFLOAT;
    spec.ds.depthTestEnable = VK_TRUE;
    spec.ds.depthWriteEnable = VK_FALSE;
    spec.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, t.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic depth bias control pipeline created");
        destroy_target(ctx, &t);
        destroy_buffer(ctx, &vb);
        return false;
    }
    auto run = [&](int mode_sel, std::vector<uint8_t>* out) -> bool {
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 0.49f, 0, &ca, &da, &sa,
                             &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdSetDepthBiasEnable(ctx.cb, VK_TRUE);
        VkDepthBiasInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT;
        info.depthBiasConstantFactor = -0.125f;
        VkDepthBiasRepresentationInfoEXT rep{};
        rep.sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT;
        rep.depthBiasRepresentation =
            mode_sel == 0
                ? VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT
                : VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT;
        info.pNext = &rep;
        vkCmdSetDepthBias2EXT(ctx.cb, &info);
        if (mode_sel == 2) {
            // Core setter resets the representation to FORMAT/false.
            vkCmdSetDepthBias(ctx.cb, -0.125f, 0.0f, 0.0f);
        }
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        *out = read_image(ctx, t.color);
        return true;
    };
    std::vector<uint8_t> fmt_img, float_img, reset_img;
    bool ok = run(0, &fmt_img) && run(1, &float_img) && run(2, &reset_img);
    if (ok) {
        EXPECT(fmt_img == clear_bytes(),
               "FORMAT dynamic depth bias control stays small at z=0.5");
        EXPECT(all_pixels_are(float_img, 0, 255, 0, 255),
               "FLOAT dynamic depth bias control shifts z=0.5 past LESS");
        EXPECT(reset_img == clear_bytes(),
               "core vkCmdSetDepthBias resets dynamic representation");
    }
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_target(ctx, &t);
    destroy_buffer(ctx, &vb);
    return ok;
}

// -----------------------------------------------------------------------------
// Stencil test enable/op/masks/reference
// -----------------------------------------------------------------------------
bool test_stencil_dynamic(Ctx& ctx, Mode mode) {
    Target target;
    if (!create_target(ctx, mode, VK_FORMAT_D24_UNORM_S8_UINT, true,
                       &target))
        return false;
    Buffer green, blue;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &green) ||
        !make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &blue))
        return false;
    PipeSpec spec;
    spec.dyn = {
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };
    spec.use_ds = true;
    spec.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.stencil_format = VK_FORMAT_D24_UNORM_S8_UINT;
    spec.ds.stencilTestEnable = VK_FALSE;
    spec.ds.front.compareOp = VK_COMPARE_OP_NEVER;
    spec.ds.back = spec.ds.front;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, target.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic stencil pipeline created");
        return false;
    }
    if (!begin_cb(ctx)) return false;
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    begin_rendering_mode(ctx, target, mode, true, 1.0f, 0x00, &ca, &da, &sa,
                         &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    // Draw green, replacing stencil with 0xA0 through write mask 0xF0.
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &green.buffer, &off);
    vkCmdSetStencilTestEnableEXT(ctx.cb, VK_TRUE);
    vkCmdSetStencilOpEXT(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                         VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE,
                         VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
    vkCmdSetStencilCompareMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xF0);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xA0);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    // Draw blue only when stencil equals 0xA0; write mask 0 leaves it alone.
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &blue.buffer, &off);
    vkCmdSetStencilOpEXT(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                         VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                         VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL);
    vkCmdSetStencilCompareMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFF);
    vkCmdSetStencilWriteMask(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0x00);
    vkCmdSetStencilReference(ctx.cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xA0);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    end_rendering_mode(ctx, mode);
    if (!submit(ctx)) return false;
    EXPECT(all_pixels_are(read_image(ctx, target.color), 0, 0, 255, 255),
           "dynamic stencil op/write-mask/reference/masks gate second blue "
           "draw");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &green);
    destroy_buffer(ctx, &blue);
    destroy_target(ctx, &target);
    return true;
}

// -----------------------------------------------------------------------------
// Rasterizer discard
// -----------------------------------------------------------------------------
bool test_rasterizer_discard_dynamic(Ctx& ctx, Mode mode) {
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_UNDEFINED, false, &t)) return false;
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, t.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic rasterizer discard pipeline created");
        destroy_target(ctx, &t);
        destroy_buffer(ctx, &vb);
        return false;
    }
    auto run = [&](bool discard) -> std::vector<uint8_t> {
        std::vector<uint8_t> out;
        if (!begin_cb(ctx)) return out;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        vkCmdSetRasterizerDiscardEnableEXT(ctx.cb,
                                          discard ? VK_TRUE : VK_FALSE);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (submit(ctx)) out = read_image(ctx, t.color);
        return out;
    };
    const std::vector<uint8_t> discarded = run(true);
    const std::vector<uint8_t> drawn = run(false);
    EXPECT(discarded == clear_bytes(),
           "dynamic rasterizer discard TRUE suppresses the draw");
    EXPECT(all_pixels_are(drawn, 0, 255, 0, 255),
           "dynamic rasterizer discard FALSE rasterizes the draw");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_target(ctx, &t);
    destroy_buffer(ctx, &vb);
    return true;
}

// -----------------------------------------------------------------------------
// Logic op dynamic state (EDS2 logicOp feature)
// -----------------------------------------------------------------------------
bool test_logic_op_dynamic(Ctx& ctx, Mode mode, bool dump) {
    Target target;
    if (!create_target(ctx, mode, VK_FORMAT_UNDEFINED, false, &target))
        return false;
    Buffer blue;
    if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &blue)) return false;
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_LOGIC_OP_EXT};
    spec.logic_op_enable = true;
    // With LOGIC_OP_EXT dynamic the static logicOp is ignored (and may be
    // invalid); creation must still succeed.
    spec.logic_op = static_cast<VkLogicOp>(99);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, target.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic logic op pipeline created");
        destroy_target(ctx, &target);
        destroy_buffer(ctx, &blue);
        return false;
    }
    if (!begin_cb(ctx)) return false;
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    // Red clear: stored 0xFF0000FF; blue source 0xFFFF0000; XOR -> magenta.
    const float red_clear[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    begin_rendering_mode(ctx, target, mode, false, 1.0f, 0, &ca, &da, &sa,
                         &ri, red_clear);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &blue.buffer, &off);
    vkCmdSetLogicOpEXT(ctx.cb, VK_LOGIC_OP_XOR);
    if (dump)
        vkCmdSetLogicOpEXT(ctx.cb, static_cast<VkLogicOp>(99));
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    end_rendering_mode(ctx, mode);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> img = read_image(ctx, target.color);
    bool ok = true;
    for (size_t i = 0; i < img.size(); i += 4) {
        if (img[i] != 255 || img[i + 1] != 0 || img[i + 2] != 255 ||
            img[i + 3] != 0)
            ok = false;
    }
    EXPECT(ok, "dynamic logicOp XOR combines stored red with blue source");
    if (dump) dump_image("logic_op_xor.bin", img);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_buffer(ctx, &blue);
    destroy_target(ctx, &target);
    return true;
}

// -----------------------------------------------------------------------------
// Topology / primitive restart / vertex stride output differences
// -----------------------------------------------------------------------------
bool test_topology_restart_stride(Ctx& ctx, Mode mode) {
    Buffer quad;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &quad)) return false;
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_UNDEFINED, false, &t)) return false;

    // Packed 32-byte records with a color offset of 12: dynamic stride 32
    // renders the green quad, while the conflicting stride 24 reinterprets the
    // record padding as vertex data and changes the output.
    std::vector<uint8_t> padded(6 * 32, 0);
    const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                           {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        float pos[3] = {q[i][0], q[i][1], 0.5f};
        float col[3] = {0.0f, 1.0f, 0.0f};
        float pad[2] = {0.75f, -0.25f};
        std::memcpy(&padded[i * 32 + 0], pos, 12);
        std::memcpy(&padded[i * 32 + 12], col, 12);
        std::memcpy(&padded[i * 32 + 24], pad, 8);
    }
    Buffer padded_vb = make_buffer(ctx, padded.data(), padded.size(),
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    PipeSpec stride_spec;
    stride_spec.dyn = {VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
    stride_spec.binding_stride = sizeof(Vertex3);
    VkPipeline stride_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, stride_spec, t.rp, &stride_pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic stride pipeline created");
        destroy_buffer(ctx, &padded_vb);
        destroy_buffer(ctx, &quad);
        destroy_target(ctx, &t);
        return false;
    }
    auto draw_stride = [&](VkDeviceSize stride) -> std::vector<uint8_t> {
        std::vector<uint8_t> out;
        if (!begin_cb(ctx)) return out;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, stride_pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers2EXT(ctx.cb, 0, 1, &padded_vb.buffer, &off,
                                   nullptr, &stride);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (submit(ctx)) out = read_image(ctx, t.color);
        return out;
    };
    if (!rtl_subset()) {
        const std::vector<uint8_t> stride32 = draw_stride(32);
        EXPECT(all_pixels_are(stride32, 0, 255, 0, 255),
               "dynamic padded stride 32 renders the green quad");
        const std::vector<uint8_t> stride24 = draw_stride(24);
        EXPECT(stride24 != stride32,
               "dynamic vertex stride changes the fetched vertex "
               "stream/output");
    }

    // Topology output difference: a 3-vertex triangle vs point list.
    PipeSpec topo_spec;
    topo_spec.dyn = {VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                     VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
    VkPipeline topo_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, topo_spec, t.rp, &topo_pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic topology pipeline created");
        vkDestroyPipeline(ctx.device, stride_pipe, nullptr);
        destroy_buffer(ctx, &padded_vb);
        destroy_buffer(ctx, &quad);
        destroy_target(ctx, &t);
        return false;
    }
    auto draw_topology = [&](VkPrimitiveTopology topology,
                             uint32_t count) -> std::vector<uint8_t> {
        std::vector<uint8_t> out;
        if (!begin_cb(ctx)) return out;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, topo_pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad.buffer, &off);
        vkCmdSetPrimitiveTopologyEXT(ctx.cb, topology);
        vkCmdSetPrimitiveRestartEnableEXT(ctx.cb, VK_FALSE);
        vkCmdDraw(ctx.cb, count, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (submit(ctx)) out = read_image(ctx, t.color);
        return out;
    };
    if (!rtl_subset()) {
        const std::vector<uint8_t> tri_img =
            draw_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 3);
        const std::vector<uint8_t> point_img =
            draw_topology(VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 3);
        EXPECT(tri_img != point_img,
               "dynamic primitive topology changes the rasterized output");
        EXPECT(tri_img != clear_bytes() && point_img != clear_bytes(),
               "dynamic triangle/point topologies both produce visible "
               "fragments");
        const std::vector<uint8_t> tri_list_b =
            draw_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 6);
        EXPECT(all_pixels_are(tri_list_b, 0, 255, 0, 255),
               "dynamic TRIANGLE_LIST renders the full quad");
    }

    // Primitive restart on a dynamic TRIANGLE_STRIP indexed draw.  Strip
    // vertices use zig-zag order so the two triangles cover the full quad.
    Vertex3 strip_v[4]{};
    const float sq[4][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        strip_v[i].pos[0] = sq[i][0];
        strip_v[i].pos[1] = sq[i][1];
        strip_v[i].pos[2] = 0.5f;
        strip_v[i].color[0] = 0.0f;
        strip_v[i].color[1] = 1.0f;
        strip_v[i].color[2] = 0.0f;
    }
    Buffer strip_vb = make_buffer(ctx, strip_v, sizeof strip_v,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    const uint16_t indices[9] = {0, 1, 2, 3, 0xFFFF, 0, 1, 2, 3};
    Buffer idx = make_buffer(ctx, indices, sizeof indices,
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    if (!begin_cb(ctx)) return false;
    VkRenderingAttachmentInfo ca{}, da{}, sa{};
    VkRenderingInfo ri{};
    begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, topo_pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &strip_vb.buffer, &off);
    vkCmdBindIndexBuffer(ctx.cb, idx.buffer, 0, VK_INDEX_TYPE_UINT16);
    vkCmdSetPrimitiveTopologyEXT(ctx.cb,
                                 VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    vkCmdSetPrimitiveRestartEnableEXT(ctx.cb, VK_TRUE);
    vkCmdDrawIndexed(ctx.cb, 9, 1, 0, 0, 0);
    end_rendering_mode(ctx, mode);
    if (!submit(ctx)) return false;
    const std::vector<uint8_t> restart_img = read_image(ctx, t.color);
    dump_image("restart.bin", restart_img);
    EXPECT(all_pixels_are(restart_img, 0, 255, 0, 255),
           "dynamic triangle-strip + restart renders the full indexed quad");
    destroy_buffer(ctx, &strip_vb);

    if (!rtl_subset()) {
        // Non-strip restart and missing restart state reject loudly.
        if (!begin_cb(ctx)) return false;
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa,
                             &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, topo_pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad.buffer, &off);
        vkCmdSetPrimitiveTopologyEXT(ctx.cb,
                                     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        vkCmdSetPrimitiveRestartEnableEXT(ctx.cb, VK_TRUE);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(read_image(ctx, t.color) == clear_bytes(),
               "dynamic restart on non-strip topology rejected");

        if (!begin_cb(ctx)) return false;
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa,
                             &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, topo_pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &quad.buffer, &off);
        vkCmdSetPrimitiveTopologyEXT(ctx.cb,
                                     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(read_image(ctx, t.color) == clear_bytes(),
               "missing dynamic restart state rejected");
    }
    vkDestroyPipeline(ctx.device, stride_pipe, nullptr);
    vkDestroyPipeline(ctx.device, topo_pipe, nullptr);
    destroy_buffer(ctx, &idx);
    destroy_buffer(ctx, &padded_vb);
    destroy_buffer(ctx, &quad);
    destroy_target(ctx, &t);
    return true;
}

// -----------------------------------------------------------------------------
// VK_EXT_vertex_input_dynamic_state
// -----------------------------------------------------------------------------
bool test_vertex_input_dynamic(Ctx& ctx, Mode mode) {
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_UNDEFINED, false, &t)) {
        destroy_buffer(ctx, &vb);
        return false;
    }
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_VERTEX_INPUT_EXT};
    spec.null_vertex_input = true;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, t.rp, &pipe) != VK_SUCCESS) {
        EXPECT(false, "dynamic vertex input pipeline with null static state "
                      "created");
        destroy_target(ctx, &t);
        destroy_buffer(ctx, &vb);
        return false;
    }
    auto set_vi = [&](bool wrong_color_offset) {
        VkVertexInputBindingDescription2EXT b{};
        b.sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
        b.binding = 0;
        b.stride = sizeof(Vertex3);
        b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        b.divisor = 1;
        VkVertexInputAttributeDescription2EXT a[2]{};
        a[0].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        a[0].location = 0;
        a[0].binding = 0;
        a[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        a[0].offset = 0;
        a[1].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        a[1].location = 1;
        a[1].binding = 0;
        a[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        a[1].offset = wrong_color_offset ? 0 : 12;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &b, 2, a);
    };
    auto draw = [&](VkPipeline p, bool set_state, bool wrong_offset,
                    std::vector<uint8_t>* out) -> bool {
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        if (set_state) set_vi(wrong_offset);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        *out = read_image(ctx, t.color);
        return true;
    };
    std::vector<uint8_t> green;
    if (!draw(pipe, true, false, &green)) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        destroy_target(ctx, &t);
        destroy_buffer(ctx, &vb);
        return false;
    }
    dump_image("vertex_input_dynamic.bin", green);
    EXPECT(all_pixels_are(green, 0, 255, 0, 255),
           "dynamic vertex input state renders the green quad with null "
           "static pVertexInputState");
    if (!rtl_subset()) {
        std::vector<uint8_t> missing;
        if (!draw(pipe, false, false, &missing)) return false;
        EXPECT(missing == clear_bytes(),
               "missing dynamic vertex input state rejects the draw");
        std::vector<uint8_t> changed;
        if (!draw(pipe, true, true, &changed)) return false;
        EXPECT(changed != green,
               "dynamic vertex attribute offset changes the rendered output");
        // A conflicting valid static vertex-input layout must be ignored
        // when VK_DYNAMIC_STATE_VERTEX_INPUT_EXT is declared.
        PipeSpec conflict = spec;
        conflict.null_vertex_input = false;
        conflict.conflicting_vertex_input = true;
        VkPipeline cpipe = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, conflict, t.rp, &cpipe) == VK_SUCCESS &&
                   cpipe != VK_NULL_HANDLE,
               "dynamic vertex input ignores conflicting static layout");
        if (cpipe) {
            std::vector<uint8_t> cgreen;
            if (!draw(cpipe, true, false, &cgreen)) return false;
            EXPECT(all_pixels_are(cgreen, 0, 255, 0, 255),
                   "dynamic vertex input overrides conflicting static "
                   "layout");
            vkDestroyPipeline(ctx.device, cpipe, nullptr);
        }
        // Multiple dynamic vertex bindings/attributes (same backing buffer
        // bound on bindings 0 and 1 with per-binding attribute selection).
        {
            VkPipeline mp = VK_NULL_HANDLE;
            if (create_pipe(ctx, spec, t.rp, &mp) == VK_SUCCESS) {
                if (!begin_cb(ctx)) return false;
                VkRenderingAttachmentInfo ca{}, da{}, sa{};
                VkRenderingInfo ri{};
                begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da,
                                     &sa, &ri);
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  mp);
                VkBuffer bufs[2] = {vb.buffer, vb.buffer};
                VkDeviceSize offs[2] = {0, 0};
                vkCmdBindVertexBuffers(ctx.cb, 0, 2, bufs, offs);
                VkVertexInputBindingDescription2EXT b[2]{};
                for (int i = 0; i < 2; ++i) {
                    b[i].sType =
                        VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
                    b[i].binding = static_cast<uint32_t>(i);
                    b[i].stride = sizeof(Vertex3);
                    b[i].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
                    b[i].divisor = 1;
                }
                VkVertexInputAttributeDescription2EXT ma[2]{};
                ma[0].sType =
                    VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                ma[0].location = 0;
                ma[0].binding = 0;
                ma[0].format = VK_FORMAT_R32G32B32_SFLOAT;
                ma[0].offset = 0;
                ma[1].sType =
                    VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                ma[1].location = 1;
                ma[1].binding = 1;
                ma[1].format = VK_FORMAT_R32G32B32_SFLOAT;
                ma[1].offset = 12;
                vkCmdSetVertexInputEXT(ctx.cb, 2, b, 2, ma);
                vkCmdDraw(ctx.cb, 6, 1, 0, 0);
                end_rendering_mode(ctx, mode);
                if (!submit(ctx)) return false;
                EXPECT(all_pixels_are(read_image(ctx, t.color), 0, 255, 0,
                                      255),
                       "dynamic vertex input supports multiple bindings");
                vkDestroyPipeline(ctx.device, mp, nullptr);
            } else {
                EXPECT(false, "multiple-binding dynamic pipeline created");
            }
        }
        // Invalid setter arguments are atomic and preserve prior dynamic
        // vertex input state.
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        set_vi(false);
        VkVertexInputBindingDescription2EXT bad_b{};
        bad_b.sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
        bad_b.binding = 0;
        bad_b.stride = sizeof(Vertex3);
        bad_b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        bad_b.divisor = 1;
        VkVertexInputAttributeDescription2EXT valid_a[2]{};
        valid_a[0].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        valid_a[0].location = 0;
        valid_a[0].binding = 0;
        valid_a[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        valid_a[0].offset = 0;
        valid_a[1].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        valid_a[1].location = 1;
        valid_a[1].binding = 0;
        valid_a[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        valid_a[1].offset = 12;
        vkCmdSetVertexInputEXT(ctx.cb, 1, nullptr, 2, valid_a);
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, nullptr);
        vkCmdSetVertexInputEXT(ctx.cb, 17, &bad_b, 0, nullptr);
        VkVertexInputBindingDescription2EXT bad_st = bad_b;
        bad_st.stride = 2049;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_st, 2, valid_a);
        VkVertexInputBindingDescription2EXT zero_b = bad_b;
        zero_b.stride = 0;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &zero_b, 2, valid_a);
        VkVertexInputBindingDescription2EXT dup_b[2] = {bad_b, bad_b};
        vkCmdSetVertexInputEXT(ctx.cb, 2, dup_b, 2, valid_a);
        VkVertexInputBindingDescription2EXT bad_rate = bad_b;
        bad_rate.inputRate = static_cast<VkVertexInputRate>(7);
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_rate, 2, valid_a);
        VkVertexInputBindingDescription2EXT bad_div = bad_b;
        bad_div.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
        bad_div.divisor = 2;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_div, 2, valid_a);
        VkVertexInputBindingDescription2EXT bad_stype = bad_b;
        bad_stype.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_stype, 2, valid_a);
        VkVertexInputBindingDescription2EXT bad_pnext = bad_b;
        bad_pnext.pNext = &bad_b;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_pnext, 2, valid_a);
        VkVertexInputAttributeDescription2EXT bad_a[2] = {valid_a[0],
                                                          valid_a[1]};
        bad_a[1].binding = 7;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, bad_a);
        bad_a[1] = valid_a[1];
        bad_a[1].location = 16;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, bad_a);
        bad_a[1] = valid_a[1];
        bad_a[1].format = VK_FORMAT_UNDEFINED;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, bad_a);
        bad_a[1] = valid_a[1];
        bad_a[1].offset = 2048;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, bad_a);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(all_pixels_are(read_image(ctx, t.color), 0, 255, 0, 255),
               "invalid vkCmdSetVertexInputEXT calls are ignored atomically");
        // Reset clears recorded dynamic vertex input state.
        if (!begin_cb(ctx)) return false;
        set_vi(false);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        std::vector<uint8_t> after_reset;
        if (!draw(pipe, false, false, &after_reset)) return false;
        EXPECT(after_reset == clear_bytes(),
               "command buffer reset clears dynamic vertex input state");
    }
    // VK_EXT_legacy_vertex_attributes: feature-off alignment/numeric rejects
    // and feature-on unaligned/arbitrary-stride/numeric-mismatch fetch on
    // both RefBackend and RTL SimBackend staging.
    {
        // Feature-off: misaligned non-packed attribute address rejected.
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        VkVertexInputBindingDescription2EXT bad_b{};
        bad_b.sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
        bad_b.binding = 0;
        bad_b.stride = sizeof(Vertex3);
        bad_b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        bad_b.divisor = 1;
        VkVertexInputAttributeDescription2EXT bad_a[2]{};
        bad_a[0].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        bad_a[0].location = 0;
        bad_a[0].binding = 0;
        bad_a[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        bad_a[0].offset = 1;  // misaligned for a 4-byte component format
        bad_a[1].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        bad_a[1].location = 1;
        bad_a[1].binding = 0;
        bad_a[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        bad_a[1].offset = 12;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &bad_b, 2, bad_a);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(read_image(ctx, t.color) == clear_bytes(),
               "feature-off misaligned vertex attribute fetch rejected "
               "(VUID 10390)");

        // Build a 24-byte stride buffer with float position at offset 0 and
        // an unaligned packed A2B10G10R10_UNORM color at offset 13 (green).
        std::vector<uint8_t> packed_data(6 * 24, 0);
        const float q[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                               {-1, -1}, {1, 1},  {-1, 1}};
        for (int i = 0; i < 6; ++i) {
            uint8_t* rec = packed_data.data() + i * 24;
            float pos[3] = {q[i][0], q[i][1], 0.5f};
            std::memcpy(rec, pos, sizeof pos);
            const uint32_t packed = 0xC00FFC00u;  // A=3 G=1023 B=0 R=0
            std::memcpy(rec + 13, &packed, sizeof packed);
        }
        Buffer packed_vb = make_buffer(
            ctx, packed_data.data(), packed_data.size(),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        // Feature-off: packed format requires format-size (4-byte) alignment.
        if (!begin_cb(ctx)) return false;
        begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &packed_vb.buffer, &off);
        VkVertexInputBindingDescription2EXT pb{};
        pb.sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
        pb.binding = 0;
        pb.stride = 24;
        pb.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        pb.divisor = 1;
        VkVertexInputAttributeDescription2EXT pa[2]{};
        pa[0].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        pa[0].location = 0;
        pa[0].binding = 0;
        pa[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        pa[0].offset = 0;
        pa[1].sType =
            VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
        pa[1].location = 1;
        pa[1].binding = 0;
        pa[1].format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        pa[1].offset = 13;
        vkCmdSetVertexInputEXT(ctx.cb, 1, &pb, 2, pa);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, mode);
        if (!submit(ctx)) return false;
        EXPECT(read_image(ctx, t.color) == clear_bytes(),
               "feature-off unaligned packed vertex attribute rejected "
               "(VUID 10389)");

        // Feature-off: dynamic integer shader with unsigned format mismatch.
        PipeSpec ispec;
        ispec.vert = "vk11_fmt_vfetch_i.vert.spv";
        ispec.frag = "vk11_fmt_vfetch_i.frag.spv";
        ispec.dyn = {VK_DYNAMIC_STATE_VERTEX_INPUT_EXT};
        ispec.null_vertex_input = true;
        VkPipeline ipipe_off = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, ispec, t.rp, &ipipe_off) == VK_SUCCESS &&
                   ipipe_off != VK_NULL_HANDLE,
               "feature-off integer vertex pipeline created");
        if (ipipe_off) {
            if (!begin_cb(ctx)) return false;
            begin_rendering_mode(ctx, t, mode, false, 1.0f, 0, &ca, &da, &sa,
                                 &ri);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              ipipe_off);
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
            VkVertexInputBindingDescription2EXT ib{};
            ib.sType =
                VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
            ib.binding = 0;
            ib.stride = 24;
            ib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
            ib.divisor = 1;
            VkVertexInputAttributeDescription2EXT ia{};
            ia.sType =
                VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
            ia.location = 0;
            ia.binding = 0;
            ia.format = VK_FORMAT_R8_UINT;
            ia.offset = 0;
            vkCmdSetVertexInputEXT(ctx.cb, 1, &ib, 1, &ia);
            vkCmdDraw(ctx.cb, 3, 1, 0, 0);
            end_rendering_mode(ctx, mode);
            if (!submit(ctx)) return false;
            EXPECT(read_image(ctx, t.color) == clear_bytes(),
                   "feature-off dynamic vertex numeric-type mismatch "
                   "rejected (VUID 08734)");
            vkDestroyPipeline(ctx.device, ipipe_off, nullptr);
        }

        // Feature-on device: legacyVertexAttributes enabled with dependency.
        Ctx lctx;
        if (!lctx.create_instance()) return false;
        if (!lctx.create_device(true, true, true, true, true, false, false,
                                true)) {
            EXPECT(false, "legacy vertex attributes device created");
            lctx.destroy();
            return false;
        }
        Target lt;
        if (!create_target(lctx, mode, VK_FORMAT_UNDEFINED, false, &lt)) {
            lctx.destroy();
            return false;
        }
        VkPipeline fpipe = VK_NULL_HANDLE;
        EXPECT(create_pipe(lctx, spec, lt.rp, &fpipe) == VK_SUCCESS &&
                   fpipe != VK_NULL_HANDLE,
               "legacy float dynamic vertex pipeline created");
        VkPipeline ipipe = VK_NULL_HANDLE;
        EXPECT(create_pipe(lctx, ispec, lt.rp, &ipipe) == VK_SUCCESS &&
                   ipipe != VK_NULL_HANDLE,
               "legacy integer dynamic vertex pipeline created");
        {
            PipeSpec bad_static;
            bad_static.null_vertex_input = false;
            bad_static.attr0_format = VK_FORMAT_R8_UINT;
            VkPipeline badp = VK_NULL_HANDLE;
            EXPECT(create_pipe(lctx, bad_static, lt.rp, &badp) ==
                           VK_ERROR_INITIALIZATION_FAILED &&
                       badp == VK_NULL_HANDLE,
                   "legacy feature does not relax static vertex input "
                   "numeric-type matching (VUID 08733)");
            if (badp) vkDestroyPipeline(lctx.device, badp, nullptr);
        }
        PipeSpec uspec = ispec;
        uspec.vert = "vk11_fmt_vfetch_u.vert.spv";
        uspec.frag = "vk11_fmt_vfetch_u.frag.spv";
        VkPipeline upipe = VK_NULL_HANDLE;
        EXPECT(create_pipe(lctx, uspec, lt.rp, &upipe) == VK_SUCCESS &&
                   upipe != VK_NULL_HANDLE,
               "legacy unsigned dynamic vertex pipeline created");
        auto attr2 = [](uint32_t loc, VkFormat fmt, uint32_t attr_off) {
            VkVertexInputAttributeDescription2EXT a{};
            a.sType =
                VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
            a.location = loc;
            a.binding = 0;
            a.format = fmt;
            a.offset = attr_off;
            return a;
        };
        auto legacy_draw =
            [&](VkPipeline p, VkBuffer buf, VkDeviceSize bind_off,
                uint32_t stride, uint32_t count,
                std::vector<VkVertexInputAttributeDescription2EXT> attrs,
                std::vector<uint8_t>* out) -> bool {
            if (!begin_cb(lctx)) return false;
            VkRenderingAttachmentInfo lca{}, lda{}, lsa{};
            VkRenderingInfo lri{};
            begin_rendering_mode(lctx, lt, mode, false, 1.0f, 0, &lca, &lda,
                                 &lsa, &lri);
            vkCmdBindPipeline(lctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            vkCmdBindVertexBuffers(lctx.cb, 0, 1, &buf, &bind_off);
            VkVertexInputBindingDescription2EXT b{};
            b.sType =
                VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
            b.binding = 0;
            b.stride = stride;
            b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
            b.divisor = 1;
            for (auto& a : attrs) {
                a.sType =
                    VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                a.binding = 0;
            }
            vkCmdSetVertexInputEXT(lctx.cb, 1, &b,
                                   static_cast<uint32_t>(attrs.size()),
                                   attrs.data());
            vkCmdDraw(lctx.cb, count, 1, 0, 0);
            end_rendering_mode(lctx, mode);
            if (!submit(lctx)) return false;
            *out = read_image(lctx, lt.color);
            return true;
        };
        if (fpipe && ipipe && upipe) {
            // Proposal example: binding offset 7, R32_UINT stride 1, and
            // R8_UINT read as signed int.  The prefixed green quad also
            // exercises arbitrary buffer alignment with float attributes.
            std::vector<uint8_t> prefixed(7 + 6 * sizeof(Vertex3), 0);
            Vertex3* lv = reinterpret_cast<Vertex3*>(prefixed.data() + 7);
            for (int i = 0; i < 6; ++i) {
                lv[i].pos[0] = q[i][0];
                lv[i].pos[1] = q[i][1];
                lv[i].pos[2] = 0.5f;
                lv[i].color[0] = 0.0f;
                lv[i].color[1] = 1.0f;
                lv[i].color[2] = 0.0f;
            }
            Buffer prefixed_vb = make_buffer(
                lctx, prefixed.data(), prefixed.size(),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            std::vector<uint8_t> img;
            if (!legacy_draw(
                    fpipe, prefixed_vb.buffer, 7, sizeof(Vertex3), 6,
                    {attr2(0, VK_FORMAT_R32G32B32_SFLOAT, 0),
                     attr2(1, VK_FORMAT_R32G32B32_SFLOAT, 12)},
                    &img))
                return false;
            EXPECT(all_pixels_are(img, 0, 255, 0, 255),
                   "legacy unaligned float vertex fetch with binding offset "
                   "7 renders the green quad");
            // Unaligned packed format at offset 13 now succeeds.
            Buffer lpacked = make_buffer(
                lctx, packed_data.data(), packed_data.size(),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            if (!legacy_draw(
                    fpipe, lpacked.buffer, 0, 24, 6,
                    {attr2(0, VK_FORMAT_R32G32B32_SFLOAT, 0),
                     attr2(1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 13)},
                    &img))
                return false;
            EXPECT(all_pixels_are(img, 0, 255, 0, 255),
                   "legacy unaligned packed vertex fetch decodes normalized "
                   "color");
            // R8_UINT read as signed int, stride 1, binding offset 7.
            std::vector<uint8_t> ibytes(32, 0xFF);
            Buffer ir8 = make_buffer(lctx, ibytes.data(), ibytes.size(),
                                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            if (!legacy_draw(
                    ipipe, ir8.buffer, 7, 1, 3,
                    {attr2(0, VK_FORMAT_R8_UINT, 0)}, &img))
                return false;
            EXPECT(all_pixels_are(img, 255, 0, 0, 255),
                   "legacy R8_UINT read as signed int with stride 1 and "
                   "offset 7 renders red");
            // Arbitrary stride includes a zero vertex-rate stride (same
            // element fetched for every vertex).
            if (!legacy_draw(
                    ipipe, ir8.buffer, 7, 0, 3,
                    {attr2(0, VK_FORMAT_R8_UINT, 0)}, &img))
                return false;
            EXPECT(all_pixels_are(img, 255, 0, 0, 255),
                   "legacy zero vertex-rate stride renders red");
            // R32_UINT stride 1 with unaligned binding offset 7.
            std::vector<uint8_t> ubytes(32, 0x01);
            Buffer ur32 = make_buffer(lctx, ubytes.data(), ubytes.size(),
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            if (!legacy_draw(
                    upipe, ur32.buffer, 7, 1, 3,
                    {attr2(0, VK_FORMAT_R32_UINT, 0)}, &img))
                return false;
            EXPECT(all_pixels_are(img, 255, 0, 0, 255),
                   "legacy R32_UINT stride 1 with unaligned offset 7 "
                   "renders red");
            destroy_buffer(lctx, &ur32);
            destroy_buffer(lctx, &ir8);
            destroy_buffer(lctx, &lpacked);
            destroy_buffer(lctx, &prefixed_vb);
        }
        if (upipe) vkDestroyPipeline(lctx.device, upipe, nullptr);
        if (ipipe) vkDestroyPipeline(lctx.device, ipipe, nullptr);
        if (fpipe) vkDestroyPipeline(lctx.device, fpipe, nullptr);
        destroy_target(lctx, &lt);
        lctx.destroy();
        destroy_buffer(ctx, &packed_vb);
    }
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_target(ctx, &t);
    destroy_buffer(ctx, &vb);
    return true;
}

// -----------------------------------------------------------------------------
// VK_EXT_discard_rectangles: static/dynamic inclusive/exclusive coverage,
// zero-area rectangles, reset, missing state, scissor and early-depth ordering
// -----------------------------------------------------------------------------
bool test_discard_rectangles(Ctx& ctx) {
    Target target;
    if (!create_target(ctx, Mode::RenderPass, VK_FORMAT_UNDEFINED, false,
                       &target))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) {
        destroy_target(ctx, &target);
        return false;
    }
    auto inside = [](uint32_t x, uint32_t y, const VkRect2D& r) -> bool {
        const int64_t x0 = r.offset.x;
        const int64_t y0 = r.offset.y;
        const int64_t x1 = x0 + static_cast<int64_t>(r.extent.width);
        const int64_t y1 = y0 + static_cast<int64_t>(r.extent.height);
        return static_cast<int64_t>(x) >= x0 &&
               static_cast<int64_t>(x) < x1 &&
               static_cast<int64_t>(y) >= y0 &&
               static_cast<int64_t>(y) < y1;
    };
    auto expect_pattern = [&](const std::vector<uint8_t>& img,
                              auto&& should_green, const char* what) -> bool {
        bool good = img.size() == kImageBytes;
        for (uint32_t y = 0; y < kH && good; ++y) {
            for (uint32_t x = 0; x < kW && good; ++x) {
                const bool green = should_green(x, y);
                const size_t i = (static_cast<size_t>(y) * kW + x) * 4;
                const uint8_t wr = green ? 0 : 32;
                const uint8_t wg = green ? 255 : 64;
                const uint8_t wb = green ? 0 : 96;
                const uint8_t wa = green ? 255 : 128;
                if (img[i] != wr || img[i + 1] != wg || img[i + 2] != wb ||
                    img[i + 3] != wa)
                    good = false;
            }
        }
        EXPECT(good, what);
        return good;
    };
    auto render = [&](VkPipeline pipe, auto&& hook,
                      std::vector<uint8_t>* out) -> bool {
        if (!begin_cb(ctx)) return false;
        VkRenderingAttachmentInfo ca{}, da{}, sa{};
        VkRenderingInfo ri{};
        begin_rendering_mode(ctx, target, Mode::RenderPass, false, 1.0f, 0,
                             &ca, &da, &sa, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
        hook();
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        end_rendering_mode(ctx, Mode::RenderPass);
        if (!submit(ctx)) return false;
        *out = read_image(ctx, target.color);
        return true;
    };

    const VkRect2D rectA{{1, 1}, {3, 2}};
    const VkRect2D rectB{{5, 0}, {2, 3}};
    const VkRect2D zero_rect{{0, 0}, {0, 0}};
    std::vector<VkPipeline> pipes;
    auto make_pipe = [&](PipeSpec spec, VkPipeline* out,
                         const char* what) -> bool {
        VkResult r = create_pipe(ctx, spec, target.rp, out);
        EXPECT(r == VK_SUCCESS && *out != VK_NULL_HANDLE, what);
        if (*out) pipes.push_back(*out);
        return r == VK_SUCCESS && *out != VK_NULL_HANDLE;
    };

    // Static inclusive/exclusive, default, count 0 and zero-area rectangles.
    PipeSpec sp;
    sp.has_discard = true;
    sp.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    sp.discard_count = 1;
    sp.discard_rects = &rectA;
    VkPipeline p_inc = VK_NULL_HANDLE;
    if (!make_pipe(sp, &p_inc, "static inclusive discard pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    sp.discard_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    VkPipeline p_exc = VK_NULL_HANDLE;
    if (!make_pipe(sp, &p_exc, "static exclusive discard pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    PipeSpec sp_default;
    VkPipeline p_default = VK_NULL_HANDLE;
    if (!make_pipe(sp_default, &p_default, "default discard pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    PipeSpec sp_count0;
    sp_count0.has_discard = true;
    sp_count0.discard_count = 0;
    VkPipeline p_count0 = VK_NULL_HANDLE;
    if (!make_pipe(sp_count0, &p_count0, "count-0 discard pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    PipeSpec sp_zero_inc;
    sp_zero_inc.has_discard = true;
    sp_zero_inc.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    sp_zero_inc.discard_count = 1;
    sp_zero_inc.discard_rects = &zero_rect;
    VkPipeline p_zero_inc = VK_NULL_HANDLE;
    if (!make_pipe(sp_zero_inc, &p_zero_inc, "zero-area inclusive pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    PipeSpec sp_zero_exc = sp_zero_inc;
    sp_zero_exc.discard_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    VkPipeline p_zero_exc = VK_NULL_HANDLE;
    if (!make_pipe(sp_zero_exc, &p_zero_exc, "zero-area exclusive pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }

    std::vector<uint8_t> img;
    if (!render(p_inc, [] {}, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectA);
    }, "inclusive discard keeps only samples inside active rectangles");
    dump_image("discard_inclusive.bin", img);

    if (!render(p_exc, [] {}, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return !inside(x, y, rectA);
    }, "exclusive discard removes samples inside active rectangles");
    dump_image("discard_exclusive.bin", img);

    if (!render(p_default, [] {}, &img)) return false;
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "pipeline without discard rectangle state is unmodified");
    if (!render(p_count0, [] {}, &img)) return false;
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "discardRectangleCount 0 leaves coverage unmodified");
    if (!render(p_zero_inc, [] {}, &img)) return false;
    EXPECT(img == clear_bytes(),
           "zero-area rectangle is ineffective but active: inclusive discards "
           "all samples");
    dump_image("discard_zero_area_inclusive.bin", img);
    if (!render(p_zero_exc, [] {}, &img)) return false;
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "zero-area rectangle is ineffective: exclusive keeps all samples");

    // Dynamic rectangles: per-command-buffer slots update per draw, invalid
    // setters are ignored, and command-buffer reset clears the slot state.
    PipeSpec dyn;
    dyn.dyn = {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT};
    dyn.has_discard = true;
    dyn.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    dyn.discard_count = 1;
    dyn.discard_rects = nullptr;
    VkPipeline p_dyn = VK_NULL_HANDLE;
    if (!make_pipe(dyn, &p_dyn, "dynamic discard rectangle pipeline")) {
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &target);
        return false;
    }
    if (!render(p_dyn, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &rectA);
            // Invalid setters must not disturb the valid slot state.
            const VkRect2D bad_neg{{-1, 0}, {2, 2}};
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &bad_neg);
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 0, &rectA);
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, nullptr);
            vkCmdSetDiscardRectangleEXT(ctx.cb, 4, 1, &rectA);
            const VkRect2D bad_ov{{1, 0},
                                  {static_cast<uint32_t>(
                                       std::numeric_limits<int32_t>::max()),
                                   2}};
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &bad_ov);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectA);
    }, "dynamic discard rectangle updates per command-buffer state");
    if (!render(p_dyn, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &rectB);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectB);
    }, "second vkCmdSetDiscardRectangleEXT replaces the active rectangle");
    dump_image("discard_dynamic_update.bin", img);
    // submit() reset the command buffer; the dynamic rectangle slot must be
    // unset and the draw must fail loudly leaving the clear colour.
    if (!render(p_dyn, [] {}, &img)) return false;
    EXPECT(img == clear_bytes(),
           "command buffer reset clears dynamic discard rectangle state and "
           "rejects the draw loudly");

    // Dynamic mode switch.
    PipeSpec dm;
    dm.dyn = {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
              VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT};
    dm.has_discard = true;
    dm.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    dm.discard_count = 1;
    dm.discard_rects = nullptr;
    VkPipeline p_dm = VK_NULL_HANDLE;
    if (!make_pipe(dm, &p_dm, "dynamic discard mode pipeline")) return false;
    if (!render(p_dm, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &rectA);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, static_cast<VkDiscardRectangleModeEXT>(9));
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return !inside(x, y, rectA);
    }, "dynamic exclusive discard mode removes inside samples");
    if (!render(p_dm, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &rectA);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectA);
    }, "dynamic inclusive discard mode keeps only inside samples");
    dump_image("discard_dynamic_mode.bin", img);

    // All-discard dynamic pipeline (structure omitted): count ignored, all
    // maxDiscardRectangles slots are operational when enabled, and missing
    // enable/mode/rect slots reject the draw loudly.
    PipeSpec de;
    de.dyn = {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
              VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT,
              VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT};
    de.has_discard = false;
    VkPipeline p_de = VK_NULL_HANDLE;
    if (!make_pipe(de, &p_de,
                   "all-dynamic discard pipeline without struct")) {
        return false;
    }
    const VkRect2D slots[4] = {rectA, zero_rect, zero_rect, zero_rect};
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 4, slots);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_FALSE);
        }, &img)) return false;
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "dynamically disabled discard rectangles leave coverage unmodified");
    dump_image("discard_dynamic_disabled.bin", img);
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 4, slots);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_TRUE);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectA);
    }, "dynamically enabled inclusive discard keeps inside samples");
    dump_image("discard_dynamic_enabled_inclusive.bin", img);
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 4, slots);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT);
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_TRUE);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return !inside(x, y, rectA);
    }, "dynamically enabled exclusive discard removes inside samples");
    dump_image("discard_dynamic_enabled_exclusive.bin", img);
    // Missing enable, missing mode and missing max slots each reject loudly.
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 4, slots);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
        }, &img)) return false;
    EXPECT(img == clear_bytes(),
           "missing dynamic discard enable rejects the draw loudly");
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 4, slots);
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_TRUE);
        }, &img)) return false;
    EXPECT(img == clear_bytes(),
           "missing dynamic discard mode rejects the draw loudly");
    if (!render(p_de, [&]() {
            vkCmdSetDiscardRectangleEXT(ctx.cb, 0, 1, &rectA);
            vkCmdSetDiscardRectangleModeEXT(
                ctx.cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_TRUE);
        }, &img)) return false;
    EXPECT(img == clear_bytes(),
           "all-dynamic enable requires every maxDiscardRectangles slot set "
           "before the draw");

    // Dynamic enable toggles static pipeline rectangles (no dynamic rect
    // state declared).
    PipeSpec dse;
    dse.dyn = {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT};
    dse.has_discard = true;
    dse.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    dse.discard_count = 1;
    dse.discard_rects = &rectA;
    VkPipeline p_dse = VK_NULL_HANDLE;
    if (!make_pipe(dse, &p_dse, "dynamic enable static rect pipeline"))
        return false;
    if (!render(p_dse, [&]() {
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_FALSE);
        }, &img)) return false;
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "dynamic enable false disables static discard rectangles");
    if (!render(p_dse, [&]() {
            vkCmdSetDiscardRectangleEnableEXT(ctx.cb, VK_TRUE);
        }, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, rectA);
    }, "dynamic enable true enables static discard rectangles");

    // Orthogonality with scissor: both tests intersect coverage.
    PipeSpec sc;
    sc.has_discard = true;
    sc.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    sc.discard_count = 1;
    const VkRect2D sc_rect{{2, 0}, {6, 4}};
    sc.discard_rects = &sc_rect;
    sc.sc = {{0, 0}, {4, 4}};
    VkPipeline p_sc = VK_NULL_HANDLE;
    if (!make_pipe(sc, &p_sc, "scissor+discard pipeline")) return false;
    if (!render(p_sc, [] {}, &img)) return false;
    expect_pattern(img, [&](uint32_t x, uint32_t y) {
        return inside(x, y, sc_rect) && x < 4 && y < 4;
    }, "discard rectangles and scissor test intersect independently");

    // Discard runs before early depth tests: a discarded pixel must not
    // write depth while a surviving pixel does.
    Target dt;
    if (!create_target(ctx, Mode::RenderPass, VK_FORMAT_D32_SFLOAT, false,
                       &dt)) {
        return false;
    }
    Buffer depth_vb;
    // This bounded rasterizer maps NDC z directly to the [0,1] viewport
    // depth range, so z=0.5 writes window depth 0.5.
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &depth_vb)) {
        destroy_target(ctx, &dt);
        return false;
    }
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    PipeSpec dps;
    dps.use_ds = true;
    dps.ds = ds;
    dps.depth_format = VK_FORMAT_D32_SFLOAT;
    dps.has_discard = true;
    dps.discard_mode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    dps.discard_count = 1;
    dps.discard_rects = &rectA;
    VkPipeline p_depth = VK_NULL_HANDLE;
    VkResult depth_pr = create_pipe(ctx, dps, dt.rp, &p_depth);
    EXPECT(depth_pr == VK_SUCCESS && p_depth != VK_NULL_HANDLE,
           "discard+early-depth pipeline created");
    if (depth_pr == VK_SUCCESS && p_depth) {
        if (begin_cb(ctx)) {
            VkRenderingAttachmentInfo ca{}, da{}, sa{};
            VkRenderingInfo ri{};
            begin_rendering_mode(ctx, dt, Mode::RenderPass, false, 1.0f, 0,
                                 &ca, &da, &sa, &ri);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              p_depth);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &depth_vb.buffer, &off);
            vkCmdDraw(ctx.cb, 6, 1, 0, 0);
            end_rendering_mode(ctx, Mode::RenderPass);
            if (submit(ctx)) {
                const std::vector<uint8_t> dimg = read_image(ctx, dt.depth);
                bool depth_ok = dimg.size() >= kImageBytes;
                for (uint32_t y = 0; y < kH && depth_ok; ++y) {
                    for (uint32_t x = 0; x < kW && depth_ok; ++x) {
                        const size_t off2 =
                            (static_cast<size_t>(y) * kW + x) * 4;
                        float d = 0.0f;
                        std::memcpy(&d, dimg.data() + off2, 4);
                        const float want = inside(x, y, rectA) ? 0.5f : 1.0f;
                        if (std::fabs(d - want) > 0.01f) depth_ok = false;
                    }
                }
                EXPECT(depth_ok,
                       "discard rectangle test runs before early depth test/"
                       "write (discarded pixels keep clear depth)");
            }
        }
        vkDestroyPipeline(ctx.device, p_depth, nullptr);
    }
    destroy_buffer(ctx, &depth_vb);
    destroy_target(ctx, &dt);

    for (VkPipeline p : pipes)
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &target);
    return true;
}

// -----------------------------------------------------------------------------
// Unsupported EDS3 dynamic states remain loud
// -----------------------------------------------------------------------------
bool test_eds3_boundary(Ctx& ctx) {
    // Supported bounded EDS3 dynamic states are accepted (covered in the
    // matrix above); unsupported EDS3 state enums stay loudly rejected.
    PipeSpec clamp;
    clamp.dyn = {VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT};
    clamp.depth_clamp_enable = true;
    VkPipeline p = VK_NULL_HANDLE;
    EXPECT(create_pipe(ctx, clamp, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
               p != VK_NULL_HANDLE,
           "bounded dynamic depth-clamp state accepted with EDS3 feature");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    PipeSpec poly;
    poly.dyn = {VK_DYNAMIC_STATE_POLYGON_MODE_EXT};
    p = VK_NULL_HANDLE;
    EXPECT(create_pipe(ctx, poly, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
               p != VK_NULL_HANDLE,
           "bounded dynamic polygon-mode state accepted with EDS3 feature");
    if (p) vkDestroyPipeline(ctx.device, p, nullptr);

    for (VkDynamicState state :
         {VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT,
          VK_DYNAMIC_STATE_TESSELLATION_DOMAIN_ORIGIN_EXT,
          VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT,
          VK_DYNAMIC_STATE_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT,
          VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT}) {
        PipeSpec bad;
        bad.dyn = {state};
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               ("unsupported EDS3 dynamic state rejected: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
    }
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    Ctx ctx;
    if (!ctx.create_instance()) return 1;
    if (!ctx.create_device(true, true, true, true, true, false)) {
        std::fprintf(stderr, "FAIL: main device creation\n");
        return 1;
    }

    bool ok = test_contract(ctx);
    ok = test_pipeline_matrix(ctx) && ok;
    ok = test_discard_rectangles(ctx) && ok;
    if (!rtl_subset()) {
        ok = test_missing_per_state(ctx) && ok;
        ok = test_equivalence(ctx, Mode::RenderPass, "equiv_rp") && ok;
        ok = test_equivalence(ctx, Mode::DynamicRendering, "equiv_dr") && ok;
        ok = test_cull_front(ctx, Mode::RenderPass, true) && ok;
        ok = test_cull_front(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_depth_dynamic(ctx, Mode::RenderPass, true) && ok;
        ok = test_depth_dynamic(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_depth_bias_dynamic(ctx, Mode::RenderPass) && ok;
        ok = test_depth_bias_control_dynamic(ctx, Mode::RenderPass) && ok;
        ok = test_stencil_dynamic(ctx, Mode::RenderPass) && ok;
        ok = test_stencil_dynamic(ctx, Mode::DynamicRendering) && ok;
        ok = test_rasterizer_discard_dynamic(ctx, Mode::RenderPass) && ok;
        ok = test_logic_op_dynamic(ctx, Mode::RenderPass, true) && ok;
        ok = test_logic_op_dynamic(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_topology_restart_stride(ctx, Mode::RenderPass) && ok;
        ok = test_vertex_input_dynamic(ctx, Mode::RenderPass) && ok;
        ok = test_vertex_input_dynamic(ctx, Mode::DynamicRendering) && ok;
        ok = test_eds3_boundary(ctx) && ok;
    } else {
        // Compact RefBackend-vs-RTL differential subset: meaningful state
        // changes on both paths with deterministic full-screen images.
        ok = test_equivalence(ctx, Mode::RenderPass, "equiv_rp") && ok;
        ok = test_cull_front(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_depth_dynamic(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_depth_bias_control_dynamic(ctx, Mode::DynamicRendering) &&
             ok;
        ok = test_logic_op_dynamic(ctx, Mode::DynamicRendering, true) && ok;
        ok = test_topology_restart_stride(ctx, Mode::DynamicRendering) && ok;
        ok = test_vertex_input_dynamic(ctx, Mode::DynamicRendering) && ok;
        ok = test_eds3_boundary(ctx) && ok;
    }

    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_dynamic_state_ext: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_dynamic_state_ext: PASS\n");
    return 0;
}
