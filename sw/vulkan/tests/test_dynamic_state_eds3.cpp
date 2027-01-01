// VK_EXT_extended_dynamic_state3 + VK_EXT_color_write_enable host and
// RefBackend-vs-RTL contract.
//
// Covers extension/feature/property advertisement and device-create gating
// (including honest rejection of unsupported EDS3 feature bits), pipeline
// dynamic-state feature/extension gating and duplicate/unsupported/conflicting
// static-vs-dynamic create state, EXT setter enum/range/feature validation,
// missing/reset/secondary command-buffer behavior, per-attachment
// colorWriteEnable/colorWriteMask/colorBlendEnable/colorBlendEquation state,
// sampleMask/alphaToCoverage/alphaToOne (4x MSAA resolve), depthClamp/polygonMode
// output changes, logicOpEnable, and descriptor/format constraints.  Stable
// full-screen images are dumped when AURORA_VK_EDS3_OUT is set for the
// RefBackend-vs-RTL differential.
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
constexpr size_t kFloatImageBytes = static_cast<size_t>(kW) * kH * 16;
constexpr const char* kExtEd1 = "VK_EXT_extended_dynamic_state";
constexpr const char* kExtEd2 = "VK_EXT_extended_dynamic_state2";
constexpr const char* kExtEd3 = "VK_EXT_extended_dynamic_state3";
constexpr const char* kExtCw = "VK_EXT_color_write_enable";
constexpr const char* kExtDce = "VK_EXT_depth_clip_enable";
constexpr const char* kExtDcc = "VK_EXT_depth_clip_control";

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

const char* out_dir() {
    const char* d = std::getenv("AURORA_VK_EDS3_OUT");
    return d && d[0] ? d : nullptr;
}

bool rtl_subset() {
    const char* e = std::getenv("AURORA_VK_EDS3_RTL");
    return e && *e;
}

void dump_image(const char* name, const std::vector<uint8_t>& bytes) {
    const char* dir = out_dir();
    if (!dir) return;
    std::ofstream f(std::string(dir) + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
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

struct Vertex3 {
    float pos[3];
    float color[3];
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t samples = 1;
    size_t bytes = 0;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct Target {
    Image color;
    Image resolve;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t samples = 1;
    bool has_resolve = false;
    bool render_pass = true;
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

    bool attach_device(VkDevice dev) {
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
        return true;
    }

    void destroy_device_only() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
    }

    bool create_main_device() {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat{};
        feat.depthClamp = VK_TRUE;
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
        VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ed1{};
        ed1.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
        ed1.extendedDynamicState = VK_TRUE;
        VkPhysicalDeviceExtendedDynamicState2FeaturesEXT ed2{};
        ed2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
        ed2.extendedDynamicState2 = VK_TRUE;
        ed2.extendedDynamicState2LogicOp = VK_TRUE;
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT ed3{};
        ed3.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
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
        ed3.extendedDynamicState3DepthClipEnable = VK_TRUE;
        ed3.extendedDynamicState3DepthClipNegativeOneToOne = VK_TRUE;
        VkPhysicalDeviceColorWriteEnableFeaturesEXT cw{};
        cw.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
        cw.colorWriteEnable = VK_TRUE;
        // Both static depth-clip extensions and the EDS3 dynamic
        // depth-clip states are supported on the main device.
        VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
        dcc.depthClipControl = VK_TRUE;
        VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
        dce.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        dce.depthClipEnable = VK_TRUE;
        f2.pNext = &ed1;
        ed1.pNext = &ed2;
        ed2.pNext = &ed3;
        ed3.pNext = &cw;
        cw.pNext = &dcc;
        dcc.pNext = &dce;
        const char* exts[] = {kExtEd1, kExtEd2, kExtEd3, kExtCw,
                              kExtDcc, kExtDce};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 6;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
        VkDevice dev = VK_NULL_HANDLE;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: main device create -> %d\n",
                         static_cast<int>(r));
            return false;
        }
        return attach_device(dev);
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

VkResult create_probe_device(VkPhysicalDevice phys, const char* const* exts,
                             uint32_t ext_count, bool ed3_any,
                             bool ed3_unsupported, bool cw_feature) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT ed3{};
    ed3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    if (ed3_any) {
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
    }
    if (ed3_unsupported)
        ed3.extendedDynamicState3RasterizationSamples = VK_TRUE;
    VkPhysicalDeviceColorWriteEnableFeaturesEXT cw{};
    cw.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
    cw.colorWriteEnable = cw_feature ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = (ed3_any || ed3_unsupported || cw_feature) ? &ed3 : nullptr;
    if (f2.pNext) ed3.pNext = cw_feature ? &cw : nullptr;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ext_count;
    dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
    if (f2.pNext) dci.pNext = &f2;
    VkDevice dev = VK_NULL_HANDLE;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (r == VK_SUCCESS && dev) vkDestroyDevice(dev, nullptr);
    return r;
}

bool create_image(Ctx& ctx, Image* out, VkFormat format, uint32_t samples,
                  VkImageUsageFlags usage) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                              : VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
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
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->samples = samples;
    const size_t bpp =
        format == VK_FORMAT_R32G32B32A32_SFLOAT ? 16u : 4u;
    out->bytes = static_cast<size_t>(kW) * kH * bpp * samples;
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool create_target(Ctx& ctx, Mode mode, VkFormat format, uint32_t samples,
                   bool resolve, Target* t) {
    *t = Target{};
    t->format = format;
    t->samples = samples;
    t->render_pass = mode == Mode::RenderPass;
    t->has_resolve = resolve;
    if (!create_image(ctx, &t->color, format, samples,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    if (resolve) {
        if (!create_image(ctx, &t->resolve, format, 1,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            return false;
    }
    if (mode != Mode::RenderPass) return true;
    std::vector<VkAttachmentDescription> atts;
    VkAttachmentDescription ca{};
    ca.format = format;
    ca.samples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                              : VK_SAMPLE_COUNT_1_BIT;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ca.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts.push_back(ca);
    if (resolve) {
        VkAttachmentDescription ra = ca;
        ra.samples = VK_SAMPLE_COUNT_1_BIT;
        ra.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts.push_back(ra);
    }
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference rref{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    if (resolve) sub.pResolveAttachments = &rref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = static_cast<uint32_t>(atts.size());
    rpi.pAttachments = atts.data();
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &t->rp));
    std::vector<VkImageView> views = {t->color.view};
    if (resolve) views.push_back(t->resolve.view);
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = t->rp;
    fbi.attachmentCount = static_cast<uint32_t>(views.size());
    fbi.pAttachments = views.data();
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &t->fb));
    return true;
}

void destroy_target(Ctx& ctx, Target* t) {
    if (t->fb) vkDestroyFramebuffer(ctx.device, t->fb, nullptr);
    if (t->rp) vkDestroyRenderPass(ctx.device, t->rp, nullptr);
    destroy_image(ctx, &t->color);
    destroy_image(ctx, &t->resolve);
    *t = Target{};
}

std::vector<uint8_t> read_image_bytes(Ctx& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(img.bytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, img.bytes, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, img.bytes);
        vkUnmapMemory(ctx.device, img.memory);
    } else {
        ++g_failures;
    }
    return out;
}

std::vector<uint8_t> read_target(Ctx& ctx, const Target& t) {
    return read_image_bytes(ctx, t.has_resolve ? t.resolve : t.color);
}

Buffer make_buffer(Ctx& ctx, const void* data, size_t bytes,
                   VkBufferUsageFlags usage) {
    Buffer b;
    b.size = bytes;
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
    std::memcpy(mapped, data, bytes);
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

struct PipeSpec {
    std::vector<VkDynamicState> dyn;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    const char* frag = "depth_tri.frag.spv";
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    bool depth_clamp_enable = false;
    bool rasterizer_discard = false;
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_XOR;
    bool static_sample_mask = false;
    VkSampleMask sample_mask = 0;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    std::vector<VkPipelineColorBlendAttachmentState> attachments;
    VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
    bool use_color_write_info = false;
    std::vector<VkBool32> color_write_enables;
    bool color_write_null_array = false;
    uint32_t color_write_count_override = 0;
    bool color_write_bad_pnext = false;
    // VK_EXT_depth_clip_enable / VK_EXT_depth_clip_control static pNext.
    bool use_raster_depth_clip = false;
    bool raster_depth_clip_enable = true;
    bool raster_depth_clip_bad_bool = false;
    bool duplicate_raster_depth_clip = false;
    bool raster_pnext_unknown = false;
    bool use_viewport_depth_clip = false;
    bool viewport_negative_one_to_one = false;
    bool viewport_depth_clip_bad_bool = false;
};

VkResult create_pipe(Ctx& ctx, const PipeSpec& spec, VkRenderPass rp,
                     VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = module(ctx, "depth_tri.vert.spv");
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
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = spec.topology;
    VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
    VkPipelineViewportDepthClipControlCreateInfoEXT vdc{};
    vdc.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT;
    vdc.negativeOneToOne =
        spec.viewport_negative_one_to_one ? VK_TRUE : VK_FALSE;
    if (spec.viewport_depth_clip_bad_bool)
        vdc.negativeOneToOne = static_cast<VkBool32>(2);
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    if (spec.use_viewport_depth_clip) vps.pNext = &vdc;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT rdc{};
    rdc.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT;
    rdc.depthClipEnable =
        spec.raster_depth_clip_enable ? VK_TRUE : VK_FALSE;
    if (spec.raster_depth_clip_bad_bool)
        rdc.depthClipEnable = static_cast<VkBool32>(2);
    VkPipelineRasterizationDepthClipStateCreateInfoEXT rdc_dup = rdc;
    rdc_dup.pNext = nullptr;
    VkPipelineMultisampleStateCreateInfo unknown_raster{};
    unknown_raster.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = spec.polygon_mode;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    rs.depthClampEnable = spec.depth_clamp_enable ? VK_TRUE : VK_FALSE;
    rs.rasterizerDiscardEnable =
        spec.rasterizer_discard ? VK_TRUE : VK_FALSE;
    if (spec.use_raster_depth_clip) {
        rs.pNext = &rdc;
        if (spec.duplicate_raster_depth_clip) rdc.pNext = &rdc_dup;
        if (spec.raster_pnext_unknown) rdc.pNext = &unknown_raster;
    } else if (spec.raster_pnext_unknown) {
        rs.pNext = &unknown_raster;
    }
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = spec.samples;
    if (spec.static_sample_mask) ms.pSampleMask = &spec.sample_mask;
    ms.alphaToCoverageEnable =
        spec.alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms.alphaToOneEnable = spec.alpha_to_one ? VK_TRUE : VK_FALSE;
    std::vector<VkPipelineColorBlendAttachmentState> atts = spec.attachments;
    if (atts.empty()) {
        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_FALSE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        atts.push_back(cba);
    }
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.logicOpEnable = spec.logic_op_enable ? VK_TRUE : VK_FALSE;
    cbs.logicOp = spec.logic_op;
    cbs.attachmentCount = static_cast<uint32_t>(atts.size());
    cbs.pAttachments = atts.data();
    VkPipelineColorWriteCreateInfoEXT cwi{};
    cwi.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT;
    VkPhysicalDeviceFeatures2 dummy_pnext{};
    dummy_pnext.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    if (spec.use_color_write_info) {
        cwi.attachmentCount = spec.color_write_count_override
                                  ? spec.color_write_count_override
                                  : cbs.attachmentCount;
        if (spec.color_write_null_array) {
            cwi.pColorWriteEnables = nullptr;
        } else {
            if (spec.color_write_enables.size() == 1 &&
                cbs.attachmentCount > 1) {
                // Broadcast a single explicit static enable across attachments.
            }
            cwi.pColorWriteEnables = spec.color_write_enables.empty()
                                         ? nullptr
                                         : spec.color_write_enables.data();
        }
        cwi.pNext = spec.color_write_bad_pnext ? &dummy_pnext : nullptr;
        cbs.pNext = &cwi;
    }
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = static_cast<uint32_t>(spec.dyn.size());
    dyn.pDynamicStates = spec.dyn.empty() ? nullptr : spec.dyn.data();
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    VkFormat fmt = spec.color_format;
    pri.pColorAttachmentFormats = &fmt;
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
    ci.pDynamicState = spec.dyn.empty() ? nullptr : &dyn;
    ci.layout = layout;
    if (rp != VK_NULL_HANDLE) {
        ci.renderPass = rp;
    } else {
        ci.renderPass = VK_NULL_HANDLE;
        ci.pNext = &pri;
    }
    r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  out);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return r;
}

bool begin_cb(Ctx& ctx, VkCommandBuffer cb = VK_NULL_HANDLE) {
    if (cb == VK_NULL_HANDLE) cb = ctx.cb;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    return true;
}

bool submit_cb(Ctx& ctx, VkCommandBuffer cb = VK_NULL_HANDLE) {
    if (cb == VK_NULL_HANDLE) cb = ctx.cb;
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    return true;
}

void begin_clear_draw(Ctx& ctx, const Target& t, Mode mode,
                      const float clear[4]) {
    if (mode == Mode::RenderPass) {
        VkClearValue cv{};
        for (int i = 0; i < 4; ++i) cv.color.float32[i] = clear[i];
        VkRenderPassBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        bi.renderPass = t.rp;
        bi.framebuffer = t.fb;
        bi.renderArea = {{0, 0}, {kW, kH}};
        bi.clearValueCount = 1;
        bi.pClearValues = &cv;
        vkCmdBeginRenderPass(ctx.cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    } else {
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = t.color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int i = 0; i < 4; ++i) ca.clearValue.color.float32[i] = clear[i];
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
    }
}

void end_draw(Ctx& ctx, Mode mode) {
    if (mode == Mode::RenderPass)
        vkCmdEndRenderPass(ctx.cb);
    else
        vkCmdEndRendering(ctx.cb);
}

typedef void (*StateFn)(Ctx&, Buffer&);

bool draw_and_read(Ctx& ctx, const Target& t, Mode mode, VkPipeline pipe,
                   Buffer& vb, const float clear[4], StateFn state,
                   std::vector<uint8_t>* out, const char* dump = nullptr) {
    if (!begin_cb(ctx)) return false;
    begin_clear_draw(ctx, t, mode, clear);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    if (state) state(ctx, vb);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    end_draw(ctx, mode);
    if (!submit_cb(ctx)) return false;
    *out = read_target(ctx, t);
    if (dump) dump_image(dump, *out);
    return true;
}

// -----------------------------------------------------------------------------
// Contract, feature advertisement and device-create gating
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
    const auto* e1 = find_ext(kExtEd1);
    const auto* e2 = find_ext(kExtEd2);
    const auto* e3 = find_ext(kExtEd3);
    const auto* cw = find_ext(kExtCw);
    const auto* dce = find_ext(kExtDce);
    EXPECT(e1 && e1->specVersion == 1, "EDS1 spec 1");
    EXPECT(e2 && e2->specVersion == 1, "EDS2 spec 1");
    EXPECT(e3 && e3->specVersion == 2, "EDS3 spec 2");
    EXPECT(cw && cw->specVersion == 1, "color_write_enable spec 1");
    EXPECT(dce && dce->specVersion == 1,
           "VK_EXT_depth_clip_enable spec 1");

    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f3{};
    f3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    VkPhysicalDeviceColorWriteEnableFeaturesEXT fcw{};
    fcw.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
    VkPhysicalDeviceExtendedDynamicState3PropertiesEXT props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT;
    VkPhysicalDeviceDepthClipEnableFeaturesEXT fdce{};
    fdce.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 q{};
    q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f3.pNext = &fcw;
    fcw.pNext = &fdce;
    q.pNext = &f3;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &q);
    EXPECT(f3.extendedDynamicState3DepthClampEnable == VK_TRUE &&
               f3.extendedDynamicState3PolygonMode == VK_TRUE &&
               f3.extendedDynamicState3SampleMask == VK_TRUE &&
               f3.extendedDynamicState3AlphaToCoverageEnable == VK_TRUE &&
               f3.extendedDynamicState3AlphaToOneEnable == VK_TRUE &&
               f3.extendedDynamicState3LogicOpEnable == VK_TRUE &&
               f3.extendedDynamicState3ColorBlendEnable == VK_TRUE &&
               f3.extendedDynamicState3ColorBlendEquation == VK_TRUE &&
               f3.extendedDynamicState3ColorWriteMask == VK_TRUE &&
               f3.extendedDynamicState3ProvokingVertexMode == VK_TRUE &&
               f3.extendedDynamicState3DepthClipEnable == VK_TRUE &&
               f3.extendedDynamicState3DepthClipNegativeOneToOne == VK_TRUE,
           "bounded EDS3 feature bits advertised true");
    EXPECT(fdce.depthClipEnable == VK_TRUE,
           "VK_EXT_depth_clip_enable depthClipEnable advertised true");
    EXPECT(f3.extendedDynamicState3TessellationDomainOrigin == VK_FALSE &&
               f3.extendedDynamicState3RasterizationSamples == VK_FALSE &&
               f3.extendedDynamicState3RasterizationStream == VK_FALSE &&
               f3.extendedDynamicState3ConservativeRasterizationMode ==
                   VK_FALSE &&
               f3.extendedDynamicState3ExtraPrimitiveOverestimationSize ==
                   VK_FALSE &&
               f3.extendedDynamicState3SampleLocationsEnable == VK_FALSE &&
               f3.extendedDynamicState3ColorBlendAdvanced == VK_FALSE &&
               f3.extendedDynamicState3LineRasterizationMode == VK_FALSE &&
               f3.extendedDynamicState3LineStippleEnable == VK_FALSE &&
               f3.extendedDynamicState3ViewportWScalingEnable == VK_FALSE &&
               f3.extendedDynamicState3ViewportSwizzle == VK_FALSE &&
               f3.extendedDynamicState3CoverageToColorEnable == VK_FALSE &&
               f3.extendedDynamicState3CoverageToColorLocation == VK_FALSE &&
               f3.extendedDynamicState3CoverageModulationMode == VK_FALSE &&
               f3.extendedDynamicState3CoverageModulationTableEnable ==
                   VK_FALSE &&
               f3.extendedDynamicState3CoverageModulationTable == VK_FALSE &&
               f3.extendedDynamicState3CoverageReductionMode == VK_FALSE &&
               f3.extendedDynamicState3RepresentativeFragmentTestEnable ==
                   VK_FALSE &&
               f3.extendedDynamicState3ShadingRateImageEnable == VK_FALSE,
           "unsupported EDS3 feature bits advertised false");
    EXPECT(fcw.colorWriteEnable == VK_TRUE,
           "colorWriteEnable feature advertised true");
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.dynamicPrimitiveTopologyUnrestricted == VK_FALSE,
           "dynamicPrimitiveTopologyUnrestricted truthful false");

    const char* ed3_name = kExtEd3;
    const char* cw_name = kExtCw;
    EXPECT(create_probe_device(ctx.phys, nullptr, 0, true, false, false) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "EDS3 feature without extension refused");
    EXPECT(create_probe_device(ctx.phys, &ed3_name, 1, true, false, false) ==
               VK_SUCCESS,
           "EDS3 supported features with extension accepted");
    EXPECT(create_probe_device(ctx.phys, &ed3_name, 1, false, false, false) ==
               VK_SUCCESS,
           "EDS3 extension with absent features accepted");
    EXPECT(create_probe_device(ctx.phys, &ed3_name, 1, false, true, false) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "unsupported EDS3 rasterizationSamples feature refused");
    EXPECT(create_probe_device(ctx.phys, nullptr, 0, false, false, true) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "colorWriteEnable without extension refused");
    EXPECT(create_probe_device(ctx.phys, &cw_name, 1, false, false, true) ==
               VK_SUCCESS,
           "colorWriteEnable with extension accepted");

    const char* present[] = {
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
        "vkCmdSetRasterizationStreamEXT",
        "vkCmdSetConservativeRasterizationModeEXT",
        "vkCmdSetExtraPrimitiveOverestimationSizeEXT",
        "vkCmdSetDepthClipEnableEXT",
        "vkCmdSetSampleLocationsEnableEXT",
        "vkCmdSetColorBlendAdvancedEXT",
        "vkCmdSetLineRasterizationModeEXT",
        "vkCmdSetLineStippleEnableEXT",
        "vkCmdSetDepthClipNegativeOneToOneEXT",
    };
    for (const char* name : present)
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("present EDS3 entry point: ") + name).c_str());
    EXPECT(vkGetDeviceProcAddr(ctx.device, "vkCmdSetVertexInputEXT") ==
               nullptr,
           "vertex input dynamic state stays unadvertised/absent");
    return true;
}

// Create a minimal device with EDS3 extension and a selected feature bit mask.
VkResult create_feature_device(VkPhysicalDevice phys, bool eds3_ext,
                               uint32_t ed3_mask, bool cw_ext, bool cw_feat,
                               VkDevice* out, bool dce_ext = false,
                               bool dce_feat = false, bool dcc_ext = false,
                               bool dcc_feat = false) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures feat{};
    feat.depthClamp = VK_TRUE;
    feat.fillModeNonSolid = VK_TRUE;
    feat.logicOp = VK_TRUE;
    feat.independentBlend = VK_TRUE;
    feat.dualSrcBlend = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features = feat;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT ed3{};
    ed3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    ed3.extendedDynamicState3DepthClampEnable = (ed3_mask & 1u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3PolygonMode = (ed3_mask & 2u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3SampleMask = (ed3_mask & 4u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3AlphaToCoverageEnable = (ed3_mask & 8u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3AlphaToOneEnable = (ed3_mask & 16u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3LogicOpEnable = (ed3_mask & 32u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3ColorBlendEnable = (ed3_mask & 64u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3ColorBlendEquation = (ed3_mask & 128u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3ColorWriteMask = (ed3_mask & 256u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3ProvokingVertexMode = (ed3_mask & 512u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3DepthClipEnable = (ed3_mask & 1024u) ? VK_TRUE : VK_FALSE;
    ed3.extendedDynamicState3DepthClipNegativeOneToOne =
        (ed3_mask & 2048u) ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceColorWriteEnableFeaturesEXT cw{};
    cw.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
    cw.colorWriteEnable = cw_feat ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
    dce.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    dce.depthClipEnable = dce_feat ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
    dcc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
    dcc.depthClipControl = dcc_feat ? VK_TRUE : VK_FALSE;
    VkBaseInStructure* tail = nullptr;
    auto append = [&](void* p) {
        VkBaseInStructure* node = reinterpret_cast<VkBaseInStructure*>(p);
        if (tail)
            tail->pNext = node;
        else
            f2.pNext = node;
        tail = node;
    };
    if (ed3_mask != 0) append(&ed3);
    if (cw_feat) append(&cw);
    if (dce_feat) append(&dce);
    if (dcc_feat) append(&dcc);
    const char* exts[4] = {kExtEd3, kExtCw, kExtDce, kExtDcc};
    uint32_t n = 0;
    if (eds3_ext) exts[n++] = kExtEd3;
    if (cw_ext) exts[n++] = kExtCw;
    if (dce_ext) exts[n++] = kExtDce;
    if (dcc_ext) exts[n++] = kExtDcc;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = n;
    dci.ppEnabledExtensionNames = n ? exts : nullptr;
    dci.pNext = f2.pNext ? static_cast<void*>(&f2) : nullptr;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, out);
    if (r == VK_SUCCESS) return r;
    *out = VK_NULL_HANDLE;
    return r;
}

// -----------------------------------------------------------------------------
// Pipeline feature/extension gating, duplicates, conflicts, unsupported states
// -----------------------------------------------------------------------------
bool test_pipeline_matrix(Ctx& ctx) {
    const VkDynamicState supported[] = {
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
        VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
        VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
    };
    for (VkDynamicState state : supported) {
        PipeSpec spec;
        spec.dyn = {state};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               ("supported EDS3 dynamic state accepted: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        PipeSpec dup = spec;
        dup.dyn.push_back(state);
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, dup, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               ("duplicate EDS3 dynamic state rejected: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
    }

    const VkDynamicState unsupported[] = {
        VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT,
        VK_DYNAMIC_STATE_TESSELLATION_DOMAIN_ORIGIN_EXT,
        VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT,
        VK_DYNAMIC_STATE_RASTERIZATION_STREAM_EXT,
        VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
        VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT,
        VK_DYNAMIC_STATE_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT,
        VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT,
        VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT,
        VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT,
        VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT,
    };
    for (VkDynamicState state : unsupported) {
        PipeSpec spec;
        spec.dyn = {state};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               ("unsupported EDS3 dynamic state rejected: " +
                std::to_string(static_cast<int>(state)))
                   .c_str());
    }

    // Conflicting static values are ignored when the matching state is
    // dynamic; invalid enum values are only checked for active state.
    {
        PipeSpec spec;
        spec.dyn = {supported[0], supported[1], supported[2], supported[3],
                    supported[4], supported[5], supported[6], supported[7],
                    supported[8], supported[9], supported[10], supported[11],
                    VK_DYNAMIC_STATE_LOGIC_OP_EXT};
        spec.depth_clamp_enable = true;
        spec.use_raster_depth_clip = true;
        spec.raster_depth_clip_enable = false;
        spec.use_viewport_depth_clip = true;
        spec.viewport_negative_one_to_one = true;
        spec.polygon_mode = VK_POLYGON_MODE_POINT;
        spec.static_sample_mask = true;
        spec.sample_mask = 0;
        spec.alpha_to_coverage = true;
        spec.alpha_to_one = true;
        spec.logic_op_enable = true;
        spec.logic_op = static_cast<VkLogicOp>(99);
        VkPipelineColorBlendAttachmentState ba{};
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = static_cast<VkBlendFactor>(99);
        ba.dstColorBlendFactor = static_cast<VkBlendFactor>(99);
        ba.colorBlendOp = static_cast<VkBlendOp>(99);
        ba.srcAlphaBlendFactor = static_cast<VkBlendFactor>(99);
        ba.dstAlphaBlendFactor = static_cast<VkBlendFactor>(99);
        ba.alphaBlendOp = static_cast<VkBlendOp>(99);
        ba.colorWriteMask = 0x1F;
        spec.attachments = {ba};
        spec.use_color_write_info = true;
        spec.color_write_enables = {VK_FALSE};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "conflicting static state accepted when overridden dynamically");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Static color_write_enable pNext structural validation.
    {
        PipeSpec ok;
        ok.use_color_write_info = true;
        ok.color_write_enables = {VK_FALSE};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, ok, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "static color write enable pNext accepted with feature");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        PipeSpec bad_count = ok;
        bad_count.color_write_count_override = 2;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad_count, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "color write pNext mismatched attachmentCount rejected");
        PipeSpec null_arr = ok;
        null_arr.color_write_null_array = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, null_arr, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "color write pNext null array rejected");
        PipeSpec bad_chain = ok;
        bad_chain.color_write_bad_pnext = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad_chain, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "color write pNext non-null pNext rejected");
    }
    // Static VK_EXT_depth_clip_enable rasterization pNext validation and
    // static VK_EXT_depth_clip_control viewport pNext validation.
    {
        PipeSpec ok;
        ok.use_raster_depth_clip = true;
        ok.raster_depth_clip_enable = false;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, ok, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "static depth clip enable pNext accepted with extension+feature");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec default_ok;
        default_ok.use_raster_depth_clip = true;
        default_ok.raster_depth_clip_enable = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, default_ok, VK_NULL_HANDLE, &p) ==
                       VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "static depth clip enable TRUE accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec bad_bool = ok;
        bad_bool.raster_depth_clip_bad_bool = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, bad_bool, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "non-boolean static depthClipEnable rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec duplicate = ok;
        duplicate.duplicate_raster_depth_clip = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, duplicate, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "duplicate static rasterization depth clip pNext rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec unknown = ok;
        unknown.use_raster_depth_clip = false;
        unknown.raster_pnext_unknown = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, unknown, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "unknown rasterization pNext rejected loudly");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec vp_ok;
        vp_ok.use_viewport_depth_clip = true;
        vp_ok.viewport_negative_one_to_one = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, vp_ok, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "static viewport negativeOneToOne accepted");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);

        PipeSpec vp_bad = vp_ok;
        vp_bad.viewport_depth_clip_bad_bool = true;
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(ctx, vp_bad, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   p == VK_NULL_HANDLE,
               "non-boolean static negativeOneToOne rejected");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Feature/extension gating on separate devices.
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_feature_device(ctx.phys, false, 0, false, false, &d));
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        for (VkDynamicState state : supported) {
            PipeSpec spec;
            spec.dyn = {state};
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_pipe(sub, spec, VK_NULL_HANDLE, &p) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   ("EDS3 state rejected without extension/feature: " +
                    std::to_string(static_cast<int>(state)))
                       .c_str());
        }
        PipeSpec cwp;
        cwp.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, cwp, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "color write enable state rejected without extension");
        cwp.dyn.clear();
        cwp.use_color_write_info = true;
        cwp.color_write_enables = {VK_TRUE};
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, cwp, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "color write pNext rejected without extension/feature");
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_feature_device(ctx.phys, true, 4u, false, false, &d));
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        PipeSpec ok;
        ok.dyn = {VK_DYNAMIC_STATE_SAMPLE_MASK_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, ok, VK_NULL_HANDLE, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "enabled sampleMask feature accepted");
        if (p) vkDestroyPipeline(d, p, nullptr);
        PipeSpec bad;
        bad.dyn = {VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT};
        p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, bad, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "EDS3 state with feature bit false rejected");
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_feature_device(ctx.phys, false, 0, true, false, &d));
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        PipeSpec bad;
        bad.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, bad, VK_NULL_HANDLE, &p) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "color write enable state requires colorWriteEnable feature");
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    // EDS3 dynamic depth-clip states require both the EDS3 feature bit and
    // their owning extension (depth_clip_enable / depth_clip_control).
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_feature_device(ctx.phys, true, 1024u | 2048u, false,
                                       false, &d));
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        for (VkDynamicState state :
             {VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
              VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT}) {
            PipeSpec spec;
            spec.dyn = {state};
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_pipe(sub, spec, VK_NULL_HANDLE, &p) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   ("dynamic depth clip state requires owning extension: " +
                    std::to_string(static_cast<int>(state)))
                       .c_str());
        }
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    for (int mode = 0; mode < 2; ++mode) {
        VkDevice d = VK_NULL_HANDLE;
        const VkResult dr = create_feature_device(
            ctx.phys, true, mode == 0 ? 1024u : 2048u, false, false, &d,
            mode == 0, mode == 0, mode == 1, mode == 1);
        VK_CHECK(dr);
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        PipeSpec spec;
        spec.dyn = {mode == 0 ? VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT
                              : VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, spec, VK_NULL_HANDLE, &p) ==
                       VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "dynamic depth clip state accepted with extension+feature");
        if (p) vkDestroyPipeline(d, p, nullptr);
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    // Pipeline creation still works with the dependency extension but the
    // depth clip feature disabled; the setter is rejected loudly at record
    // time so the state can never be consumed.
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_feature_device(ctx.phys, true, 1024u | 2048u, false,
                                       false, &d, true, false, true, false));
        Ctx sub;
        sub.device = d;
        EXPECT(sub.attach_device(d), "probe command pool");
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
                    VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(create_pipe(sub, spec, VK_NULL_HANDLE, &p) ==
                       VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "dynamic depth clip pipeline created without owning features");
        if (p) {
            if (begin_cb(sub)) {
                vkCmdSetDepthClipEnableEXT(sub.cb, VK_TRUE);
                vkCmdSetDepthClipNegativeOneToOneEXT(sub.cb, VK_TRUE);
                vkEndCommandBuffer(sub.cb);
                vkResetCommandBuffer(sub.cb, 0);
            }
            vkDestroyPipeline(d, p, nullptr);
        }
        sub.destroy_device_only();
        vkDestroyDevice(d, nullptr);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Missing state, reset, secondary commands
// -----------------------------------------------------------------------------
bool test_missing_reset_secondary(Ctx& ctx) {
    const VkDynamicState supported[] = {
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
        VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
        VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
    };
    Target t;
    if (!create_target(ctx, Mode::DynamicRendering,
                       VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    const float clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    for (VkDynamicState state : supported) {
        PipeSpec spec;
        spec.dyn = {state};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS ||
            p == VK_NULL_HANDLE) {
            EXPECT(false, ("missing-state pipeline created: " +
                           std::to_string(static_cast<int>(state)))
                              .c_str());
            continue;
        }
        std::vector<uint8_t> img;
        if (draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                          nullptr, &img)) {
            EXPECT(img == clear_bytes(),
                   ("missing dynamic state rejects draw: " +
                    std::to_string(static_cast<int>(state)))
                       .c_str());
        }
        vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Missing alpha-to-coverage-on-1x and sample-mask sample-count mismatch
    // reject the draw rather than silently using 1x states.
    {
        PipeSpec a;
        a.dyn = {VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, a, VK_NULL_HANDLE, &p) == VK_SUCCESS) {
            auto set_true = [](Ctx& c, Buffer&) {
                vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_TRUE);
            };
            std::vector<uint8_t> img;
            draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                          set_true, &img);
            EXPECT(img == clear_bytes(),
                   "dynamic alpha-to-coverage true at 1x rejected");
            vkDestroyPipeline(ctx.device, p, nullptr);
        }
        PipeSpec m;
        m.dyn = {VK_DYNAMIC_STATE_SAMPLE_MASK_EXT};
        p = VK_NULL_HANDLE;
        if (create_pipe(ctx, m, VK_NULL_HANDLE, &p) == VK_SUCCESS) {
            auto set_4x = [](Ctx& c, Buffer&) {
                VkSampleMask mask = 0xF;
                vkCmdSetSampleMaskEXT(c.cb, VK_SAMPLE_COUNT_4_BIT, &mask);
            };
            std::vector<uint8_t> img;
            draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                          set_4x, &img);
            EXPECT(img == clear_bytes(),
                   "dynamic sample mask sample-count mismatch rejected");
            vkDestroyPipeline(ctx.device, p, nullptr);
        }
    }
    // Explicit logicOpEnable + blendEnable conflict rejects the draw.
    {
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT,
                    VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
                    VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT};
        spec.logic_op = VK_LOGIC_OP_XOR;
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS) {
            auto conflict = [](Ctx& c, Buffer&) {
                vkCmdSetLogicOpEnableEXT(c.cb, VK_TRUE);
                VkBool32 en = VK_TRUE;
                vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
                VkColorBlendEquationEXT eq{};
                eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                eq.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                eq.colorBlendOp = VK_BLEND_OP_ADD;
                eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                eq.alphaBlendOp = VK_BLEND_OP_ADD;
                vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
            };
            std::vector<uint8_t> img;
            draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                          conflict, &img);
            EXPECT(img == clear_bytes(),
                   "logicOpEnable + blendEnable conflict rejected");
            vkDestroyPipeline(ctx.device, p, nullptr);
        }
    }
    // Reset clears dynamic state (command-buffer and command-pool reset).
    {
        PipeSpec spec;
        spec.dyn = {supported[8]};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        auto set_mask = [](Ctx& c, Buffer&) {
            VkColorComponentFlags mask = 0xF;
            vkCmdSetColorWriteMaskEXT(c.cb, 0, 1, &mask);
        };
        std::vector<uint8_t> img;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear, set_mask,
                      &img);
        EXPECT(all_pixels_are(img, 0, 255, 0, 255),
               "dynamic color mask valid draw renders green");
        // begin/record/end without submit so reset drops the recorded setter
        if (begin_cb(ctx)) {
            begin_clear_draw(ctx, t, Mode::DynamicRendering, clear);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
            VkColorComponentFlags mask = 0xF;
            vkCmdSetColorWriteMaskEXT(ctx.cb, 0, 1, &mask);
            end_draw(ctx, Mode::DynamicRendering);
            vkEndCommandBuffer(ctx.cb);
            vkResetCommandBuffer(ctx.cb, 0);
        }
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear, nullptr,
                      &img);
        EXPECT(img == clear_bytes(),
               "vkResetCommandBuffer clears dynamic state");
        if (begin_cb(ctx)) {
            begin_clear_draw(ctx, t, Mode::DynamicRendering, clear);
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
            VkColorComponentFlags mask = 0xF;
            vkCmdSetColorWriteMaskEXT(ctx.cb, 0, 1, &mask);
            end_draw(ctx, Mode::DynamicRendering);
            vkEndCommandBuffer(ctx.cb);
            vkResetCommandPool(ctx.device, ctx.pool, 0);
        }
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear, nullptr,
                      &img);
        EXPECT(img == clear_bytes(),
               "vkResetCommandPool clears dynamic state");
        vkDestroyPipeline(ctx.device, p, nullptr);
    }
    // Secondary command buffers record a per-draw EDS3 snapshot and reject
    // missing state loudly at record time.
    {
        Target rp_t;
        if (!create_target(ctx, Mode::RenderPass,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &rp_t))
            return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT,
                    VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
                    VK_DYNAMIC_STATE_SAMPLE_MASK_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, rp_t.rp, &p) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer sec = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &sec));
        auto begin_sec = [&](VkCommandBuffer s) {
            VkCommandBufferInheritanceInfo ih{};
            ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            ih.renderPass = rp_t.rp;
            ih.subpass = 0;
            ih.framebuffer = rp_t.fb;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &ih;
            return vkBeginCommandBuffer(s, &bi);
        };
        VK_CHECK(begin_sec(sec));
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
        vkCmdDraw(sec, 6, 1, 0, 0);  // missing state -> rejected, no draw
        VK_CHECK(vkEndCommandBuffer(sec));
        if (begin_cb(ctx)) {
            VkClearValue cv{};
            cv.color.float32[0] = 0.125f;
            cv.color.float32[1] = 0.25f;
            cv.color.float32[2] = 0.375f;
            cv.color.float32[3] = 0.5f;
            VkRenderPassBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            bi.renderPass = rp_t.rp;
            bi.framebuffer = rp_t.fb;
            bi.renderArea = {{0, 0}, {kW, kH}};
            bi.clearValueCount = 1;
            bi.pClearValues = &cv;
            vkCmdBeginRenderPass(ctx.cb, &bi,
                                 VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            vkCmdExecuteCommands(ctx.cb, 1, &sec);
            vkCmdEndRenderPass(ctx.cb);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(ctx.queue));
            vkResetCommandBuffer(ctx.cb, 0);
        }
        EXPECT(read_target(ctx, rp_t) == clear_bytes(),
               "secondary missing dynamic state rejects draw");
        VK_CHECK(vkResetCommandBuffer(sec, 0));
        VK_CHECK(begin_sec(sec));
        vkCmdBindPipeline(sec, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
        vkCmdBindVertexBuffers(sec, 0, 1, &vb.buffer, &off);
        VkBool32 en = VK_TRUE;
        vkCmdSetColorWriteEnableEXT(sec, 1, &en);
        VkColorComponentFlags mask = 0xF;
        vkCmdSetColorWriteMaskEXT(sec, 0, 1, &mask);
        VkSampleMask sm = 1;
        vkCmdSetSampleMaskEXT(sec, VK_SAMPLE_COUNT_1_BIT, &sm);
        vkCmdDraw(sec, 6, 1, 0, 0);
        VK_CHECK(vkEndCommandBuffer(sec));
        if (begin_cb(ctx)) {
            VkClearValue cv{};
            cv.color.float32[0] = 0.125f;
            cv.color.float32[1] = 0.25f;
            cv.color.float32[2] = 0.375f;
            cv.color.float32[3] = 0.5f;
            VkRenderPassBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            bi.renderPass = rp_t.rp;
            bi.framebuffer = rp_t.fb;
            bi.renderArea = {{0, 0}, {kW, kH}};
            bi.clearValueCount = 1;
            bi.pClearValues = &cv;
            vkCmdBeginRenderPass(ctx.cb, &bi,
                                 VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            vkCmdExecuteCommands(ctx.cb, 1, &sec);
            vkCmdEndRenderPass(ctx.cb);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(ctx.queue));
            vkResetCommandBuffer(ctx.cb, 0);
        }
        EXPECT(all_pixels_are(read_target(ctx, rp_t), 0, 255, 0, 255),
               "secondary EDS3 dynamic snapshot renders green");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_target(ctx, &rp_t);
    }
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &t);
    return true;
}

// -----------------------------------------------------------------------------
// Positive output-changing state cases and static/dynamic equivalence
// -----------------------------------------------------------------------------
void state_all_defaults(Ctx& c, Buffer&) {
    VkCommandBuffer cb = c.cb;
    vkCmdSetDepthClampEnableEXT(cb, VK_FALSE);
    vkCmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
    VkSampleMask sm = 1;
    vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, &sm);
    vkCmdSetAlphaToCoverageEnableEXT(cb, VK_FALSE);
    vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
    VkBool32 off = VK_FALSE;
    vkCmdSetColorBlendEnableEXT(cb, 0, 1, &off);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.colorBlendOp = VK_BLEND_OP_ADD;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(cb, 0, 1, &eq);
    VkColorComponentFlags mask = 0xF;
    vkCmdSetColorWriteMaskEXT(cb, 0, 1, &mask);
    VkBool32 on = VK_TRUE;
    vkCmdSetColorWriteEnableEXT(cb, 1, &on);
    vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
    vkCmdSetDepthClipEnableEXT(cb, VK_TRUE);
    vkCmdSetDepthClipNegativeOneToOneEXT(cb, VK_FALSE);
}

bool test_equivalence(Ctx& ctx, Mode mode, const char* prefix) {
    Target t;
    if (!create_target(ctx, mode, VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    const float clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    PipeSpec ref_spec;
    VkPipeline ref_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, ref_spec, mode == Mode::RenderPass ? t.rp : nullptr,
                    &ref_pipe) != VK_SUCCESS)
        return false;
    PipeSpec dyn_spec;
    dyn_spec.dyn = {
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
        VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
        VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
    };
    dyn_spec.depth_clamp_enable = true;
    dyn_spec.use_raster_depth_clip = true;
    dyn_spec.raster_depth_clip_enable = false;
    dyn_spec.use_viewport_depth_clip = true;
    dyn_spec.viewport_negative_one_to_one = true;
    dyn_spec.polygon_mode = VK_POLYGON_MODE_POINT;
    dyn_spec.static_sample_mask = true;
    dyn_spec.sample_mask = 0;
    dyn_spec.alpha_to_coverage = true;
    dyn_spec.alpha_to_one = true;
    dyn_spec.logic_op_enable = true;
    dyn_spec.logic_op = VK_LOGIC_OP_XOR;
    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = VK_TRUE;
    ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    ba.colorBlendOp = VK_BLEND_OP_ADD;
    ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    ba.alphaBlendOp = VK_BLEND_OP_ADD;
    ba.colorWriteMask = 0x0;
    dyn_spec.attachments = {ba};
    dyn_spec.use_color_write_info = true;
    dyn_spec.color_write_enables = {VK_FALSE};
    VkPipeline dyn_pipe = VK_NULL_HANDLE;
    if (create_pipe(ctx, dyn_spec, mode == Mode::RenderPass ? t.rp : nullptr,
                    &dyn_pipe) != VK_SUCCESS)
        return false;
    std::vector<uint8_t> ref_img, dyn_img;
    if (!draw_and_read(ctx, t, mode, ref_pipe, vb, clear, nullptr, &ref_img,
                       (std::string(prefix) + "_static.bin").c_str()))
        return false;
    if (!draw_and_read(ctx, t, mode, dyn_pipe, vb, clear,
                       state_all_defaults, &dyn_img,
                       (std::string(prefix) + "_dynamic.bin").c_str()))
        return false;
    EXPECT(all_pixels_are(ref_img, 0, 255, 0, 255),
           "static reference renders full green quad");
    EXPECT(dyn_img == ref_img,
           "dynamic EDS3 state matches conflicting static reference");
    vkDestroyPipeline(ctx.device, ref_pipe, nullptr);
    vkDestroyPipeline(ctx.device, dyn_pipe, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &t);
    return true;
}

void set_cw_on(Ctx& c, Buffer&) {
    VkBool32 en = VK_TRUE;
    vkCmdSetColorWriteEnableEXT(c.cb, 1, &en);
}
void set_cw_off(Ctx& c, Buffer&) {
    VkBool32 en = VK_FALSE;
    vkCmdSetColorWriteEnableEXT(c.cb, 1, &en);
    VkBool32 bad[5] = {VK_TRUE, VK_TRUE, VK_TRUE, VK_TRUE, VK_TRUE};
    vkCmdSetColorWriteEnableEXT(c.cb, 5, bad);
    vkCmdSetColorWriteEnableEXT(c.cb, 1, nullptr);
}
void set_mask_g(Ctx& c, Buffer&) {
    VkColorComponentFlags mask = 0x2;
    vkCmdSetColorWriteMaskEXT(c.cb, 0, 1, &mask);
    VkColorComponentFlags bad = 0x1F;
    vkCmdSetColorWriteMaskEXT(c.cb, 0, 1, &bad);
    vkCmdSetColorWriteMaskEXT(c.cb, 0, 1, nullptr);
}
void set_mask_zero(Ctx& c, Buffer&) {
    VkColorComponentFlags mask = 0x0;
    vkCmdSetColorWriteMaskEXT(c.cb, 0, 1, &mask);
}
void set_blend_off(Ctx& c, Buffer&) {
    VkBool32 en = VK_FALSE;
    vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.colorBlendOp = VK_BLEND_OP_ADD;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
}
void set_blend_add(Ctx& c, Buffer&) {
    VkBool32 en = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.colorBlendOp = VK_BLEND_OP_ADD;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
    VkColorBlendEquationEXT bad{};
    bad.srcColorBlendFactor = static_cast<VkBlendFactor>(99);
    bad.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    bad.colorBlendOp = VK_BLEND_OP_ADD;
    bad.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    bad.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    bad.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &bad);
}
void set_blend_sub(Ctx& c, Buffer&) {
    VkBool32 en = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.colorBlendOp = VK_BLEND_OP_SUBTRACT;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    eq.alphaBlendOp = VK_BLEND_OP_SUBTRACT;
    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
}
void set_blend_generic(Ctx& c, Buffer&) {
    VkBool32 en = VK_TRUE;
    vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
    VkColorBlendEquationEXT eq{};
    eq.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.colorBlendOp = VK_BLEND_OP_ADD;
    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    eq.alphaBlendOp = VK_BLEND_OP_ADD;
    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
}
void set_logic_on(Ctx& c, Buffer&) {
    vkCmdSetLogicOpEnableEXT(c.cb, VK_TRUE);
}
void set_logic_off(Ctx& c, Buffer&) {
    vkCmdSetLogicOpEnableEXT(c.cb, VK_FALSE);
}
void set_sm_on(Ctx& c, Buffer&) {
    VkSampleMask m = 1;
    vkCmdSetSampleMaskEXT(c.cb, VK_SAMPLE_COUNT_1_BIT, &m);
}
void set_sm_off(Ctx& c, Buffer&) {
    VkSampleMask m = 0;
    vkCmdSetSampleMaskEXT(c.cb, VK_SAMPLE_COUNT_1_BIT, &m);
    VkSampleMask bad = 0;
    vkCmdSetSampleMaskEXT(c.cb, VK_SAMPLE_COUNT_1_BIT, nullptr);
    vkCmdSetSampleMaskEXT(c.cb, static_cast<VkSampleCountFlagBits>(0), &bad);
}
void set_dc_off(Ctx& c, Buffer&) {
    vkCmdSetDepthClampEnableEXT(c.cb, VK_FALSE);
}
void set_dc_on(Ctx& c, Buffer&) {
    vkCmdSetDepthClampEnableEXT(c.cb, VK_TRUE);
}
void set_clip_on(Ctx& c, Buffer&) {
    vkCmdSetDepthClipEnableEXT(c.cb, VK_TRUE);
}
void set_clip_off(Ctx& c, Buffer&) {
    vkCmdSetDepthClipEnableEXT(c.cb, VK_FALSE);
}
void set_neg_off(Ctx& c, Buffer&) {
    vkCmdSetDepthClipNegativeOneToOneEXT(c.cb, VK_FALSE);
}
void set_neg_on(Ctx& c, Buffer&) {
    vkCmdSetDepthClipNegativeOneToOneEXT(c.cb, VK_TRUE);
}
void set_poly_fill(Ctx& c, Buffer&) {
    vkCmdSetPolygonModeEXT(c.cb, VK_POLYGON_MODE_FILL);
}
void set_poly_point(Ctx& c, Buffer&) {
    vkCmdSetPolygonModeEXT(c.cb, VK_POLYGON_MODE_POINT);
    vkCmdSetPolygonModeEXT(c.cb, static_cast<VkPolygonMode>(99));
}

bool test_functional(Ctx& ctx) {
    const float clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    const float red_clear[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float zero_clear[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PipeSpec base;
    // ---- depth clamp: z=1.5 clipped off vs clamped and drawn --------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 1.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_dc_off, &off, "depth_clamp_off.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_dc_on, &on, "depth_clamp_on.bin");
        EXPECT(off == clear_bytes(),
               "dynamic depthClamp false clips z=1.5 quad");
        EXPECT(all_pixels_are(on, 0, 255, 0, 255),
               "dynamic depthClamp true clamps z=1.5 quad and draws");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- dynamic depthClipEnable: z=1.5 clipped vs clamped ---------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 1.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> clipped, clamped;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_clip_on, &clipped, "depth_clip_enabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_clip_off, &clamped, "depth_clip_disabled.bin");
        EXPECT(clipped == clear_bytes(),
               "dynamic depthClipEnable true clips z=1.5 quad");
        EXPECT(all_pixels_are(clamped, 0, 255, 0, 255),
               "dynamic depthClipEnable false clamps z=1.5 quad and draws");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- dynamic negativeOneToOne: z=-0.5 clipped vs mapped --------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, -0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> default_clip, neg_clip;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_neg_off, &default_clip, "neg_one_to_one_off.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_neg_on, &neg_clip, "neg_one_to_one_on.bin");
        EXPECT(default_clip == clear_bytes(),
               "dynamic negativeOneToOne false clips z=-0.5 quad");
        EXPECT(all_pixels_are(neg_clip, 0, 255, 0, 255),
               "dynamic negativeOneToOne true maps z=-0.5 inside the volume");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- polygon mode dynamic line/point changes output -------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_POLYGON_MODE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> fill, point;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_poly_fill, &fill, "polygon_fill.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_poly_point, &point, "polygon_point.bin");
        EXPECT(all_pixels_are(fill, 0, 255, 0, 255),
               "dynamic polygonMode FILL fills the quad");
        EXPECT(point != fill && point != clear_bytes(),
               "dynamic polygonMode POINT changes the rasterized output");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- colorWriteEnable --------------------------------------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_cw_off, &off, "cw_disabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_cw_on, &on, "cw_enabled.bin");
        EXPECT(off == clear_bytes(), "colorWriteEnable FALSE leaves clear");
        EXPECT(all_pixels_are(on, 0, 255, 0, 255),
               "colorWriteEnable TRUE writes source green");
        // Static pNext false vs true, and dynamic override of static false.
        PipeSpec sp;
        sp.use_color_write_info = true;
        sp.color_write_enables = {VK_FALSE};
        VkPipeline static_off = VK_NULL_HANDLE;
        if (create_pipe(ctx, sp, VK_NULL_HANDLE, &static_off) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> simg;
        draw_and_read(ctx, t, Mode::DynamicRendering, static_off, vb, clear,
                      nullptr, &simg, "cw_static_disabled.bin");
        EXPECT(simg == clear_bytes(),
               "static colorWriteEnable FALSE leaves clear");
        sp.color_write_enables = {VK_TRUE};
        VkPipeline static_on = VK_NULL_HANDLE;
        if (create_pipe(ctx, sp, VK_NULL_HANDLE, &static_on) != VK_SUCCESS)
            return false;
        draw_and_read(ctx, t, Mode::DynamicRendering, static_on, vb, clear,
                      nullptr, &simg, "cw_static_enabled.bin");
        EXPECT(all_pixels_are(simg, 0, 255, 0, 255),
               "static colorWriteEnable TRUE writes green");
        PipeSpec dyn_over;
        dyn_over.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
        dyn_over.use_color_write_info = true;
        dyn_over.color_write_enables = {VK_FALSE};
        VkPipeline over_pipe = VK_NULL_HANDLE;
        if (create_pipe(ctx, dyn_over, VK_NULL_HANDLE, &over_pipe) !=
            VK_SUCCESS)
            return false;
        draw_and_read(ctx, t, Mode::DynamicRendering, over_pipe, vb, clear,
                      set_cw_on, &simg, "cw_dynamic_override.bin");
        EXPECT(all_pixels_are(simg, 0, 255, 0, 255),
               "dynamic colorWriteEnable TRUE overrides static FALSE");
        vkDestroyPipeline(ctx.device, p, nullptr);
        vkDestroyPipeline(ctx.device, static_off, nullptr);
        vkDestroyPipeline(ctx.device, static_on, nullptr);
        vkDestroyPipeline(ctx.device, over_pipe, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- colorWriteMask ----------------------------------------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> g, zero;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_mask_g, &g, "cwm_g.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_mask_zero, &zero, "cwm_zero.bin");
        bool g_ok = g.size() == kImageBytes;
        for (size_t i = 0; g_ok && i < g.size(); i += 4)
            if (g[i] != 32 || g[i + 1] != 255 || g[i + 2] != 96 ||
                g[i + 3] != 128)
                g_ok = false;
        EXPECT(g_ok,
               "dynamic colorWriteMask G writes only green channel and "
               "ignores invalid mask");
        EXPECT(zero == clear_bytes(),
               "dynamic colorWriteMask 0 leaves clear");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- blendEnable / blendEquation --------------------------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
                    VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, add, sub, gen;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_blend_off, &off, "blend_disabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_blend_add, &add, "blend_add.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_blend_sub, &sub, "blend_sub.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_blend_generic, &gen, "blend_generic.bin");
        EXPECT(all_pixels_are(off, 0, 0, 255, 255),
               "blendEnable FALSE replaces with blue source");
        EXPECT(all_pixels_are(add, 255, 0, 255, 255),
               "dynamic ONE/ONE ADD blends red clear + blue = magenta");
        EXPECT(all_pixels_are(sub, 0, 0, 255, 0),
               "dynamic ONE/ONE SUBTRACT yields blue delta with zero alpha");
        EXPECT(all_pixels_are(gen, 0, 0, 0, 255),
               "dynamic generic DST_COLOR/ZERO equation yields black");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- logicOpEnable -----------------------------------------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT};
        spec.logic_op = VK_LOGIC_OP_XOR;
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_logic_off, &off, "logic_disabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_logic_on, &on, "logic_enabled.bin");
        EXPECT(all_pixels_are(off, 0, 0, 255, 255),
               "logicOpEnable FALSE keeps replace blue");
        EXPECT(all_pixels_are(on, 255, 0, 255, 0),
               "dynamic logicOpEnable TRUE XORs red clear and blue source");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- sampleMask --------------------------------------------------------
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_SAMPLE_MASK_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> on, off;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear, set_sm_on,
                      &on, "sample_mask_on.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear, set_sm_off,
                      &off, "sample_mask_off.bin");
        EXPECT(all_pixels_are(on, 0, 255, 0, 255),
               "dynamic sampleMask bit0 enabled draws green");
        EXPECT(off == clear_bytes(),
               "dynamic sampleMask bit0 disabled suppresses draw");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // ---- alphaToCoverage / alphaToOne at 4x MSAA with resolve --------------
    {
        Target t;
        if (!create_target(ctx, Mode::RenderPass, VK_FORMAT_R8G8B8A8_UNORM, 4,
                           true, &t))
            return false;
        Buffer vb_zero, vb_half;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 0.0f, &vb_zero) ||
            !make_quad(ctx, 0.5f, 0.5f, 0.0f, 0.0f, &vb_half))
            return false;
        PipeSpec spec;
        spec.samples = VK_SAMPLE_COUNT_4_BIT;
        spec.frag = "alpha_const.frag.spv";
        spec.dyn = {VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
                    VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, t.rp, &p) != VK_SUCCESS) return false;
        auto a2c_off = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_FALSE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_FALSE);
        };
        auto a2c_on = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_TRUE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_FALSE);
        };
        auto a2o_off = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_FALSE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_FALSE);
        };
        auto a2o_on = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_FALSE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_TRUE);
        };
        std::vector<uint8_t> c_off, c_on, o_off, o_on;
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_zero, zero_clear,
                      a2c_off, &c_off, "alpha2c_off.bin");
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_zero, zero_clear,
                      a2c_on, &c_on, "alpha2c_on.bin");
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_half, zero_clear,
                      a2o_off, &o_off, "alpha2o_off.bin");
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_half, zero_clear,
                      a2o_on, &o_on, "alpha2o_on.bin");
        EXPECT(all_pixels_are(c_off, 255, 0, 255, 0),
               "alpha=0 without alpha-to-coverage writes magenta alpha0");
        EXPECT(all_pixels_are(c_on, 0, 0, 0, 0),
               "dynamic alphaToCoverage with alpha=0 drops all samples");
        bool a2o_off_ok = o_off.size() == kImageBytes;
        bool a2o_on_ok = o_on.size() == kImageBytes;
        for (size_t i = 0; a2o_off_ok && i < o_off.size(); i += 4) {
            if (o_off[i] != 255 || o_off[i + 1] != 0 || o_off[i + 2] != 255 ||
                o_off[i + 3] < 120 || o_off[i + 3] > 135)
                a2o_off_ok = false;
        }
        for (size_t i = 0; a2o_on_ok && i < o_on.size(); i += 4) {
            if (o_on[i] != 255 || o_on[i + 1] != 0 || o_on[i + 2] != 255 ||
                o_on[i + 3] != 255)
                a2o_on_ok = false;
        }
        EXPECT(a2o_off_ok, "alpha=0.5 without alphaToOne keeps half alpha");
        EXPECT(a2o_on_ok, "dynamic alphaToOne forces resolved alpha to 255");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb_zero);
        destroy_buffer(ctx, &vb_half);
        destroy_target(ctx, &t);
    }
    if (!rtl_subset()) {
        // ---- RGBA32F dynamic blending is mandatory on the host path --------
        Target ft;
        if (create_target(ctx, Mode::DynamicRendering,
                          VK_FORMAT_R32G32B32A32_SFLOAT, 1, false, &ft)) {
            Buffer vb;
            make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &vb);
            PipeSpec spec;
            spec.color_format = VK_FORMAT_R32G32B32A32_SFLOAT;
            spec.dyn = {VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
                        VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT};
            VkPipeline p = VK_NULL_HANDLE;
            if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) == VK_SUCCESS) {
                auto blend_add = [](Ctx& c, Buffer&) {
                    VkBool32 en = VK_TRUE;
                    vkCmdSetColorBlendEnableEXT(c.cb, 0, 1, &en);
                    VkColorBlendEquationEXT eq{};
                    eq.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                    eq.colorBlendOp = VK_BLEND_OP_ADD;
                    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    eq.alphaBlendOp = VK_BLEND_OP_ADD;
                    vkCmdSetColorBlendEquationEXT(c.cb, 0, 1, &eq);
                };
                std::vector<uint8_t> img;
                draw_and_read(ctx, ft, Mode::DynamicRendering, p, vb,
                              zero_clear, blend_add, &img);
                bool blend_ok = img.size() == kFloatImageBytes;
                for (size_t i = 0; blend_ok && i < img.size(); i += 16) {
                    float px[4];
                    std::memcpy(px, img.data() + i, 16);
                    if (std::fabs(px[0]) > 1e-6f ||
                        std::fabs(px[1]) > 1e-6f ||
                        std::fabs(px[2] - 1.0f) > 1e-6f ||
                        std::fabs(px[3] - 1.0f) > 1e-6f)
                        blend_ok = false;
                }
                EXPECT(blend_ok,
                       "RGBA32F dynamic blendEnable applies ONE/ONE ADD");
                vkDestroyPipeline(ctx.device, p, nullptr);
            }
            destroy_buffer(ctx, &vb);
        }
        destroy_target(ctx, &ft);
        // ---- dual-source dynamic equation constraints ---------------------
        {
            PipeSpec spec;
            VkPipeline p = VK_NULL_HANDLE;
            spec.attachments = {VkPipelineColorBlendAttachmentState{}};
            VkPipelineColorBlendAttachmentState& ba = spec.attachments[0];
            ba.blendEnable = VK_FALSE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
            ba.colorWriteMask = 0xF;
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout);
            VkShaderModule vs = module(ctx, "depth_tri.vert.spv");
            VkShaderModule fs = module(ctx, "depth_tri.frag.spv");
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
            vis.sType =
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vis.vertexBindingDescriptionCount = 1;
            vis.pVertexBindingDescriptions = &binding;
            vis.vertexAttributeDescriptionCount = 2;
            vis.pVertexAttributeDescriptions = attrs;
            VkPipelineInputAssemblyStateCreateInfo ias{};
            ias.sType =
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport vp{0, 0, float(kW), float(kH), 0, 1};
            VkRect2D sc{{0, 0}, {kW, kH}};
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
            VkPipelineColorBlendStateCreateInfo cbs{};
            cbs.sType =
                VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            cbs.attachmentCount = 1;
            cbs.pAttachments = &ba;
            VkPipelineDynamicStateCreateInfo dyn{};
            dyn.sType =
                VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            VkDynamicState ds = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
            dyn.dynamicStateCount = 1;
            dyn.pDynamicStates = &ds;
            VkPipelineRenderingCreateInfo pri{};
            pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            pri.colorAttachmentCount = 1;
            VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
            pri.pColorAttachmentFormats = &fmt;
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
            ci.pDynamicState = &dyn;
            ci.layout = layout;
            ci.pNext = &pri;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
            EXPECT(rr == VK_SUCCESS && p != VK_NULL_HANDLE,
                   "dual-source constraint pipeline created");
            if (p) {
                // Verify invalid second-attachment dual-source setter is
                // rejected before mutation; this pipeline has 1 attachment.
                if (begin_cb(ctx)) {
                    VkColorBlendEquationEXT eq{};
                    eq.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                    eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
                    eq.colorBlendOp = VK_BLEND_OP_ADD;
                    eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                    eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                    eq.alphaBlendOp = VK_BLEND_OP_ADD;
                    vkCmdSetColorBlendEquationEXT(ctx.cb, 1, 1, &eq);
                    vkEndCommandBuffer(ctx.cb);
                    vkResetCommandBuffer(ctx.cb, 0);
                }
                vkDestroyPipeline(ctx.device, p, nullptr);
            }
            vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            vkDestroyShaderModule(ctx.device, vs, nullptr);
            vkDestroyShaderModule(ctx.device, fs, nullptr);
        }
        // ---- 2-attachment MRT per-attachment dynamic mask/enable ----------
        {
            Image c0{}, c1{};
            create_image(ctx, &c0, VK_FORMAT_R8G8B8A8_UNORM, 1,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            create_image(ctx, &c1, VK_FORMAT_R8G8B8A8_UNORM, 1,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            VkAttachmentDescription atts[2]{};
            for (int i = 0; i < 2; ++i) {
                atts[i].format = VK_FORMAT_R8G8B8A8_UNORM;
                atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
                atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                atts[i].finalLayout =
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            VkAttachmentReference refs[2] = {
                {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 2;
            sub.pColorAttachments = refs;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 2;
            rpi.pAttachments = atts;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp);
            VkImageView views[2] = {c0.view, c1.view};
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 2;
            fbi.pAttachments = views;
            fbi.width = kW;
            fbi.height = kH;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb);
            VkPipelineColorBlendAttachmentState bas[2]{};
            for (int i = 0; i < 2; ++i) {
                bas[i].blendEnable = VK_FALSE;
                bas[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                bas[i].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
                bas[i].colorBlendOp = VK_BLEND_OP_ADD;
                bas[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                bas[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                bas[i].alphaBlendOp = VK_BLEND_OP_ADD;
                bas[i].colorWriteMask = 0xF;
            }
            PipeSpec spec;
            spec.frag = "mrt.frag.spv";
            spec.attachments = {bas[0], bas[1]};
            spec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
                        VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
            VkPipeline p = VK_NULL_HANDLE;
            if (create_pipe(ctx, spec, rp, &p) == VK_SUCCESS) {
                Buffer vb;
                make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb);
                auto set_a = [](Ctx& c, Buffer&) {
                    VkColorComponentFlags masks[2] = {0xF, 0x0};
                    vkCmdSetColorWriteMaskEXT(c.cb, 0, 2, masks);
                    VkBool32 en[2] = {VK_FALSE, VK_TRUE};
                    vkCmdSetColorWriteEnableEXT(c.cb, 2, en);
                };
                auto set_b = [](Ctx& c, Buffer&) {
                    VkColorComponentFlags masks[2] = {0x1, 0xF};
                    vkCmdSetColorWriteMaskEXT(c.cb, 0, 2, masks);
                    VkBool32 en[2] = {VK_TRUE, VK_FALSE};
                    vkCmdSetColorWriteEnableEXT(c.cb, 2, en);
                };
                auto run_mrt = [&](StateFn fn, bool stage_a) {
                    begin_cb(ctx);
                    VkClearValue cv[2]{};
                    for (int a = 0; a < 2; ++a)
                        for (int i = 0; i < 4; ++i)
                            cv[a].color.float32[i] = 0.5f;
                    VkRenderPassBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                    bi.renderPass = rp;
                    bi.framebuffer = fb;
                    bi.renderArea = {{0, 0}, {kW, kH}};
                    bi.clearValueCount = 2;
                    bi.pClearValues = cv;
                    vkCmdBeginRenderPass(ctx.cb, &bi,
                                         VK_SUBPASS_CONTENTS_INLINE);
                    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      p);
                    VkDeviceSize off = 0;
                    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
                    fn(ctx, vb);
                    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
                    vkCmdEndRenderPass(ctx.cb);
                    vkEndCommandBuffer(ctx.cb);
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &ctx.cb;
                    vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
                    vkQueueWaitIdle(ctx.queue);
                    vkResetCommandBuffer(ctx.cb, 0);
                    auto b0 = read_image_bytes(ctx, c0);
                    auto b1 = read_image_bytes(ctx, c1);
                    bool ok = true;
                    for (size_t i = 0; i < kImageBytes; i += 4) {
                        for (int k = 0; k < 4; ++k) {
                            const uint8_t w0 =
                                stage_a ? 128
                                        : ((k == 0) ? 64 : 128);
                            const uint8_t w1 = 128;
                            if (b0[i + k] != w0 || b1[i + k] != w1)
                                ok = false;
                        }
                    }
                    EXPECT(ok, "per-attachment dynamic color mask/enable MRT");
                };
                run_mrt(set_a, true);
                run_mrt(set_b, false);
                vkDestroyPipeline(ctx.device, p, nullptr);
                destroy_buffer(ctx, &vb);
            }
            vkDestroyFramebuffer(ctx.device, fb, nullptr);
            vkDestroyRenderPass(ctx.device, rp, nullptr);
            destroy_image(ctx, &c0);
            destroy_image(ctx, &c1);
        }
    }
    return true;
}

// Compact RTL differential subset: one real draw per EDS3 feature group with
// deterministic full-screen output and byte-exact RefBackend/RTL comparison.
bool test_rtl_subset(Ctx& ctx) {
    const float clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    const float red_clear[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float zero_clear[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // depthClamp pair
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 1.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_dc_off, &off, "depth_clamp_off.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_dc_on, &on, "depth_clamp_on.bin");
        EXPECT(off == clear_bytes(), "RTL subset depthClamp false clear");
        EXPECT(all_pixels_are(on, 0, 255, 0, 255),
               "RTL subset depthClamp true renders green");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // dynamic depthClipEnable pair
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 1.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> clipped, clamped;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_clip_on, &clipped, "depth_clip_enabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_clip_off, &clamped, "depth_clip_disabled.bin");
        EXPECT(clipped == clear_bytes(),
               "RTL subset dynamic depthClipEnable true clips z=1.5");
        EXPECT(all_pixels_are(clamped, 0, 255, 0, 255),
               "RTL subset dynamic depthClipEnable false renders green");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // dynamic negativeOneToOne pair
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, -0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> clipped, mapped;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_neg_off, &clipped, "neg_one_to_one_off.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_neg_on, &mapped, "neg_one_to_one_on.bin");
        EXPECT(clipped == clear_bytes(),
               "RTL subset dynamic negativeOneToOne false clips z=-0.5");
        EXPECT(all_pixels_are(mapped, 0, 255, 0, 255),
               "RTL subset dynamic negativeOneToOne true renders green");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // polygonMode point single draw
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_POLYGON_MODE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> pt;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_poly_point, &pt, "polygon_point.bin");
        EXPECT(pt != clear_bytes(), "RTL subset polygon point non-empty");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // colorWriteEnable pair + colorWriteMask single
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off, on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_cw_off, &off, "cw_disabled.bin");
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_cw_on, &on, "cw_enabled.bin");
        EXPECT(off == clear_bytes(), "RTL subset colorWriteEnable false clear");
        EXPECT(all_pixels_are(on, 0, 255, 0, 255),
               "RTL subset colorWriteEnable true green");
        vkDestroyPipeline(ctx.device, p, nullptr);
        PipeSpec mspec;
        mspec.dyn = {VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT};
        VkPipeline mp = VK_NULL_HANDLE;
        if (create_pipe(ctx, mspec, VK_NULL_HANDLE, &mp) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> g;
        draw_and_read(ctx, t, Mode::DynamicRendering, mp, vb, clear,
                      set_mask_g, &g, "cwm_g.bin");
        bool g_ok = g.size() == kImageBytes;
        for (size_t i = 0; g_ok && i < g.size(); i += 4)
            if (g[i] != 32 || g[i + 1] != 255 || g[i + 2] != 96 ||
                g[i + 3] != 128)
                g_ok = false;
        EXPECT(g_ok, "RTL subset colorWriteMask G output");
        vkDestroyPipeline(ctx.device, mp, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // blendEnable/Equation single draw (ADD ONE/ONE magenta)
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
                    VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> add;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_blend_add, &add, "blend_add.bin");
        EXPECT(all_pixels_are(add, 255, 0, 255, 255),
               "RTL subset dynamic blend ADD ONE/ONE magenta");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // logicOpEnable single draw
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 1.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT};
        spec.logic_op = VK_LOGIC_OP_XOR;
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> on;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, red_clear,
                      set_logic_on, &on, "logic_enabled.bin");
        EXPECT(all_pixels_are(on, 255, 0, 255, 0),
               "RTL subset dynamic logicOpEnable XOR");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // sampleMask off single draw
    {
        Target t;
        if (!create_target(ctx, Mode::DynamicRendering,
                           VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
            return false;
        Buffer vb;
        if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
        PipeSpec spec;
        spec.dyn = {VK_DYNAMIC_STATE_SAMPLE_MASK_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS)
            return false;
        std::vector<uint8_t> off;
        draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                      set_sm_off, &off, "sample_mask_off.bin");
        EXPECT(off == clear_bytes(),
               "RTL subset sampleMask bit0 off leaves clear");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb);
        destroy_target(ctx, &t);
    }
    // alphaToCoverage-on and alphaToOne-on 4x MSAA resolve draws
    {
        Target t;
        if (!create_target(ctx, Mode::RenderPass, VK_FORMAT_R8G8B8A8_UNORM, 4,
                           true, &t))
            return false;
        Buffer vb_zero, vb_half;
        if (!make_quad(ctx, 0.5f, 0.0f, 0.0f, 0.0f, &vb_zero) ||
            !make_quad(ctx, 0.5f, 0.5f, 0.0f, 0.0f, &vb_half))
            return false;
        PipeSpec spec;
        spec.samples = VK_SAMPLE_COUNT_4_BIT;
        spec.frag = "alpha_const.frag.spv";
        spec.dyn = {VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
                    VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT};
        VkPipeline p = VK_NULL_HANDLE;
        if (create_pipe(ctx, spec, t.rp, &p) != VK_SUCCESS) return false;
        auto a2c_on = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_TRUE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_FALSE);
        };
        auto a2o_on = [](Ctx& c, Buffer&) {
            vkCmdSetAlphaToCoverageEnableEXT(c.cb, VK_FALSE);
            vkCmdSetAlphaToOneEnableEXT(c.cb, VK_TRUE);
        };
        std::vector<uint8_t> c_on, o_on;
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_zero, zero_clear,
                      a2c_on, &c_on, "alpha2c_on.bin");
        draw_and_read(ctx, t, Mode::RenderPass, p, vb_half, zero_clear,
                      a2o_on, &o_on, "alpha2o_on.bin");
        EXPECT(all_pixels_are(c_on, 0, 0, 0, 0),
               "RTL subset dynamic alphaToCoverage alpha=0 clears");
        bool o_ok = o_on.size() == kImageBytes;
        for (size_t i = 0; o_ok && i < o_on.size(); i += 4)
            if (o_on[i] != 255 || o_on[i + 1] != 0 || o_on[i + 2] != 255 ||
                o_on[i + 3] != 255)
                o_ok = false;
        EXPECT(o_ok, "RTL subset dynamic alphaToOne forces alpha 255");
        vkDestroyPipeline(ctx.device, p, nullptr);
        destroy_buffer(ctx, &vb_zero);
        destroy_buffer(ctx, &vb_half);
        destroy_target(ctx, &t);
    }
    return true;
}

// Negative setter calls in a valid recording must not corrupt prior state.
bool test_invalid_setters(Ctx& ctx) {
    Target t;
    if (!create_target(ctx, Mode::DynamicRendering,
                       VK_FORMAT_R8G8B8A8_UNORM, 1, false, &t))
        return false;
    Buffer vb;
    if (!make_quad(ctx, 0.5f, 0.0f, 1.0f, 0.0f, &vb)) return false;
    const float clear[4] = {0.125f, 0.25f, 0.375f, 0.5f};
    PipeSpec spec;
    spec.dyn = {VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
                VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
                VK_DYNAMIC_STATE_SAMPLE_MASK_EXT,
                VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
                VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT,
                VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT,
                VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
                VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
                VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
                VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT,
                VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
                VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
    VkPipeline p = VK_NULL_HANDLE;
    if (create_pipe(ctx, spec, VK_NULL_HANDLE, &p) != VK_SUCCESS) return false;
    auto valid_then_invalid = [](Ctx& c, Buffer&) {
        Buffer dummy{};
        state_all_defaults(c, dummy);
        VkCommandBuffer cb = c.cb;
        // Unsupported EDS3 feature setter stubs reject without state change.
        vkCmdSetRasterizationSamplesEXT(cb, VK_SAMPLE_COUNT_4_BIT);
        vkCmdSetTessellationDomainOriginEXT(
            cb, VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);
        vkCmdSetRasterizationStreamEXT(cb, 0);
        vkCmdSetConservativeRasterizationModeEXT(
            cb, VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT);
        vkCmdSetExtraPrimitiveOverestimationSizeEXT(cb, 0.25f);
        vkCmdSetSampleLocationsEnableEXT(cb, VK_TRUE);
        VkColorBlendAdvancedEXT adv{};
        vkCmdSetColorBlendAdvancedEXT(cb, 0, 1, &adv);
        vkCmdSetLineRasterizationModeEXT(
            cb, VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT);
        vkCmdSetLineStippleEnableEXT(cb, VK_TRUE);
        // Non-boolean depth-clip setter values are rejected preserving the
        // valid defaults recorded above.
        vkCmdSetDepthClipEnableEXT(cb, static_cast<VkBool32>(2));
        vkCmdSetDepthClipNegativeOneToOneEXT(cb, static_cast<VkBool32>(2));
        // Invalid supported setter values must be ignored and keep defaults.
        VkColorComponentFlags bad_mask = 0x1F;
        vkCmdSetColorWriteMaskEXT(cb, 0, 1, &bad_mask);
        VkColorComponentFlags masks[2] = {0x0, 0x0};
        vkCmdSetColorWriteMaskEXT(cb, 3, 2, masks);
        VkBool32 bad_en[5] = {VK_FALSE, VK_FALSE, VK_FALSE, VK_FALSE,
                              VK_FALSE};
        vkCmdSetColorWriteEnableEXT(cb, 5, bad_en);
        vkCmdSetColorWriteEnableEXT(cb, 1, nullptr);
        VkColorBlendEquationEXT bad_eq{};
        bad_eq.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        bad_eq.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        bad_eq.colorBlendOp = static_cast<VkBlendOp>(99);
        bad_eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        bad_eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        bad_eq.alphaBlendOp = VK_BLEND_OP_ADD;
        vkCmdSetColorBlendEquationEXT(cb, 0, 1, &bad_eq);
        vkCmdSetColorBlendEnableEXT(cb, 4, 1, nullptr);
        VkSampleMask sm = 0;
        vkCmdSetSampleMaskEXT(cb, static_cast<VkSampleCountFlagBits>(3), &sm);
        vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, nullptr);
        vkCmdSetDepthClampEnableEXT(cb, VK_FALSE);
        vkCmdSetPolygonModeEXT(cb, static_cast<VkPolygonMode>(99));
    };
    std::vector<uint8_t> img;
    draw_and_read(ctx, t, Mode::DynamicRendering, p, vb, clear,
                  valid_then_invalid, &img);
    EXPECT(all_pixels_are(img, 0, 255, 0, 255),
           "invalid/unsupported setters ignored preserving valid EDS3 state");
    vkDestroyPipeline(ctx.device, p, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_target(ctx, &t);
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    Ctx ctx;
    if (!ctx.create_instance()) return 1;
    if (!ctx.create_main_device()) return 1;
    bool ok = test_contract(ctx);
    if (!rtl_subset()) {
        ok = test_pipeline_matrix(ctx) && ok;
        ok = test_missing_reset_secondary(ctx) && ok;
        ok = test_equivalence(ctx, Mode::RenderPass, "equiv_rp") && ok;
        ok = test_equivalence(ctx, Mode::DynamicRendering, "equiv_dr") && ok;
        ok = test_functional(ctx) && ok;
        ok = test_invalid_setters(ctx) && ok;
    } else {
        ok = test_equivalence(ctx, Mode::RenderPass, "equiv_rp") && ok;
        ok = test_rtl_subset(ctx) && ok;
    }
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_dynamic_state_eds3: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_dynamic_state_eds3: PASS\n");
    return 0;
}
