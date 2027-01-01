// Vulkan 1.1 StorageInputOutput16 (storageInputOutput16) graphics stage-I/O
// slice: 16-bit vertex outputs and fragment inputs (float16/int16/uint16
// scalar/packs), host RefBackend draws and RefBackend-vs-RTL byte-exact
// differential dumps, plus loud compiler/pipeline/feature negatives.
//
// When AURORA_VK_IO16_OUT is set every colour attachment is dumped for the
// differential driver (run_io16_rtl.py).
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

#include "spirv13_modules.hpp"

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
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
            return false;                                                   \
        }                                                                   \
    } while (0)

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

constexpr uint32_t kW = 4;
constexpr uint32_t kH = 4;
std::string g_outdir;

void write_dump(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

// Independent IEEE binary16 helpers (RNE) used by the expected-image model.
uint32_t f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3FFu;
        return sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
    if (exp == 31) return sign | 0x7F800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}

double f16_to_double(uint16_t h) {
    const uint32_t bits = f16_to_f32_bits(h);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return static_cast<double>(f);
}

uint16_t f16_from_double(double v) {
    const bool neg = std::signbit(v);
    const uint16_t sign = neg ? 0x8000u : 0u;
    const double a = std::fabs(v);
    if (std::isnan(a)) return static_cast<uint16_t>(sign | 0x7E00u);
    if (std::isinf(a) || a >= 65520.0)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (a == 0.0) return sign;
    if (a < 6.103515625e-05) {
        const double scaled = a * 16777216.0;
        const double fl = std::floor(scaled);
        uint32_t m = static_cast<uint32_t>(fl);
        const double rem = scaled - fl;
        if (rem > 0.5 || (rem == 0.5 && (m & 1u))) ++m;
        if (m == 0) return sign;
        if (m >= 1024u) return static_cast<uint16_t>(sign | 0x0400u);
        return static_cast<uint16_t>(sign | m);
    }
    int e = 0;
    const double f = std::frexp(a, &e);
    int he = e + 14;
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const double frac = std::ldexp(f, 11) - 1024.0;
    const double fl = std::floor(frac);
    uint32_t m = static_cast<uint32_t>(fl);
    const double rem = frac - fl;
    if (rem > 0.5 || (rem == 0.5 && (m & 1u))) {
        ++m;
        if (m == 1024u) {
            m = 0;
            ++he;
            if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(he) << 10) |
                                 static_cast<uint16_t>(m));
}

double f16_of_value(double v) {
    return f16_to_double(f16_from_double(v));
}

// Non-flat 16-bit varying interpolation result domain: signed Q8.24 (matching
// the RTL fixed-function rasterizer) truncated toward zero, saturating to the
// int32 endpoint, then packed to binary16 RNE.
double q24_value(double v) {
    if (std::isnan(v))
        return std::signbit(v) ? -2147483647.0 / 16777216.0
                               : 2147483647.0 / 16777216.0;
    double q = std::trunc(v * 16777216.0);
    if (q > 2147483647.0) q = 2147483647.0;
    if (q < -2147483648.0) q = -2147483648.0;
    return q / 16777216.0;
}

uint16_t f16_q24(double v) { return f16_from_double(q24_value(v)); }

VkDevice make_device(VkPhysicalDevice phys, bool shader_f16, bool shader_i16,
                     bool storage16, bool shader_i8 = false) {
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8.shaderFloat16 = shader_f16 ? VK_TRUE : VK_FALSE;
    f16i8.shaderInt8 = shader_i8 ? VK_TRUE : VK_FALSE;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16.storageInputOutput16 = storage16 ? VK_TRUE : VK_FALSE;
    s16.storageBuffer16BitAccess = VK_FALSE;
    s16.uniformAndStorageBuffer16BitAccess = VK_FALSE;
    s16.storagePushConstant16 = VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features.shaderInt16 = shader_i16 ? VK_TRUE : VK_FALSE;
    f2.features.shaderFloat64 = VK_FALSE;
    f2.pNext = &f16i8;
    f16i8.pNext = &s16;
    static const char* kExtensions[] = {
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_KHR_storage_buffer_storage_class",
    };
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
    dci.enabledExtensionCount =
        static_cast<uint32_t>(sizeof(kExtensions) / sizeof(kExtensions[0]));
    dci.ppEnabledExtensionNames = kExtensions;
    dci.pNext = &f2;
    VkDevice dev = VK_NULL_HANDLE;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateDevice -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return dev;
}

struct GfxContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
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

        VkPhysicalDeviceShaderFloat16Int8Features qf16{};
        qf16.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDevice16BitStorageFeatures q16{};
        q16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        q16.pNext = &qf16;
        VkPhysicalDeviceVulkan11Features q11{};
        q11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        q11.pNext = &q16;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q11;
        vkGetPhysicalDeviceFeatures2(phys, &qf2);
        EXPECT(q16.storageInputOutput16 == VK_TRUE,
               "16BitStorageFeatures advertises storageInputOutput16");
        EXPECT(q11.storageInputOutput16 == VK_TRUE,
               "Vulkan11Features advertises storageInputOutput16");
        EXPECT(qf16.shaderInt8 == VK_TRUE,
               "ShaderFloat16Int8Features advertises shaderInt8");

        device = make_device(phys, true, true, true, true);
        if (!device) return false;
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
};

VkRenderPass create_render_pass(VkDevice device) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &rpi, nullptr, &rp) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return rp;
}

VkShaderModule make_module_bytes(VkDevice device,
                                 const std::vector<uint8_t>& blob,
                                 const char* label) {
    EXPECT(!blob.empty(), (std::string("empty shader ") + label).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &si, nullptr, &m) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

VkShaderModule make_module(VkDevice device, const std::string& name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    return make_module_bytes(device, read_file_bytes(path), path.c_str());
}

struct Vertex16 {
    float pos[4];
    float attr[4];
};

VkResult create_pipeline_modules(
    VkDevice device, VkRenderPass rp, VkShaderModule vs, VkShaderModule fs,
    const VkPipelineVertexInputStateCreateInfo& vis,
    uint32_t color_attachment_count, VkPipelineLayout* layout_out,
    VkPipeline* pipeline_out) {
    *layout_out = VK_NULL_HANDLE;
    *pipeline_out = VK_NULL_HANDLE;
    if (!vs || !fs) return VK_ERROR_INITIALIZATION_FAILED;
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = 4;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkResult r = vkCreatePipelineLayout(device, &pli, nullptr, layout_out);
    if (r != VK_SUCCESS) return r;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(kW),
                  static_cast<float>(kH), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kW, kH}};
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
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    std::vector<VkPipelineColorBlendAttachmentState> cbas(
        color_attachment_count ? color_attachment_count : 1, cba);
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = static_cast<uint32_t>(cbas.size());
    cbs.pAttachments = cbas.data();
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = *layout_out;
    ci.renderPass = rp;
    r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  pipeline_out);
    return r;
}

VkResult create_pipeline_vis(
    VkDevice device, VkRenderPass rp, const std::string& vert,
    const std::string& frag,
    const VkPipelineVertexInputStateCreateInfo& vis,
    uint32_t color_attachment_count, VkPipelineLayout* layout_out,
    VkPipeline* pipeline_out) {
    *layout_out = VK_NULL_HANDLE;
    *pipeline_out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module(device, vert);
    VkShaderModule fs = make_module(device, frag);
    VkResult r = create_pipeline_modules(device, rp, vs, fs, vis,
                                         color_attachment_count, layout_out,
                                         pipeline_out);
    if (vs) vkDestroyShaderModule(device, vs, nullptr);
    if (fs) vkDestroyShaderModule(device, fs, nullptr);
    return r;
}

VkResult create_pipeline_words(
    VkDevice device, VkRenderPass rp, const std::vector<uint8_t>& vert,
    const std::vector<uint8_t>& frag,
    const VkPipelineVertexInputStateCreateInfo& vis,
    uint32_t color_attachment_count, VkPipelineLayout* layout_out,
    VkPipeline* pipeline_out) {
    *layout_out = VK_NULL_HANDLE;
    *pipeline_out = VK_NULL_HANDLE;
    VkShaderModule vs = make_module_bytes(device, vert, "vertex words");
    VkShaderModule fs = make_module_bytes(device, frag, "fragment words");
    VkResult r = create_pipeline_modules(device, rp, vs, fs, vis,
                                         color_attachment_count, layout_out,
                                         pipeline_out);
    if (vs) vkDestroyShaderModule(device, vs, nullptr);
    if (fs) vkDestroyShaderModule(device, fs, nullptr);
    return r;
}

VkResult create_pipeline(VkDevice device, VkRenderPass rp,
                         const std::string& vert, const std::string& frag,
                         VkPipelineLayout* layout_out,
                         VkPipeline* pipeline_out) {
    VkVertexInputBindingDescription binding{
        0, sizeof(Vertex16), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    return create_pipeline_vis(device, rp, vert, frag, vis, 1, layout_out,
                               pipeline_out);
}

struct Pass {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;

    void destroy(VkDevice device) {
        if (vb) vkDestroyBuffer(device, vb, nullptr);
        if (vb_mem) vkFreeMemory(device, vb_mem, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (fb) vkDestroyFramebuffer(device, fb, nullptr);
        if (rp) vkDestroyRenderPass(device, rp, nullptr);
        if (view) vkDestroyImageView(device, view, nullptr);
        if (image) vkDestroyImage(device, image, nullptr);
        if (image_mem) vkFreeMemory(device, image_mem, nullptr);
        *this = Pass{};
    }
};

bool setup_pass_custom(VkDevice device, const std::string& vert,
                       const std::string& frag, const void* verts,
                       size_t bytes, VkVertexInputBindingDescription binding,
                       const std::vector<VkVertexInputAttributeDescription>& attrs,
                       Pass* o) {
    o->rp = create_render_pass(device);
    if (!o->rp) return false;
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
    vis.pVertexAttributeDescriptions = attrs.data();
    if (create_pipeline_vis(device, o->rp, vert, frag, vis, 1, &o->layout,
                            &o->pipeline) != VK_SUCCESS)
        return false;
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(device, &ii, nullptr, &o->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, o->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &o->image_mem));
    VK_CHECK(vkBindImageMemory(device, o->image, o->image_mem, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = o->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(device, &vi, nullptr, &o->view));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = o->rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &o->view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(device, &fbi, nullptr, &o->fb));
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &o->vb));
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(device, o->vb, &breq);
    VkMemoryAllocateInfo bmai{};
    bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bmai.allocationSize = breq.size;
    bmai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(device, &bmai, nullptr, &o->vb_mem));
    VK_CHECK(vkBindBufferMemory(device, o->vb, o->vb_mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(device, o->vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    std::memcpy(mapped, verts, bytes);
    vkUnmapMemory(device, o->vb_mem);
    return true;
}

bool setup_pass(VkDevice device, const std::string& vert,
                const std::string& frag, const Vertex16* verts, size_t bytes,
                Pass* o) {
    VkVertexInputBindingDescription binding{
        0, sizeof(Vertex16), VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs(2);
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16};
    return setup_pass_custom(device, vert, frag, verts, bytes, binding, attrs,
                             o);
}

bool submit_and_read(GfxContext& ctx, const Pass& o, uint32_t mode,
                     std::vector<uint8_t>* color) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clear{};
    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.0f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 0.0f;
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = o.rp;
    rbi.framebuffer = o.fb;
    rbi.renderArea = {{0, 0}, {kW, kH}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &o.vb, &offset);
    vkCmdPushConstants(ctx.cb, o.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4,
                       &mode);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    color->assign(static_cast<size_t>(kW) * kH * 4, 0);
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, o.image_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(color->data(), mapped, color->size());
    vkUnmapMemory(ctx.device, o.image_mem);
    return true;
}

double edge2d(double ax, double ay, double bx, double by, double px,
              double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}
bool is_top_left(double ax, double ay, double bx, double by) {
    const double dx = bx - ax;
    const double dy = by - ay;
    return (dy == 0.0 && dx > 0.0) || dy < 0.0;
}

struct TriModel {
    double sx[3] = {0, 0, 0};
    double sy[3] = {0, 0, 0};
    double w[3] = {1, 1, 1};
    double attr[3][4] = {};
    double area = 0.0;
};

TriModel make_model(const Vertex16 v[3]) {
    TriModel t;
    for (int i = 0; i < 3; ++i) {
        t.w[i] = static_cast<double>(v[i].pos[3]);
        const double nx = static_cast<double>(v[i].pos[0]) / t.w[i];
        const double ny = static_cast<double>(v[i].pos[1]) / t.w[i];
        t.sx[i] = (nx * 0.5 + 0.5) * static_cast<double>(kW);
        t.sy[i] = (ny * 0.5 + 0.5) * static_cast<double>(kH);
        for (int c = 0; c < 4; ++c)
            t.attr[i][c] = f16_of_value(static_cast<double>(v[i].attr[c]));
    }
    t.area = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], t.sx[2], t.sy[2]);
    return t;
}

bool covered_at(const TriModel& t, double px, double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    auto inside = [&](double e, int ia, int ib) {
        return e > 0.0 ||
               (e == 0.0 && is_top_left(t.sx[ia], t.sy[ia], t.sx[ib],
                                        t.sy[ib]));
    };
    if (t.area > 0.0)
        return inside(e0, 1, 2) && inside(e1, 2, 0) && inside(e2, 0, 1);
    return inside(-e0, 2, 1) && inside(-e1, 0, 2) && inside(-e2, 1, 0);
}

double eval_comp(const TriModel& t, int comp, bool noperspective, double px,
                 double py) {
    const double e0 = edge2d(t.sx[1], t.sy[1], t.sx[2], t.sy[2], px, py);
    const double e1 = edge2d(t.sx[2], t.sy[2], t.sx[0], t.sy[0], px, py);
    const double e2 = edge2d(t.sx[0], t.sy[0], t.sx[1], t.sy[1], px, py);
    const double l0 = e0 / t.area;
    const double l1 = e1 / t.area;
    const double l2 = e2 / t.area;
    if (noperspective)
        return l0 * t.attr[0][comp] + l1 * t.attr[1][comp] +
               l2 * t.attr[2][comp];
    const double den = l0 / t.w[0] + l1 / t.w[1] + l2 / t.w[2];
    if (std::fabs(den) < 1e-12) return 0.0;
    return (l0 * t.attr[0][comp] / t.w[0] +
            l1 * t.attr[1][comp] / t.w[1] +
            l2 * t.attr[2][comp] / t.w[2]) / den;
}

std::vector<uint8_t> expected_flat(const TriModel& t) {
    std::vector<uint8_t> out(static_cast<size_t>(kW) * kH * 4, 0);
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            if (!covered_at(t, x + 0.5, y + 0.5)) continue;
            uint8_t* p = out.data() + (static_cast<size_t>(y) * kW + x) * 4;
            p[0] = p[1] = p[2] = p[3] = 255;
        }
    return out;
}

std::vector<uint8_t> expected_smooth(const TriModel& t, uint32_t mode) {
    std::vector<uint8_t> out(static_cast<size_t>(kW) * kH * 4, 0);
    for (uint32_t y = 0; y < kH; ++y)
        for (uint32_t x = 0; x < kW; ++x) {
            const double px = x + 0.5;
            const double py = y + 0.5;
            if (!covered_at(t, px, py)) continue;
            const uint16_t smooth[4] = {
                f16_q24(eval_comp(t, 0, false, px, py)),
                f16_q24(eval_comp(t, 1, false, px, py)),
                f16_q24(eval_comp(t, 2, false, px, py)),
                f16_q24(eval_comp(t, 3, false, px, py))};
            const uint16_t linear[4] = {
                f16_q24(eval_comp(t, 0, true, px, py)),
                f16_q24(eval_comp(t, 1, true, px, py)),
                f16_q24(eval_comp(t, 2, true, px, py)),
                f16_q24(eval_comp(t, 3, true, px, py))};
            uint16_t a = 0, b = 0;
            switch (mode) {
                case 0: a = smooth[0]; b = smooth[1]; break;
                case 1: a = smooth[2]; b = smooth[3]; break;
                case 2: a = linear[0]; b = linear[1]; break;
                case 3: a = linear[2]; b = linear[3]; break;
                case 4:
                    a = f16_q24(eval_comp(t, 0, false, px, py));
                    b = linear[1];
                    break;
                case 5:
                    a = linear[2];
                    b = f16_from_double(t.attr[0][3]);  // provoking vertex 0
                    break;
                default: break;
            }
            uint8_t* p = out.data() + (static_cast<size_t>(y) * kW + x) * 4;
            p[0] = static_cast<uint8_t>(a & 0xFFu);
            p[1] = static_cast<uint8_t>((a >> 8) & 0xFFu);
            p[2] = static_cast<uint8_t>(b & 0xFFu);
            p[3] = static_cast<uint8_t>((b >> 8) & 0xFFu);
        }
    return out;
}

bool run_colour_case(GfxContext& ctx, const char* tag,
                     const std::string& vs, const std::string& fs,
                     const Vertex16* verts, const std::vector<uint8_t>& want,
                     uint32_t mode, std::vector<uint8_t>* got_out) {
    Pass o;
    if (!setup_pass(ctx.device, vs, fs, verts, sizeof(Vertex16) * 3, &o)) {
        o.destroy(ctx.device);
        std::fprintf(stderr, "FAIL: %s setup/pipeline\n", tag);
        ++g_failures;
        return false;
    }
    std::vector<uint8_t> got;
    bool ok = submit_and_read(ctx, o, mode, &got);
    if (ok) {
        if (got != want) {
            size_t first = 0;
            while (first < got.size() && first < want.size() &&
                   got[first] == want[first])
                ++first;
            std::fprintf(stderr,
                         "FAIL: %s mismatch at byte %zu: got 0x%02x want "
                         "0x%02x\n",
                         tag, first,
                         first < got.size() ? got[first] : 0,
                         first < want.size() ? want[first] : 0);
            ++g_failures;
            ok = false;
        }
        write_dump(std::string(tag) + ".bin", got);
        std::printf("io16: %s %s\n", tag, ok ? "PASS" : "FAIL");
    } else {
        std::fprintf(stderr, "FAIL: %s draw failed\n", tag);
        ++g_failures;
    }
    if (got_out) *got_out = got;
    o.destroy(ctx.device);
    return ok;
}

bool test_flat(GfxContext& ctx) {
    Vertex16 v[3] = {};
    // Screen-space triangle (0,0)-(4,0)-(0,4); clip = screen*0.5-1.
    v[0].pos[0] = -1.0f; v[0].pos[1] = -1.0f; v[0].pos[2] = 0.5f; v[0].pos[3] = 1.0f;
    v[1].pos[0] = 1.0f;  v[1].pos[1] = -1.0f; v[1].pos[2] = 0.5f; v[1].pos[3] = 1.0f;
    v[2].pos[0] = -1.0f; v[2].pos[1] = 1.0f;  v[2].pos[2] = 0.5f; v[2].pos[3] = 1.0f;
    const float attrs[3][4] = {
        {0.25f, 0.25f, 0.25f, 0.25f},
        {0.5f, 0.5f, 0.5f, 0.5f},
        {1.0f, 0.5f, -0.0f, 0.75f},
    };
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 4; ++c) v[i].attr[c] = attrs[i][c];
    const TriModel model = make_model(v);
    const std::vector<uint8_t> want = expected_flat(model);
    bool ok = true;
    for (uint32_t mode = 0; mode < 3; ++mode) {
        const std::string tag = "flat_mode" + std::to_string(mode);
        ok = run_colour_case(ctx, tag.c_str(), "io16_flat.vert.spv",
                             "io16_flat.frag.spv", v, want, mode, nullptr) &&
             ok;
    }
    return ok;
}

bool test_smooth(GfxContext& ctx) {
    Vertex16 v[3] = {};
    const float attrs[3][4] = {
        {0.25f, 0.5f, 0.75f, 1.0f},
        {0.5f, 0.25f, 0.125f, 0.75f},
        {1.0f, 0.75f, 0.5f, 0.5f},
    };
    for (int i = 0; i < 3; ++i) {
        const float w = i == 0 ? 1.0f : (i == 1 ? 2.0f : 4.0f);
        const float sx = i == 1 ? static_cast<float>(kW) : 0.0f;
        const float sy = i == 2 ? static_cast<float>(kH) : 0.0f;
        v[i].pos[0] = (sx / (kW * 0.5f) - 1.0f) * w;
        v[i].pos[1] = (sy / (kH * 0.5f) - 1.0f) * w;
        v[i].pos[2] = 0.5f * w;
        v[i].pos[3] = w;
        for (int c = 0; c < 4; ++c) v[i].attr[c] = attrs[i][c];
    }
    const TriModel model = make_model(v);
    bool ok = true;
    for (uint32_t mode = 0; mode < 6; ++mode) {
        const std::vector<uint8_t> want = expected_smooth(model, mode);
        const std::string tag = "smooth_mode" + std::to_string(mode);
        ok = run_colour_case(ctx, tag.c_str(), "io16_smooth.vert.spv",
                             "io16_smooth.frag.spv", v, want, mode,
                             nullptr) &&
             ok;
    }

    // Exact binary16 tie-to-even rounding geometry: pixel (1,1) centre is
    // (1.5,1.5), with barycentric weight 0.5 on v0 and v1 (v2 duplicates v0).
    // x averages 0x3800/0x3801 -> tie rounds to even 0x3800; y averages
    // 0x3801/0x3802 -> tie rounds to even 0x3802.
    Vertex16 tie[3] = {};
    const double sx[3] = {0.5, 2.5, 0.5};
    const double sy[3] = {-0.5, -0.5, 5.5};
    for (int i = 0; i < 3; ++i) {
        tie[i].pos[0] = static_cast<float>(sx[i] * 0.5 - 1.0);
        tie[i].pos[1] = static_cast<float>(sy[i] * 0.5 - 1.0);
        tie[i].pos[2] = 0.5f;
        tie[i].pos[3] = 1.0f;
    }
    tie[0].attr[0] = static_cast<float>(f16_to_double(0x3800));
    tie[1].attr[0] = static_cast<float>(f16_to_double(0x3801));
    tie[2].attr[0] = tie[0].attr[0];
    tie[0].attr[1] = static_cast<float>(f16_to_double(0x3801));
    tie[1].attr[1] = static_cast<float>(f16_to_double(0x3802));
    tie[2].attr[1] = tie[0].attr[1];
    for (int i = 0; i < 3; ++i) {
        tie[i].attr[2] = 0.5f;
        tie[i].attr[3] = 0.5f;
    }
    const TriModel tie_model = make_model(tie);
    const std::vector<uint8_t> tie_want = expected_smooth(tie_model, 0);
    std::vector<uint8_t> tie_got;
    const bool tie_ok = run_colour_case(
        ctx, "smooth_tie", "io16_smooth.vert.spv", "io16_smooth.frag.spv",
        tie, tie_want, 0, &tie_got);
    const size_t off = (1u * kW + 1u) * 4;
    if (tie_got.size() >= off + 4) {
        const bool exact = tie_got[off + 0] == 0x00 &&
                           tie_got[off + 1] == 0x38 &&
                           tie_got[off + 2] == 0x02 &&
                           tie_got[off + 3] == 0x38;
        EXPECT(exact, "smooth_tie pixel(1,1) RNE tie bits");
        if (!exact)
            std::fprintf(stderr,
                         "FAIL: smooth_tie pixel(1,1) got %02x %02x %02x "
                         "%02x want 00 38 02 38\n",
                         tie_got[off], tie_got[off + 1], tie_got[off + 2],
                         tie_got[off + 3]);
    } else {
        EXPECT(false, "smooth_tie readback size");
    }
    return ok && tie_ok;
}


struct Vertex16In {
    float pos[4];
    uint8_t attr[32];
};
static_assert(sizeof(Vertex16In) == 48, "Vertex16In layout");

void put_u16le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

bool test_vertex_input16(GfxContext& ctx) {
    Vertex16In vin[3] = {};
    const float pos[3][4] = {
        {-1.0f, -1.0f, 0.5f, 1.0f},
        {1.0f, -1.0f, 0.5f, 1.0f},
        {-1.0f, 1.0f, 0.5f, 1.0f},
    };
    Vertex16 model_v[3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 4; ++c) {
            vin[i].pos[c] = pos[i][c];
            model_v[i].pos[c] = pos[i][c];
        }
        // f16vec4(1.0, 0.5, -0.0, 0.75)
        put_u16le(vin[i].attr + 0, 0x3C00u);
        put_u16le(vin[i].attr + 2, 0x3800u);
        put_u16le(vin[i].attr + 4, 0x8000u);
        put_u16le(vin[i].attr + 6, 0x3A00u);
        // i16vec4(-6, -3, -2, 1234)
        put_u16le(vin[i].attr + 8, 0xFFFAu);
        put_u16le(vin[i].attr + 10, 0xFFFDu);
        put_u16le(vin[i].attr + 12, 0xFFFEu);
        put_u16le(vin[i].attr + 14, 1234u);
        // u16vec4(2500, 65535, 0, 32768)
        put_u16le(vin[i].attr + 16, 2500u);
        put_u16le(vin[i].attr + 18, 65535u);
        put_u16le(vin[i].attr + 20, 0u);
        put_u16le(vin[i].attr + 22, 32768u);
        // scalars: f16 1.0, i16 -1234, u16 65532
        put_u16le(vin[i].attr + 24, 0x3C00u);
        put_u16le(vin[i].attr + 26, static_cast<uint16_t>(-1234));
        put_u16le(vin[i].attr + 28, 65532u);
    }
    VkVertexInputBindingDescription binding{
        0, sizeof(Vertex16In), VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> attrs = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {2, 0, VK_FORMAT_R16G16B16A16_SFLOAT, 16},
        {3, 0, VK_FORMAT_R16G16B16A16_SINT, 24},
        {4, 0, VK_FORMAT_R16G16B16A16_UINT, 32},
        {5, 0, VK_FORMAT_R16_SFLOAT, 40},
        {6, 0, VK_FORMAT_R16_SINT, 42},
        {7, 0, VK_FORMAT_R16_UINT, 44},
    };
    Pass o;
    if (!setup_pass_custom(ctx.device, "io16_vin_flat.vert.spv",
                           "io16_vin_flat.frag.spv", vin, sizeof(vin),
                           binding, attrs, &o)) {
        o.destroy(ctx.device);
        EXPECT(false, "vertex input16 setup/pipeline");
        return false;
    }
    const TriModel model = make_model(model_v);
    const std::vector<uint8_t> want = expected_flat(model);
    bool ok = true;
    for (uint32_t mode = 0; mode < 3; ++mode) {
        std::vector<uint8_t> got;
        const std::string tag = "vin_mode" + std::to_string(mode);
        if (!submit_and_read(ctx, o, mode, &got) || got != want) {
            size_t first = 0;
            while (first < got.size() && first < want.size() &&
                   got[first] == want[first])
                ++first;
            std::fprintf(stderr,
                         "FAIL: %s mismatch at byte %zu: got 0x%02x want "
                         "0x%02x\n",
                         tag.c_str(), first,
                         first < got.size() ? got[first] : 0,
                         first < want.size() ? want[first] : 0);
            ++g_failures;
            ok = false;
        } else {
            std::printf("io16: %s PASS\n", tag.c_str());
        }
        write_dump(tag + ".bin", got);
    }
    o.destroy(ctx.device);
    return ok;
}

VkRenderPass create_render_pass_3(VkDevice device, VkFormat f1, VkFormat f2) {
    VkAttachmentDescription att[3]{};
    const VkFormat formats[3] = {VK_FORMAT_R8G8B8A8_UNORM, f1, f2};
    for (int i = 0; i < 3; ++i) {
        att[i].format = formats[i];
        att[i].samples = VK_SAMPLE_COUNT_1_BIT;
        att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[i].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkAttachmentReference refs[3]{};
    for (int i = 0; i < 3; ++i)
        refs[i] = {static_cast<uint32_t>(i),
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 3;
    sub.pColorAttachments = refs;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 3;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &rpi, nullptr, &rp) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return rp;
}

bool test_fragment_output16(GfxContext& ctx) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    const std::string dev_name = props.deviceName ? props.deviceName : "";
    if (dev_name.find("SimBackend") != std::string::npos ||
        dev_name.find("RTL") != std::string::npos) {
        std::printf("io16: fragment_output16 SKIP (R16 colour attachments "
                    "are not supported by the RTL ROP)\n");
        return true;
    }
    struct FCase {
        const char* frag;
        VkFormat vec_fmt;
        VkFormat scalar_fmt;
        uint8_t vec_pixel[4];
        uint8_t scalar_pixel[2];
    };
    const FCase cases[] = {
        {"io16_fout_float.frag.spv", VK_FORMAT_R16G16_SFLOAT,
         VK_FORMAT_R16_SFLOAT, {0x00, 0x3E, 0x00, 0xB4}, {0x00, 0xB8}},
        {"io16_fout_sint.frag.spv", VK_FORMAT_R16G16_SINT,
         VK_FORMAT_R16_SINT, {0xFE, 0xFF, 0xD2, 0x04}, {0x2E, 0xFB}},
        {"io16_fout_uint.frag.spv", VK_FORMAT_R16G16_UINT,
         VK_FORMAT_R16_UINT, {0x60, 0xEA, 0x02, 0x00}, {0xFC, 0xFF}},
    };
    // Two full-screen triangles.
    const float verts[6][4] = {
        {-1.0f, -1.0f, 0.5f, 1.0f}, {1.0f, -1.0f, 0.5f, 1.0f},
        {-1.0f, 1.0f, 0.5f, 1.0f},  {-1.0f, 1.0f, 0.5f, 1.0f},
        {1.0f, -1.0f, 0.5f, 1.0f},  {1.0f, 1.0f, 0.5f, 1.0f},
    };
    const VkVertexInputBindingDescription binding{
        0, 16, VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attr{
        0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    bool ok = true;
    for (const FCase& fc : cases) {
        const VkFormat fmts[3] = {VK_FORMAT_R8G8B8A8_UNORM, fc.vec_fmt,
                                  fc.scalar_fmt};
        const uint32_t bpps[3] = {4, 4, 2};
        VkRenderPass rp = create_render_pass_3(ctx.device, fc.vec_fmt,
                                               fc.scalar_fmt);
        if (!rp) {
            EXPECT(false, "fragment_output16 render pass");
            ok = false;
            continue;
        }
        // create_pipeline_vis builds the pipeline object and shader modules
        // internally; pass the minimal one-attribute vertex input state.
        VkVertexInputBindingDescription b = binding;
        VkVertexInputAttributeDescription a = attr;
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &b;
        vis.vertexAttributeDescriptionCount = 1;
        vis.pVertexAttributeDescriptions = &a;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkResult r = create_pipeline_vis(ctx.device, rp,
                                         "io16_fout_min.vert.spv", fc.frag,
                                         vis, 3, &layout, &pipeline);
        if (r != VK_SUCCESS || !pipeline) {
            EXPECT(false, ("fragment_output16 pipeline " +
                           std::string(fc.frag)).c_str());
            if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            vkDestroyRenderPass(ctx.device, rp, nullptr);
            ok = false;
            continue;
        }
        VkImage images[3]{};
        VkDeviceMemory mems[3]{};
        VkImageView views[3]{};
        bool images_ok = true;
        for (int i = 0; i < 3; ++i) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = fmts[i];
            ii.extent = {kW, kH, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(ctx.device, &ii, nullptr, &images[i]) !=
                VK_SUCCESS) {
                images_ok = false;
                break;
            }
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, images[i], &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(ctx.device, &mai, nullptr, &mems[i]) !=
                    VK_SUCCESS ||
                vkBindImageMemory(ctx.device, images[i], mems[i], 0) !=
                    VK_SUCCESS) {
                images_ok = false;
                break;
            }
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = images[i];
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = fmts[i];
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(ctx.device, &vi, nullptr, &views[i]) !=
                VK_SUCCESS) {
                images_ok = false;
                break;
            }
        }
        EXPECT(images_ok, "fragment_output16 images");
        if (!images_ok) {
            for (int i = 0; i < 3; ++i) {
                if (views[i]) vkDestroyImageView(ctx.device, views[i], nullptr);
                if (images[i]) vkDestroyImage(ctx.device, images[i], nullptr);
                if (mems[i]) vkFreeMemory(ctx.device, mems[i], nullptr);
            }
            vkDestroyPipeline(ctx.device, pipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            vkDestroyRenderPass(ctx.device, rp, nullptr);
            ok = false;
            continue;
        }
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 3;
        fbi.pAttachments = views;
        fbi.width = kW;
        fbi.height = kH;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = sizeof(verts);
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer vb = VK_NULL_HANDLE;
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &vb));
        VkMemoryRequirements vreq{};
        vkGetBufferMemoryRequirements(ctx.device, vb, &vreq);
        VkMemoryAllocateInfo vmai{};
        vmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        vmai.allocationSize = vreq.size;
        vmai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &vmai, nullptr, &vb_mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));
        void* vmap = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vmap));
        std::memcpy(vmap, verts, sizeof(verts));
        vkUnmapMemory(ctx.device, vb_mem);

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbi));
        VkClearValue clear[3]{};
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 3;
        rbi.pClearValues = clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (sr == VK_SUCCESS) sr = vkQueueWaitIdle(ctx.queue);
        EXPECT(sr == VK_SUCCESS, "fragment_output16 submit");
        bool case_ok = sr == VK_SUCCESS;
        for (int t = 0; t < 3; ++t) {
            void* mapped = nullptr;
            VkResult mr = vkMapMemory(ctx.device, mems[t], 0, VK_WHOLE_SIZE,
                                      0, &mapped);
            if (mr != VK_SUCCESS || !mapped) {
                EXPECT(false, "fragment_output16 map");
                case_ok = false;
                continue;
            }
            const size_t pixel_bytes = bpps[t];
            const size_t bytes = static_cast<size_t>(kW) * kH * pixel_bytes;
            std::vector<uint8_t> got(bytes);
            std::memcpy(got.data(), mapped, bytes);
            vkUnmapMemory(ctx.device, mems[t]);
            std::vector<uint8_t> want(bytes, 0);
            if (t == 1) {
                for (uint32_t p = 0; p < kW * kH; ++p)
                    std::memcpy(want.data() + p * 4, fc.vec_pixel, 4);
            } else if (t == 2) {
                for (uint32_t p = 0; p < kW * kH; ++p)
                    std::memcpy(want.data() + p * 2, fc.scalar_pixel, 2);
            } else {
                uint8_t c[4] = {255, 0, 255, 255};
                const std::string frag_name = fc.frag;
                if (frag_name.find("sint") != std::string::npos) {
                    c[0] = 255; c[1] = 255; c[2] = 0; c[3] = 255;
                } else if (frag_name.find("uint") != std::string::npos) {
                    c[0] = 0; c[1] = 255; c[2] = 255; c[3] = 255;
                }
                for (uint32_t p = 0; p < kW * kH; ++p)
                    std::memcpy(want.data() + p * 4, c, 4);
            }
            if (got != want) {
                size_t first = 0;
                while (first < got.size() && first < want.size() &&
                       got[first] == want[first])
                    ++first;
                std::fprintf(stderr,
                             "FAIL: fragment_output16 %s attachment %d "
                             "mismatch at byte %zu: got 0x%02x want 0x%02x\n",
                             fc.frag, t, first,
                             first < got.size() ? got[first] : 0,
                             first < want.size() ? want[first] : 0);
                ++g_failures;
                case_ok = false;
            }
        }
        if (case_ok) {
            std::printf("io16: fragment_output16 %s PASS\n", fc.frag);
            ok = true;
        } else {
            ok = false;
        }
        vkDestroyBuffer(ctx.device, vb, nullptr);
        vkFreeMemory(ctx.device, vb_mem, nullptr);
        vkDestroyFramebuffer(ctx.device, fb, nullptr);
        for (int i = 0; i < 3; ++i) {
            vkDestroyImageView(ctx.device, views[i], nullptr);
            vkDestroyImage(ctx.device, images[i], nullptr);
            vkFreeMemory(ctx.device, mems[i], nullptr);
        }
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyRenderPass(ctx.device, rp, nullptr);
    }
    return ok;
}

bool test_pipeline_negatives(GfxContext& ctx) {
    VkRenderPass rp = create_render_pass(ctx.device);
    if (!rp) return false;
    struct Neg {
        const char* vs;
        const char* fs;
        const char* label;
    };
    const Neg cases[] = {
        {"io16_bad_vertex_in.vert.spv", "io16_flat.frag.spv",
         "16-bit matrix vertex input rejected"},
        {"io16_flat.vert.spv", "io16_bad_frag_out.frag.spv",
         "16-bit array fragment output rejected"},
        {"io16_bad_matrix.vert.spv", "io16_flat.frag.spv",
         "16-bit matrix output rejected"},
        {"io16_bad_array.vert.spv", "io16_flat.frag.spv",
         "16-bit array output rejected"},
        {"io16_flat.vert.spv", "io16_bad_nonflat_int.frag.spv",
         "non-flat 16-bit integer input rejected"},
        {"io16_flat.vert.spv", "io16_bad_builtin.frag.spv",
         "16-bit builtin input rejected"},
        {"io16_bad_nocap.vert.spv", "io16_flat.frag.spv",
         "missing StorageInputOutput16 capability rejected"},
        {"io16_smooth.vert.spv", "io16_match_bad.frag.spv",
         "16-bit/32-bit varying mismatch rejected"},
    };
    bool ok = true;
    for (const Neg& n : cases) {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult r = create_pipeline(ctx.device, rp, n.vs, n.fs,
                                           &layout, &pipeline);
        const bool rejected = r != VK_SUCCESS && pipeline == VK_NULL_HANDLE;
        EXPECT(rejected, n.label);
        if (!rejected) {
            std::fprintf(stderr, "FAIL: %s (pipeline unexpectedly created)\n",
                         n.label);
            ok = false;
        }
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    }
    // Vulkan VUID-RuntimeSpirv-None-10980 forbids 8-bit integer elements in
    // Input/Output storage classes even with Int8 capability and shaderInt8
    // enabled.  Every 8-bit graphics stage interface direction/form must be
    // rejected loudly at pipeline creation (no fake non-spec acceptance).
    {
        using namespace aurora_spirv13_test;
        VkPipelineVertexInputStateCreateInfo empty_vis{};
        empty_vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        const std::vector<uint8_t> vs_min = minimal_vertex_module();
        const std::vector<uint8_t> fs_min = minimal_fragment_module();
        struct I8Case {
            const char* label;
            std::vector<uint8_t> vs;
            std::vector<uint8_t> fs;
        };
        const I8Case cases[] = {
            {"8-bit vertex output rejected",
             graphics_8bit_interface_module(false, true, true, 1, true, 0),
             fs_min},
            {"8-bit uint8 vec4 vertex output rejected",
             graphics_8bit_interface_module(false, true, false, 4, true, 0),
             fs_min},
            {"8-bit vertex input rejected",
             graphics_8bit_interface_module(false, false, true, 2, true, 0),
             fs_min},
            {"8-bit fragment input rejected", vs_min,
             graphics_8bit_interface_module(true, false, true, 4, true, 0)},
            {"8-bit non-flat fragment input rejected", vs_min,
             graphics_8bit_interface_module(true, false, true, 2, false, 0)},
            {"8-bit fragment output rejected", vs_min,
             graphics_8bit_interface_module(true, true, false, 3, true, 0)},
            {"8-bit array varying rejected", vs_min,
             graphics_8bit_interface_module(true, false, true, 1, true, 1)},
            {"8-bit interface block rejected", vs_min,
             graphics_8bit_interface_module(true, false, false, 1, true, 2)},
            {"8-bit builtin rejected", vs_min,
             graphics_8bit_interface_module(true, false, true, 4, true, 3)},
        };
        for (const I8Case& c : cases) {
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
            const VkResult r = create_pipeline_words(
                ctx.device, rp, c.vs, c.fs, empty_vis, 1, &layout, &pipeline);
            const bool rejected = r != VK_SUCCESS && pipeline == VK_NULL_HANDLE;
            EXPECT(rejected, c.label);
            if (!rejected) {
                std::fprintf(stderr,
                             "FAIL: %s (pipeline unexpectedly created)\n",
                             c.label);
                ok = false;
            }
            if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
            if (layout)
                vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        }
    }
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (ok) std::printf("io16: pipeline negatives PASS\n");
    return ok;
}

bool test_feature_gating(GfxContext& ctx) {
    bool ok = true;
    {
        VkDevice dev = make_device(ctx.phys, true, true, false);
        EXPECT(dev != VK_NULL_HANDLE, "device without storageInputOutput16");
        if (dev) {
            VkRenderPass rp = create_render_pass(dev);
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
            const VkResult r = create_pipeline(
                dev, rp, "io16_flat.vert.spv", "io16_flat.frag.spv", &layout,
                &pipeline);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "pipeline rejects 16-bit stage IO without "
                   "storageInputOutput16 feature");
            if (r != VK_ERROR_FEATURE_NOT_PRESENT) ok = false;
            if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            vkDestroyDevice(dev, nullptr);
        } else {
            ok = false;
        }
    }
    {
        VkDevice dev = make_device(ctx.phys, false, true, true);
        EXPECT(dev != VK_NULL_HANDLE, "device without shaderFloat16");
        if (dev) {
            VkRenderPass rp = create_render_pass(dev);
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
            const VkResult r = create_pipeline(
                dev, rp, "io16_smooth.vert.spv", "io16_smooth.frag.spv",
                &layout, &pipeline);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "pipeline rejects 16-bit float stage IO without "
                   "shaderFloat16");
            if (r != VK_ERROR_FEATURE_NOT_PRESENT) ok = false;
            if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            vkDestroyDevice(dev, nullptr);
        } else {
            ok = false;
        }
    }
    {
        VkDevice dev = make_device(ctx.phys, true, true, false);
        EXPECT(dev != VK_NULL_HANDLE,
               "device without storageInputOutput16 (vertex input)");
        if (dev) {
            VkRenderPass rp = create_render_pass(dev);
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
            const VkResult r = create_pipeline(
                dev, rp, "io16_vin_flat.vert.spv", "io16_vin_flat.frag.spv",
                &layout, &pipeline);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "pipeline rejects 16-bit vertex inputs without "
                   "storageInputOutput16");
            if (r != VK_ERROR_FEATURE_NOT_PRESENT) ok = false;
            if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            vkDestroyDevice(dev, nullptr);
        } else {
            ok = false;
        }
    }
    {
        VkDevice dev = make_device(ctx.phys, true, true, false);
        EXPECT(dev != VK_NULL_HANDLE,
               "device without storageInputOutput16 (fragment output)");
        if (dev) {
            VkRenderPass rp = create_render_pass(dev);
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipeline = VK_NULL_HANDLE;
            const VkResult r = create_pipeline(
                dev, rp, "io16_fout_min.vert.spv",
                "io16_fout_float.frag.spv", &layout, &pipeline);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "pipeline rejects 16-bit fragment outputs without "
                   "storageInputOutput16");
            if (r != VK_ERROR_FEATURE_NOT_PRESENT) ok = false;
            if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
            vkDestroyDevice(dev, nullptr);
        } else {
            ok = false;
        }
    }
    // shaderInt8 device feature gating for legal Int8-capability shaders (no
    // 8-bit Input/Output): disabled device rejects, enabled device accepts.
    {
        const std::vector<uint8_t> vs =
            aurora_spirv13_test::minimal_vertex_module(true);
        const std::vector<uint8_t> fs =
            aurora_spirv13_test::minimal_fragment_module();
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        {
            VkDevice dev = make_device(ctx.phys, true, true, true, false);
            EXPECT(dev != VK_NULL_HANDLE, "device without shaderInt8");
            if (dev) {
                VkRenderPass rp = create_render_pass(dev);
                VkPipelineLayout layout = VK_NULL_HANDLE;
                VkPipeline pipeline = VK_NULL_HANDLE;
                const VkResult r = create_pipeline_words(
                    dev, rp, vs, fs, vis, 1, &layout, &pipeline);
                EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                       "Int8 capability requires the shaderInt8 feature");
                if (r != VK_ERROR_FEATURE_NOT_PRESENT) ok = false;
                if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
                if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
                if (rp) vkDestroyRenderPass(dev, rp, nullptr);
                vkDestroyDevice(dev, nullptr);
            } else {
                ok = false;
            }
        }
        {
            VkDevice dev = make_device(ctx.phys, true, true, true, true);
            EXPECT(dev != VK_NULL_HANDLE, "device with shaderInt8");
            if (dev) {
                VkRenderPass rp = create_render_pass(dev);
                VkPipelineLayout layout = VK_NULL_HANDLE;
                VkPipeline pipeline = VK_NULL_HANDLE;
                const VkResult r = create_pipeline_words(
                    dev, rp, vs, fs, vis, 1, &layout, &pipeline);
                EXPECT(r == VK_SUCCESS && pipeline != VK_NULL_HANDLE,
                       "enabled shaderInt8 accepts Int8-capability pipeline");
                if (r != VK_SUCCESS) ok = false;
                if (pipeline) vkDestroyPipeline(dev, pipeline, nullptr);
                if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
                if (rp) vkDestroyRenderPass(dev, rp, nullptr);
                vkDestroyDevice(dev, nullptr);
            } else {
                ok = false;
            }
        }
    }
    if (ok) std::printf("io16: feature gating negatives PASS\n");
    return ok;
}

}  // namespace

int main() {
    GfxContext ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_io16: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("test_io16 device: %s\n", props.deviceName);
    if (const char* out = std::getenv("AURORA_VK_IO16_OUT"))
        g_outdir = out;
    bool ok = true;
    ok = test_flat(ctx) && ok;
    ok = test_smooth(ctx) && ok;
    ok = test_vertex_input16(ctx) && ok;
    ok = test_fragment_output16(ctx) && ok;
    ok = test_pipeline_negatives(ctx) && ok;
    ok = test_feature_gating(ctx) && ok;
    if (ctx.pool) vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    if (ctx.device) vkDestroyDevice(ctx.device, nullptr);
    if (ctx.instance) vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_io16: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_io16: PASS\n");
    return 0;
}
