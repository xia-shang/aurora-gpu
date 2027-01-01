// P3 robustness2 / robustImageAccess compute + graphics breadth.
//
// Exercises core robustBufferAccess vs VK_EXT_robustness2
// robustBufferAccess2 per-component vector semantics, null descriptors,
// core robustImageAccess / robustImageAccess2 storage-image out-of-range
// load/store guards in compute and fragment stages, feature/property query
// gating and device-creation negative validation.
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
            return false;                                                   \
        }                                                                   \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t read_word(const std::vector<uint8_t>& b, size_t i) {
    uint32_t w = 0;
    std::memcpy(&w, b.data() + i * 4, 4);
    return w;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool robust2 = false;
    bool pipeline_robustness = false;
    bool image_robustness_ext = false;

    VkResult create_device(VkDevice* out_device, bool enable_robust2,
                           bool enable_robust_image, VkQueue* out_queue,
                           bool enable_pipeline_extension = false,
                           bool enable_pipeline_feature = false,
                           bool enable_image_robustness_extension = false,
                           bool enable_image_robustness_feature = false) {
        VkPhysicalDeviceVulkan13Features v13{};
        v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        v13.robustImageAccess = enable_robust_image ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob2.nullDescriptor = VK_TRUE;
        rob2.robustBufferAccess2 = enable_robust2 ? VK_TRUE : VK_FALSE;
        rob2.robustImageAccess2 = enable_robust2 ? VK_TRUE : VK_FALSE;
        VkPhysicalDevicePipelineRobustnessFeaturesEXT prf{};
        prf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
        prf.pipelineRobustness =
            enable_pipeline_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        ir.robustImageAccess =
            enable_image_robustness_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.robustBufferAccess = VK_TRUE;
        f2.pNext = &v13;
        v13.pNext = &rob2;
        if (enable_pipeline_extension) rob2.pNext = &prf;
        if (enable_image_robustness_extension ||
            enable_image_robustness_feature) {
            if (enable_pipeline_extension)
                prf.pNext = &ir;
            else
                rob2.pNext = &ir;
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[3];
        uint32_t ext_count = 0;
        exts[ext_count++] = "VK_EXT_robustness2";
        if (enable_pipeline_extension)
            exts[ext_count++] = "VK_EXT_pipeline_robustness";
        if (enable_image_robustness_extension)
            exts[ext_count++] = "VK_EXT_image_robustness";
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, out_device);
        if (r == VK_SUCCESS && out_queue)
            vkGetDeviceQueue(*out_device, 0, 0, out_queue);
        return r;
    }

    bool init(bool use_robust2, bool enable_pipeline_extension = false,
              bool enable_pipeline_feature = false,
              bool enable_image_robustness_extension = false,
              bool enable_image_robustness_feature = false) {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        robust2 = use_robust2;
        pipeline_robustness = enable_pipeline_feature;
        image_robustness_ext =
            enable_image_robustness_extension &&
            enable_image_robustness_feature;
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
        VK_CHECK(create_device(&device, use_robust2, use_robust2, &queue,
                               enable_pipeline_extension,
                               enable_pipeline_feature,
                               enable_image_robustness_extension,
                               enable_image_robustness_feature));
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
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

bool create_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                   const std::vector<uint8_t>& init, Buffer* out) {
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
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    if (!init.empty()) std::memcpy(mapped, init.data(), init.size());
    vkUnmapMemory(ctx.device, out->memory);
    out->size = size;
    return true;
}

std::vector<uint8_t> read_buffer(Ctx& ctx, const Buffer& b) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(static_cast<size_t>(b.size), 0);
    if (vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, static_cast<size_t>(b.size));
        vkUnmapMemory(ctx.device, b.memory);
    } else {
        ++g_failures;
    }
    return out;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0;
    size_t bytes = 0;
};

bool create_color_image(Ctx& ctx, Image* out, uint32_t w, uint32_t h,
                        VkFormat format, VkImageUsageFlags usage,
                        uint8_t seed,
                        VkImageLayout initial_layout =
                            VK_IMAGE_LAYOUT_UNDEFINED) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = initial_layout;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    void* mapped = nullptr;
    out->bytes = static_cast<size_t>(w) * h * 4;
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memset(mapped, seed, out->bytes);
    vkUnmapMemory(ctx.device, out->memory);
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->width = w;
    out->height = h;
    return true;
}

std::vector<uint8_t> read_image(Ctx& ctx, const Image& img) {
    void* mapped = nullptr;
    std::vector<uint8_t> out(img.bytes, 0);
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) ==
        VK_SUCCESS) {
        std::memcpy(out.data(), mapped, img.bytes);
        vkUnmapMemory(ctx.device, img.memory);
    } else {
        ++g_failures;
    }
    return out;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkShaderModule load_module(Ctx& ctx, const std::string& name) {
    std::vector<uint8_t> blob =
        read_file(std::string(AURORA_SPV_DIR) + "/" + name);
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

struct DescResources {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

bool create_desc_resources(Ctx& ctx, const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                           DescResources* out) {
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(bindings.size());
    sli.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &out->layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &out->layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                    &out->pipeline_layout));
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         static_cast<uint32_t>(bindings.size())},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         static_cast<uint32_t>(bindings.size())},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         static_cast<uint32_t>(bindings.size())}};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &out->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = out->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &out->layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &out->set));
    return true;
}

void destroy_desc_resources(Ctx& ctx, DescResources* d) {
    if (d->pool) vkDestroyDescriptorPool(ctx.device, d->pool, nullptr);
    if (d->pipeline_layout)
        vkDestroyPipelineLayout(ctx.device, d->pipeline_layout, nullptr);
    if (d->layout)
        vkDestroyDescriptorSetLayout(ctx.device, d->layout, nullptr);
    *d = DescResources{};
}

bool seed_buffer_words(Ctx& ctx, const Buffer& b,
                       const std::vector<uint32_t>& words);
bool fill_buffer_bytes(Ctx& ctx, const Buffer& b, uint8_t value);
std::vector<uint32_t> read_buffer_words(Ctx& ctx, const Buffer& b);
bool reset_image_bytes(Ctx& ctx, const Image& img, uint8_t value);

bool submit_and_wait(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

// ---------------------------------------------------------------------------
// Feature queries / device gating
// ---------------------------------------------------------------------------
bool test_features(Ctx& ctx) {
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
    rob2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
    VkPhysicalDeviceRobustness2PropertiesEXT props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.robustStorageBufferAccessSizeAlignment == 1 &&
               props.robustUniformBufferAccessSizeAlignment == 1,
           "robustness2 properties report byte alignment");
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v13;
    v13.pNext = &rob2;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(f2.features.robustBufferAccess == VK_TRUE,
           "core robustBufferAccess advertised");
    EXPECT(v13.robustImageAccess == VK_TRUE,
           "core robustImageAccess advertised");
    EXPECT(rob2.nullDescriptor == VK_TRUE &&
               rob2.robustBufferAccess2 == VK_TRUE &&
               rob2.robustImageAccess2 == VK_TRUE,
           "robustness2 null/robustBufferAccess2/robustImageAccess2 "
           "advertised");
    {
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 irf2{};
        irf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        irf2.pNext = &ir;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &irf2);
        EXPECT(ir.robustImageAccess == VK_TRUE,
               "VK_EXT_image_robustness robustImageAccess advertised");
    }

    // robustness2 features without the extension are rejected.
    {
        VkPhysicalDeviceRobustness2FeaturesEXT r{};
        r.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        r.robustBufferAccess2 = VK_TRUE;
        VkPhysicalDeviceFeatures2 nf{};
        nf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf.pNext = &r;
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
        dci.pNext = &nf;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "robustness2 *2 feature without extension is refused");
        if (d) vkDestroyDevice(d, nullptr);
    }
    // Unsupported optional core feature / unknown device pNext is loud.
    {
        VkPhysicalDeviceFeatures2 nf{};
        nf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf.features.geometryShader = VK_TRUE;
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
        dci.pNext = &nf;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "geometryShader feature is refused loudly");
        if (d) vkDestroyDevice(d, nullptr);
    }
    {
        VkPhysicalDeviceTransformFeedbackFeaturesEXT tf{};
        tf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        tf.transformFeedback = VK_TRUE;
        VkPhysicalDeviceFeatures2 nf{};
        nf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf.pNext = &tf;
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
        dci.pNext = &nf;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "transform feedback feature struct is refused loudly");
        if (d) vkDestroyDevice(d, nullptr);
    }
    {
        VkPhysicalDevicePipelineRobustnessFeaturesEXT prf{};
        prf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &prf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(prf.pipelineRobustness == VK_TRUE,
               "pipelineRobustness feature advertised");
        VkPhysicalDevicePipelineRobustnessPropertiesEXT prp{};
        prp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &prp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(prp.defaultRobustnessStorageBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessUniformBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessVertexInputs ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessImages ==
                       VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
               "pipeline robustness properties reflect implementation "
               "defaults");
    }
    return true;
}

// ---------------------------------------------------------------------------
// Compute robustBufferAccess2 per-component vector behavior
// ---------------------------------------------------------------------------
bool test_compute_robust2(Ctx& ctx) {
    Buffer src, dst, out;
    std::vector<uint8_t> src_init(16), dst_init(16, 0xEE), out_init(32, 0);
    const uint32_t words[3] = {1, 2, 3};
    std::memcpy(src_init.data(), words, 12);
    uint32_t fourth = 4;
    std::memcpy(src_init.data() + 12, &fourth, 4);
    if (!create_buffer(ctx, 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       src_init, &src) ||
        !create_buffer(ctx, 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       dst_init, &dst) ||
        !create_buffer(ctx, 32,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       out_init, &out))
        return false;
    std::vector<VkDescriptorSetLayoutBinding> binds(3);
    for (uint32_t i = 0; i < 3; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    DescResources desc;
    if (!create_desc_resources(ctx, binds, &desc)) return false;
    VkDescriptorBufferInfo bi_src{src.buffer, 0, 12};
    VkDescriptorBufferInfo bi_dst{dst.buffer, 0, 12};
    VkDescriptorBufferInfo bi_out{out.buffer, 0, 32};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo =
            i == 0 ? &bi_src : (i == 1 ? &bi_dst : &bi_out);
    }
    vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);

    VkShaderModule cs = load_module(ctx, "robust2_vec.spv");
    if (!cs) return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = desc.pipeline_layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r =
        vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                 nullptr, &pipe);
    vkDestroyShaderModule(ctx.device, cs, nullptr);
    if (r != VK_SUCCESS) {
        EXPECT(false, "robust2_vec pipeline created");
        destroy_desc_resources(ctx, &desc);
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        destroy_buffer(ctx, &out);
        return false;
    }
    VkCommandBufferBeginInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                            desc.pipeline_layout, 0, 1, &desc.set, 0,
                            nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (!submit_and_wait(ctx)) return false;

    std::vector<uint8_t> o = read_buffer(ctx, out);
    std::vector<uint8_t> d = read_buffer(ctx, dst);
    if (ctx.robust2) {
        EXPECT(read_word(o, 0) == 1 && read_word(o, 1) == 2 &&
                   read_word(o, 2) == 3 && read_word(o, 3) == 0,
               "robustBufferAccess2 loads in-range vec4 components and zeros "
               "out-of-range component");
        EXPECT(read_word(o, 4) == 0 && read_word(o, 5) == 0 &&
                   read_word(o, 6) == 0 && read_word(o, 7) == 0,
               "out-of-range vec4 arm reads zero");
        EXPECT(read_word(d, 0) == 1 && read_word(d, 1) == 2 &&
                   read_word(d, 2) == 3 && read_word(d, 3) == 0xEEEEEEEEu,
               "robustBufferAccess2 stores in-range vector components and "
               "discards only the out-of-range component");
    } else {
        EXPECT(read_word(o, 0) == 0 && read_word(o, 1) == 0 &&
                   read_word(o, 2) == 0 && read_word(o, 3) == 0,
               "core robustBufferAccess guards the whole 128-bit vector");
        EXPECT(read_word(d, 0) == 0xEEEEEEEEu &&
                   read_word(d, 3) == 0xEEEEEEEEu,
               "core robustBufferAccess discards the whole out-of-range "
               "vector store");
    }

    // Null descriptor read zero / store discard (nullDescriptor enabled).
    VkDescriptorBufferInfo null_src{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet null_write{};
    null_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    null_write.dstSet = desc.set;
    null_write.dstBinding = 0;
    null_write.descriptorCount = 1;
    null_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    null_write.pBufferInfo = &null_src;
    vkUpdateDescriptorSets(ctx.device, 1, &null_write, 0, nullptr);
    // reset dst/out seeds
    {
        void* mapped = nullptr;
        vkMapMemory(ctx.device, dst.memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        std::memset(mapped, 0xEE, 16);
        vkUnmapMemory(ctx.device, dst.memory);
        vkMapMemory(ctx.device, out.memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        std::memset(mapped, 0, 32);
        vkUnmapMemory(ctx.device, out.memory);
    }
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                            desc.pipeline_layout, 0, 1, &desc.set, 0,
                            nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (!submit_and_wait(ctx)) return false;
    o = read_buffer(ctx, out);
    d = read_buffer(ctx, dst);
    EXPECT(read_word(o, 0) == 0 && read_word(o, 7) == 0,
           "null storage-buffer descriptor reads zero");
    if (ctx.robust2) {
        EXPECT(read_word(d, 0) == 0 && read_word(d, 2) == 0 &&
                   read_word(d, 3) == 0xEEEEEEEEu,
               "null descriptor per-component store writes zeros in-range "
               "and discards out-of-range");
    } else {
        EXPECT(read_word(d, 0) == 0xEEEEEEEEu &&
                   read_word(d, 2) == 0xEEEEEEEEu,
               "null descriptor core robust store is discarded");
    }
    std::printf("test_robustness2: compute %s PASS\n",
                ctx.robust2 ? "robust2" : "robust1");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_desc_resources(ctx, &desc);
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    destroy_buffer(ctx, &out);
    return true;
}

// ---------------------------------------------------------------------------
// Compute robustImageAccess / robustImageAccess2 storage-image guards
// ---------------------------------------------------------------------------
bool test_compute_image_robust(Ctx& ctx) {
    Image src, dst;
    if (!create_color_image(ctx, &src, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            0xAB, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_color_image(ctx, &dst, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            0xEE, VK_IMAGE_LAYOUT_GENERAL))
        return false;
    std::vector<VkDescriptorSetLayoutBinding> binds(2);
    for (uint32_t i = 0; i < 2; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    DescResources desc;
    if (!create_desc_resources(ctx, binds, &desc)) return false;
    VkDescriptorImageInfo ii_src{nullptr, src.view,
                                 VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii_dst{nullptr, dst.view,
                                 VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = desc.set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &ii_src;
    writes[1] = writes[0];
    writes[1].dstBinding = 1;
    writes[1].pImageInfo = &ii_dst;
    vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
    VkShaderModule cs = load_module(ctx, "storage_image_robust.spv");
    if (!cs) return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = desc.pipeline_layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r =
        vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                 nullptr, &pipe);
    vkDestroyShaderModule(ctx.device, cs, nullptr);
    if (r != VK_SUCCESS) {
        EXPECT(false, "storage_image_robust pipeline created");
        return false;
    }
    VkCommandBufferBeginInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                            desc.pipeline_layout, 0, 1, &desc.set, 0,
                            nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (!submit_and_wait(ctx)) return false;
    std::vector<uint8_t> d = read_image(ctx, dst);
    bool ok = true;
    for (int i = 0; i < 4; ++i) ok = ok && d[i] == 0;
    for (size_t i = 4; i < d.size(); ++i) ok = ok && d[i] == 0xEE;
    EXPECT(ok,
           "storage-image out-of-range read returns zero and out-of-range "
           "store is discarded");
    std::printf("test_robustness2: compute image robust %s PASS\n",
                ctx.image_robustness_ext
                    ? "VK_EXT_image_robustness"
                    : (ctx.robust2 ? "robust2" : "default"));
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    destroy_desc_resources(ctx, &desc);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    return true;
}

// ---------------------------------------------------------------------------
// Graphics robustBufferAccess2 + storage-image OOB read/write
// ---------------------------------------------------------------------------
bool test_graphics_robust2(Ctx& ctx) {
    Buffer src, dst;
    std::vector<uint8_t> src_init(16, 0), dst_init(16, 0xEE);
    uint32_t w[4] = {1, 2, 3, 4};
    std::memcpy(src_init.data(), w, 16);
    if (!create_buffer(ctx, 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       src_init, &src) ||
        !create_buffer(ctx, 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       dst_init, &dst))
        return false;
    Image img, color;
    if (!create_color_image(ctx, &img, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            0x77, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_color_image(ctx, &color, 8, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            0x55))
        return false;
    std::vector<VkDescriptorSetLayoutBinding> binds(3);
    for (uint32_t i = 0; i < 2; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    binds[2].binding = 2;
    binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[2].descriptorCount = 1;
    binds[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    DescResources desc;
    if (!create_desc_resources(ctx, binds, &desc)) return false;
    VkDescriptorBufferInfo bi_src{src.buffer, 0, 12};
    VkDescriptorBufferInfo bi_dst{dst.buffer, 0, 12};
    VkDescriptorImageInfo bi_img{nullptr, img.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &bi_src;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &bi_dst;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &bi_img;
    vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);

    VkShaderModule vs = load_module(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = load_module(ctx, "robust2_graphics.spv");
    if (!vs || !fs) return false;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    struct V3 { float pos[3]; float color[3]; };
    VkVertexInputBindingDescription bind{0, sizeof(V3),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, 8, 4, 0, 1};
    VkRect2D sc{{0, 0}, {8, 4}};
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
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    VkFormat cf = VK_FORMAT_R8G8B8A8_UNORM;
    pri.pColorAttachmentFormats = &cf;
    VkGraphicsPipelineCreateInfo gpi{};
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.pNext = &pri;
    gpi.stageCount = 2;
    gpi.pStages = stages;
    gpi.pVertexInputState = &vis;
    gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps;
    gpi.pRasterizationState = &rs;
    gpi.pMultisampleState = &ms;
    gpi.pColorBlendState = &cbs;
    gpi.layout = desc.pipeline_layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gpi, nullptr, &pipe);
    if (pr != VK_SUCCESS) {
        EXPECT(false, "robust2_graphics pipeline created");
        destroy_desc_resources(ctx, &desc);
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        destroy_image(ctx, &img);
        destroy_image(ctx, &color);
        return false;
    }
    // Full-screen quad.
    V3 verts[6];
    const float quad[6][2] = {{-1, -1}, {1, -1}, {1, 1},
                              {-1, -1}, {1, 1},  {-1, 1}};
    for (int i = 0; i < 6; ++i) {
        verts[i].pos[0] = quad[i][0];
        verts[i].pos[1] = quad[i][1];
        verts[i].pos[2] = 0.5f;
        verts[i].color[0] = 1.0f;
        verts[i].color[1] = 0.5f;
        verts[i].color[2] = 0.25f;
    }
    Buffer vb;
    std::vector<uint8_t> vb_bytes(sizeof(verts));
    std::memcpy(vb_bytes.data(), verts, sizeof(verts));
    if (!create_buffer(ctx, sizeof(verts),
                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb_bytes, &vb))
        return false;
    VkCommandBufferBeginInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci));
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = color.view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {8, 4}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            desc.pipeline_layout, 0, 1, &desc.set, 0,
                            nullptr);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    if (!submit_and_wait(ctx)) return false;
    std::vector<uint8_t> color_bytes = read_image(ctx, color);
    std::vector<uint8_t> dst_bytes = read_buffer(ctx, dst);
    std::vector<uint8_t> img_bytes = read_image(ctx, img);
    bool color_ok = true;
    for (uint32_t i = 0; i < 8 * 4; ++i) {
        const uint8_t* p = color_bytes.data() + i * 4;
        if (ctx.robust2) {
            color_ok = color_ok && p[0] == 1 && p[1] == 2 && p[2] == 3 &&
                       p[3] == 0;
        } else {
            color_ok = color_ok && p[0] == 0 && p[1] == 0 && p[2] == 0 &&
                       p[3] == 0;
        }
    }
    EXPECT(color_ok,
           "graphics fragment robust vector/image guards match the model");
    if (ctx.robust2) {
        EXPECT(read_word(dst_bytes, 0) == 1 &&
                   read_word(dst_bytes, 1) == 2 &&
                   read_word(dst_bytes, 2) == 3 &&
                   read_word(dst_bytes, 3) == 0xEEEEEEEEu,
               "fragment robustBufferAccess2 stores in-range vector "
               "components and discards only the OOB component");
    } else {
        EXPECT(read_word(dst_bytes, 0) == 0xEEEEEEEEu &&
                   read_word(dst_bytes, 3) == 0xEEEEEEEEu,
               "fragment core robustBufferAccess discards the partial vector "
               "store");
    }
    bool img_ok = true;
    for (uint8_t b : img_bytes) img_ok = img_ok && b == 0x77;
    EXPECT(img_ok,
           "fragment storage-image out-of-range store is discarded");
    if (ctx.pipeline_robustness) {
        VkPipelineRobustnessCreateInfoEXT rob{};
        rob.sType =
            VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT;
        rob.storageBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        rob.uniformBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
        rob.vertexInputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        rob.images =
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT;
        rob.pNext = &pri;
        VkGraphicsPipelineCreateInfo gpi_rob = gpi;
        gpi_rob.pNext = &rob;
        VkPipeline pipe_rob = VK_NULL_HANDLE;
        VkResult rr = vkCreateGraphicsPipelines(
            ctx.device, VK_NULL_HANDLE, 1, &gpi_rob, nullptr, &pipe_rob);
        EXPECT(rr == VK_SUCCESS && pipe_rob != VK_NULL_HANDLE,
               "graphics pipeline with storage DISABLED created");
        VkPipelineRobustnessCreateInfoEXT badf = rob;
        badf.storageBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
        badf.vertexInputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
        badf.pNext = &pri;
        gpi_rob.pNext = &badf;
        VkPipeline bad_pipe = reinterpret_cast<VkPipeline>(0x1);
        EXPECT(vkCreateGraphicsPipelines(
                   ctx.device, VK_NULL_HANDLE, 1, &gpi_rob, nullptr,
                   &bad_pipe) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad_pipe == VK_NULL_HANDLE,
               "graphics robust vertex-input request rejected");
        if (pipe_rob) {
            fill_buffer_bytes(ctx, dst, 0xEE);
            reset_image_bytes(ctx, img, 0x77);
            if (vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS) {
                VkCommandBufferBeginInfo bci2{};
                bci2.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci2));
                vkCmdBeginRendering(ctx.cb, &ri);
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe_rob);
                vkCmdBindDescriptorSets(
                    ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    desc.pipeline_layout, 0, 1, &desc.set, 0, nullptr);
                VkDeviceSize off2 = 0;
                vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off2);
                vkCmdDraw(ctx.cb, 6, 1, 0, 0);
                vkCmdEndRendering(ctx.cb);
                if (submit_and_wait(ctx)) {
                    std::vector<uint8_t> c2 = read_image(ctx, color);
                    std::vector<uint8_t> d2 = read_buffer(ctx, dst);
                    std::vector<uint8_t> i2 = read_image(ctx, img);
                    bool c_ok = c2.size() >= 8 * 4 * 4;
                    for (uint32_t px = 0; px < 8 * 4 && c_ok; ++px) {
                        const uint8_t* p = c2.data() + px * 4;
                        c_ok = c_ok && p[0] == 1 && p[1] == 2 &&
                               p[2] == 3 && p[3] == 0;
                    }
                    EXPECT(c_ok,
                           "graphics storage DISABLED still guards images "
                           "and preserves color output");
                    EXPECT(read_word(d2, 0) == 1 &&
                               read_word(d2, 1) == 2 &&
                               read_word(d2, 2) == 3 &&
                               read_word(d2, 3) == 4,
                           "graphics storage DISABLED writes full OOB vector "
                           "to backing buffer");
                    bool i_ok = true;
                    for (uint8_t b : i2) i_ok = i_ok && b == 0x77;
                    EXPECT(i_ok,
                           "graphics image guards remain active with "
                           "DEVICE_DEFAULT images");
                } else {
                    EXPECT(false, "graphics robustness dispatch");
                }
            }
            vkDestroyPipeline(ctx.device, pipe_rob, nullptr);
        }
    }
    std::printf("test_robustness2: graphics %s PASS\n",
                ctx.robust2 ? "robust2" : "robust1");
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_desc_resources(ctx, &desc);
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    destroy_image(ctx, &img);
    destroy_image(ctx, &color);
    return true;
}

VkResult create_compute_pipeline_pnext(Ctx& ctx, VkShaderModule mod,
                                       VkPipelineLayout layout,
                                       const void* pnext,
                                       VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.pNext = pnext;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    return vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, out);
}

bool seed_buffer_words(Ctx& ctx, const Buffer& b,
                       const std::vector<uint32_t>& words) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    std::memset(mapped, 0, static_cast<size_t>(b.size));
    std::memcpy(mapped, words.data(),
                std::min(static_cast<size_t>(b.size), words.size() * 4));
    vkUnmapMemory(ctx.device, b.memory);
    return true;
}

bool fill_buffer_bytes(Ctx& ctx, const Buffer& b, uint8_t value) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    std::memset(mapped, value, static_cast<size_t>(b.size));
    vkUnmapMemory(ctx.device, b.memory);
    return true;
}

std::vector<uint32_t> read_buffer_words(Ctx& ctx, const Buffer& b) {
    std::vector<uint8_t> bytes = read_buffer(ctx, b);
    std::vector<uint32_t> words(bytes.size() / 4, 0);
    if (!words.empty()) std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

bool reset_image_bytes(Ctx& ctx, const Image& img, uint8_t value) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, img.memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    std::memset(mapped, value, img.bytes);
    vkUnmapMemory(ctx.device, img.memory);
    return true;
}

bool test_pipeline_robustness(Ctx& ctx) {
    EXPECT(ctx.pipeline_robustness,
           "pipeline robustness feature enabled on test device");
    VkPipelineRobustnessCreateInfoEXT base{};
    base.sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT;
    base.storageBuffers =
        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
    base.uniformBuffers =
        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
    base.vertexInputs =
        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;
    base.images =
        VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT;

    auto run_compute = [&](VkPipeline pipe, VkPipelineLayout layout,
                           VkDescriptorSet set) -> bool {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bci));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        return submit_and_wait(ctx);
    };

    // ---- storage-buffer per-pipeline overrides ---------------------------
    {
        Buffer src, dst, out;
        if (!create_buffer(ctx, 32,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, {}, &src) ||
            !create_buffer(ctx, 32,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, {}, &dst) ||
            !create_buffer(ctx, 32,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, {}, &out))
            return false;
        std::vector<VkDescriptorSetLayoutBinding> binds(3);
        for (uint32_t i = 0; i < 3; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        DescResources desc;
        if (!create_desc_resources(ctx, binds, &desc)) return false;
        VkDescriptorBufferInfo info[3] = {
            {src.buffer, 0, 12}, {dst.buffer, 0, 12}, {out.buffer, 0, 32}};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc.set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);
        VkShaderModule mod = load_module(ctx, "robust2_vec.spv");
        if (!mod) return false;

        VkPipelineRobustnessCreateInfoEXT rd = base;
        rd.storageBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        rd.vertexInputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        VkPipelineRobustnessCreateInfoEXT rb = rd;
        rb.storageBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
        VkPipelineRobustnessCreateInfoEXT r2 = rd;
        r2.storageBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

        // Malformed and unsupported requests reject loudly with null output.
        {
            VkPipeline bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT rv = base;
            rv.vertexInputs =
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &rv, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "per-pipeline robust vertex input (robust1) rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            rv.vertexInputs =
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &rv, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "per-pipeline robust vertex input (robust2) rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT re = base;
            re.storageBuffers = static_cast<
                VkPipelineRobustnessBufferBehaviorEXT>(99);
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &re, &bad) !=
                           VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "malformed storageBuffers enum rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            re = base;
            re.uniformBuffers = static_cast<
                VkPipelineRobustnessBufferBehaviorEXT>(99);
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &re, &bad) !=
                           VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "malformed uniformBuffers enum rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            re = base;
            re.vertexInputs = static_cast<
                VkPipelineRobustnessBufferBehaviorEXT>(99);
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &re, &bad) !=
                           VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "malformed vertexInputs enum rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            re = base;
            re.images = static_cast<VkPipelineRobustnessImageBehaviorEXT>(99);
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &re, &bad) !=
                           VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "malformed images enum rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT dup1 = base;
            VkPipelineRobustnessCreateInfoEXT dup2 = base;
            dup1.pNext = &dup2;
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &dup1, &bad) ==
                           VK_ERROR_INITIALIZATION_FAILED &&
                       bad == VK_NULL_HANDLE,
                   "duplicate VkPipelineRobustnessCreateInfoEXT rejected");
            dup1.pNext = nullptr;
            bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT wrong = base;
            wrong.sType = static_cast<VkStructureType>(0x7fff0100);
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &wrong, &bad) !=
                           VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "malformed robustness pNext sType rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT rdsp = base;
            rdsp.images =
                VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &rdsp, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "per-pipeline image DISABLED rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            rdsp.images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT;
            EXPECT(create_compute_pipeline_pnext(
                       ctx, mod, desc.pipeline_layout, &rdsp, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "per-pipeline image ROBUST_IMAGE_ACCESS_2 rejected");
            bad = reinterpret_cast<VkPipeline>(0x1);
            VkPipelineRobustnessCreateInfoEXT rdv = base;
            rdv.vertexInputs =
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
            VkPipelineShaderStageCreateInfo stage{};
            stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = mod;
            stage.pName = "main";
            stage.pNext = &rdv;
            VkComputePipelineCreateInfo cpi_bad{};
            cpi_bad.sType =
                VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi_bad.stage = stage;
            cpi_bad.layout = desc.pipeline_layout;
            EXPECT(vkCreateComputePipelines(
                       ctx.device, VK_NULL_HANDLE, 1, &cpi_bad, nullptr,
                       &bad) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "robustness struct on shader stage pNext rejected");
        }

        VkPipeline p_disable = VK_NULL_HANDLE;
        VkPipeline p_basic = VK_NULL_HANDLE;
        VkPipeline p_access2 = VK_NULL_HANDLE;
        VkPipeline p_default = VK_NULL_HANDLE;
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rd, &p_disable) ==
                   VK_SUCCESS,
               "storage DISABLED pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rb, &p_basic) ==
                   VK_SUCCESS,
               "storage ROBUST pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &r2, &p_access2) ==
                   VK_SUCCESS,
               "storage ROBUST2 pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &base, &p_default) ==
                   VK_SUCCESS,
               "storage DEVICE_DEFAULT pipeline created");

        const std::vector<uint32_t> src_words = {1, 2, 3, 4, 0, 0, 0, 0};
        auto prepare = [&]() {
            seed_buffer_words(ctx, src, src_words);
            fill_buffer_bytes(ctx, dst, 0xEE);
            fill_buffer_bytes(ctx, out, 0);
        };
        if (p_disable) {
            prepare();
            EXPECT(run_compute(p_disable, desc.pipeline_layout, desc.set),
                   "storage DISABLED dispatch");
            std::vector<uint32_t> w = read_buffer_words(ctx, out);
            std::vector<uint32_t> d = read_buffer_words(ctx, dst);
            EXPECT(w.size() >= 8 && w[0] == 1 && w[1] == 2 && w[2] == 3 &&
                       w[3] == 4 && w[4] == 0 && w[7] == 0 &&
                       d.size() >= 4 && d[0] == 1 && d[2] == 3 &&
                       d[3] == 4,
                   "storage DISABLED omits bounds guards (OOB reads data and "
                   "OOB descriptor store reaches backing buffer)");
        }
        if (p_basic) {
            prepare();
            EXPECT(run_compute(p_basic, desc.pipeline_layout, desc.set),
                   "storage ROBUST dispatch");
            std::vector<uint32_t> w = read_buffer_words(ctx, out);
            std::vector<uint32_t> d = read_buffer_words(ctx, dst);
            bool wz = true, dz = true;
            for (size_t i = 0; i < w.size(); ++i) wz = wz && w[i] == 0;
            for (size_t i = 0; i < d.size(); ++i)
                dz = dz && d[i] == 0xEEEEEEEEu;
            EXPECT(wz && dz,
                   "storage ROBUST guards whole-vector OOB load/store");
        }
        if (p_access2) {
            prepare();
            EXPECT(run_compute(p_access2, desc.pipeline_layout, desc.set),
                   "storage ROBUST2 dispatch");
            std::vector<uint32_t> w = read_buffer_words(ctx, out);
            std::vector<uint32_t> d = read_buffer_words(ctx, dst);
            EXPECT(w.size() >= 8 && w[0] == 1 && w[1] == 2 && w[2] == 3 &&
                       w[3] == 0 && w[4] == 0 &&
                       d.size() >= 4 && d[0] == 1 && d[1] == 2 &&
                       d[2] == 3 && d[3] == 0xEEEEEEEEu,
                   "storage ROBUST2 guards per component");
        }
        if (p_default) {
            prepare();
            EXPECT(run_compute(p_default, desc.pipeline_layout, desc.set),
                   "storage DEVICE_DEFAULT dispatch");
            std::vector<uint32_t> w = read_buffer_words(ctx, out);
            std::vector<uint32_t> d = read_buffer_words(ctx, dst);
            EXPECT(w.size() >= 8 && w[0] == 1 && w[1] == 2 && w[2] == 3 &&
                       w[3] == 0 && w[5] == 0 &&
                       d.size() >= 4 && d[3] == 0xEEEEEEEEu,
                   "storage DEVICE_DEFAULT follows enabled robust2 feature");
        }
        if (p_disable) vkDestroyPipeline(ctx.device, p_disable, nullptr);
        if (p_basic) vkDestroyPipeline(ctx.device, p_basic, nullptr);
        if (p_access2) vkDestroyPipeline(ctx.device, p_access2, nullptr);
        if (p_default) vkDestroyPipeline(ctx.device, p_default, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        destroy_desc_resources(ctx, &desc);
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        destroy_buffer(ctx, &out);
    }

    // ---- uniform-buffer per-pipeline overrides ---------------------------
    {
        Buffer ubo, uout;
        if (!create_buffer(ctx, 32, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, {},
                           &ubo) ||
            !create_buffer(ctx, 512,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, {}, &uout))
            return false;
        std::vector<uint32_t> init = {1, 2, 3, 4, 0x11, 0x22, 0x33, 0x44};
        seed_buffer_words(ctx, ubo, init);
        fill_buffer_bytes(ctx, uout, 0);
        std::vector<VkDescriptorSetLayoutBinding> binds(2);
        binds[0].binding = 0;
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[1].binding = 1;
        binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[1].descriptorCount = 1;
        binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        DescResources desc;
        if (!create_desc_resources(ctx, binds, &desc)) return false;
        VkDescriptorBufferInfo bi0{ubo.buffer, 0, 20};
        VkDescriptorBufferInfo bi1{uout.buffer, 0, 512};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = desc.set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo = &bi0;
        writes[1] = writes[0];
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &bi1;
        vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
        VkShaderModule mod = load_module(ctx, "uniform_robust.spv");
        if (!mod) return false;

        VkPipelineRobustnessCreateInfoEXT rd = base;
        rd.uniformBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        rd.vertexInputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        VkPipelineRobustnessCreateInfoEXT rb = rd;
        rb.uniformBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
        VkPipelineRobustnessCreateInfoEXT r2 = rd;
        r2.uniformBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
        VkPipeline p_disable = VK_NULL_HANDLE;
        VkPipeline p_basic = VK_NULL_HANDLE;
        VkPipeline p_access2 = VK_NULL_HANDLE;
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rd, &p_disable) ==
                   VK_SUCCESS,
               "uniform DISABLED pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rb, &p_basic) ==
                   VK_SUCCESS,
               "uniform ROBUST pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &r2, &p_access2) ==
                   VK_SUCCESS,
               "uniform ROBUST2 pipeline created");
        auto check_uniform = [&](VkPipeline pipe, int mode) {
            fill_buffer_bytes(ctx, uout, 0);
            if (!run_compute(pipe, desc.pipeline_layout, desc.set)) {
                EXPECT(false, "uniform robustness dispatch");
                return;
            }
            std::vector<uint32_t> w = read_buffer_words(ctx, uout);
            bool ok = w.size() >= 128;
            for (uint32_t lane = 0; lane < 32 && ok; ++lane) {
                const bool odd = (lane & 1u) != 0;
                uint32_t want[4] = {1, 2, 3, 4};
                if (odd) {
                    if (mode == 0)
                        want[0] = 0x11u, want[1] = 0x22u, want[2] = 0x33u,
                        want[3] = 0x44u;
                    else if (mode == 1)
                        want[0] = want[1] = want[2] = want[3] = 0;
                    else
                        want[0] = 0x11u, want[1] = want[2] = want[3] = 0;
                }
                for (int c = 0; c < 4; ++c)
                    ok = ok && w[lane * 4 + c] == want[c];
            }
            EXPECT(ok, "uniform per-pipeline behavior exact");
        };
        if (p_disable) check_uniform(p_disable, 0);
        if (p_basic) check_uniform(p_basic, 1);
        if (p_access2) check_uniform(p_access2, 2);
        if (p_disable) vkDestroyPipeline(ctx.device, p_disable, nullptr);
        if (p_basic) vkDestroyPipeline(ctx.device, p_basic, nullptr);
        if (p_access2) vkDestroyPipeline(ctx.device, p_access2, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        destroy_desc_resources(ctx, &desc);
        destroy_buffer(ctx, &uout);
        destroy_buffer(ctx, &ubo);
    }

    // ---- image per-pipeline behavior -------------------------------------
    {
        Image src, dst;
        if (!create_color_image(ctx, &src, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                0xAB, VK_IMAGE_LAYOUT_GENERAL) ||
            !create_color_image(ctx, &dst, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                0xEE, VK_IMAGE_LAYOUT_GENERAL))
            return false;
        std::vector<VkDescriptorSetLayoutBinding> binds(2);
        for (uint32_t i = 0; i < 2; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        DescResources desc;
        if (!create_desc_resources(ctx, binds, &desc)) return false;
        VkDescriptorImageInfo ii[2] = {
            {VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc.set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &ii[i];
        }
        vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
        VkShaderModule mod = load_module(ctx, "storage_image_robust.spv");
        if (!mod) return false;
        VkPipelineRobustnessCreateInfoEXT rrob = base;
        rrob.images =
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT;
        VkPipelineRobustnessCreateInfoEXT rdef = base;
        VkPipeline p_rob = VK_NULL_HANDLE;
        VkPipeline p_def = VK_NULL_HANDLE;
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rrob, &p_rob) ==
                   VK_SUCCESS,
               "image ROBUST per-pipeline pipeline created");
        EXPECT(create_compute_pipeline_pnext(
                   ctx, mod, desc.pipeline_layout, &rdef, &p_def) ==
                   VK_SUCCESS,
               "image DEVICE_DEFAULT per-pipeline pipeline created");
        auto run_image = [&](VkPipeline pipe) {
            reset_image_bytes(ctx, dst, 0xEE);
            if (!run_compute(pipe, desc.pipeline_layout, desc.set)) {
                EXPECT(false, "image robustness dispatch");
                return;
            }
            std::vector<uint8_t> d = read_image(ctx, dst);
            bool ok = d.size() >= 64;
            for (size_t i = 0; i < 4 && ok; ++i) ok = ok && d[i] == 0;
            for (size_t i = 4; i < d.size() && ok; ++i)
                ok = ok && d[i] == 0xEE;
            EXPECT(ok,
                   "image OOB load reads zero and OOB store is discarded "
                   "under per-pipeline robustness");
        };
        if (p_rob) run_image(p_rob);
        if (p_def) run_image(p_def);
        if (p_rob) vkDestroyPipeline(ctx.device, p_rob, nullptr);
        if (p_def) vkDestroyPipeline(ctx.device, p_def, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
        destroy_desc_resources(ctx, &desc);
        destroy_image(ctx, &src);
        destroy_image(ctx, &dst);
    }
    return true;
}

bool test_pipeline_robustness_feature_off() {
    Ctx off;
    if (!off.init(true, true, false)) return false;
    Image src, dst;
    bool ok = true;
    if (!create_color_image(off, &src, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            0xAB, VK_IMAGE_LAYOUT_GENERAL) ||
        !create_color_image(off, &dst, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            0xEE, VK_IMAGE_LAYOUT_GENERAL))
        ok = false;
    if (ok) {
        std::vector<VkDescriptorSetLayoutBinding> binds(2);
        for (uint32_t i = 0; i < 2; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        DescResources desc;
        if (!create_desc_resources(off, binds, &desc)) {
            ok = false;
        } else {
            VkDescriptorImageInfo ii[2] = {
                {VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL}};
            VkWriteDescriptorSet writes[2]{};
            for (uint32_t i = 0; i < 2; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = desc.set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType =
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[i].pImageInfo = &ii[i];
            }
            vkUpdateDescriptorSets(off.device, 2, writes, 0, nullptr);
            VkShaderModule mod =
                load_module(off, "storage_image_robust.spv");
            if (!mod) {
                ok = false;
            } else {
                VkPipelineRobustnessCreateInfoEXT r{};
                r.sType =
                    VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT;
                VkPipeline pipe = reinterpret_cast<VkPipeline>(0x1);
                EXPECT(create_compute_pipeline_pnext(
                           off, mod, desc.pipeline_layout, &r, &pipe) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           pipe == VK_NULL_HANDLE,
                       "pipeline robustness struct rejected when feature "
                       "is disabled");
                pipe = VK_NULL_HANDLE;
                EXPECT(create_compute_pipeline_pnext(
                           off, mod, desc.pipeline_layout, nullptr, &pipe) ==
                           VK_SUCCESS && pipe != VK_NULL_HANDLE,
                       "baseline pipeline without robustness struct still "
                       "accepted when feature is disabled");
                if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
                vkDestroyShaderModule(off.device, mod, nullptr);
            }
            destroy_desc_resources(off, &desc);
        }
    }
    destroy_image(off, &src);
    destroy_image(off, &dst);
    off.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "feature-off robustness context leaves no live objects");
    return ok;
}

}  // namespace

int main() {
    Ctx robust2;
    if (!robust2.init(true, true, true)) return 1;
    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(robust2.phys, &dev_props);
    std::printf("test_robustness2: physical device: %s\n",
                dev_props.deviceName);
    bool ok = true;
    ok = test_features(robust2) && ok;
    ok = test_compute_robust2(robust2) && ok;
    ok = test_compute_image_robust(robust2) && ok;
    ok = test_graphics_robust2(robust2) && ok;
    ok = test_pipeline_robustness(robust2) && ok;
    robust2.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD has no live objects after destroy");
    ok = test_pipeline_robustness_feature_off() && ok;

    Ctx robust1;
    if (!robust1.init(false)) return 1;
    ok = test_compute_robust2(robust1) && ok;
    ok = test_compute_image_robust(robust1) && ok;
    ok = test_graphics_robust2(robust1) && ok;
    robust1.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD has no live objects after destroy");

    // VK_EXT_image_robustness extension path with robustImageAccess enabled
    // through the extension feature struct (no robustImageAccess2).
    Ctx image_ext;
    if (!image_ext.init(false, false, false, true, true)) return 1;
    ok = test_compute_image_robust(image_ext) && ok;
    image_ext.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD has no live objects after VK_EXT_image_robustness destroy");

    if (g_failures || !ok) {
        std::fprintf(stderr, "test_robustness2: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_robustness2: PASS\n");
    return 0;
}
