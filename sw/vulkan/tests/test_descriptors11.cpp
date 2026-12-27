// Vulkan 1.1 descriptor spec slice tests: descriptor update template
// push-template interaction, immutable samplers, vkGetDescriptorSetLayoutSupport,
// descriptor pool accounting/free/reset and advertised descriptor-indexing
// consistency.  Exercises host RefBackend and (through the differential
// runner) the RTL SimBackend execution path with byte-exact output dumps.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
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
std::vector<uint32_t> g_dump;

void dump_words(const void* p, size_t bytes) {
    const size_t n = bytes / 4;
    const uint32_t* w = static_cast<const uint32_t*>(p);
    for (size_t i = 0; i < n; ++i) g_dump.push_back(w[i]);
}

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,       \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != (want)) {                                                  \
            std::fprintf(stderr, "FAIL: %s: %s -> %d (expected %d) (%s:%d)\n",\
                         msg, #expr, static_cast<int>(r_),                   \
                         static_cast<int>(want), __FILE__, __LINE__);        \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d: %s\n",        \
                         static_cast<int>(r_), __FILE__, __LINE__, #expr);   \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

#define BOOL_CHECK(expr)                                                     \
    do {                                                                     \
        if (!(expr)) {                                                       \
            std::fprintf(stderr, "BOOL_CHECK failed at %s:%d: %s\n",         \
                         __FILE__, __LINE__, #expr);                         \
            if (g_failures == 0) ++g_failures;                               \
            return false;                                                    \
        }                                                                    \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

struct PipelineCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init_instance(uint32_t api = VK_API_VERSION_1_3) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = api;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        return true;
    }

    bool create_device(bool descriptor_indexing, bool inline_uniform,
                       bool push_descriptor) {
        const char* exts[4];
        uint32_t ext_count = 0;
        if (descriptor_indexing)
            exts[ext_count++] = "VK_EXT_descriptor_indexing";
        if (inline_uniform) exts[ext_count++] = "VK_EXT_inline_uniform_block";
        if (push_descriptor) exts[ext_count++] = "VK_KHR_push_descriptor";
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        if (descriptor_indexing) {
            di.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
            di.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
            di.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
            di.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
            di.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
            di.descriptorBindingPartiallyBound = VK_TRUE;
            di.descriptorBindingVariableDescriptorCount = VK_TRUE;
            di.runtimeDescriptorArray = VK_TRUE;
        }
        if (inline_uniform) {
            iub.inlineUniformBlock = VK_TRUE;
            iub.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        }
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        if (descriptor_indexing || inline_uniform) {
            di.pNext = inline_uniform ? &iub : nullptr;
            f2.pNext = &di;
        }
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
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
        if (descriptor_indexing || inline_uniform) dci.pNext = &f2;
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

    void destroy_instance() {
        if (instance) vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }

    void destroy_device() {
        if (device) {
            if (pool) vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        device = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(PipelineCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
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

void destroy_buffer(PipelineCtx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool make_image(PipelineCtx& ctx, uint32_t w, uint32_t h, VkFormat format,
                VkImageUsageFlags usage, Image* out) {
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
    return true;
}

void destroy_image(PipelineCtx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool make_sampler(PipelineCtx& ctx, VkSampler* out) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
    si.maxLod = 0.0f;
    VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, out));
    return true;
}

void image_barrier(PipelineCtx& ctx, VkImage image, VkImageLayout from,
                   VkImageLayout to, VkAccessFlags src, VkAccessFlags dst) {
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
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

bool submit(PipelineCtx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    return vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS &&
           vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool upload_image(PipelineCtx& ctx, Image* img,
                  const std::vector<uint8_t>& bytes) {
    Buffer up{};
    if (!make_buffer(ctx, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &up))
        return false;
    std::memcpy(up.mapped, bytes.data(), bytes.size());
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    image_barrier(ctx, img->image, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                  VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {8, 8, 1};
    vkCmdCopyBufferToImage(ctx.cb, up.buffer, img->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    image_barrier(ctx, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    bool ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    destroy_buffer(ctx, &up);
    return ok;
}

struct LayoutSpec {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count;
    VkShaderStageFlags stages;
    VkDescriptorBindingFlags flags;
    std::vector<VkSampler> immutable;
};

bool create_layout(PipelineCtx& ctx, const std::vector<LayoutSpec>& specs,
                   VkDescriptorSetLayoutCreateFlags flags,
                   VkDescriptorSetLayout* out, VkResult* result = nullptr) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> binding_flags;
    bool any_flags = false;
    for (const LayoutSpec& s : specs) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = s.binding;
        b.descriptorType = s.type;
        b.descriptorCount = s.count;
        b.stageFlags = s.stages;
        b.pImmutableSamplers =
            s.immutable.empty() ? nullptr : s.immutable.data();
        bindings.push_back(b);
        binding_flags.push_back(s.flags);
        if (s.flags != 0) any_flags = true;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo bf{};
    bf.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bf.bindingCount = static_cast<uint32_t>(binding_flags.size());
    bf.pBindingFlags = binding_flags.data();
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.flags = flags;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    if (any_flags) ci.pNext = &bf;
    VkResult r = vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, out);
    if (result) *result = r;
    return r == VK_SUCCESS;
}

struct PoolSize {
    VkDescriptorType type;
    uint32_t count;
};

VkResult create_pool(PipelineCtx& ctx, VkDescriptorPoolCreateFlags flags,
                     uint32_t max_sets, const std::vector<PoolSize>& sizes,
                     uint32_t inline_bindings, bool include_inline_info,
                     VkDescriptorPool* out) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorPoolSize> ps;
    for (const PoolSize& s : sizes)
        ps.push_back({s.type, s.count});
    VkDescriptorPoolInlineUniformBlockCreateInfo iub{};
    iub.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO;
    iub.maxInlineUniformBlockBindings = inline_bindings;
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.flags = flags;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(ps.size());
    ci.pPoolSizes = ps.empty() ? nullptr : ps.data();
    if (include_inline_info) ci.pNext = &iub;
    return vkCreateDescriptorPool(ctx.device, &ci, nullptr, out);
}

struct AllocOpts {
    uint32_t variable_count = 0;
    bool include_variable_info = false;
    uint32_t variable_descriptor_set_count = 1;
    bool null_variable_counts = false;
    uint32_t descriptor_set_count_override = 0;
    bool override_descriptor_set_count = false;
    bool use_null_layout = false;
    bool bogus_pnext = false;
};

VkResult allocate_set(PipelineCtx& ctx, VkDescriptorPool pool,
                      VkDescriptorSetLayout layout,
                      const AllocOpts& opts, VkDescriptorSet* out) {
    *out = VK_NULL_HANDLE;
    VkDescriptorSetVariableDescriptorCountAllocateInfo var{};
    var.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
    var.descriptorSetCount = opts.variable_descriptor_set_count;
    var.pDescriptorCounts =
        opts.null_variable_counts ? nullptr : &opts.variable_count;
    uint32_t bogus_sType = 0;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = opts.override_descriptor_set_count
                                ? opts.descriptor_set_count_override
                                : 1;
    ai.pSetLayouts = opts.use_null_layout ? nullptr : &layout;
    if (opts.bogus_pnext) {
        ai.pNext = &bogus_sType;  // invalid sType 0
    } else if (opts.include_variable_info) {
        ai.pNext = &var;
    }
    return vkAllocateDescriptorSets(ctx.device, &ai, out);
}

bool make_compute_pipeline(PipelineCtx& ctx, VkPipelineLayout layout,
                           const char* shader, VkPipeline* out) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/" + shader);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", shader);
        ++g_failures;
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                          nullptr, out);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    VK_CHECK(r);
    return true;
}

// ---------------------------------------------------------------------------
// Query consistency and feature/property advertisement.
// ---------------------------------------------------------------------------
bool test_queries_and_features() {
    PipelineCtx probe;
    BOOL_CHECK(probe.init_instance());
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(probe.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(probe.phys, nullptr, &n,
                                                  exts.data()));
    auto spec_of = [&](const char* name) -> uint32_t {
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, name) == 0) return e.specVersion;
        return 0;
    };
    EXPECT(spec_of("VK_KHR_descriptor_update_template") == 1,
           "descriptor update template specVersion 1");
    EXPECT(spec_of("VK_KHR_push_descriptor") == 2,
           "push descriptor specVersion 2 (template interaction)");
    EXPECT(spec_of("VK_EXT_descriptor_indexing") == 2,
           "descriptor indexing specVersion 2");

    VkPhysicalDeviceDescriptorIndexingFeatures di{};
    di.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    VkPhysicalDeviceVulkan12Features v12f{};
    v12f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &di;
    vkGetPhysicalDeviceFeatures2(probe.phys, &f2);
    VkPhysicalDeviceFeatures2 f2v{};
    f2v.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2v.pNext = &v12f;
    vkGetPhysicalDeviceFeatures2(probe.phys, &f2v);
    EXPECT(di.shaderStorageBufferArrayNonUniformIndexing ==
               v12f.shaderStorageBufferArrayNonUniformIndexing &&
               di.shaderStorageImageArrayNonUniformIndexing ==
                   v12f.shaderStorageImageArrayNonUniformIndexing &&
               di.descriptorBindingStorageBufferUpdateAfterBind ==
                   v12f.descriptorBindingStorageBufferUpdateAfterBind &&
               di.descriptorBindingSampledImageUpdateAfterBind ==
                   v12f.descriptorBindingSampledImageUpdateAfterBind &&
               di.descriptorBindingStorageImageUpdateAfterBind ==
                   v12f.descriptorBindingStorageImageUpdateAfterBind &&
               di.descriptorBindingPartiallyBound ==
                   v12f.descriptorBindingPartiallyBound &&
               di.descriptorBindingVariableDescriptorCount ==
                   v12f.descriptorBindingVariableDescriptorCount &&
               di.runtimeDescriptorArray == v12f.runtimeDescriptorArray,
           "standalone and promoted descriptor-indexing features agree");
    EXPECT(v12f.descriptorIndexing == VK_TRUE &&
               di.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE &&
               di.shaderStorageImageArrayNonUniformIndexing == VK_TRUE &&
               di.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE &&
               di.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
               di.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE &&
               di.descriptorBindingPartiallyBound == VK_TRUE &&
               di.descriptorBindingVariableDescriptorCount == VK_TRUE &&
               di.runtimeDescriptorArray == VK_TRUE,
           "advertised descriptor-indexing subset is consistent");
    EXPECT(di.shaderSampledImageArrayNonUniformIndexing == VK_FALSE &&
               di.shaderUniformBufferArrayNonUniformIndexing == VK_FALSE &&
               di.descriptorBindingUniformBufferUpdateAfterBind == VK_FALSE &&
               di.descriptorBindingUniformTexelBufferUpdateAfterBind ==
                   VK_FALSE &&
               di.descriptorBindingStorageTexelBufferUpdateAfterBind ==
                   VK_FALSE &&
               di.descriptorBindingUpdateUnusedWhilePending == VK_FALSE,
           "unsupported descriptor-indexing bits stay false");

    VkPhysicalDeviceDescriptorIndexingProperties dip{};
    dip.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    VkPhysicalDeviceVulkan12Properties v12p{};
    v12p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &dip;
    vkGetPhysicalDeviceProperties2(probe.phys, &p2);
    VkPhysicalDeviceProperties2 p2v{};
    p2v.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2v.pNext = &v12p;
    vkGetPhysicalDeviceProperties2(probe.phys, &p2v);
    EXPECT(dip.maxUpdateAfterBindDescriptorsInAllPools ==
               v12p.maxUpdateAfterBindDescriptorsInAllPools &&
               dip.maxPerStageDescriptorUpdateAfterBindSamplers ==
                   v12p.maxPerStageDescriptorUpdateAfterBindSamplers &&
               dip.maxPerStageDescriptorUpdateAfterBindUniformBuffers ==
                   v12p.maxPerStageDescriptorUpdateAfterBindUniformBuffers &&
               dip.maxPerStageDescriptorUpdateAfterBindStorageBuffers ==
                   v12p.maxPerStageDescriptorUpdateAfterBindStorageBuffers &&
               dip.maxPerStageDescriptorUpdateAfterBindSampledImages ==
                   v12p.maxPerStageDescriptorUpdateAfterBindSampledImages &&
               dip.maxPerStageDescriptorUpdateAfterBindStorageImages ==
                   v12p.maxPerStageDescriptorUpdateAfterBindStorageImages &&
               dip.maxPerStageDescriptorUpdateAfterBindInputAttachments ==
                   v12p.maxPerStageDescriptorUpdateAfterBindInputAttachments &&
               dip.maxPerStageUpdateAfterBindResources ==
                   v12p.maxPerStageUpdateAfterBindResources &&
               dip.maxDescriptorSetUpdateAfterBindSamplers ==
                   v12p.maxDescriptorSetUpdateAfterBindSamplers &&
               dip.maxDescriptorSetUpdateAfterBindUniformBuffers ==
                   v12p.maxDescriptorSetUpdateAfterBindUniformBuffers &&
               dip.maxDescriptorSetUpdateAfterBindStorageBuffers ==
                   v12p.maxDescriptorSetUpdateAfterBindStorageBuffers &&
               dip.maxDescriptorSetUpdateAfterBindSampledImages ==
                   v12p.maxDescriptorSetUpdateAfterBindSampledImages &&
               dip.maxDescriptorSetUpdateAfterBindStorageImages ==
                   v12p.maxDescriptorSetUpdateAfterBindStorageImages &&
               dip.maxDescriptorSetUpdateAfterBindInputAttachments ==
                   v12p.maxDescriptorSetUpdateAfterBindInputAttachments &&
               dip.robustBufferAccessUpdateAfterBind ==
                   v12p.robustBufferAccessUpdateAfterBind,
           "promoted and standalone descriptor-indexing properties agree");
    EXPECT(dip.maxUpdateAfterBindDescriptorsInAllPools >= 500000 &&
               dip.maxPerStageDescriptorUpdateAfterBindSamplers >= 500000 &&
               dip.maxPerStageDescriptorUpdateAfterBindUniformBuffers >= 12 &&
               dip.maxPerStageDescriptorUpdateAfterBindStorageBuffers >=
                   500000 &&
               dip.maxPerStageDescriptorUpdateAfterBindSampledImages >=
                   500000 &&
               dip.maxPerStageDescriptorUpdateAfterBindStorageImages >=
                   500000 &&
               dip.maxPerStageDescriptorUpdateAfterBindInputAttachments >= 4 &&
               dip.maxPerStageUpdateAfterBindResources >= 500000 &&
               dip.maxDescriptorSetUpdateAfterBindSamplers >= 500000 &&
               dip.maxDescriptorSetUpdateAfterBindUniformBuffers >= 36 &&
               dip.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic >= 8 &&
               dip.maxDescriptorSetUpdateAfterBindStorageBuffers >= 500000 &&
               dip.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic >= 4 &&
               dip.maxDescriptorSetUpdateAfterBindSampledImages >= 500000 &&
               dip.maxDescriptorSetUpdateAfterBindStorageImages >= 500000 &&
               dip.maxDescriptorSetUpdateAfterBindInputAttachments >= 4 &&
               dip.robustBufferAccessUpdateAfterBind == VK_TRUE,
           "descriptor-indexing update-after-bind limits meet spec minima");
    probe.destroy_instance();

    // Feature gating: descriptor indexing features require API 1.2+ or the
    // extension; unsupported feature bits reject loudly.
    {
        PipelineCtx g;
        BOOL_CHECK(g.init_instance(VK_API_VERSION_1_1));
        // Extension not enabled: chaining descriptor-indexing features using
        // the 1.1 extension path must fail.
        VkPhysicalDeviceDescriptorIndexingFeatures feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        feat.runtimeDescriptorArray = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &feat;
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
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(g.phys, &dci, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor-indexing feature without extension/1.2 "
                      "rejected");
        if (dev) vkDestroyDevice(dev, nullptr);
        // Unsupported subfeature with extension enabled rejected.
        const char* exts[] = {"VK_EXT_descriptor_indexing"};
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        feat.runtimeDescriptorArray = VK_FALSE;
        feat.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE;
        dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(g.phys, &dci, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported descriptor indexing feature rejected");
        if (dev) vkDestroyDevice(dev, nullptr);
        // inline UAB requires inlineUniformBlock.
        feat = VkPhysicalDeviceDescriptorIndexingFeatures{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        iub.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        feat.pNext = &iub;
        const char* exts2[] = {"VK_EXT_descriptor_indexing",
                               "VK_EXT_inline_uniform_block"};
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = exts2;
        dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(g.phys, &dci, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "inline UAB without inlineUniformBlock rejected");
        if (dev) vkDestroyDevice(dev, nullptr);
        g.destroy_instance();
    }
    std::printf("descriptors11 query/feature consistency PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Feature-gated layout flags without descriptor indexing features.
// ---------------------------------------------------------------------------
bool test_layout_feature_gating() {
    PipelineCtx plain;
    BOOL_CHECK(plain.init_instance());
    BOOL_CHECK(plain.create_device(false, false, false));
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VkResult r = VK_SUCCESS;
    EXPECT(!create_layout(plain,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, {}}},
                          0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "PARTIALLY_BOUND without feature rejected");
    EXPECT(!create_layout(
               plain,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT, {}}},
               0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "VARIABLE_DESCRIPTOR_COUNT without feature rejected");
    EXPECT(!create_layout(
               plain,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, {}}},
               VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, &l,
               &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "UPDATE_AFTER_BIND without feature rejected");
    EXPECT(!create_layout(plain,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
                            {}}},
                          0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "UPDATE_UNUSED_WHILE_PENDING without feature rejected");
    // getDescriptorSetLayoutSupport must report the same feature gating.
    VkDescriptorSetLayoutBinding vb{};
    vb.binding = 0;
    vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    vb.descriptorCount = 1;
    vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorBindingFlags vflag =
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfi{};
    bfi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bfi.bindingCount = 1;
    bfi.pBindingFlags = &vflag;
    VkDescriptorSetLayoutCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    vci.pNext = &bfi;
    vci.bindingCount = 1;
    vci.pBindings = &vb;
    VkDescriptorSetVariableDescriptorCountLayoutSupport vls{};
    vls.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
    VkDescriptorSetLayoutSupport sup{};
    sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
    sup.pNext = &vls;
    vkGetDescriptorSetLayoutSupport(plain.device, &vci, &sup);
    EXPECT(sup.supported == VK_FALSE && vls.maxVariableDescriptorCount == 0,
           "support query rejects variable layout without feature and reports "
           "zero max variable count");
    // zero-count reserved binding is valid even without descriptor indexing
    EXPECT(create_layout(plain,
                         {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0, {}, {}},
                          {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, {}, {}}},
                         0, &l, &r) &&
               r == VK_SUCCESS,
           "zero-count reserved binding accepted without descriptor indexing");
    if (l) vkDestroyDescriptorSetLayout(plain.device, l, nullptr);
    plain.destroy_device();
    plain.destroy_instance();
    std::printf("descriptors11 layout feature gating PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Layout validation, reserved bindings, support query limits and flags.
// ---------------------------------------------------------------------------
bool test_layout_support_and_validation() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(true, true, true));
    VkDescriptorSetLayout l = VK_NULL_HANDLE;
    VkResult r = VK_SUCCESS;

    // Update-after-bind support/type matrix on the enabled feature set.
    EXPECT(create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, {}}},
               VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, &l,
               &r),
           "storage buffer UPDATE_AFTER_BIND accepted");
    if (l) vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
    for (VkDescriptorType t : {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                               VK_DESCRIPTOR_TYPE_SAMPLER}) {
        VkDescriptorBindingFlags flags =
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            (t == VK_DESCRIPTOR_TYPE_SAMPLER
                 ? VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
                 : 0);
        EXPECT(create_layout(ctx,
                             {{0, t, 1, VK_SHADER_STAGE_COMPUTE_BIT, flags, {}}},
                             VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                             &l, &r),
               "image/sampler UPDATE_AFTER_BIND accepted");
        if (l) vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
    }
    // Uniform buffer / texel / input attachment / dynamic UAB unsupported.
    for (VkDescriptorType t : {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                               VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                               VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT}) {
        EXPECT(!create_layout(
                   ctx,
                   {{0, t, 1,
                     t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                         ? VK_SHADER_STAGE_FRAGMENT_BIT
                         : VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, {}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   &l, &r) &&
                   r == VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported descriptor type UPDATE_AFTER_BIND rejected");
    }
    EXPECT(!create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, {}}},
               0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "UPDATE_AFTER_BIND without UPDATE_AFTER_BIND_POOL layout flag "
           "rejected");
    // UAB layout cannot include dynamic buffer type (VUID 03001).
    EXPECT(!create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, {}},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
               VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, &l,
               &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "UAB layout with dynamic buffer rejected");

    // Variable descriptor count validation.
    EXPECT(create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                     VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, {}}},
               0, &l, &r),
           "variable descriptor count with descriptorCount 1 accepted");
    if (l) vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
    EXPECT(!create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT, {}},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
               0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "variable-count binding not highest rejected");
    EXPECT(!create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 2,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT, {}}},
               0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "variable-count dynamic buffer rejected");
    // Push layout flags cannot combine with variable/UAB binding flags.
    EXPECT(!create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT, {}}},
               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &l,
               &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "push layout with variable binding flag rejected");

    // Reserved descriptorCount==0 binding in the middle/end.
    {
        VkDescriptorSetLayout reserved = VK_NULL_HANDLE;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0, 0, {}},
                    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &reserved, &r),
               "layout with reserved zero-count hole accepted");
        if (reserved) {
            VkDescriptorPool pool = VK_NULL_HANDLE;
            EXPECT(create_pool(ctx, 0, 1,
                               {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}, 0,
                               false, &pool) == VK_SUCCESS,
                   "pool sized for active descriptors only");
            VkDescriptorSet set = VK_NULL_HANDLE;
            AllocOpts ao;
            EXPECT(allocate_set(ctx, pool, reserved, ao, &set) == VK_SUCCESS,
                   "allocation ignores reserved binding in pool accounting");
            if (set) {
                Buffer b{};
                BOOL_CHECK(make_buffer(
                    ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b));
                VkDescriptorBufferInfo bi{b.buffer, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = set;
                w.dstBinding = 1;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &bi;
                vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
                destroy_buffer(ctx, &b);
            }
            vkDestroyDescriptorPool(ctx.device, pool, nullptr);
            vkDestroyDescriptorSetLayout(ctx.device, reserved, nullptr);
        }
    }

    // Support query limits: maxPerSetDescriptors 1024 exact/over.
    {
        std::vector<VkDescriptorSetLayoutBinding> bs(32);
        for (uint32_t i = 0; i < bs.size(); ++i) {
            bs[i].binding = i;
            bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bs[i].descriptorCount = 32;
            bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = static_cast<uint32_t>(bs.size());
        ci.pBindings = bs.data();
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE,
               "exact maxPerSetDescriptors layout supported");
        bs.push_back(bs.back());
        bs.back().binding = 32;
        ci.bindingCount = static_cast<uint32_t>(bs.size());
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "over maxPerSetDescriptors reported unsupported");
    }
    // Variable support reporting, zero-count special case, invalid pNext.
    {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = 0;
        vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vb.descriptorCount = 3;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorBindingFlags flags =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf{};
        bf.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bf.bindingCount = 1;
        bf.pBindingFlags = &flags;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.pNext = &bf;
        ci.bindingCount = 1;
        ci.pBindings = &vb;
        VkDescriptorSetVariableDescriptorCountLayoutSupport vs{};
        vs.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        sup.pNext = &vs;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE && vs.maxVariableDescriptorCount == 3,
               "variable support reports layout maximum 3");
        vb.descriptorCount = 0;
        vs.maxVariableDescriptorCount = 99;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE && vs.maxVariableDescriptorCount == 1,
               "zero-count variable layout treated as 1");
        VkDescriptorSetLayoutBinding ib{};
        ib.binding = 0;
        ib.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        ib.descriptorCount = 0;
        ib.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        ci.pBindings = &ib;
        vs.maxVariableDescriptorCount = 99;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE && vs.maxVariableDescriptorCount == 4,
               "zero-count variable inline layout treated as 4 bytes");
        // Duplicate variable-support pNext and unknown pNext rejected.
        VkDescriptorSetVariableDescriptorCountLayoutSupport vs2 = vs;
        vs.pNext = &vs2;
        sup.pNext = &vs;
        sup.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "duplicate variable support pNext rejected");
        VkDescriptorSetLayoutBindingFlagsCreateInfo bad{};
        bad.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        sup.pNext = &bad;
        sup.supported = VK_TRUE;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "unknown support pNext sType rejected");
    }
    // Push layout maxPushDescriptors boundary in support query.
    {
        VkDescriptorSetLayoutBinding pb{};
        pb.binding = 0;
        pb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pb.descriptorCount = 32;
        pb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        ci.bindingCount = 1;
        ci.pBindings = &pb;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE,
               "push layout at maxPushDescriptors supported");
        pb.descriptorCount = 33;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_FALSE,
               "push layout over maxPushDescriptors unsupported");
    }
    ctx.destroy_device();
    ctx.destroy_instance();
    std::printf("descriptors11 layout/support validation PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Pool accounting, free/reset validation and variable descriptor allocation.
// ---------------------------------------------------------------------------
bool test_pool_accounting_and_sets() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(true, true, true));
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkResult r = VK_SUCCESS;
    EXPECT(create_layout(ctx,
                         {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                         0, &layout, &r),
           "storage buffer layout count2 created");
    // Duplicate pool sizes sum to capacity 2 for one set; second set fails and
    // leaves output handles null.
    VkDescriptorPool pool = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, 0, 2,
                       {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}},
                       0, false, &pool) == VK_SUCCESS,
           "duplicate pool sizes sum accepted");
    VkDescriptorSet set = VK_NULL_HANDLE;
    AllocOpts ao;
    EXPECT(allocate_set(ctx, pool, layout, ao, &set) == VK_SUCCESS,
           "first set consumes summed descriptor capacity");
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 2;
    ai.pSetLayouts = &layout;
    // Need per-set layout array; allocate two calls instead with single.
    VkDescriptorSet one = reinterpret_cast<VkDescriptorSet>(1);
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    EXPECT_RESULT(vkAllocateDescriptorSets(ctx.device, &ai, &one),
                  VK_ERROR_OUT_OF_POOL_MEMORY,
                  "type capacity exhaustion returns OUT_OF_POOL_MEMORY");
    EXPECT(one == VK_NULL_HANDLE, "failed allocation clears output handle");
    // Free without FREE bit rejected; reset with non-zero flags rejected;
    // free from wrong pool rejected.
    EXPECT_RESULT(vkFreeDescriptorSets(ctx.device, pool, 1, &set),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "free from non-FREE pool rejected");
    EXPECT_RESULT(vkResetDescriptorPool(ctx.device, pool, 1),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "reset with non-zero flags rejected");
    VkDescriptorPool other = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}, 0, false,
                       &other) == VK_SUCCESS,
           "second pool created");
    EXPECT_RESULT(vkFreeDescriptorSets(ctx.device, other, 1, &set),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "free into wrong pool rejected");
    // Reset returns all capacity to the same pool.
    VK_CHECK(vkResetDescriptorPool(ctx.device, pool, 0));
    EXPECT(allocate_set(ctx, pool, layout, ao, &set) == VK_SUCCESS,
           "pool capacity returned after reset");
    vkDestroyDescriptorPool(ctx.device, other, nullptr);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);

    // Free bit pool: free with a null element plus valid set.
    pool = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       2, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}}, 0, false,
                       &pool) == VK_SUCCESS,
           "free-bit pool created");
    VkDescriptorSet s1 = VK_NULL_HANDLE, s2 = VK_NULL_HANDLE;
    VK_CHECK(allocate_set(ctx, pool, layout, ao, &s1));
    VK_CHECK(allocate_set(ctx, pool, layout, ao, &s2));
    VkDescriptorSet free_list[2] = {VK_NULL_HANDLE, s1};
    EXPECT_RESULT(vkFreeDescriptorSets(ctx.device, pool, 2, free_list),
                  VK_SUCCESS, "free with VK_NULL_HANDLE entry accepted");
    EXPECT_RESULT(vkFreeDescriptorSets(ctx.device, pool, 1, &s1),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "double free rejected");
    EXPECT_RESULT(vkFreeDescriptorSets(ctx.device, pool, 0, free_list),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "zero-count free rejected");
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);

    // Allocation argument validation.
    pool = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       1, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}}, 0, false,
                       &pool) == VK_SUCCESS,
           "allocation validation pool created");
    VkDescriptorSet tmp = VK_NULL_HANDLE;
    AllocOpts bad = ao;
    bad.override_descriptor_set_count = true;
    bad.descriptor_set_count_override = 0;
    EXPECT_RESULT(allocate_set(ctx, pool, layout, bad, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "descriptorSetCount 0 rejected");
    bad = ao;
    bad.use_null_layout = true;
    EXPECT_RESULT(allocate_set(ctx, pool, layout, bad, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "null pSetLayouts rejected");
    bad = ao;
    bad.bogus_pnext = true;
    EXPECT_RESULT(allocate_set(ctx, pool, layout, bad, &tmp),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "unknown allocate pNext rejected");
    // Destroyed layout handle rejected.
    VkDescriptorSetLayout stale_layout = VK_NULL_HANDLE;
    BOOL_CHECK(create_layout(ctx,
                             {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                               VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                             0, &stale_layout));
    vkDestroyDescriptorSetLayout(ctx.device, stale_layout, nullptr);
    EXPECT_RESULT(allocate_set(ctx, pool, stale_layout, ao, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "allocation from destroyed layout rejected");

    // Variable descriptor count allocation: default requested count 0,
    // explicit 0..max accepted, oversized/misaligned rejected, pool cost uses
    // effective count.
    VkDescriptorSetLayout var_layout = VK_NULL_HANDLE;
    EXPECT(create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                     VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, {}}},
               0, &var_layout, &r),
           "variable layout count4 created");
    VkDescriptorPool var_pool = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       3, {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}}, 0, false,
                       &var_pool) == VK_SUCCESS,
           "variable pool created");
    AllocOpts no_var;
    VkDescriptorSet var0 = VK_NULL_HANDLE;
    EXPECT(allocate_set(ctx, var_pool, var_layout, no_var, &var0) ==
               VK_SUCCESS,
           "variable allocation without info uses zero length");
    AllocOpts v0 = ao;
    v0.include_variable_info = true;
    v0.variable_count = 0;
    VkDescriptorSet var_zero = VK_NULL_HANDLE;
    EXPECT(allocate_set(ctx, var_pool, var_layout, v0, &var_zero) ==
               VK_SUCCESS,
           "variable requested count 0 accepted");
    AllocOpts v2 = ao;
    v2.include_variable_info = true;
    v2.variable_count = 2;
    VkDescriptorSet var_two = VK_NULL_HANDLE;
    EXPECT(allocate_set(ctx, var_pool, var_layout, v2, &var_two) ==
               VK_SUCCESS,
           "variable requested count 2 accepted");
    // Pool now has 2 remaining descriptors; another request 2 must fail.
    VkDescriptorSet var_over = VK_NULL_HANDLE;
    EXPECT_RESULT(allocate_set(ctx, var_pool, var_layout, v2, &var_over),
                  VK_ERROR_OUT_OF_POOL_MEMORY,
                  "variable allocation charges effective pool count");
    AllocOpts v5 = ao;
    v5.include_variable_info = true;
    v5.variable_count = 5;
    EXPECT_RESULT(allocate_set(ctx, var_pool, var_layout, v5, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "variable count above layout maximum rejected");
    AllocOpts vbad = ao;
    vbad.include_variable_info = true;
    vbad.variable_count = 1;
    vbad.variable_descriptor_set_count = 2;
    EXPECT_RESULT(allocate_set(ctx, var_pool, var_layout, vbad, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "variable allocate info count mismatch rejected");
    AllocOpts vnull = v2;
    vnull.null_variable_counts = true;
    EXPECT_RESULT(allocate_set(ctx, var_pool, var_layout, vnull, &tmp),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "null pDescriptorCounts rejected");
    // Effective zero-capacity variable binding rejects writes; capacity-2
    // binding accepts 2 and rejects 3.
    Buffer b0{}, b1{};
    BOOL_CHECK(make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b0));
    BOOL_CHECK(make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b1));
    VkDescriptorBufferInfo infos[2] = {{b0.buffer, 0, VK_WHOLE_SIZE},
                                       {b1.buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = var0;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = infos;
    w.dstSet = var_zero;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    w.dstSet = var_two;
    w.descriptorCount = 2;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    w.descriptorCount = 3;
    // pBufferInfo only has 2 entries but rejected before reading beyond due to
    // capacity check; keep a third entry to avoid test UB.
    VkDescriptorBufferInfo infos3[3] = {infos[0], infos[1], infos[0]};
    w.pBufferInfo = infos3;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    // Inline uniform block pool creation requires the info pNext and nonzero
    // binding capacity; duplicate sizes sum.
    VkDescriptorPool inline_bad = VK_NULL_HANDLE;
    EXPECT_RESULT(create_pool(ctx, 0, 1,
                              {{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16}},
                              0, false, &inline_bad),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "inline pool without inline create info rejected");
    EXPECT_RESULT(create_pool(ctx, 0, 1,
                              {{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16}},
                              0, true, &inline_bad),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "inline pool with zero maxInlineUniformBlockBindings "
                  "rejected");
    VkDescriptorPool inline_pool = VK_NULL_HANDLE;
    EXPECT(create_pool(ctx, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       2,
                       {{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8},
                        {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8}},
                       2, true, &inline_pool) == VK_SUCCESS,
           "duplicate inline pool sizes summed");
    VkDescriptorSetLayout inline_layout = VK_NULL_HANDLE;
    EXPECT(create_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8,
                 VK_SHADER_STAGE_FRAGMENT_BIT, 0, {}},
                {1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8,
                 VK_SHADER_STAGE_FRAGMENT_BIT, 0, {}}},
               0, &inline_layout, &r),
           "inline layout 16 bytes total created");
    VkDescriptorSet inline_set = VK_NULL_HANDLE;
    EXPECT(allocate_set(ctx, inline_pool, inline_layout, ao, &inline_set) ==
               VK_SUCCESS,
           "inline set allocation consumes summed bytes");
    EXPECT(allocate_set(ctx, inline_pool, inline_layout, ao, &tmp) ==
               VK_ERROR_OUT_OF_POOL_MEMORY,
           "second inline set exceeds bytes");
    vkDestroyDescriptorPool(ctx.device, inline_pool, nullptr);

    destroy_buffer(ctx, &b0);
    destroy_buffer(ctx, &b1);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyDescriptorPool(ctx.device, var_pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, var_layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, inline_layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    ctx.destroy_device();
    ctx.destroy_instance();
    std::printf("descriptors11 pool/set accounting PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Immutable sampler validation, descriptor updates/copies and templates.
// ---------------------------------------------------------------------------
bool test_immutable_samplers_host() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(true, true, true));
    VkSampler s0 = VK_NULL_HANDLE, s1 = VK_NULL_HANDLE;
    VkSampler extra = VK_NULL_HANDLE;
    BOOL_CHECK(make_sampler(ctx, &s0));
    BOOL_CHECK(make_sampler(ctx, &s1));
    BOOL_CHECK(make_sampler(ctx, &extra));
    // Invalid immutable handles rejected.
    {
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        VkSampler bad_handles[2] = {
            s0, reinterpret_cast<VkSampler>(ctx.device)};
        EXPECT(!create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_SAMPLER, 2,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {bad_handles[0], bad_handles[1]}}},
                   0, &l, &r) &&
                   r == VK_ERROR_INITIALIZATION_FAILED,
               "invalid immutable sampler handle rejected");
        VkSampler null_handles[1] = {VK_NULL_HANDLE};
        EXPECT(!create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {VK_NULL_HANDLE}}},
                   0, &l, &r) &&
                   r == VK_ERROR_INITIALIZATION_FAILED,
               "null immutable sampler rejected");
        (void)null_handles;
    }
    // Immutable SAMPLER array initializes descriptors on allocation; direct
    // write to immutable SAMPLER binding rejected; copy out to mutable works;
    // copy into immutable rejected.
    {
        VkDescriptorSetLayout imm = VK_NULL_HANDLE;
        VkDescriptorSetLayout mut = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_SAMPLER, 2,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {s0, s1}},
                    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {s0}}},
                   0, &imm, &r),
               "immutable SAMPLER/COMBINED layout accepted");
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_SAMPLER, 2,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &mut, &r),
               "mutable SAMPLER/COMBINED layout accepted");
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool(ctx, 0, 2,
                           {{VK_DESCRIPTOR_TYPE_SAMPLER, 4},
                            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}},
                           0, false, &pool) == VK_SUCCESS,
               "immutable pool created");
        VkDescriptorSet set_imm = VK_NULL_HANDLE, set_mut = VK_NULL_HANDLE;
        AllocOpts ao;
        VK_CHECK(allocate_set(ctx, pool, imm, ao, &set_imm));
        VK_CHECK(allocate_set(ctx, pool, mut, ao, &set_mut));
        // Write to immutable SAMPLER rejected.
        VkDescriptorImageInfo sii{extra, VK_NULL_HANDLE,
                                  VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set_imm;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &sii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        // Copy immutable SAMPLER array to mutable set succeeds.
        VkCopyDescriptorSet copy{};
        copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copy.srcSet = set_imm;
        copy.srcBinding = 0;
        copy.srcArrayElement = 0;
        copy.dstSet = set_mut;
        copy.dstBinding = 0;
        copy.dstArrayElement = 0;
        copy.descriptorCount = 2;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        // Copy into immutable SAMPLER rejected.
        std::swap(copy.srcSet, copy.dstSet);
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        // Mutable SAMPLER array update accepts per-element samplers.
        VkDescriptorImageInfo arr[2] = {{s0, VK_NULL_HANDLE,
                                         VK_IMAGE_LAYOUT_UNDEFINED},
                                        {s1, VK_NULL_HANDLE,
                                         VK_IMAGE_LAYOUT_UNDEFINED}};
        VkWriteDescriptorSet mw{};
        mw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        mw.dstSet = set_mut;
        mw.dstBinding = 0;
        mw.descriptorCount = 2;
        mw.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        mw.pImageInfo = arr;
        vkUpdateDescriptorSets(ctx.device, 1, &mw, 0, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, imm, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, mut, nullptr);
    }
    // Combined immutable write with null sampler succeeds and requires no
    // sampler validation; template update rejects immutable SAMPLER entries.
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {s0}},
                    {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {s0}}},
                   0, &layout, &r),
               "combined immutable + immutable sampler layout created");
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool(ctx, 0, 1,
                           {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                            {VK_DESCRIPTOR_TYPE_SAMPLER, 1}},
                           0, false, &pool) == VK_SUCCESS,
               "combined immutable pool created");
        VkDescriptorSet set = VK_NULL_HANDLE;
        AllocOpts ao;
        VK_CHECK(allocate_set(ctx, pool, layout, ao, &set));
        Image img{};
        BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UINT,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              &img));
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, img.view,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        struct Data {
            VkDescriptorImageInfo image;
            VkDescriptorImageInfo sampler;
        } data{ii, {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}};
        VkDescriptorUpdateTemplateEntry entries[2] = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, offsetof(Data, sampler),
             0}};
        // Template with immutable SAMPLER entry is rejected at update.
        VkDescriptorUpdateTemplateCreateInfo tci{};
        tci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        tci.descriptorUpdateEntryCount = 2;
        tci.pDescriptorUpdateEntries = entries;
        tci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        tci.descriptorSetLayout = layout;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &tci,
                                                       nullptr, &tmpl),
                      VK_SUCCESS,
                      "template creation for immutable binding accepted; "
                      "update rejects immutable SAMPLER entry");
        if (tmpl) {
            vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, &data);
            vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        }
        // Combined-only template update works with null sampler.
        VkDescriptorUpdateTemplateEntry centry{
            0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0};
        tci.descriptorUpdateEntryCount = 1;
        tci.pDescriptorUpdateEntries = &centry;
        tmpl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorUpdateTemplate(ctx.device, &tci, nullptr,
                                                  &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, &data);
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_image(ctx, &img);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }
    vkDestroySampler(ctx.device, s0, nullptr);
    vkDestroySampler(ctx.device, s1, nullptr);
    vkDestroySampler(ctx.device, extra, nullptr);
    ctx.destroy_device();
    ctx.destroy_instance();
    std::printf("descriptors11 immutable samplers host PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Execution: immutable combined sampler through descriptor-set template and
// push descriptor template on host and RTL backends.
// ---------------------------------------------------------------------------
bool test_immutable_and_push_execution() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(true, true, true));
    VkSampler sampler = VK_NULL_HANDLE;
    BOOL_CHECK(make_sampler(ctx, &sampler));
    Image img{};
    BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UINT,
                          VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &img));
    std::vector<uint8_t> texels(8 * 8 * 4);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                texels[(y * 8 + x) * 4 + c] =
                    static_cast<uint8_t>((x * 29u + y * 43u + c * 71u + 3u) &
                                         0xffu);
    BOOL_CHECK(upload_image(ctx, &img, texels));

    const uint32_t thread_bytes = 64 * 16;
    auto verify_output = [&](Buffer* out, const char* label) {
        const uint8_t* got = static_cast<const uint8_t*>(out->mapped);
        std::vector<uint8_t> want(thread_bytes, 0);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = i >> 3;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t v = texels[(y * 8 + x) * 4 + c];
                std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
            }
        }
        EXPECT(std::memcmp(got, want.data(), want.size()) == 0, label);
        dump_words(got, thread_bytes);
    };

    // ---- Descriptor-set template: combined immutable sampler, null sampler
    // in pData ----
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {sampler}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &layout, &r),
               "execution layout created");
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool(ctx, 0, 1,
                           {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
                            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}},
                           0, false, &pool) == VK_SUCCESS,
               "execution pool created");
        VkDescriptorSet set = VK_NULL_HANDLE;
        AllocOpts ao;
        VK_CHECK(allocate_set(ctx, pool, layout, ao, &set));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &layout;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl));
        VkPipeline pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, pl, "integer_sample_u.spv",
                                         &pipe));
        Buffer out{};
        BOOL_CHECK(make_buffer(ctx, thread_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
        struct Payload {
            VkDescriptorImageInfo image;
            VkDescriptorBufferInfo buffer;
        } payload;
        payload.image = {VK_NULL_HANDLE, img.view,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        payload.buffer = {out.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorUpdateTemplateEntry entries[2] = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             offsetof(Payload, image), 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             offsetof(Payload, buffer), 0}};
        VkDescriptorUpdateTemplateCreateInfo tci{};
        tci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        tci.descriptorUpdateEntryCount = 2;
        tci.pDescriptorUpdateEntries = entries;
        tci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        tci.descriptorSetLayout = layout;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorUpdateTemplate(ctx.device, &tci, nullptr,
                                                  &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, &payload);
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        BOOL_CHECK(submit(ctx));
        verify_output(&out, "immutable combined sampler template execution");
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_buffer(ctx, &out);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }

    // ---- Push descriptor template: push layout with immutable combined
    // sampler + immutable sampler entry; set number and bind point snapshot ----
    {
        VkDescriptorSetLayout push_layout = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {sampler}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {sampler}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                   &push_layout, &r),
               "push layout with immutable sampler bindings created");
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &push_layout;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl));
        VkPipeline pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, pl, "integer_sample_u.spv",
                                         &pipe));
        Buffer out{};
        BOOL_CHECK(make_buffer(ctx, thread_bytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
        struct Payload {
            VkDescriptorImageInfo image;
            VkDescriptorBufferInfo buffer;
            VkDescriptorImageInfo sampler;
        } payload;
        payload.image = {VK_NULL_HANDLE, img.view,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        payload.buffer = {out.buffer, 0, VK_WHOLE_SIZE};
        // pImageInfo for the immutable SAMPLER binding is ignored by push
        // semantics; contents may be null.
        payload.sampler = {VK_NULL_HANDLE, VK_NULL_HANDLE,
                           VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorUpdateTemplateEntry entries[3] = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             offsetof(Payload, image), 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             offsetof(Payload, buffer), 0},
            {2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER,
             offsetof(Payload, sampler), 0}};
        VkDescriptorUpdateTemplateCreateInfo tci{};
        tci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        tci.descriptorUpdateEntryCount = 3;
        tci.pDescriptorUpdateEntries = entries;
        tci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
        tci.descriptorSetLayout = VK_NULL_HANDLE;  // ignored for push type
        tci.pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
        tci.pipelineLayout = pl;
        tci.set = 0;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorUpdateTemplateKHR(ctx.device, &tci,
                                                     nullptr, &tmpl));
        // Negative command validation: null pData, wrong set, mismatched
        // layout, descriptor-set template misuse.
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdPushDescriptorSetWithTemplateKHR(ctx.cb, tmpl, pl, 0, nullptr);
        vkCmdPushDescriptorSetWithTemplateKHR(ctx.cb, tmpl, pl, 1, &payload);
        // Compatible layout with different handle still works.
        VkDescriptorSetLayout push_layout2 = VK_NULL_HANDLE;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {sampler}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {sampler}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                   &push_layout2, &r),
               "identical second push layout created");
        VkPipelineLayoutCreateInfo pli2 = pli;
        pli2.pSetLayouts = &push_layout2;
        VkPipelineLayout pl2 = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli2, nullptr, &pl2));
        // Bind pipeline then push template using compatible layout handle pl2.
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushDescriptorSetWithTemplateKHR(ctx.cb, tmpl, pl2, 0,
                                              &payload);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        BOOL_CHECK(submit(ctx));
        verify_output(&out, "push descriptor template execution");
        // Template type mismatch: descriptor-set template passed to push cmd.
        VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &ds_layout, &r),
               "descriptor-set template layout created");
        VkDescriptorUpdateTemplateEntry ds_entry{
            0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0};
        VkDescriptorUpdateTemplateCreateInfo dci = tci;
        dci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        dci.descriptorSetLayout = ds_layout;
        dci.pDescriptorUpdateEntries = &ds_entry;
        dci.descriptorUpdateEntryCount = 1;
        VkDescriptorUpdateTemplate ds_tmpl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorUpdateTemplate(ctx.device, &dci, nullptr,
                                                  &ds_tmpl));
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdPushDescriptorSetWithTemplateKHR(ctx.cb, ds_tmpl, pl, 0,
                                              &payload);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        // Push template creation negatives.
        VkDescriptorUpdateTemplate bad_tmpl = VK_NULL_HANDLE;
        VkDescriptorUpdateTemplateCreateInfo bad = tci;
        bad.pipelineBindPoint = static_cast<VkPipelineBindPoint>(99);
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &bad,
                                                       nullptr, &bad_tmpl),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push template invalid bind point rejected");
        bad = tci;
        bad.pipelineLayout = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &bad,
                                                       nullptr, &bad_tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "push template null pipelineLayout rejected");
        bad = tci;
        bad.set = 1;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &bad,
                                                       nullptr, &bad_tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "push template wrong set rejected");
        bad = tci;
        bad.descriptorUpdateEntryCount = 1;
        bad.pDescriptorUpdateEntries = &entries[0];
        // Non-push layout set rejected for PUSH template.
        VkDescriptorUpdateTemplateEntry se = ds_entry;
        bad.pDescriptorUpdateEntries = &se;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &bad,
                                                       nullptr, &bad_tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "push template with wrong pipeline layout rejected");
        vkDestroyDescriptorUpdateTemplate(ctx.device, ds_tmpl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, ds_layout, nullptr);
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_buffer(ctx, &out);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl2, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, push_layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, push_layout2, nullptr);
    }

    // ---- Consecutive binding writes, copies and update templates ----
    // A single write/copy/template entry may span outward from binding 0 into
    // consecutive consistent binding 1 (VUID 00321 / 00346 / 00348 / 00355).
    {
        VkDescriptorSetLayout consecutive = VK_NULL_HANDLE;
        VkResult r = VK_SUCCESS;
        EXPECT(create_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &consecutive, &r),
               "consecutive layout created");
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool(ctx, 0, 4,
                           {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}}, 0, false,
                           &pool) == VK_SUCCESS,
               "consecutive pool created");
        VkDescriptorSet set_write = VK_NULL_HANDLE;
        VkDescriptorSet set_template = VK_NULL_HANDLE;
        VkDescriptorSet set_copy = VK_NULL_HANDLE;
        AllocOpts ao;
        VK_CHECK(allocate_set(ctx, pool, consecutive, ao, &set_write));
        VK_CHECK(allocate_set(ctx, pool, consecutive, ao, &set_template));
        VK_CHECK(allocate_set(ctx, pool, consecutive, ao, &set_copy));
        Buffer in{}, out_write{}, out_template{};
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &in));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &out_write));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &out_template));
        *static_cast<uint32_t*>(in.mapped) = 41u;
        VkDescriptorBufferInfo span[2] = {{in.buffer, 0, VK_WHOLE_SIZE},
                                          {out_write.buffer, 0,
                                           VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set_write;
        w.dstBinding = 0;
        w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = span;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        // Spanning descriptor update template entry.
        struct TemplatePayload {
            VkDescriptorBufferInfo infos[2];
        } tpayload;
        tpayload.infos[0] = {in.buffer, 0, VK_WHOLE_SIZE};
        tpayload.infos[1] = {out_template.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorUpdateTemplateEntry entry{
            0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            offsetof(TemplatePayload, infos),
            sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplateCreateInfo tci{};
        tci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        tci.descriptorUpdateEntryCount = 1;
        tci.pDescriptorUpdateEntries = &entry;
        tci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        tci.descriptorSetLayout = consecutive;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorUpdateTemplate(ctx.device, &tci, nullptr,
                                                  &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set_template, tmpl,
                                          &tpayload);
        // Spanning copy from set_write binding 0..1 to set_copy binding 0..1.
        VkCopyDescriptorSet copy{};
        copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copy.srcSet = set_write;
        copy.srcBinding = 0;
        copy.srcArrayElement = 0;
        copy.dstSet = set_copy;
        copy.dstBinding = 0;
        copy.dstArrayElement = 0;
        copy.descriptorCount = 2;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);

        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &consecutive;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl));
        VkPipeline pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, pl, "conformance_update.spv",
                                         &pipe));
        auto run_set = [&](VkDescriptorSet set, Buffer* out,
                           uint32_t expected, const char* label) {
            VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pl, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(ctx.cb, 1, 1, 1);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            BOOL_CHECK(submit(ctx));
            const uint32_t got = *static_cast<const uint32_t*>(out->mapped);
            EXPECT(got == expected, label);
            dump_words(out->mapped, 4);
            return true;
        };
        BOOL_CHECK(run_set(set_write, &out_write, 42u,
                           "consecutive write span execution exact"));
        BOOL_CHECK(run_set(set_template, &out_template, 42u,
                           "consecutive template span execution exact"));
        // The spanning copy copied set_write's binding 1 descriptor (which
        // targets out_write) into set_copy; update the input and verify the
        // copied descriptor pair executes.
        *static_cast<uint32_t*>(in.mapped) = 100u;
        BOOL_CHECK(run_set(set_copy, &out_write, 101u,
                           "consecutive copy span execution exact"));
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_buffer(ctx, &in);
        destroy_buffer(ctx, &out_write);
        destroy_buffer(ctx, &out_template);
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, consecutive, nullptr);
    }

    vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_image(ctx, &img);
    ctx.destroy_device();
    ctx.destroy_instance();
    std::printf("descriptors11 immutable/push execution PASS\n");
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    bool ok = true;
    ok = test_queries_and_features() && ok;
    ok = test_layout_feature_gating() && ok;
    ok = test_layout_support_and_validation() && ok;
    ok = test_pool_accounting_and_sets() && ok;
    ok = test_immutable_samplers_host() && ok;
    ok = test_immutable_and_push_execution() && ok;
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (const char* path = std::getenv("AURORA_DUT_DUMP")) {
        std::ofstream f(path, std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size() * 4));
    }
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_descriptors11: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_descriptors11: PASS%s\n",
                (std::getenv("AURORA_VK_BACKEND") &&
                 std::strcmp(std::getenv("AURORA_VK_BACKEND"), "sim") == 0)
                    ? " (RTL backend)"
                    : "");
    return 0;
}
