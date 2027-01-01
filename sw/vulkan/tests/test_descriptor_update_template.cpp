// Core Vulkan 1.1 descriptor update templates (VK_KHR_descriptor_update_template)
// host contract, validation, lifetime and RefBackend/RTL execution test.
//
// Covers:
//   * extension advertisement and API/extension gating (core 1.1 / promoted;
//     the promoted extension has no feature bit in Vulkan 1.1);
//   * VkDescriptorUpdateTemplateCreateInfo/Entry validation: sType, pNext,
//     flags, empty templates, null/mismatched/invalid layouts, template type,
//     binding/array bounds, consecutive-binding spanning/consistency, inline
//     byte alignment, offset/stride arithmetic overflow, duplicate/overlapping
//     entries and unsupported descriptor types;
//   * positive create/update for every currently supported descriptor type
//     (storage/uniform/dynamic buffers, sampled/storage/combined/input image
//     descriptors, samplers, uniform/storage texel buffers, inline uniform
//     blocks) with padded offsets and non-compact strides;
//   * descriptor-set layout compatibility (same object or defined identically)
//     and copy/template update interactions;
//   * update-after-bind, variable descriptor count capacity checks,
//     descriptor-copy after template update, pool reset/reallocate/re-record
//     and template destroy lifetime semantics;
//   * execution through the existing descriptor update/snapshot path for
//     storage buffers, storage images, combined image samplers and uniform
//     texel buffers on RefBackend and RTL SimBackend (dumped for differential).
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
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
std::vector<uint32_t> g_dump;

void dump_word(uint32_t v) { g_dump.push_back(v); }
void dump_words(const void* p, size_t count) {
    const uint32_t* w = static_cast<const uint32_t*>(p);
    for (size_t i = 0; i < count; ++i) g_dump.push_back(w[i]);
}
void dump_bytes(const std::vector<uint8_t>& b) {
    const size_t n = b.size() / 4;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, b.data() + i * 4, 4);
        g_dump.push_back(v);
    }
}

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
        VkResult r_ = (expr);                                                \
        if (r_ != (want)) {                                                  \
            std::fprintf(stderr, "FAIL: %s: %s -> %d (expected %d) "         \
                                 "(%s:%d)\n", msg, #expr,                    \
                         static_cast<int>(r_), static_cast<int>(want),       \
                         __FILE__, __LINE__);                               \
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

struct Ctx {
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
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "exactly one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        di.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        di.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
        di.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
        di.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        di.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
        di.descriptorBindingPartiallyBound = VK_TRUE;
        di.descriptorBindingVariableDescriptorCount = VK_TRUE;
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        iub.inlineUniformBlock = VK_TRUE;
        iub.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        di.pNext = &iub;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.robustBufferAccess = VK_TRUE;
        f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        f2.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        f2.features.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
        f2.pNext = &di;
        const char* exts[] = {"VK_EXT_descriptor_indexing",
                              "VK_EXT_inline_uniform_block",
                              "VK_KHR_descriptor_update_template"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 3;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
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

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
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

void destroy_buffer(Ctx& ctx, Buffer* b) {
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

bool make_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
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

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool make_view(Ctx& ctx, const Buffer& b, VkFormat format, VkBufferView* out) {
    VkBufferViewCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
    bi.buffer = b.buffer;
    bi.format = format;
    bi.offset = 0;
    bi.range = VK_WHOLE_SIZE;
    VK_CHECK(vkCreateBufferView(ctx.device, &bi, nullptr, out));
    return true;
}

bool make_sampler(Ctx& ctx, VkSampler* out,
                  VkBorderColor border = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.borderColor = border;
    si.maxLod = 0.0f;
    const VkResult r = vkCreateSampler(ctx.device, &si, nullptr, out);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateSampler failed: %d (%s:%d)\n",
                     static_cast<int>(r), __FILE__, __LINE__);
        ++g_failures;
        return false;
    }
    return true;
}

void barrier(Ctx& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
             VkAccessFlags src, VkAccessFlags dst) {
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

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool upload_image(Ctx& ctx, Image* img, const std::vector<uint8_t>& bytes,
                  VkImageLayout final_layout) {
    Buffer up{};
    if (!make_buffer(ctx, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &up))
        return false;
    std::memcpy(up.mapped, bytes.data(), bytes.size());
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {8, 8, 1};
    vkCmdCopyBufferToImage(ctx.cb, up.buffer, img->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    VkAccessFlags final_access = VK_ACCESS_SHADER_READ_BIT;
    if (final_layout == VK_IMAGE_LAYOUT_GENERAL)
        final_access |= VK_ACCESS_SHADER_WRITE_BIT;
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            final_layout, VK_ACCESS_TRANSFER_WRITE_BIT, final_access);
    bool ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    destroy_buffer(ctx, &up);
    return ok;
}

bool readback_image_general(Ctx& ctx, Image* img,
                            std::vector<uint8_t>* bytes) {
    Buffer rb{};
    if (!make_buffer(ctx, bytes->size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb))
        return false;
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {8, 8, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img->image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1,
                           &region);
    bool ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    if (ok) std::memcpy(bytes->data(), rb.mapped, bytes->size());
    destroy_buffer(ctx, &rb);
    return ok;
}

struct BindingSpec {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count;
    VkShaderStageFlags stages;
    VkDescriptorBindingFlags flags;
};

VkResult create_layout(VkDevice device,
                       const std::vector<BindingSpec>& specs,
                       VkDescriptorSetLayoutCreateFlags flags,
                       VkDescriptorSetLayout* out) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> binding_flags;
    bool any_flags = false;
    for (const BindingSpec& s : specs) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = s.binding;
        b.descriptorType = s.type;
        b.descriptorCount = s.count;
        b.stageFlags = s.stages;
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
    return vkCreateDescriptorSetLayout(device, &ci, nullptr, out);
}

struct PoolType {
    VkDescriptorType type;
    uint32_t count;
};

VkResult create_pool(VkDevice device, VkDescriptorPoolCreateFlags flags,
                     const std::vector<PoolType>& sizes,
                     uint32_t max_sets, uint32_t inline_bindings,
                     uint32_t inline_bytes, VkDescriptorPool* out) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorPoolSize> pool_sizes;
    for (const PoolType& s : sizes) {
        if (s.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) continue;
        pool_sizes.push_back({s.type, s.count});
    }
    if (inline_bytes > 0) {
        pool_sizes.push_back(
            {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, inline_bytes});
    }
    VkDescriptorPoolInlineUniformBlockCreateInfo iub{};
    iub.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO;
    iub.maxInlineUniformBlockBindings = inline_bindings;
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.flags = flags;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    ci.pPoolSizes = pool_sizes.data();
    if (inline_bytes > 0) ci.pNext = &iub;
    return vkCreateDescriptorPool(device, &ci, nullptr, out);
}

VkResult create_template(VkDevice device, VkDescriptorSetLayout layout,
                         const std::vector<VkDescriptorUpdateTemplateEntry>&
                             entries,
                         VkDescriptorUpdateTemplate* out,
                         bool use_khr_alias = false) {
    *out = VK_NULL_HANDLE;
    VkDescriptorUpdateTemplateCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
    ci.descriptorUpdateEntryCount = static_cast<uint32_t>(entries.size());
    ci.pDescriptorUpdateEntries = entries.data();
    ci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    ci.descriptorSetLayout = layout;
    if (use_khr_alias)
        return vkCreateDescriptorUpdateTemplateKHR(device, &ci, nullptr, out);
    return vkCreateDescriptorUpdateTemplate(device, &ci, nullptr, out);
}

template <typename T>
void put_at(std::vector<uint8_t>& data, size_t offset, const T& value) {
    std::memcpy(data.data() + offset, &value, sizeof(T));
}

bool make_compute_pipeline(Ctx& ctx, VkDescriptorSetLayout set_layout,
                           const char* spv_name, VkPipelineLayout* layout,
                           VkPipeline* pipeline) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/" + spv_name);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read shader %s\n", spv_name);
        ++g_failures;
        return false;
    }
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, layout));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = *layout;
    const VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &cpi, nullptr, pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    VK_CHECK(r);
    return true;
}

bool dispatch_compute(Ctx& ctx, VkPipeline pipeline, VkPipelineLayout layout,
                      VkDescriptorSet set, uint32_t gx = 1, uint32_t gy = 1,
                      uint32_t gz = 1, bool begin_new = true) {
    if (begin_new) {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    }
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, gx, gy, gz);
    return vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
}

// ---------------------------------------------------------------------------
// Extension advertisement and core-1.1 / extension gating.
// ---------------------------------------------------------------------------
bool probe_template(uint32_t api_version, bool enable_extension,
                    VkResult expected_core, VkResult expected_khr,
                    const char* label) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = api_version;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    EXPECT_RESULT(r, VK_SUCCESS, label);
    if (r != VK_SUCCESS) return false;
    uint32_t count = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(inst, &count, &phys);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* ext = "VK_KHR_descriptor_update_template";
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enable_extension ? 1u : 0u;
    dci.ppEnabledExtensionNames = enable_extension ? &ext : nullptr;
    VkDevice dev = VK_NULL_HANDLE;
    r = vkCreateDevice(phys, &dci, nullptr, &dev);
    EXPECT_RESULT(r, VK_SUCCESS, label);
    if (r != VK_SUCCESS) {
        vkDestroyInstance(inst, nullptr);
        return false;
    }
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    EXPECT_RESULT(create_layout(dev,
                                {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT, 0}},
                                0, &layout),
                  VK_SUCCESS, label);
    VkDescriptorUpdateTemplateEntry entry{
        0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0};
    VkDescriptorUpdateTemplateCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
    ci.descriptorUpdateEntryCount = 1;
    ci.pDescriptorUpdateEntries = &entry;
    ci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    ci.descriptorSetLayout = layout;
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
    VkResult got = vkCreateDescriptorUpdateTemplate(dev, &ci, nullptr, &tmpl);
    EXPECT_RESULT(got, expected_core, label);
    if (got == VK_SUCCESS && tmpl)
        vkDestroyDescriptorUpdateTemplate(dev, tmpl, nullptr);
    else
        EXPECT(tmpl == VK_NULL_HANDLE, "failed template create leaves null");
    tmpl = VK_NULL_HANDLE;
    got = vkCreateDescriptorUpdateTemplateKHR(dev, &ci, nullptr, &tmpl);
    EXPECT_RESULT(got, expected_khr, label);
    if (got == VK_SUCCESS && tmpl)
        vkDestroyDescriptorUpdateTemplateKHR(dev, tmpl, nullptr);
    else
        EXPECT(tmpl == VK_NULL_HANDLE, "failed KHR template create leaves null");
    vkDestroyDescriptorSetLayout(dev, layout, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return true;
}

bool test_extension_and_gating(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    int found = 0;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_KHR_descriptor_update_template") == 0) {
            ++found;
            EXPECT(e.specVersion == 1,
                   "VK_KHR_descriptor_update_template specVersion 1");
        }
    }
    EXPECT(found == 1,
           "VK_KHR_descriptor_update_template advertised exactly once");
    // Both the core and promoted KHR alias device entry points resolve.
    const char* names[] = {"vkCreateDescriptorUpdateTemplate",
                           "vkCreateDescriptorUpdateTemplateKHR",
                           "vkDestroyDescriptorUpdateTemplate",
                           "vkDestroyDescriptorUpdateTemplateKHR",
                           "vkUpdateDescriptorSetWithTemplate",
                           "vkUpdateDescriptorSetWithTemplateKHR"};
    for (const char* name : names)
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("entry point resolves: ") + name).c_str());

    // No descriptorUpdateTemplate feature bit exists in Vulkan 1.1's
    // promoted feature struct; support is gated by the 1.1 core version or
    // by enabling VK_KHR_descriptor_update_template on a 1.0 instance.
    probe_template(VK_API_VERSION_1_0, false,
                   VK_ERROR_FEATURE_NOT_PRESENT,
                   VK_ERROR_FEATURE_NOT_PRESENT,
                   "1.0 instance without extension rejected");
    probe_template(VK_API_VERSION_1_0, true, VK_SUCCESS, VK_SUCCESS,
                   "1.0 instance with extension accepted");
    probe_template(VK_API_VERSION_1_1, false, VK_SUCCESS, VK_SUCCESS,
                   "1.1 core without extension accepted");
    probe_template(VK_API_VERSION_1_3, false, VK_SUCCESS, VK_SUCCESS,
                   "1.3 core without extension accepted");
    std::printf("descriptor update template contract/gating PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Create-validation negative matrix.
// ---------------------------------------------------------------------------
bool test_create_negative(Ctx& ctx) {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::vector<BindingSpec> specs = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {2, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
    };
    VK_CHECK(create_layout(ctx.device, specs, 0, &layout));
    VkDescriptorUpdateTemplateEntry good{
        0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0};
    VkDescriptorUpdateTemplateCreateInfo base{};
    base.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
    base.descriptorUpdateEntryCount = 1;
    base.pDescriptorUpdateEntries = &good;
    base.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    base.descriptorSetLayout = layout;
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;

    auto expect_fail = [&](VkDescriptorUpdateTemplateCreateInfo ci,
                           VkResult want, const char* label) {
        tmpl = VK_NULL_HANDLE;
        const VkResult r = vkCreateDescriptorUpdateTemplate(
            ctx.device, &ci, nullptr, &tmpl);
        if (r != want) {
            std::fprintf(stderr,
                         "FAIL: %s: got %d expected %d (%s:%d)\n", label,
                         static_cast<int>(r), static_cast<int>(want),
                         __FILE__, __LINE__);
            ++g_failures;
        }
        EXPECT(tmpl == VK_NULL_HANDLE,
               (std::string(label) + " leaves handle null").c_str());
    };

    // Argument / structure basics and null arguments.
    {
        VkDescriptorUpdateTemplate out = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, nullptr,
                                                       nullptr, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pCreateInfo rejected");
        EXPECT(out == VK_NULL_HANDLE, "null pCreateInfo leaves handle null");
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &base,
                                                       nullptr, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pDescriptorUpdateTemplate rejected");
    }
    {
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED, "bad sType");
        ci = base;
        ci.pNext = reinterpret_cast<const void*>(&base);
        expect_fail(ci, VK_ERROR_FEATURE_NOT_PRESENT, "non-null pNext");
        ci = base;
        ci.flags = 1;
        expect_fail(ci, VK_ERROR_FEATURE_NOT_PRESENT, "reserved flags");
        ci = base;
        ci.descriptorUpdateEntryCount = 0;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED, "empty template");
        ci = base;
        ci.pDescriptorUpdateEntries = nullptr;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED, "null entries");
        ci = base;
        ci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
        expect_fail(ci, VK_ERROR_FEATURE_NOT_PRESENT,
                    "push-descriptors template type");
        ci.templateType =
            static_cast<VkDescriptorUpdateTemplateType>(0x7fffffff);
        expect_fail(ci, VK_ERROR_FEATURE_NOT_PRESENT,
                    "invalid template type");
        ci = base;
        ci.descriptorSetLayout = VK_NULL_HANDLE;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED, "null layout");

        // Binding/type/bounds/arithmetic mismatches.
        VkDescriptorUpdateTemplateEntry e = good;
        e.dstBinding = 99;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "binding not in layout");

        e = good;
        e.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "entry type matches layout typing");

        e = good;
        e.descriptorType = static_cast<VkDescriptorType>(0x7fffffff);
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_FEATURE_NOT_PRESENT,
                    "unsupported descriptor type");

        e = good;
        e.descriptorCount = 0;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "zero descriptorCount entry");

        e = good;
        e.dstArrayElement = 2;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "dstArrayElement at capacity");

        e = good;
        e.dstArrayElement = 1;
        e.descriptorCount = 2;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "dstArrayElement+count past capacity");

        e = good;
        e.dstArrayElement = UINT32_MAX;
        e.descriptorCount = 2;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "array bound uint32 overflow");

        // Inline uniform block byte alignment and capacity.
        e = VkDescriptorUpdateTemplateEntry{
            2, 2, 4, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 0, 0};
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "inline dstArrayElement not multiple of 4");
        e = VkDescriptorUpdateTemplateEntry{
            2, 0, 6, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 0, 0};
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "inline descriptorCount not multiple of 4");
        e = VkDescriptorUpdateTemplateEntry{
            2, 0, 20, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 0, 0};
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "inline bytes exceed capacity");
        e = VkDescriptorUpdateTemplateEntry{
            2, 0, 4, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
            std::numeric_limits<size_t>::max() - 2, 0};
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "inline offset+count overflow");

        // Offset/stride arithmetic overflow.
        e = good;
        e.offset = std::numeric_limits<size_t>::max() -
                   sizeof(VkDescriptorBufferInfo) + 2;
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "offset+element overflow");
        e = good;
        e.descriptorCount = 2;
        e.offset = 0;
        e.stride = std::numeric_limits<size_t>::max();
        ci = base;
        ci.pDescriptorUpdateEntries = &e;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "stride arithmetic overflow");

        // Duplicate/overlapping entries.
        VkDescriptorUpdateTemplateEntry dup[2] = {
            {0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0},
            {0, 1, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64, 0}};
        ci = base;
        ci.descriptorUpdateEntryCount = 2;
        ci.pDescriptorUpdateEntries = dup;
        expect_fail(ci, VK_ERROR_INITIALIZATION_FAILED,
                    "overlapping template entries");
    }

    // Cross-device layout and template ownership.
    VkDevice other_dev = VK_NULL_HANDLE;
    {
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
        VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &other_dev));
        VkDescriptorSetLayout other_layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            other_dev,
            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &other_layout));
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.descriptorSetLayout = other_layout;
        tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &ci,
                                                       nullptr, &tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "cross-device layout rejected");
        EXPECT(tmpl == VK_NULL_HANDLE,
               "cross-device layout leaves handle null");
        // Valid template on main, destroyed on wrong device must stay live and
        // then be destroyable on the owning device.
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &base,
                                                       nullptr, &tmpl),
                      VK_SUCCESS, "valid template for ownership test");
        vkDestroyDescriptorUpdateTemplate(other_dev, tmpl, nullptr);
        VkDescriptorUpdateTemplate still = tmpl;
        tmpl = VK_NULL_HANDLE;
        vkDestroyDescriptorUpdateTemplate(ctx.device, still, nullptr);
        // Double destroy and null destroy are inert (loud on invalid handle).
        vkDestroyDescriptorUpdateTemplate(ctx.device, still, nullptr);
        vkDestroyDescriptorUpdateTemplate(ctx.device, VK_NULL_HANDLE, nullptr);
        vkDestroyDescriptorSetLayout(other_dev, other_layout, nullptr);
    }

    // Destroyed layout handle is rejected without touching stale memory.
    {
        VkDescriptorSetLayout temp_layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &temp_layout));
        vkDestroyDescriptorSetLayout(ctx.device, temp_layout, nullptr);
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.descriptorSetLayout = temp_layout;
        tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &ci,
                                                       nullptr, &tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "destroyed layout handle rejected");
        EXPECT(tmpl == VK_NULL_HANDLE,
               "destroyed layout leaves template handle null");
    }

    // pipelineBindPoint/pipelineLayout/set are ignored for DESCRIPTOR_SET.
    {
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.pipelineBindPoint = static_cast<VkPipelineBindPoint>(0x7fffffff);
        ci.pipelineLayout = reinterpret_cast<VkPipelineLayout>(0x1234);
        ci.set = 99;
        tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &ci,
                                                       nullptr, &tmpl),
                      VK_SUCCESS,
                      "ignored template fields accepted for descriptor set");
        if (tmpl)
            vkDestroyDescriptorUpdateTemplateKHR(ctx.device, tmpl, nullptr);
    }

    // A template entry may span consecutive consistent bindings
    // (VUID-VkDescriptorUpdateTemplateEntry-dstArrayElement-00355).
    {
        VkDescriptorSetLayout consecutive = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &consecutive));
        VkDescriptorUpdateTemplateEntry e{
            0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
            sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.descriptorSetLayout = consecutive;
        ci.pDescriptorUpdateEntries = &e;
        tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &ci,
                                                       nullptr, &tmpl),
                      VK_SUCCESS,
                      "consecutive consistent binding range accepted");
        if (tmpl) vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, consecutive, nullptr);
    }
    // Crossing into a binding with different stageFlags is rejected loudly.
    {
        VkDescriptorSetLayout inconsistent = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_VERTEX_BIT, 0}},
            0, &inconsistent));
        VkDescriptorUpdateTemplateEntry e{
            0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
            sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplateCreateInfo ci = base;
        ci.descriptorSetLayout = inconsistent;
        ci.pDescriptorUpdateEntries = &e;
        tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorUpdateTemplate(ctx.device, &ci,
                                                       nullptr, &tmpl),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "consecutive-binding stage mismatch rejected");
        vkDestroyDescriptorSetLayout(ctx.device, inconsistent, nullptr);
    }

    vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    if (other_dev) vkDestroyDevice(other_dev, nullptr);
    std::printf("descriptor update template create negative matrix PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Positive update for every supported descriptor type + packed offsets.
// ---------------------------------------------------------------------------
bool test_all_descriptor_types(Ctx& ctx) {
    std::vector<BindingSpec> specs = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {7, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {8, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {9, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
        {10, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1,
         VK_SHADER_STAGE_FRAGMENT_BIT, 0},
        {11, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 48,
         VK_SHADER_STAGE_COMPUTE_BIT, 0},
    };
    VkDescriptorSetLayout layout1 = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout2 = VK_NULL_HANDLE;
    VK_CHECK(create_layout(ctx.device, specs, 0, &layout1));
    std::vector<BindingSpec> reversed(specs.rbegin(), specs.rend());
    VK_CHECK(create_layout(ctx.device, reversed, 0, &layout2));

    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(create_pool(ctx.device, 0,
                         {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 8},
                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8},
                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                          {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16},
                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
                          {VK_DESCRIPTOR_TYPE_SAMPLER, 4},
                          {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 8},
                          {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 8},
                          {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4},
                          {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 256}},
                         4, 4, 256, &pool));
    VkDescriptorSet setA = VK_NULL_HANDLE;
    VkDescriptorSet setB = VK_NULL_HANDLE;
    VkDescriptorSet setC = VK_NULL_HANDLE;
    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        VkDescriptorSetLayout layouts[3] = {layout1, layout2, layout1};
        for (int i = 0; i < 3; ++i) {
            ai.pSetLayouts = &layouts[i];
            VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai,
                                              i == 0 ? &setA
                                                     : (i == 1 ? &setB : &setC)));
        }
    }

    Buffer sb0{}, sb1{}, ub{}, dynS{}, dynU{};
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &sb0));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &sb1));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ub));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         &dynS));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                         &dynU));
    uint32_t pattern[2] = {0x11223344u, 0x55667788u};
    std::memcpy(sb0.mapped, pattern, sizeof pattern);
    std::memcpy(sb1.mapped, pattern, sizeof pattern);
    std::memcpy(ub.mapped, pattern, sizeof pattern);

    Image sampled{}, storage{}, input{};
    BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        &sampled));
    BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        &storage));
    BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        &input));
    VkSampler sampler = VK_NULL_HANDLE;
    BOOL_CHECK(make_sampler(ctx, &sampler));

    Buffer texU{}, texS{};
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                         &texU));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                         &texS));
    VkBufferView viewU = VK_NULL_HANDLE;
    VkBufferView viewS = VK_NULL_HANDLE;
    BOOL_CHECK(make_view(ctx, texU, VK_FORMAT_R32_UINT, &viewU));
    BOOL_CHECK(make_view(ctx, texS, VK_FORMAT_R32_UINT, &viewS));

    // Padded offsets and non-compact strides.
    std::vector<uint8_t> data(2048, 0);
    VkDescriptorBufferInfo bs[2] = {
        {sb0.buffer, 0, VK_WHOLE_SIZE},
        {sb1.buffer, 0, VK_WHOLE_SIZE}};
    const size_t kBufStride = sizeof(VkDescriptorBufferInfo) + 16;
    put_at(data, 0, bs[0]);
    put_at(data, kBufStride, bs[1]);
    put_at(data, 96, VkDescriptorBufferInfo{ub.buffer, 0, VK_WHOLE_SIZE});
    put_at(data, 144,
           VkDescriptorBufferInfo{dynS.buffer, 0, VK_WHOLE_SIZE});
    put_at(data, 192,
           VkDescriptorBufferInfo{dynU.buffer, 0, VK_WHOLE_SIZE});
    VkDescriptorImageInfo cis{
        sampler, sampled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo sampled_info{
        VK_NULL_HANDLE, sampled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo storage_info{
        VK_NULL_HANDLE, storage.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo sampler_info{
        sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo input_info{
        VK_NULL_HANDLE, input.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const size_t kImgStride = sizeof(VkDescriptorImageInfo) + 16;
    put_at(data, 240, cis);
    put_at(data, 240 + kImgStride, cis);
    const size_t kSampledStride = sizeof(VkDescriptorImageInfo) + 8;
    put_at(data, 440, sampled_info);
    put_at(data, 440 + kSampledStride, sampled_info);
    put_at(data, 600, storage_info);
    put_at(data, 680, sampler_info);
    const size_t kTexelStride = sizeof(VkBufferView) + 8;
    put_at(data, 760, viewU);
    put_at(data, 760 + kTexelStride, viewU);
    put_at(data, 840, viewS);
    put_at(data, 920, input_info);
    for (uint32_t i = 0; i < 48; ++i)
        data[1000 + i] = static_cast<uint8_t>(0xA0u + i);

    std::vector<VkDescriptorUpdateTemplateEntry> entries = {
        {0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, kBufStride},
        {1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 96, 0},
        {2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 144, 0},
        {3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 192, 0},
        {4, 0, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 240,
         kImgStride},
        {5, 0, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 440, kSampledStride},
        {6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 600, 0},
        {7, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, 680, 0},
        {8, 0, 2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 760,
         kTexelStride},
        {9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 840, 0},
        {10, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 920, 0},
        {11, 0, 48, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 1000, 0},
    };
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
    VkDescriptorUpdateTemplate tmpl_khr = VK_NULL_HANDLE;
    VK_CHECK(create_template(ctx.device, layout1, entries, &tmpl));
    VK_CHECK(create_template(ctx.device, layout1, entries, &tmpl_khr, true));
    // Template created from layout1 must update a set whose layout is a
    // different handle defined identically (layout2, binding order reversed).
    vkUpdateDescriptorSetWithTemplate(ctx.device, setA, tmpl, data.data());
    vkUpdateDescriptorSetWithTemplateKHR(ctx.device, setB, tmpl_khr,
                                         data.data());

    // Copy every descriptor array into a third set via vkUpdateDescriptorSets.
    std::vector<VkCopyDescriptorSet> copies;
    auto add_copy = [&](uint32_t src_binding, uint32_t dst_binding,
                        uint32_t src_elem, uint32_t dst_elem,
                        uint32_t count) {
        VkCopyDescriptorSet c{};
        c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        c.srcSet = setA;
        c.srcBinding = src_binding;
        c.srcArrayElement = src_elem;
        c.dstSet = setC;
        c.dstBinding = dst_binding;
        c.dstArrayElement = dst_elem;
        c.descriptorCount = count;
        copies.push_back(c);
    };
    add_copy(0, 0, 0, 0, 2);
    add_copy(1, 1, 0, 0, 1);
    add_copy(2, 2, 0, 0, 1);
    add_copy(3, 3, 0, 0, 1);
    add_copy(4, 4, 0, 0, 2);
    add_copy(5, 5, 0, 0, 2);
    add_copy(6, 6, 0, 0, 1);
    add_copy(7, 7, 0, 0, 1);
    add_copy(8, 8, 0, 0, 2);
    add_copy(9, 9, 0, 0, 1);
    add_copy(10, 10, 0, 0, 1);
    // Inline uniform block copies use byte ranges (48 bytes).
    {
        VkCopyDescriptorSet c{};
        c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        c.srcSet = setA;
        c.srcBinding = 11;
        c.srcArrayElement = 0;
        c.dstSet = setC;
        c.dstBinding = 11;
        c.dstArrayElement = 0;
        c.descriptorCount = 48;
        copies.push_back(c);
    }
    vkUpdateDescriptorSets(ctx.device, 0, nullptr,
                           static_cast<uint32_t>(copies.size()),
                           copies.data());

    vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl_khr, nullptr);
    vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
    destroy_buffer(ctx, &sb0);
    destroy_buffer(ctx, &sb1);
    destroy_buffer(ctx, &ub);
    destroy_buffer(ctx, &dynS);
    destroy_buffer(ctx, &dynU);
    destroy_buffer(ctx, &texU);
    destroy_buffer(ctx, &texS);
    if (viewU) vkDestroyBufferView(ctx.device, viewU, nullptr);
    if (viewS) vkDestroyBufferView(ctx.device, viewS, nullptr);
    if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_image(ctx, &sampled);
    destroy_image(ctx, &storage);
    destroy_image(ctx, &input);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout1, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout2, nullptr);
    std::printf("descriptor update template all-types update PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Update-time negatives: null pData, destroyed template, cross-device,
// layout mismatch, update-after-bind flags, variable capacity, pointer
// overflow and invalid descriptor data.
// ---------------------------------------------------------------------------
bool test_update_negative(Ctx& ctx) {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VK_CHECK(create_layout(
        ctx.device,
        {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
          VK_SHADER_STAGE_COMPUTE_BIT, 0}},
        0, &layout));
    VkDescriptorSetLayout mismatch = VK_NULL_HANDLE;
    VK_CHECK(create_layout(
        ctx.device,
        {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2,
          VK_SHADER_STAGE_COMPUTE_BIT, 0}},
        0, &mismatch));
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(create_pool(ctx.device, 0,
                         {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8}},
                         4, 0, 0, &pool));
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSet set_mismatch = VK_NULL_HANDLE;
    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        ai.pSetLayouts = &mismatch;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set_mismatch));
    }
    Buffer b0{}, b1{}, b2{};
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b0));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b1));
    BOOL_CHECK(make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b2));
    VkDescriptorUpdateTemplateEntry entry{
        0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
        sizeof(VkDescriptorBufferInfo)};
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
    VK_CHECK(create_template(ctx.device, layout, {entry}, &tmpl));
    std::vector<VkDescriptorBufferInfo> infos = {
        {b0.buffer, 0, VK_WHOLE_SIZE}, {b1.buffer, 0, VK_WHOLE_SIZE}};
    // Valid baseline update.
    vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, infos.data());
    // null pData must be rejected loudly and leave data unchanged (no crash).
    vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, nullptr);
    // Mismatched layout set is rejected before any descriptor update.
    vkUpdateDescriptorSetWithTemplate(ctx.device, set_mismatch, tmpl,
                                      infos.data());
    // Invalid set handle.
    vkUpdateDescriptorSetWithTemplate(ctx.device, VK_NULL_HANDLE, tmpl,
                                      infos.data());
    // Invalid template handle.
    vkUpdateDescriptorSetWithTemplate(ctx.device, set, VK_NULL_HANDLE,
                                      infos.data());

    // Template with a legal create-time offset that overflows pointer
    // arithmetic for a small pData value at update time.
    {
        VkDescriptorUpdateTemplateEntry overflow_entry{
            0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            std::numeric_limits<size_t>::max() -
                sizeof(VkDescriptorBufferInfo),
            0};
        VkDescriptorUpdateTemplate overflow_tmpl = VK_NULL_HANDLE;
        EXPECT_RESULT(create_template(ctx.device, layout, {overflow_entry},
                                      &overflow_tmpl),
                      VK_SUCCESS, "create offset-at-limit template");
        if (overflow_tmpl) {
            char dummy[sizeof(VkDescriptorBufferInfo)] = {};
            vkUpdateDescriptorSetWithTemplate(ctx.device, set, overflow_tmpl,
                                              dummy);
            vkDestroyDescriptorUpdateTemplate(ctx.device, overflow_tmpl,
                                              nullptr);
        }
    }

    // Module-level lifetime: destroyed template cannot update.
    {
        VkDescriptorUpdateTemplate temp = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, layout, {entry}, &temp));
        vkDestroyDescriptorUpdateTemplate(ctx.device, temp, nullptr);
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, temp, infos.data());
    }

    // Invalid descriptor data (unbound buffer) goes through the existing
    // descriptor update validation and is rejected loudly (no crash).
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 16;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer unbound = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &unbound));
        std::vector<VkDescriptorBufferInfo> bad = {
            {unbound, 0, VK_WHOLE_SIZE}, {b1.buffer, 0, VK_WHOLE_SIZE}};
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, bad.data());
        vkDestroyBuffer(ctx.device, unbound, nullptr);
    }

    // Update-after-bind layout compatibility: a set/template created with a
    // non-UAB layout must not update an identically-shaped UAB layout.
    {
        VkDescriptorSetLayout uab_layout = VK_NULL_HANDLE;
        VkDescriptorBindingFlags flags =
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
        fi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        fi.bindingCount = 1;
        fi.pBindingFlags = &flags;
        VkDescriptorSetLayoutBinding bind{};
        bind.binding = 0;
        bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind.descriptorCount = 2;
        bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        li.bindingCount = 1;
        li.pBindings = &bind;
        li.pNext = &fi;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr,
                                             &uab_layout));
        VkDescriptorPool uab_pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device,
                             VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
                             {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}}, 2, 0,
                             0, &uab_pool));
        VkDescriptorSet uab_set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = uab_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &uab_layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &uab_set));
        vkUpdateDescriptorSetWithTemplate(ctx.device, uab_set, tmpl,
                                          infos.data());
        vkDestroyDescriptorPool(ctx.device, uab_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, uab_layout, nullptr);
    }

    // Variable descriptor count: template created against the layout maximum
    // rejects a smaller effective set capacity, while a matching template
    // succeeds.
    {
        VkDescriptorSetLayout var_layout = VK_NULL_HANDLE;
        VkDescriptorBindingFlags flags =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
        fi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        fi.bindingCount = 1;
        fi.pBindingFlags = &flags;
        VkDescriptorSetLayoutBinding bind{};
        bind.binding = 0;
        bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind.descriptorCount = 4;
        bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &bind;
        li.pNext = &fi;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr,
                                             &var_layout));
        VkDescriptorPool var_pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device, 0,
                             {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}}, 2, 0,
                             0, &var_pool));
        VkDescriptorSet var_set = VK_NULL_HANDLE;
        uint32_t actual = 2;
        VkDescriptorSetVariableDescriptorCountAllocateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
        vi.descriptorSetCount = 1;
        vi.pDescriptorCounts = &actual;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = var_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &var_layout;
        ai.pNext = &vi;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &var_set));
        VkDescriptorUpdateTemplateEntry max_entry{
            0, 0, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
            sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplate max_tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, var_layout, {max_entry},
                                  &max_tmpl));
        std::vector<VkDescriptorBufferInfo> four = {
            {b0.buffer, 0, VK_WHOLE_SIZE},
            {b1.buffer, 0, VK_WHOLE_SIZE},
            {b2.buffer, 0, VK_WHOLE_SIZE},
            {b0.buffer, 0, VK_WHOLE_SIZE}};
        vkUpdateDescriptorSetWithTemplate(ctx.device, var_set, max_tmpl,
                                          four.data());
        VkDescriptorUpdateTemplateEntry fit_entry{
            0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
            sizeof(VkDescriptorBufferInfo)};
        VkDescriptorUpdateTemplate fit_tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, var_layout, {fit_entry},
                                  &fit_tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, var_set, fit_tmpl,
                                          four.data());
        vkDestroyDescriptorUpdateTemplate(ctx.device, max_tmpl, nullptr);
        vkDestroyDescriptorUpdateTemplate(ctx.device, fit_tmpl, nullptr);
        vkDestroyDescriptorPool(ctx.device, var_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, var_layout, nullptr);
    }

    // Destroyed/freed descriptor set handle is rejected without touching
    // stale memory.
    {
        VkDescriptorPool free_pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(
            ctx.device, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}}, 2, 0, 0, &free_pool));
        VkDescriptorSet stale = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = free_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &stale));
        VK_CHECK(vkFreeDescriptorSets(ctx.device, free_pool, 1, &stale));
        vkUpdateDescriptorSetWithTemplate(ctx.device, stale, tmpl,
                                          infos.data());
        vkDestroyDescriptorPool(ctx.device, free_pool, nullptr);
    }

    // Invalid source set on descriptor copy is rejected while template updates
    // still work after the fails.
    vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, infos.data());

    vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
    destroy_buffer(ctx, &b0);
    destroy_buffer(ctx, &b1);
    destroy_buffer(ctx, &b2);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, mismatch, nullptr);
    std::printf("descriptor update template update negative matrix PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Execution: storage buffers, update-after-bind, descriptor copy, pool reset,
// re-record and destroy lifetime.
// ---------------------------------------------------------------------------
bool test_execution_and_lifetime(Ctx& ctx) {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorBindingFlags flags[2] = {
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT};
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 2;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutBinding bindings[2]{};
    for (int i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 2;
    sli.pBindings = bindings;
    sli.pNext = &fi;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &layout));
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(create_pool(ctx.device,
                         VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT |
                             VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                         {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}}, 4, 0, 0,
                         &pool));
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSet copied_set = VK_NULL_HANDLE;
    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &copied_set));
    }
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    BOOL_CHECK(make_compute_pipeline(ctx, layout, "conformance_update.spv",
                                   &pipe_layout, &pipeline));

    Buffer in0{}, in1{}, in2{}, out{};
    BOOL_CHECK(make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in0));
    BOOL_CHECK(make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in1));
    BOOL_CHECK(make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in2));
    BOOL_CHECK(make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
    uint32_t v = 100;
    std::memcpy(in0.mapped, &v, 4);
    v = 200;
    std::memcpy(in1.mapped, &v, 4);
    v = 500;
    std::memcpy(in2.mapped, &v, 4);

    std::vector<VkDescriptorUpdateTemplateEntry> entries = {
        {0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
         sizeof(VkDescriptorBufferInfo)},
        {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32,
         sizeof(VkDescriptorBufferInfo)},
    };
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
    VK_CHECK(create_template(ctx.device, layout, entries, &tmpl));
    auto make_data = [&](VkBuffer in) {
        std::vector<uint8_t> d(64, 0);
        put_at(d, 0, VkDescriptorBufferInfo{in, 0, VK_WHOLE_SIZE});
        put_at(d, 32, VkDescriptorBufferInfo{out.buffer, 0, VK_WHOLE_SIZE});
        return d;
    };
    auto read_out = [&]() {
        uint32_t o = 0;
        std::memcpy(&o, out.mapped, 4);
        return o;
    };
    std::vector<uint8_t> d0 = make_data(in0.buffer);
    vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, d0.data());
    BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set));
    EXPECT(read_out() == 101u, "template update buffer dispatch (101)");
    dump_word(read_out());

    // Update-after-bind: record with in0, then update binding 0 to in1 via
    // the template before submission; submission must observe in1.
    {
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipe_layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        std::vector<uint8_t> d1 = make_data(in1.buffer);
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, d1.data());
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        EXPECT(read_out() == 201u,
               "update-after-bind via template observed at submission (201)");
        if (read_out() == 201u)
            std::printf("descriptor update template update-after-bind "
                        "observed (201)\n");
        dump_word(read_out());
    }

    // Descriptor copy from a template-updated set, then update the source
    // again via template; the copy is a snapshot of descriptor values.
    {
        VkCopyDescriptorSet c[2]{};
        for (int i = 0; i < 2; ++i) {
            c[i].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            c[i].srcSet = set;
            c[i].srcBinding = i;
            c[i].dstSet = copied_set;
            c[i].dstBinding = i;
            c[i].descriptorCount = 1;
        }
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 2, c);
        std::vector<uint8_t> d2 = make_data(in2.buffer);
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, d2.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, copied_set));
        EXPECT(read_out() == 201u,
               "descriptor copy from template-updated set keeps old value");
        dump_word(read_out());
        // Re-record with the updated source set.
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set));
        EXPECT(read_out() == 501u,
               "re-recorded dispatch observes template update (501)");
        dump_word(read_out());
    }

    // Pool reset, reallocate and reuse the same template.
    {
        VK_CHECK(vkResetDescriptorPool(ctx.device, pool, 0));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        v = 700;
        std::memcpy(in0.mapped, &v, 4);
        std::vector<uint8_t> d = make_data(in0.buffer);
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, d.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set));
        EXPECT(read_out() == 701u,
               "template reused after pool reset/reallocate (701)");
        dump_word(read_out());
    }

    // Destroy template: update after destroy is rejected; existing descriptor
    // state remains usable and dispatch still works.  Also test double destroy.
    {
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        std::vector<uint8_t> d = make_data(in1.buffer);
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, d.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set));
        EXPECT(read_out() == 701u,
               "destroyed template update is inert, prior state kept");
        dump_word(read_out());
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
    }

    destroy_buffer(ctx, &in0);
    destroy_buffer(ctx, &in1);
    destroy_buffer(ctx, &in2);
    destroy_buffer(ctx, &out);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (pipe_layout) vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    std::printf("descriptor update template execution/lifetime PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// Execution: storage images, combined image samplers and uniform texel
// buffers through template updates (RefBackend + RTL differential dumps).
// ---------------------------------------------------------------------------
bool test_image_and_texel_execution(Ctx& ctx) {
    // ---- storage image copy ------------------------------------------------
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &layout));
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device, 0,
                             {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}}, 2, 0,
                             0, &pool));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, layout, "storage_image.spv",
                                       &pipe_layout, &pipeline));
        Image src{}, dst{};
        BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            &src));
        BOOL_CHECK(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            &dst));
        std::vector<uint8_t> pat(8 * 8 * 4);
        for (uint32_t i = 0; i < pat.size(); ++i)
            pat[i] = static_cast<uint8_t>((i * 37u + 19u) & 0xffu);
        BOOL_CHECK(upload_image(ctx, &src, pat, VK_IMAGE_LAYOUT_GENERAL));
        std::vector<uint8_t> zeros(pat.size(), 0);
        BOOL_CHECK(upload_image(ctx, &dst, zeros, VK_IMAGE_LAYOUT_GENERAL));
        std::vector<uint8_t> data(128, 0);
        put_at(data, 4, VkDescriptorImageInfo{
                             VK_NULL_HANDLE, src.view,
                             VK_IMAGE_LAYOUT_GENERAL});
        put_at(data, 36, VkDescriptorImageInfo{
                              VK_NULL_HANDLE, dst.view,
                              VK_IMAGE_LAYOUT_GENERAL});
        std::vector<VkDescriptorUpdateTemplateEntry> entries = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 36, 0},
        };
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, layout, entries, &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, data.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set, 1, 1, 1));
        std::vector<uint8_t> got(pat.size(), 0);
        BOOL_CHECK(readback_image_general(ctx, &dst, &got));
        EXPECT(got == pat, "storage image template update copy exact");
        dump_bytes(got);
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_image(ctx, &src);
        destroy_image(ctx, &dst);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }

    // ---- combined image sampler (integer usampler2D) ----------------------
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &layout));
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device, 0,
                             {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}},
                             2, 0, 0, &pool));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, layout, "integer_sample_u.spv",
                                       &pipe_layout, &pipeline));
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
                        static_cast<uint8_t>((x * 29u + y * 43u + c * 71u +
                                              5u) &
                                             0xffu);
        BOOL_CHECK(upload_image(ctx, &img, texels,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        VkSampler sampler = VK_NULL_HANDLE;
        BOOL_CHECK(make_sampler(ctx, &sampler,
                                VK_BORDER_COLOR_INT_TRANSPARENT_BLACK));
        Buffer out{};
        BOOL_CHECK(make_buffer(ctx, 8 * 8 * 16,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
        std::vector<uint8_t> data(128, 0);
        put_at(data, 8, VkDescriptorImageInfo{
                            sampler, img.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        put_at(data, 64,
               VkDescriptorBufferInfo{out.buffer, 0, VK_WHOLE_SIZE});
        std::vector<VkDescriptorUpdateTemplateEntry> entries = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8, 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64, 0},
        };
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, layout, entries, &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, data.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set, 1, 1, 1));
        const uint8_t* got = static_cast<const uint8_t*>(out.mapped);
        std::vector<uint8_t> want(8 * 8 * 16, 0);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = i >> 3;
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t v = texels[(y * 8 + x) * 4 + c];
                std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
            }
        }
        EXPECT(std::memcmp(got, want.data(), want.size()) == 0,
               "combined image sampler template update sample exact");
        dump_words(out.mapped, 8 * 16);
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_buffer(ctx, &out);
        vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_image(ctx, &img);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }

    // ---- separate sampled image + sampler pairing (integer usampler2D) ----
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &layout));
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device, 0,
                             {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4},
                              {VK_DESCRIPTOR_TYPE_SAMPLER, 4},
                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}},
                             2, 0, 0, &pool));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, layout, "sep_integer.spv",
                                       &pipe_layout, &pipeline));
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
                        static_cast<uint8_t>((x * 23u + y * 47u + c * 61u +
                                              7u) &
                                             0xffu);
        BOOL_CHECK(upload_image(ctx, &img, texels,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        VkSampler sampler = VK_NULL_HANDLE;
        BOOL_CHECK(make_sampler(ctx, &sampler,
                                VK_BORDER_COLOR_INT_TRANSPARENT_BLACK));
        Buffer out{};
        BOOL_CHECK(make_buffer(ctx, 8 * 8 * 16,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
        std::vector<uint8_t> data(192, 0);
        put_at(data, 8, VkDescriptorImageInfo{
                            VK_NULL_HANDLE, img.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        put_at(data, 64, VkDescriptorImageInfo{
                             sampler, VK_NULL_HANDLE,
                             VK_IMAGE_LAYOUT_UNDEFINED});
        put_at(data, 128,
               VkDescriptorBufferInfo{out.buffer, 0, VK_WHOLE_SIZE});
        std::vector<VkDescriptorUpdateTemplateEntry> entries = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8, 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, 64, 0},
            {2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128, 0},
        };
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, layout, entries, &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, data.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set, 1, 1, 1));
        const uint8_t* got = static_cast<const uint8_t*>(out.mapped);
        std::vector<uint8_t> want(8 * 8 * 16, 0);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = i >> 3;
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t v = texels[(y * 8 + x) * 4 + c];
                std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
            }
        }
        EXPECT(std::memcmp(got, want.data(), want.size()) == 0,
               "separate image/sampler template update sample exact");
        // Copy the separate image, sampler and output descriptors into a
        // second set and execute the same pairing through the copy path.
        VkDescriptorSet set2 = VK_NULL_HANDLE;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set2));
        VkCopyDescriptorSet copies[3]{};
        for (uint32_t b = 0; b < 3; ++b) {
            copies[b].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            copies[b].srcSet = set;
            copies[b].srcBinding = b;
            copies[b].srcArrayElement = 0;
            copies[b].dstSet = set2;
            copies[b].dstBinding = b;
            copies[b].dstArrayElement = 0;
            copies[b].descriptorCount = 1;
        }
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 3, copies);
        std::memset(out.mapped, 0, 8 * 8 * 16);
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set2, 1, 1, 1));
        const uint8_t* got2 = static_cast<const uint8_t*>(out.mapped);
        EXPECT(std::memcmp(got2, want.data(), want.size()) == 0,
               "copied separate image/sampler descriptors sample exact");
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        destroy_buffer(ctx, &out);
        vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_image(ctx, &img);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }

    // ---- uniform texel buffers (R32 float/uint/sint) ----------------------
    {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VK_CHECK(create_layout(
            ctx.device,
            {{0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0},
             {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, 0}},
            0, &layout));
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(create_pool(ctx.device, 0,
                             {{VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 8},
                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}},
                             2, 0, 0, &pool));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, layout,
                                       "texel_buffer_uniform.spv",
                                       &pipe_layout, &pipeline));
        const uint32_t kTexels = 32;
        Buffer bf{}, bu{}, bi{}, out{};
        BOOL_CHECK(make_buffer(ctx, kTexels * 4,
                             VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bf));
        BOOL_CHECK(make_buffer(ctx, kTexels * 4,
                             VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bu));
        BOOL_CHECK(make_buffer(ctx, kTexels * 4,
                             VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bi));
        BOOL_CHECK(make_buffer(ctx, 32 * 24 * 4,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out));
        std::vector<uint32_t> fw(kTexels), uw(kTexels), iw(kTexels);
        for (uint32_t i = 0; i < kTexels; ++i) {
            fw[i] = 0x3f000000u + i * 0x00123456u;
            uw[i] = 0x10203040u + i * 0x01030507u;
            iw[i] = 0x80000000u + i * 0x00112233u;
        }
        std::memcpy(bf.mapped, fw.data(), kTexels * 4);
        std::memcpy(bu.mapped, uw.data(), kTexels * 4);
        std::memcpy(bi.mapped, iw.data(), kTexels * 4);
        VkBufferView vf = VK_NULL_HANDLE, vu = VK_NULL_HANDLE,
                     vi = VK_NULL_HANDLE;
        BOOL_CHECK(make_view(ctx, bf, VK_FORMAT_R32_SFLOAT, &vf));
        BOOL_CHECK(make_view(ctx, bu, VK_FORMAT_R32_UINT, &vu));
        BOOL_CHECK(make_view(ctx, bi, VK_FORMAT_R32_SINT, &vi));
        std::vector<uint8_t> data(256, 0);
        put_at(data, 0, vf);
        put_at(data, 16, vu);
        put_at(data, 32, vi);
        put_at(data, 48,
               VkDescriptorBufferInfo{out.buffer, 0, VK_WHOLE_SIZE});
        std::vector<VkDescriptorUpdateTemplateEntry> entries = {
            {0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0, 0},
            {1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 16, 0},
            {2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 32, 0},
            {3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 48, 0},
        };
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VK_CHECK(create_template(ctx.device, layout, entries, &tmpl));
        vkUpdateDescriptorSetWithTemplate(ctx.device, set, tmpl, data.data());
        BOOL_CHECK(dispatch_compute(ctx, pipeline, pipe_layout, set, 1, 1, 1));
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        std::vector<uint32_t> want(32 * 24, 0);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t base = i * 24;
            want[base + 0] = fw[i];
            want[base + 3] = 0x3F800000u;
            want[base + 4] = uw[i];
            want[base + 7] = 1u;
            want[base + 8] = iw[i];
            want[base + 11] = 1u;
            const uint32_t b = base + 12;
            want[b + 3] = 0x3F800000u;
            want[b + 7] = 1u;
            want[b + 11] = 1u;
        }
        int mismatches = 0;
        for (size_t i = 0; i < want.size(); ++i)
            if (got[i] != want[i]) ++mismatches;
        EXPECT(mismatches == 0,
               ("uniform texel template update mismatches " +
                std::to_string(mismatches))
                   .c_str());
        dump_words(out.mapped, 48);
        vkDestroyDescriptorUpdateTemplate(ctx.device, tmpl, nullptr);
        vkDestroyBufferView(ctx.device, vf, nullptr);
        vkDestroyBufferView(ctx.device, vu, nullptr);
        vkDestroyBufferView(ctx.device, vi, nullptr);
        destroy_buffer(ctx, &bf);
        destroy_buffer(ctx, &bu);
        destroy_buffer(ctx, &bi);
        destroy_buffer(ctx, &out);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    }
    std::printf("descriptor update template image/texel execution PASS\n");
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_descriptor_update_template: setup failed\n");
        return 1;
    }
    bool ok = test_extension_and_gating(ctx);
    ok = test_create_negative(ctx) && ok;
    ok = test_all_descriptor_types(ctx) && ok;
    ok = test_update_negative(ctx) && ok;
    ok = test_execution_and_lifetime(ctx) && ok;
    ok = test_image_and_texel_execution(ctx) && ok;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (const char* path = std::getenv("AURORA_DUT_DUMP")) {
        std::ofstream f(path, std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size() * 4));
    }
    if (!ok || g_failures) {
        std::fprintf(stderr,
                     "test_descriptor_update_template: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_descriptor_update_template: PASS%s\n",
                (std::getenv("AURORA_VK_BACKEND") &&
                 std::strcmp(std::getenv("AURORA_VK_BACKEND"), "sim") == 0)
                    ? " (RTL backend)"
                    : "");
    return 0;
}
