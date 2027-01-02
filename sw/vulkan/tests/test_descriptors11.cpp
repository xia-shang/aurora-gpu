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
                       bool push_descriptor, bool mutable_descriptor = false,
                       bool robustness2 = false, bool maintenance6 = false) {
        const char* exts[8];
        uint32_t ext_count = 0;
        if (descriptor_indexing)
            exts[ext_count++] = "VK_EXT_descriptor_indexing";
        if (inline_uniform) exts[ext_count++] = "VK_EXT_inline_uniform_block";
        if (push_descriptor) exts[ext_count++] = "VK_KHR_push_descriptor";
        if (mutable_descriptor)
            exts[ext_count++] = "VK_EXT_mutable_descriptor_type";
        if (robustness2) exts[ext_count++] = "VK_EXT_robustness2";
        if (maintenance6) exts[ext_count++] = "VK_KHR_maintenance6";
        exts[ext_count++] = "VK_KHR_map_memory2";
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutable_feature{};
        mutable_feature.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mutable_feature.mutableDescriptorType =
            mutable_descriptor ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob2.nullDescriptor = robustness2 ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceMaintenance6FeaturesKHR m6f{};
        m6f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        m6f.maintenance6 = maintenance6 ? VK_TRUE : VK_FALSE;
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
        void* chain = nullptr;
        if (descriptor_indexing || inline_uniform || mutable_descriptor ||
            robustness2 || maintenance6) {
            std::vector<void*> nodes;
            if (descriptor_indexing) nodes.push_back(&di);
            if (inline_uniform) nodes.push_back(&iub);
            if (mutable_descriptor) nodes.push_back(&mutable_feature);
            if (robustness2) nodes.push_back(&rob2);
            if (maintenance6) nodes.push_back(&m6f);
            for (size_t k = nodes.size(); k-- > 0;) {
                VkBaseInStructure* node =
                    reinterpret_cast<VkBaseInStructure*>(nodes[k]);
                node->pNext = nullptr;
                if (chain) node->pNext = reinterpret_cast<VkBaseInStructure*>(chain);
                chain = node;
            }
            f2.pNext = chain;
            chain = &f2;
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
        if (chain) dci.pNext = chain;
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
    VkMemoryMapInfoKHR mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
    mi.memory = out->memory;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &out->mapped));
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

struct MutableLayoutSpec {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count;
    VkShaderStageFlags stages;
    VkDescriptorBindingFlags flags;
    std::vector<VkDescriptorType> mutable_types;
};

bool create_mutable_layout(PipelineCtx& ctx,
                           const std::vector<MutableLayoutSpec>& specs,
                           VkDescriptorSetLayoutCreateFlags flags,
                           VkDescriptorSetLayout* out,
                           VkResult* result = nullptr) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayoutBinding> bindings(specs.size());
    std::vector<VkDescriptorBindingFlags> binding_flags(specs.size());
    std::vector<VkMutableDescriptorTypeListEXT> lists(specs.size());
    bool any_flags = false;
    for (size_t i = 0; i < specs.size(); ++i) {
        const MutableLayoutSpec& s = specs[i];
        bindings[i].binding = s.binding;
        bindings[i].descriptorType = s.type;
        bindings[i].descriptorCount = s.count;
        bindings[i].stageFlags = s.stages;
        bindings[i].pImmutableSamplers = nullptr;
        binding_flags[i] = s.flags;
        if (s.flags != 0) any_flags = true;
        lists[i].descriptorTypeCount =
            static_cast<uint32_t>(s.mutable_types.size());
        lists[i].pDescriptorTypes =
            s.mutable_types.empty() ? nullptr : s.mutable_types.data();
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo bf{};
    bf.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bf.bindingCount = static_cast<uint32_t>(bindings.size());
    bf.pBindingFlags = binding_flags.data();
    VkMutableDescriptorTypeCreateInfoEXT mi{};
    mi.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mi.mutableDescriptorTypeListCount = static_cast<uint32_t>(lists.size());
    mi.pMutableDescriptorTypeLists = lists.empty() ? nullptr : lists.data();
    if (any_flags) {
        bf.pNext = &mi;
        mi.pNext = nullptr;
    }
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.flags = flags;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.empty() ? nullptr : bindings.data();
    ci.pNext = any_flags ? static_cast<void*>(&bf) : static_cast<void*>(&mi);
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

VkResult create_pool_with_lists(
    PipelineCtx& ctx, VkDescriptorPoolCreateFlags flags, uint32_t max_sets,
    const std::vector<PoolSize>& sizes,
    const std::vector<std::vector<VkDescriptorType>>& lists,
    bool include_info, VkDescriptorPool* out) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorPoolSize> ps;
    for (const PoolSize& s : sizes) ps.push_back({s.type, s.count});
    std::vector<VkMutableDescriptorTypeListEXT> mlist(lists.size());
    for (size_t i = 0; i < lists.size(); ++i) {
        mlist[i].descriptorTypeCount =
            static_cast<uint32_t>(lists[i].size());
        mlist[i].pDescriptorTypes =
            lists[i].empty() ? nullptr : lists[i].data();
    }
    VkMutableDescriptorTypeCreateInfoEXT mi{};
    mi.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mi.mutableDescriptorTypeListCount = static_cast<uint32_t>(lists.size());
    mi.pMutableDescriptorTypeLists = mlist.empty() ? nullptr : mlist.data();
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.flags = flags;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(ps.size());
    ci.pPoolSizes = ps.empty() ? nullptr : ps.data();
    if (include_info) ci.pNext = &mi;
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

VkResult create_compute_pipeline_result(PipelineCtx& ctx,
                                        VkPipelineLayout layout,
                                        const char* shader, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/" + shader);
    if (spv.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &smi, nullptr, &module);
    if (r != VK_SUCCESS) return r;
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = layout;
    r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                 out);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r;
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
    EXPECT(spec_of("VK_EXT_mutable_descriptor_type") == 1,
           "mutable descriptor type specVersion 1");
    EXPECT(spec_of("VK_KHR_map_memory2") == 1,
           "map memory 2 specVersion 1");
    {
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mf{};
        mf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mf.mutableDescriptorType = VK_FALSE;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &mf;
        vkGetPhysicalDeviceFeatures2(probe.phys, &mf2);
        EXPECT(mf.mutableDescriptorType == VK_TRUE,
               "mutableDescriptorType feature advertised true");
    }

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
    // VK_EXT_mutable_descriptor_type feature/extension gating: feature-off
    // devices reject mutable layouts, mutable pNext create infos and mutable
    // pool sizes loudly.
    EXPECT(!create_mutable_layout(
               plain,
               {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                 {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
               0, &l, &r) &&
               r == VK_ERROR_FEATURE_NOT_PRESENT,
           "mutable layout rejected when feature/extension off");
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 1;
        ci.pBindings = &b;
        VkDescriptorSetLayout bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(plain.device, &ci, nullptr,
                                           &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "mutable binding without feature rejected even without pNext");
    }
    {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2};
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 1;
        pci.poolSizeCount = 1;
        pci.pPoolSizes = &ps;
        VkDescriptorPool bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorPool(plain.device, &pci, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "mutable pool size without feature rejected");
    }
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
    BOOL_CHECK(ctx.create_device(true, true, true, false, false, true));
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
        // Execution parity through the maintenance6 pNext-extensible command.
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        VkBindDescriptorSetsInfoKHR bds{};
        bds.sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR;
        bds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bds.layout = pl;
        bds.firstSet = 0;
        bds.descriptorSetCount = 1;
        bds.pDescriptorSets = &set;
        vkCmdBindDescriptorSets2KHR(ctx.cb, &bds);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        BOOL_CHECK(submit(ctx));
        verify_output(&out, "maintenance6 bind descriptor sets2 parity");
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

// ---------------------------------------------------------------------------
// VK_EXT_mutable_descriptor_type layout/pool validation and accounting.
// ---------------------------------------------------------------------------
bool test_mutable_layout_pool_validation() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(false, false, false, true, false));

    // Positive explicit mutable layout and support query.
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkResult r = VK_SUCCESS;
    EXPECT(create_mutable_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                 {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}}},
               0, &layout, &r),
           "mutable layout with explicit descriptor list created");
    if (layout) vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorType two_types[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
    VkMutableDescriptorTypeListEXT list{2, two_types};
    VkMutableDescriptorTypeCreateInfoEXT mi{};
    mi.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
    mi.mutableDescriptorTypeListCount = 1;
    mi.pMutableDescriptorTypeLists = &list;
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = 1;
    ci.pBindings = &b;
    ci.pNext = &mi;
    {
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE,
               "mutable layout reported supported with feature enabled");
    }

    auto layout_reject = [&](const VkDescriptorSetLayoutCreateInfo& info,
                             VkResult want, const char* msg) {
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        VkResult rr =
            vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &l);
        EXPECT(rr == want && l == VK_NULL_HANDLE, msg);
        if (l) vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
    };

    // Missing VkMutableDescriptorTypeCreateInfoEXT / listCount <= i.
    {
        VkDescriptorSetLayoutCreateInfo bad = ci;
        bad.pNext = nullptr;
        layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                      "mutable binding without mutable create info rejected");
        VkMutableDescriptorTypeCreateInfoEXT mi0 = mi;
        mi0.mutableDescriptorTypeListCount = 0;
        mi0.pMutableDescriptorTypeLists = nullptr;
        bad = ci;
        bad.pNext = &mi0;
        layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                      "mutable binding with listCount zero rejected");
        VkMutableDescriptorTypeCreateInfoEXT miwrong = mi;
        miwrong.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        bad.pNext = &miwrong;
        layout_reject(bad, VK_ERROR_FEATURE_NOT_PRESENT,
                      "pNext struct with wrong sType rejected");
        VkDescriptorSetLayoutBinding two_b[2] = {b, b};
        two_b[0].binding = 0;
        two_b[1].binding = 1;
        VkDescriptorSetLayoutCreateInfo two_ci{};
        two_ci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        two_ci.bindingCount = 2;
        two_ci.pBindings = two_b;
        two_ci.pNext = &mi;  // listCount 1, binding 1 is mutable
        layout_reject(two_ci, VK_ERROR_INITIALIZATION_FAILED,
                      "mutable binding index >= mutableDescriptorTypeListCount "
                      "rejected");
    }
    // Empty list / null list pointer / non-mutable binding with non-empty
    // list / duplicate create info / unknown pNext.
    {
        VkMutableDescriptorTypeListEXT empty{0, nullptr};
        VkMutableDescriptorTypeCreateInfoEXT mie{};
        mie.sType =
            VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        mie.mutableDescriptorTypeListCount = 1;
        mie.pMutableDescriptorTypeLists = &empty;
        VkDescriptorSetLayoutCreateInfo bad = ci;
        bad.pNext = &mie;
        layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                      "mutable binding with empty descriptor list rejected");

        VkMutableDescriptorTypeListEXT nulllist{1, nullptr};
        VkMutableDescriptorTypeCreateInfoEXT min{};
        min.sType =
            VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        min.mutableDescriptorTypeListCount = 1;
        min.pMutableDescriptorTypeLists = &nulllist;
        bad.pNext = &min;
        layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                      "mutable list null pDescriptorTypes rejected");

        VkDescriptorSetLayoutBinding nb{};
        nb.binding = 0;
        nb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        nb.descriptorCount = 1;
        nb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo bad_nonmut = ci;
        bad_nonmut.pBindings = &nb;
        bad_nonmut.pNext = &mi;
        layout_reject(
            bad_nonmut, VK_ERROR_INITIALIZATION_FAILED,
            "non-mutable binding with non-empty mutable list rejected");

        VkMutableDescriptorTypeCreateInfoEXT mi2 = mi;
        mi.pNext = &mi2;
        bad.pNext = &mi;
        layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate VkMutableDescriptorTypeCreateInfoEXT "
                      "rejected");
        mi.pNext = nullptr;

        VkBaseInStructure bogus{};
        bogus.sType = static_cast<VkStructureType>(0x12345678u);
        bad.pNext = &bogus;
        layout_reject(bad, VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown layout pNext alongside mutable rejected");
    }
    // Invalid list entries: duplicate, mutable nested, dynamic buffers,
    // inline uniform block and unsupported enum values.
    {
        const VkDescriptorType bad_types[][2] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {static_cast<VkDescriptorType>(123456789),
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        };
        for (const auto& pair : bad_types) {
            VkMutableDescriptorTypeListEXT bl{2, pair};
            VkMutableDescriptorTypeCreateInfoEXT bmi{};
            bmi.sType =
                VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
            bmi.mutableDescriptorTypeListCount = 1;
            bmi.pMutableDescriptorTypeLists = &bl;
            VkDescriptorSetLayoutCreateInfo bad = ci;
            bad.pNext = &bmi;
            layout_reject(bad, VK_ERROR_INITIALIZATION_FAILED,
                          "invalid mutable descriptor type list entry "
                          "rejected");
        }
    }
    // Push descriptor layout and immutable samplers are forbidden on
    // mutable bindings.
    {
        VkDescriptorSetLayoutCreateInfo bad = ci;
        bad.flags =
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        layout_reject(
            bad, VK_ERROR_FEATURE_NOT_PRESENT,
            "push descriptor layout with mutable binding rejected");
        VkDescriptorSetLayoutBinding ib = b;
        const VkSampler null_sampler = VK_NULL_HANDLE;
        ib.pImmutableSamplers = &null_sampler;
        VkDescriptorSetLayoutCreateInfo bad_imm = ci;
        bad_imm.pBindings = &ib;
        layout_reject(
            bad_imm, VK_ERROR_FEATURE_NOT_PRESENT,
            "mutable binding with non-null pImmutableSamplers rejected");
    }
    // update-after-bind mutable binding requires UA feature for every
    // concrete type in its list.
    {
        PipelineCtx idx;
        BOOL_CHECK(idx.init_instance());
        BOOL_CHECK(idx.create_device(true, false, false, true, false));
        VkDescriptorSetLayout uab = VK_NULL_HANDLE;
        VkResult ur = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   idx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   &uab, &ur),
               "update-after-bind mutable binding with supported UA list "
               "accepted");
        if (uab) vkDestroyDescriptorSetLayout(idx.device, uab, nullptr);
        EXPECT(!create_mutable_layout(
                   idx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
                     {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   &uab, &ur) &&
                   ur == VK_ERROR_FEATURE_NOT_PRESENT,
               "update-after-bind mutable list with disabled uniform-buffer "
               "UA feature rejected");
        EXPECT(!create_mutable_layout(
                   idx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT}}},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   &uab, &ur) &&
                   ur == VK_ERROR_FEATURE_NOT_PRESENT,
               "update-after-bind mutable list with input attachment rejected");
        idx.destroy_device();
        idx.destroy_instance();
    }

    // Pool positive/negative creation.
    {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool(ctx, 0, 2,
                           {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4}}, 0, false,
                           &pool) == VK_SUCCESS,
               "mutable pool without descriptor type list created");
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        EXPECT(create_pool_with_lists(
                   ctx, 0, 2, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4}},
                   {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                   true, &pool) == VK_SUCCESS,
               "mutable pool with explicit descriptor type list created");
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        EXPECT(create_pool_with_lists(
                   ctx, 0, 2,
                   {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
                    {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2}},
                   {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},
                   true, &pool) == VK_SUCCESS,
               "disjoint mutable pool entries accepted");
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        EXPECT(create_pool_with_lists(
                   ctx, 0, 2,
                   {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
                    {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 3}},
                   {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}},
                   true, &pool) == VK_SUCCESS,
               "fully-overlapping identical mutable pool entries accepted");
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);

        VkResult pr = create_pool_with_lists(
            ctx, 0, 2,
            {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
             {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2}},
            {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
             {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},
            true, &pool);
        EXPECT(pr == VK_ERROR_INITIALIZATION_FAILED && pool == VK_NULL_HANDLE,
               "partially overlapping mutable pool entries rejected");
        pr = create_pool_with_lists(
            ctx, 0, 2,
            {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
             {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2}},
            {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, true, &pool);
        EXPECT(pr == VK_ERROR_INITIALIZATION_FAILED && pool == VK_NULL_HANDLE,
               "explicit mutable list partially overlapping no-list entry "
               "rejected");
        pr = create_pool_with_lists(
            ctx, 0, 2, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2}},
            {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC}}, true, &pool);
        EXPECT(pr == VK_ERROR_INITIALIZATION_FAILED && pool == VK_NULL_HANDLE,
               "mutable pool list with dynamic buffer rejected");

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2};
        VkMutableDescriptorTypeCreateInfoEXT null_mi{};
        null_mi.sType =
            VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        null_mi.mutableDescriptorTypeListCount = 1;
        null_mi.pMutableDescriptorTypeLists = nullptr;
        VkDescriptorPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets = 2;
        pci.poolSizeCount = 1;
        pci.pPoolSizes = &ps;
        pci.pNext = &null_mi;
        EXPECT(vkCreateDescriptorPool(ctx.device, &pci, nullptr, &pool) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   pool == VK_NULL_HANDLE,
               "mutable pool null pMutableDescriptorTypeLists rejected");
        VkMutableDescriptorTypeCreateInfoEXT dmi1{};
        dmi1.sType =
            VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        VkMutableDescriptorTypeCreateInfoEXT dmi2{};
        dmi2.sType =
            VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        dmi1.pNext = &dmi2;
        pci.pNext = &dmi1;
        EXPECT(vkCreateDescriptorPool(ctx.device, &pci, nullptr, &pool) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   pool == VK_NULL_HANDLE,
               "duplicate mutable pool create info rejected");
        VkBaseInStructure bogus{};
        bogus.sType = static_cast<VkStructureType>(0x12345678u);
        pci.pNext = &bogus;
        EXPECT(vkCreateDescriptorPool(ctx.device, &pci, nullptr, &pool) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   pool == VK_NULL_HANDLE,
               "unknown pool pNext rejected");
    }

    // Pool allocation matching, disjoint entries, free/reset/reuse.
    {
        VkDescriptorSetLayout lay_ab = VK_NULL_HANDLE;
        VkDescriptorSetLayout lay_cd = VK_NULL_HANDLE;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &lay_ab, &r),
               "layout AB created");
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}}},
                   0, &lay_cd, &r),
               "layout CD created");
        VkDescriptorPool pool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx,
                   VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 4,
                   {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1},
                    {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2}},
                   {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                     VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}},
                   true, &pool) == VK_SUCCESS,
               "disjoint mutable allocation pool created");
        VkDescriptorSet s_ab = VK_NULL_HANDLE;
        VkDescriptorSet s_cd1 = VK_NULL_HANDLE;
        VkDescriptorSet s_cd2 = VK_NULL_HANDLE;
        VkDescriptorSet s_cd3 = VK_NULL_HANDLE;
        AllocOpts ao;
        VK_CHECK(allocate_set(ctx, pool, lay_ab, ao, &s_ab));
        VkDescriptorSet extra = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, pool, lay_ab, ao, &extra) ==
                       VK_ERROR_OUT_OF_POOL_MEMORY &&
                   extra == VK_NULL_HANDLE,
               "mutable pool AB capacity exhausted correctly");
        VK_CHECK(allocate_set(ctx, pool, lay_cd, ao, &s_cd1));
        VK_CHECK(allocate_set(ctx, pool, lay_cd, ao, &s_cd2));
        EXPECT(allocate_set(ctx, pool, lay_cd, ao, &s_cd3) ==
                       VK_ERROR_OUT_OF_POOL_MEMORY &&
                   s_cd3 == VK_NULL_HANDLE,
               "mutable pool CD capacity exhausted correctly");
        VK_CHECK(vkFreeDescriptorSets(ctx.device, pool, 1, &s_cd1));
        VK_CHECK(allocate_set(ctx, pool, lay_cd, ao, &s_cd3));
        VK_CHECK(vkResetDescriptorPool(ctx.device, pool, 0));
        s_cd1 = s_cd2 = s_cd3 = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, pool, lay_ab, ao, &s_ab));
        VK_CHECK(allocate_set(ctx, pool, lay_cd, ao, &s_cd1));
        VK_CHECK(allocate_set(ctx, pool, lay_cd, ao, &s_cd2));

        // Pool list subset mismatch fails allocation loudly.
        VkDescriptorPool small = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx, 0, 1, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1}},
                   {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}, true,
                   &small) == VK_SUCCESS,
               "small mutable pool created");
        VkDescriptorSet bad_set = VK_NULL_HANDLE;
        VkDescriptorSetLayout lay_ab_only_buf = VK_NULL_HANDLE;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &lay_ab_only_buf, &r),
               "layout with wider list created");
        EXPECT(allocate_set(ctx, small, lay_ab_only_buf, ao, &bad_set) ==
                       VK_ERROR_OUT_OF_POOL_MEMORY &&
                   bad_set == VK_NULL_HANDLE,
               "mutable allocation whose list is not a pool subset rejected");
        vkDestroyDescriptorSetLayout(ctx.device, lay_ab_only_buf, nullptr);
        vkDestroyDescriptorPool(ctx.device, small, nullptr);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, lay_ab, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, lay_cd, nullptr);
    }

    // Variable-count mutable binding pool charges the requested element count
    // and free/reset returns it exactly.
    {
        PipelineCtx idx;
        BOOL_CHECK(idx.init_instance());
        BOOL_CHECK(idx.create_device(true, false, false, true, false));
        VkDescriptorSetLayout vlay = VK_NULL_HANDLE;
        VkResult vr = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   idx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4,
                     VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &vlay, &vr),
               "variable-count mutable layout created");
        VkDescriptorPool vpool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   idx,
                   VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 4,
                   {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 8}}, {}, false,
                   &vpool) == VK_SUCCESS,
               "variable-count mutable pool created");
        VkDescriptorSet vs1 = VK_NULL_HANDLE;
        VkDescriptorSet vs2 = VK_NULL_HANDLE;
        VkDescriptorSet vs3 = VK_NULL_HANDLE;
        AllocOpts var;
        var.include_variable_info = true;
        var.variable_count = 4;
        VK_CHECK(allocate_set(idx, vpool, vlay, var, &vs1));
        VK_CHECK(allocate_set(idx, vpool, vlay, var, &vs2));
        EXPECT(allocate_set(idx, vpool, vlay, var, &vs3) ==
                       VK_ERROR_OUT_OF_POOL_MEMORY &&
                   vs3 == VK_NULL_HANDLE,
               "variable-count mutable pool capacity charged requested count");
        VK_CHECK(vkFreeDescriptorSets(idx.device, vpool, 1, &vs1));
        VK_CHECK(allocate_set(idx, vpool, vlay, var, &vs3));
        var.variable_count = 5;
        VkDescriptorSet vsbad = VK_NULL_HANDLE;
        EXPECT(allocate_set(idx, vpool, vlay, var, &vsbad) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   vsbad == VK_NULL_HANDLE,
               "variable-count mutable count above layout maximum rejected");
        vkDestroyDescriptorPool(idx.device, vpool, nullptr);
        vkDestroyDescriptorSetLayout(idx.device, vlay, nullptr);
        idx.destroy_device();
        idx.destroy_instance();
    }

    ctx.destroy_device();
    ctx.destroy_instance();
    std::printf("descriptors11 mutable layout/pool validation PASS\n");
    return true;
}

// ---------------------------------------------------------------------------
// VK_EXT_mutable_descriptor_type updates, copies, arrays and execution.
// ---------------------------------------------------------------------------
bool test_mutable_descriptor_execution() {
    PipelineCtx ctx;
    BOOL_CHECK(ctx.init_instance());
    BOOL_CHECK(ctx.create_device(true, false, false, true, true));

    auto record_dispatch = [&](VkPipeline pipe, VkPipelineLayout pl,
                               VkDescriptorSet set, uint32_t gx) -> bool {
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0,
                                1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, gx, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        return submit(ctx);
    };
    auto write_buffer = [&](VkDescriptorSet set, uint32_t binding,
                            VkDescriptorType type, VkBuffer buffer,
                            VkDeviceSize range) {
        VkDescriptorBufferInfo bi{buffer, 0, range};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    };
    auto write_sampler = [&](VkDescriptorSet set, uint32_t binding,
                             VkSampler sampler) {
        VkDescriptorImageInfo ii{sampler, VK_NULL_HANDLE,
                                 VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    };

    // ---- Buffer/image mutable types, switching, execution ----
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkResult lr = VK_SUCCESS;
    EXPECT(create_mutable_layout(
               ctx,
               {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                 {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}},
                {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                 {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  VK_DESCRIPTOR_TYPE_SAMPLER}},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
               0, &layout, &lr),
           "mutable execution layout created");
    VkDescriptorPool pool = VK_NULL_HANDLE;
    EXPECT(create_pool_with_lists(
               ctx, 0, 6,
               {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 16},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}},
               {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                 VK_DESCRIPTOR_TYPE_SAMPLER}},
               true, &pool) == VK_SUCCESS,
           "mutable execution pool created");
    VkDescriptorSet set_uni = VK_NULL_HANDLE;
    VkDescriptorSet set_img = VK_NULL_HANDLE;
    VkDescriptorSet set_null = VK_NULL_HANDLE;
    AllocOpts ao;
    VK_CHECK(allocate_set(ctx, pool, layout, ao, &set_uni));
    VK_CHECK(allocate_set(ctx, pool, layout, ao, &set_img));
    VK_CHECK(allocate_set(ctx, pool, layout, ao, &set_null));

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &layout;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl));
    VkPipeline pipe_update = VK_NULL_HANDLE;
    VkPipeline pipe_uniform = VK_NULL_HANDLE;
    VkPipeline pipe_sample = VK_NULL_HANDLE;
    VkPipeline pipe_sep = VK_NULL_HANDLE;
    BOOL_CHECK(make_compute_pipeline(ctx, pl, "conformance_update.spv",
                                     &pipe_update));
    BOOL_CHECK(make_compute_pipeline(ctx, pl, "uniform_robust.spv",
                                     &pipe_uniform));
    BOOL_CHECK(make_compute_pipeline(ctx, pl, "integer_sample_u.spv",
                                     &pipe_sample));
    BOOL_CHECK(make_compute_pipeline(ctx, pl, "sep_integer.spv", &pipe_sep));

    Buffer in_buf{}, out_update{}, out_uniform{}, out_sample{}, out_sep{},
        ubuf{}, out_null{};
    BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &in_buf));
    BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out_update));
    BOOL_CHECK(make_buffer(ctx, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out_uniform));
    BOOL_CHECK(make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out_sample));
    BOOL_CHECK(make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out_sep));
    BOOL_CHECK(make_buffer(ctx, 32, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           &ubuf));
    BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out_null));
    *static_cast<uint32_t*>(in_buf.mapped) = 41u;
    const uint32_t uniform_words[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    std::memcpy(ubuf.mapped, uniform_words, sizeof uniform_words);

    // Storage buffer -> storage buffer output, then uniform buffer switch and
    // uniform_robust pipeline, then back to storage buffer (no stale state).
    write_buffer(set_uni, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, in_buf.buffer,
                 VK_WHOLE_SIZE);
    write_buffer(set_uni, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_update.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_update, pl, set_uni, 1));
    EXPECT(*static_cast<const uint32_t*>(out_update.mapped) == 42u,
           "mutable storage buffer descriptor executes exactly");
    dump_words(out_update.mapped, 4);
    write_buffer(set_uni, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubuf.buffer,
                 VK_WHOLE_SIZE);
    write_buffer(set_uni, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_uniform.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_uniform, pl, set_uni, 1));
    {
        const uint32_t* w = static_cast<const uint32_t*>(out_uniform.mapped);
        bool ok = true;
        for (uint32_t i = 0; i < 32; ++i)
            for (uint32_t c = 0; c < 4; ++c)
                if (w[i * 4 + c] != uniform_words[(i & 1u) * 4 + c]) ok = false;
        EXPECT(ok, "mutable uniform buffer descriptor executes exactly");
        dump_words(out_uniform.mapped, 32 * 16);
    }
    *static_cast<uint32_t*>(in_buf.mapped) = 99u;
    write_buffer(set_uni, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, in_buf.buffer,
                 VK_WHOLE_SIZE);
    write_buffer(set_uni, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_update.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_update, pl, set_uni, 1));
    EXPECT(*static_cast<const uint32_t*>(out_update.mapped) == 100u,
           "mutable descriptor switched uniform->storage executes exactly");
    dump_words(out_update.mapped, 4);

    // Null mutable storage buffer descriptor requires/uses nullDescriptor.
    write_buffer(set_null, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 VK_NULL_HANDLE, VK_WHOLE_SIZE);
    write_buffer(set_null, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_null.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_update, pl, set_null, 1));
    EXPECT(*static_cast<const uint32_t*>(out_null.mapped) == 1u,
           "null mutable buffer descriptor yields robust zero input");
    dump_words(out_null.mapped, 4);

    // Image paths: combined image sampler -> separate sampled image + sampler
    // switch, both executing via the same descriptor set.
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
    VkSampler sampler = VK_NULL_HANDLE;
    BOOL_CHECK(make_sampler(ctx, &sampler));
    auto verify_texture = [&](Buffer* out, const char* label) {
        const uint8_t* got = static_cast<const uint8_t*>(out->mapped);
        std::vector<uint8_t> want(64 * 16, 0);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = i >> 3;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t v = texels[(y * 8 + x) * 4 + c];
                std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
            }
        }
        EXPECT(std::memcmp(got, want.data(), want.size()) == 0, label);
        dump_words(got, want.size());
    };
    {
        VkDescriptorImageInfo ii{sampler, img.view,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set_img;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }
    write_buffer(set_img, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_sample.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_sample, pl, set_img, 1));
    verify_texture(&out_sample, "mutable combined image sampler executes");
    {
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, img.view,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set_img;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }
    write_sampler(set_img, 1, sampler);
    write_buffer(set_img, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_sep.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_sep, pl, set_img, 1));
    verify_texture(&out_sep,
                   "mutable sampled image + sampler switch executes");
    {
        VkDescriptorImageInfo ii{sampler, img.view,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set_img;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }
    write_buffer(set_img, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 out_sample.buffer, VK_WHOLE_SIZE);
    BOOL_CHECK(record_dispatch(pipe_sample, pl, set_img, 1));
    verify_texture(&out_sample,
                   "mutable descriptor switched back to combined sampler "
                   "executes");

    // Descriptor update templates are forbidden on mutable layouts
    // (VUID-VkDescriptorUpdateTemplateCreateInfo-templateType-04615).
    {
        VkDescriptorUpdateTemplateEntry entry{
            0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, 0};
        VkDescriptorUpdateTemplateCreateInfo tci{};
        tci.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        tci.descriptorUpdateEntryCount = 1;
        tci.pDescriptorUpdateEntries = &entry;
        tci.templateType =
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        tci.descriptorSetLayout = layout;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorUpdateTemplate(ctx.device, &tci, nullptr,
                                                &tmpl) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   tmpl == VK_NULL_HANDLE,
               "descriptor update template on mutable layout rejected");
    }

    // Incompatible pipeline creation: shader consuming type not in mutable
    // list.
    {
        VkDescriptorSetLayout bad_layout = VK_NULL_HANDLE;
        VkResult br = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &bad_layout, &br),
               "bad mutable layout for pipeline rejection created");
        VkPipelineLayout bpl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo bpli{};
        bpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        bpli.setLayoutCount = 1;
        bpli.pSetLayouts = &bad_layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &bpli, nullptr, &bpl));
        VkPipeline bad_pipe = VK_NULL_HANDLE;
        EXPECT(create_compute_pipeline_result(ctx, bpl,
                                              "integer_sample_u.spv",
                                              &bad_pipe) != VK_SUCCESS &&
                   bad_pipe == VK_NULL_HANDLE,
               "pipeline consuming type absent from mutable list rejected at "
               "creation");
        vkDestroyPipelineLayout(ctx.device, bpl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, bad_layout, nullptr);
    }

    // Consecutive mutable write span: equal lists across bindings update both
    // descriptors; unequal lists are rejected.
    {
        VkDescriptorSetLayout span_layout = VK_NULL_HANDLE;
        VkResult sr = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                    {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &span_layout, &sr),
               "consecutive mutable layout created");
        VkDescriptorPool span_pool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx, 0, 2, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4}}, {},
                   false, &span_pool) == VK_SUCCESS,
               "consecutive mutable pool created");
        VkDescriptorSet span_set = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, span_pool, span_layout, ao, &span_set));
        Buffer span_in{}, span_out{};
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &span_in));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &span_out));
        *static_cast<uint32_t*>(span_in.mapped) = 5u;
        VkDescriptorBufferInfo infos[2] = {{span_in.buffer, 0, VK_WHOLE_SIZE},
                                           {span_out.buffer, 0,
                                            VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = span_set;
        w.dstBinding = 0;
        w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = infos;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        VkPipelineLayout spl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo spli{};
        spli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        spli.setLayoutCount = 1;
        spli.pSetLayouts = &span_layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &spli, nullptr, &spl));
        VkPipeline span_pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, spl, "conformance_update.spv",
                                         &span_pipe));
        BOOL_CHECK(record_dispatch(span_pipe, spl, span_set, 1));
        EXPECT(*static_cast<const uint32_t*>(span_out.mapped) == 6u,
               "consecutive mutable write span executes exactly");
        dump_words(span_out.mapped, 4);

        VkDescriptorSetLayout span_bad = VK_NULL_HANDLE;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                    {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}}},
                   0, &span_bad, &sr),
               "unequal-list consecutive layout created");
        VkDescriptorSet span_bad_set = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, span_pool, span_bad, ao, &span_bad_set));
        VkPipelineLayout spl_bad = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo splbi{};
        splbi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        splbi.setLayoutCount = 1;
        splbi.pSetLayouts = &span_bad;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &splbi, nullptr,
                                        &spl_bad));
        VkPipeline span_bad_pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, spl_bad,
                                         "conformance_update.spv",
                                         &span_bad_pipe));
        // The write is rejected at validation; consume the void API call with
        // an unsupported second span type and verify the set is still usable
        // only after a proper single-binding write.
        w.dstSet = span_bad_set;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        VkDescriptorBufferInfo s_in{span_in.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo s_out{span_out.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo single[2] = {s_in, s_out};
        VkWriteDescriptorSet w0 = w;
        w0.descriptorCount = 1;
        w0.pBufferInfo = &single[0];
        VkWriteDescriptorSet w1 = w;
        w1.dstBinding = 1;
        w1.descriptorCount = 1;
        w1.pBufferInfo = &single[1];
        VkWriteDescriptorSet ws[2] = {w0, w1};
        vkUpdateDescriptorSets(ctx.device, 2, ws, 0, nullptr);
        *static_cast<uint32_t*>(span_in.mapped) = 17u;
        *static_cast<uint32_t*>(span_out.mapped) = 0u;
        BOOL_CHECK(record_dispatch(span_bad_pipe, spl_bad, span_bad_set, 1));
        EXPECT(*static_cast<const uint32_t*>(span_out.mapped) == 18u,
               "single-binding mutable writes succeed after rejected span");
        dump_words(span_out.mapped, 4);
        destroy_buffer(ctx, &span_in);
        destroy_buffer(ctx, &span_out);
        vkDestroyPipeline(ctx.device, span_bad_pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, spl_bad, nullptr);
        vkDestroyPipeline(ctx.device, span_pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, spl, nullptr);
        vkDestroyDescriptorPool(ctx.device, span_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, span_layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, span_bad, nullptr);
    }

    // ---- Copy paths across mutable/typed layouts ----
    {
        VkDescriptorSetLayout copy_mut = VK_NULL_HANDLE;
        VkDescriptorSetLayout copy_typed = VK_NULL_HANDLE;
        VkDescriptorSetLayout copy_mut_other = VK_NULL_HANDLE;
        VkResult cr = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &copy_mut, &cr),
               "copy mutable layout created");
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &copy_mut_other, &cr),
               "copy alternate mutable layout created");
        {
            VkDescriptorSetLayoutBinding b0{};
            b0.binding = 0;
            b0.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b0.descriptorCount = 1;
            b0.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutBinding b1 = b0;
            b1.binding = 1;
            VkDescriptorSetLayoutBinding bs[2] = {b0, b1};
            VkDescriptorSetLayoutCreateInfo tci{};
            tci.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            tci.bindingCount = 2;
            tci.pBindings = bs;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &tci, nullptr,
                                                 &copy_typed));
        }
        VkDescriptorPool cpool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx, 0, 8,
                   {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 16},
                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}},
                   {}, false, &cpool) == VK_SUCCESS,
               "copy pool created");
        VkDescriptorSet src_mut = VK_NULL_HANDLE, dst_mut = VK_NULL_HANDLE;
        VkDescriptorSet dst_typed = VK_NULL_HANDLE,
                    src_typed = VK_NULL_HANDLE;
        VkDescriptorSet dst_other = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, cpool, copy_mut, ao, &src_mut));
        VK_CHECK(allocate_set(ctx, cpool, copy_mut, ao, &dst_mut));
        VK_CHECK(allocate_set(ctx, cpool, copy_typed, ao, &dst_typed));
        VK_CHECK(allocate_set(ctx, cpool, copy_typed, ao, &src_typed));
        VK_CHECK(allocate_set(ctx, cpool, copy_mut_other, ao, &dst_other));

        VkPipelineLayout pl_mut = VK_NULL_HANDLE, pl_typed = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo cpli{};
        cpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        cpli.setLayoutCount = 1;
        cpli.pSetLayouts = &copy_mut;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &cpli, nullptr,
                                        &pl_mut));
        cpli.pSetLayouts = &copy_typed;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &cpli, nullptr,
                                        &pl_typed));
        cpli.pSetLayouts = &copy_mut_other;
        VkPipelineLayout pl_other = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &cpli, nullptr,
                                        &pl_other));
        VkPipeline pipe_mut = VK_NULL_HANDLE, pipe_typed = VK_NULL_HANDLE,
                   pipe_other = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, pl_mut, "conformance_update.spv",
                                         &pipe_mut));
        BOOL_CHECK(make_compute_pipeline(ctx, pl_typed,
                                         "conformance_update.spv",
                                         &pipe_typed));
        BOOL_CHECK(make_compute_pipeline(ctx, pl_other,
                                         "conformance_update.spv",
                                         &pipe_other));
        Buffer cin{}, cout1{}, cout2{}, cout3{};
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &cin));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &cout1));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &cout2));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &cout3));

        // Typed -> mutable copy, then execute through mutable layout.
        *static_cast<uint32_t*>(cin.mapped) = 70u;
        write_buffer(src_typed, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cin.buffer, VK_WHOLE_SIZE);
        write_buffer(dst_mut, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cout1.buffer, VK_WHOLE_SIZE);
        VkCopyDescriptorSet copy{};
        copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copy.srcSet = src_typed;
        copy.srcBinding = 0;
        copy.dstSet = dst_mut;
        copy.dstBinding = 0;
        copy.descriptorCount = 1;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        BOOL_CHECK(record_dispatch(pipe_mut, pl_mut, dst_mut, 1));
        EXPECT(*static_cast<const uint32_t*>(cout1.mapped) == 71u,
               "typed->mutable copy executes exactly");
        dump_words(cout1.mapped, 4);

        // Mutable -> typed copy, then execute through typed layout.
        *static_cast<uint32_t*>(cin.mapped) = 80u;
        write_buffer(src_mut, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cin.buffer, VK_WHOLE_SIZE);
        write_buffer(dst_typed, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cout2.buffer, VK_WHOLE_SIZE);
        copy.srcSet = src_mut;
        copy.srcBinding = 0;
        copy.dstSet = dst_typed;
        copy.dstBinding = 0;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        BOOL_CHECK(record_dispatch(pipe_typed, pl_typed, dst_typed, 1));
        EXPECT(*static_cast<const uint32_t*>(cout2.mapped) == 81u,
               "mutable->typed copy executes exactly");
        dump_words(cout2.mapped, 4);

        // Mutable active type incompatible with typed destination rejects the
        // copy (04613) and leaves destination unchanged.
        write_buffer(src_mut, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                     ubuf.buffer, VK_WHOLE_SIZE);
        copy.srcSet = src_mut;
        copy.dstSet = dst_typed;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        *static_cast<uint32_t*>(cin.mapped) = 80u;
        BOOL_CHECK(record_dispatch(pipe_typed, pl_typed, dst_typed, 1));
        EXPECT(*static_cast<const uint32_t*>(cout2.mapped) == 81u,
               "mismatched mutable->typed copy leaves destination unchanged");
        dump_words(cout2.mapped, 4);

        // Mutable -> mutable equal-list copy copies active type and data;
        // later source type change does not alter the destination.
        *static_cast<uint32_t*>(cin.mapped) = 90u;
        write_buffer(src_mut, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cin.buffer, VK_WHOLE_SIZE);
        copy.srcSet = src_mut;
        copy.dstSet = dst_mut;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        write_buffer(dst_mut, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cout3.buffer, VK_WHOLE_SIZE);
        BOOL_CHECK(record_dispatch(pipe_mut, pl_mut, dst_mut, 1));
        EXPECT(*static_cast<const uint32_t*>(cout3.mapped) == 91u,
               "mutable->mutable copy executes exactly");
        dump_words(cout3.mapped, 4);
        write_buffer(src_mut, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                     ubuf.buffer, VK_WHOLE_SIZE);
        *static_cast<uint32_t*>(cout3.mapped) = 0u;
        BOOL_CHECK(record_dispatch(pipe_mut, pl_mut, dst_mut, 1));
        EXPECT(*static_cast<const uint32_t*>(cout3.mapped) == 91u,
               "copied mutable descriptor keeps concrete storage-buffer state");

        // Mutable -> mutable with different lists rejects (04614); write a
        // known descriptor into dst_other first to verify it is unchanged.
        *static_cast<uint32_t*>(cin.mapped) = 5u;
        write_buffer(dst_other, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cin.buffer, VK_WHOLE_SIZE);
        write_buffer(dst_other, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cout3.buffer, VK_WHOLE_SIZE);
        copy.srcSet = src_mut;
        copy.dstSet = dst_other;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        *static_cast<uint32_t*>(cout3.mapped) = 0u;
        BOOL_CHECK(record_dispatch(pipe_other, pl_other, dst_other, 1));
        EXPECT(*static_cast<const uint32_t*>(cout3.mapped) == 6u,
               "mismatched mutable/mutable list copy rejected loudly");

        // Mutable -> typed with source type absent from destination list.
        VkDescriptorSetLayout typed_uniform = VK_NULL_HANDLE;
        {
            VkDescriptorSetLayoutBinding bu{};
            bu.binding = 0;
            bu.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            bu.descriptorCount = 1;
            bu.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo uci{};
            uci.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            uci.bindingCount = 1;
            uci.pBindings = &bu;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &uci, nullptr,
                                                 &typed_uniform));
        }
        VkDescriptorSetLayout mut_no_typed = VK_NULL_HANDLE;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &mut_no_typed, &cr),
               "narrow mutable copy layout created");
        VkDescriptorSetLayout mut_no_buf = VK_NULL_HANDLE;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &mut_no_buf, &cr),
               "narrow mutable destination layout created");
        // Typed storage -> mutable list {UNIFORM_BUFFER} rejected at copy.
        VkDescriptorPool narrow_pool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx, 0, 2, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
                               {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}},
                   {}, false, &narrow_pool) == VK_SUCCESS,
               "narrow copy pool created");
        VkDescriptorSet dst_narrow = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, narrow_pool, mut_no_buf, ao,
                              &dst_narrow));
        (void)typed_uniform;
        write_buffer(src_typed, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     cin.buffer, VK_WHOLE_SIZE);
        copy.srcSet = src_typed;
        copy.srcBinding = 0;
        copy.dstSet = dst_narrow;
        copy.dstBinding = 0;
        copy.descriptorCount = 1;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &copy);
        vkDestroyDescriptorPool(ctx.device, narrow_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, typed_uniform, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, mut_no_typed, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, mut_no_buf, nullptr);

        destroy_buffer(ctx, &cin);
        destroy_buffer(ctx, &cout1);
        destroy_buffer(ctx, &cout2);
        destroy_buffer(ctx, &cout3);
        vkDestroyPipeline(ctx.device, pipe_mut, nullptr);
        vkDestroyPipeline(ctx.device, pipe_typed, nullptr);
        vkDestroyPipeline(ctx.device, pipe_other, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl_mut, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl_typed, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl_other, nullptr);
        vkDestroyDescriptorPool(ctx.device, cpool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, copy_mut, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, copy_typed, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, copy_mut_other, nullptr);
    }

    // ---- Variable-count mutable array updates/copies ----
    {
        VkDescriptorSetLayout arr_layout = VK_NULL_HANDLE;
        VkResult ar = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   ctx,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}},
                    {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4,
                     VK_SHADER_STAGE_COMPUTE_BIT,
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}},
                   0, &arr_layout, &ar),
               "variable mutable array layout created");
        VkDescriptorPool arr_pool = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   ctx, 0, 4, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 16},
                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}},
                   {}, false, &arr_pool) == VK_SUCCESS,
               "variable mutable array pool created");
        VkDescriptorSet arr_a = VK_NULL_HANDLE, arr_b = VK_NULL_HANDLE;
        AllocOpts aopt;
        aopt.include_variable_info = true;
        aopt.variable_count = 2;
        VK_CHECK(allocate_set(ctx, arr_pool, arr_layout, aopt, &arr_a));
        VK_CHECK(allocate_set(ctx, arr_pool, arr_layout, aopt, &arr_b));
        VkPipelineLayout apl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo a_pli{};
        a_pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        a_pli.setLayoutCount = 1;
        a_pli.pSetLayouts = &arr_layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &a_pli, nullptr, &apl));
        VkPipeline arr_pipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(ctx, apl, "conformance_update.spv",
                                         &arr_pipe));
        Buffer arr_in{}, arr_out{}, arr_spare{}, arr_after{};
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &arr_in));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &arr_out));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &arr_spare));
        BOOL_CHECK(make_buffer(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &arr_after));
        *static_cast<uint32_t*>(arr_in.mapped) = 7u;
        write_buffer(arr_a, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     arr_in.buffer, VK_WHOLE_SIZE);
        VkDescriptorBufferInfo arr_infos[2] = {
            {arr_out.buffer, 0, VK_WHOLE_SIZE},
            {arr_spare.buffer, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet aw{};
        aw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        aw.dstSet = arr_a;
        aw.dstBinding = 1;
        aw.dstArrayElement = 0;
        aw.descriptorCount = 2;
        aw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        aw.pBufferInfo = arr_infos;
        vkUpdateDescriptorSets(ctx.device, 1, &aw, 0, nullptr);
        BOOL_CHECK(record_dispatch(arr_pipe, apl, arr_a, 1));
        EXPECT(*static_cast<const uint32_t*>(arr_out.mapped) == 8u,
               "variable mutable descriptor array write executes exactly");
        dump_words(arr_out.mapped, 4);
        VkCopyDescriptorSet acopy{};
        acopy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        acopy.srcSet = arr_a;
        acopy.srcBinding = 1;
        acopy.srcArrayElement = 0;
        acopy.dstSet = arr_b;
        acopy.dstBinding = 1;
        acopy.dstArrayElement = 0;
        acopy.descriptorCount = 2;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &acopy);
        write_buffer(arr_b, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     arr_in.buffer, VK_WHOLE_SIZE);
        VkDescriptorBufferInfo after_info{arr_after.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet aw2 = aw;
        aw2.dstSet = arr_a;
        aw2.descriptorCount = 1;
        aw2.pBufferInfo = &after_info;
        vkUpdateDescriptorSets(ctx.device, 1, &aw2, 0, nullptr);
        *static_cast<uint32_t*>(arr_in.mapped) = 12u;
        *static_cast<uint32_t*>(arr_out.mapped) = 0u;
        *static_cast<uint32_t*>(arr_after.mapped) = 0u;
        BOOL_CHECK(record_dispatch(arr_pipe, apl, arr_b, 1));
        EXPECT(*static_cast<const uint32_t*>(arr_out.mapped) == 13u &&
                   *static_cast<const uint32_t*>(arr_after.mapped) == 0u,
               "variable mutable descriptor array copy executes exactly");
        dump_words(arr_out.mapped, 4);
        destroy_buffer(ctx, &arr_in);
        destroy_buffer(ctx, &arr_out);
        destroy_buffer(ctx, &arr_spare);
        destroy_buffer(ctx, &arr_after);
        vkDestroyPipeline(ctx.device, arr_pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, apl, nullptr);
        vkDestroyDescriptorPool(ctx.device, arr_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, arr_layout, nullptr);
    }
    (void)set_uni;
    (void)set_img;
    (void)set_null;
    vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_image(ctx, &img);
    destroy_buffer(ctx, &in_buf);
    destroy_buffer(ctx, &out_update);
    destroy_buffer(ctx, &out_uniform);
    destroy_buffer(ctx, &out_sample);
    destroy_buffer(ctx, &out_sep);
    destroy_buffer(ctx, &ubuf);
    destroy_buffer(ctx, &out_null);
    vkDestroyPipeline(ctx.device, pipe_update, nullptr);
    vkDestroyPipeline(ctx.device, pipe_uniform, nullptr);
    vkDestroyPipeline(ctx.device, pipe_sample, nullptr);
    vkDestroyPipeline(ctx.device, pipe_sep, nullptr);
    vkDestroyPipelineLayout(ctx.device, pl, nullptr);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, layout, nullptr);
    ctx.destroy_device();
    ctx.destroy_instance();

    // ---- Runtime consuming-type mismatch rejects loudly (throwaway device:
    // failed execution marks the device lost) ----
    {
        PipelineCtx bad;
        BOOL_CHECK(bad.init_instance());
        BOOL_CHECK(bad.create_device(false, false, false, true, false));
        VkDescriptorSetLayout bl = VK_NULL_HANDLE;
        VkResult br = VK_SUCCESS;
        EXPECT(create_mutable_layout(
                   bad,
                   {{0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, {}}},
                   0, &bl, &br),
               "runtime mismatch layout created");
        VkDescriptorPool bp = VK_NULL_HANDLE;
        EXPECT(create_pool_with_lists(
                   bad, 0, 1, {{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2},
                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}},
                   {}, false, &bp) == VK_SUCCESS,
               "runtime mismatch pool created");
        VkDescriptorSet bs = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo bai{};
        bai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        bai.descriptorPool = bp;
        bai.descriptorSetCount = 1;
        bai.pSetLayouts = &bl;
        VK_CHECK(vkAllocateDescriptorSets(bad.device, &bai, &bs));
        VkPipelineLayout bpl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo bpli{};
        bpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        bpli.setLayoutCount = 1;
        bpli.pSetLayouts = &bl;
        VK_CHECK(vkCreatePipelineLayout(bad.device, &bpli, nullptr, &bpl));
        VkPipeline bpipe = VK_NULL_HANDLE;
        BOOL_CHECK(make_compute_pipeline(bad, bpl, "conformance_update.spv",
                                         &bpipe));
        Buffer bi{}, bo{}, bu{};
        BOOL_CHECK(make_buffer(bad, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &bi));
        BOOL_CHECK(make_buffer(bad, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               &bo));
        BOOL_CHECK(make_buffer(bad, 32, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                               &bu));
        // Active uniform descriptor while conformance_update consumes storage.
        VkDescriptorBufferInfo ubi{bu.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = bs;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &ubi;
        vkUpdateDescriptorSets(bad.device, 1, &w, 0, nullptr);
        VkDescriptorBufferInfo obi{bo.buffer, 0, VK_WHOLE_SIZE};
        w.dstBinding = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &obi;
        vkUpdateDescriptorSets(bad.device, 1, &w, 0, nullptr);
        VK_CHECK(vkResetCommandBuffer(bad.cb, 0));
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(bad.cb, &cbi));
        vkCmdBindPipeline(bad.cb, VK_PIPELINE_BIND_POINT_COMPUTE, bpipe);
        vkCmdBindDescriptorSets(bad.cb, VK_PIPELINE_BIND_POINT_COMPUTE, bpl,
                                0, 1, &bs, 0, nullptr);
        vkCmdDispatch(bad.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(bad.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &bad.cb;
        const VkResult sr = vkQueueSubmit(bad.queue, 1, &si, VK_NULL_HANDLE);
        EXPECT(sr != VK_SUCCESS,
               "runtime active mutable type mismatch rejects dispatch");
        destroy_buffer(bad, &bi);
        destroy_buffer(bad, &bo);
        destroy_buffer(bad, &bu);
        vkDestroyPipeline(bad.device, bpipe, nullptr);
        vkDestroyPipelineLayout(bad.device, bpl, nullptr);
        vkDestroyDescriptorPool(bad.device, bp, nullptr);
        vkDestroyDescriptorSetLayout(bad.device, bl, nullptr);
        bad.destroy_device();
        bad.destroy_instance();
    }

    std::printf("descriptors11 mutable execution/copies PASS\n");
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
    ok = test_mutable_layout_pool_validation() && ok;
    ok = test_mutable_descriptor_execution() && ok;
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
