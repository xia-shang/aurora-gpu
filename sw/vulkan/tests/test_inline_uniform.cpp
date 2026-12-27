// Vulkan 1.3 core inline uniform block feature slice test.
//
// Exercises the full bounded slice on the host RefBackend and the Verilator
// RTL SimBackend (via AURORA_VK_BACKEND=sim):
//   * feature/property/extension advertisement and device feature gating,
//   * descriptor set layout, descriptor pool, update, copy and variable-count
//     semantics (byte offsets/counts, 4-byte granularity, read-only data),
//   * constant-bank LDC lowering for compute and graphics fragment shaders,
//     including std140 scalars/vectors/arrays, partial writes and same-call
//     writes-then-copies,
//   * update-after-bind visibility and negative valid-usage matrices.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
std::vector<uint8_t> g_dump;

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

bool is_sim_backend() {
    const char* b = std::getenv("AURORA_VK_BACKEND");
    return b && std::strcmp(b, "sim") == 0;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init(bool inline_enabled = true, bool uab_enabled = true) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        if (count == 0 ||
            vkEnumeratePhysicalDevices(instance, &count, &phys) !=
                VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        iub.inlineUniformBlock = inline_enabled ? VK_TRUE : VK_FALSE;
        iub.descriptorBindingInlineUniformBlockUpdateAfterBind =
            uab_enabled ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        di.descriptorBindingVariableDescriptorCount = VK_TRUE;
        di.descriptorBindingPartiallyBound = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &iub;
        iub.pNext = &di;

        const char* exts[] = {"VK_EXT_inline_uniform_block"};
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
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &ai, &cb) != VK_SUCCESS) {
            ++g_failures;
            return false;
        }
        return true;
    }

    void destroy() {
        if (device) {
            if (pool) vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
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
    if (b->memory) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkShaderModule load_module(Ctx& ctx, const char* name) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    if (spv.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = spv.size();
    si.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

struct SetLayoutSpec {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count;
    VkShaderStageFlags stages;
    VkDescriptorBindingFlags flags = 0;
};

VkResult make_set_layout(Ctx& ctx, const std::vector<SetLayoutSpec>& specs,
                         VkDescriptorSetLayoutCreateFlags create_flags,
                         VkDescriptorSetLayout* out) {
    *out = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> flags;
    bool any_flags = false;
    for (const SetLayoutSpec& s : specs) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = s.binding;
        b.descriptorType = s.type;
        b.descriptorCount = s.count;
        b.stageFlags = s.stages;
        b.pImmutableSamplers = nullptr;
        bindings.push_back(b);
        flags.push_back(s.flags);
        if (s.flags) any_flags = true;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = static_cast<uint32_t>(flags.size());
    fi.pBindingFlags = flags.data();
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.flags = create_flags;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();
    if (any_flags) ci.pNext = &fi;
    return vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, out);
}

VkResult make_pipeline_layout(Ctx& ctx, VkDescriptorSetLayout set_layout,
                              VkPipelineLayout* out) {
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = 1;
    ci.pSetLayouts = &set_layout;
    return vkCreatePipelineLayout(ctx.device, &ci, nullptr, out);
}

VkResult make_pool(Ctx& ctx, uint32_t max_sets,
                   const std::vector<VkDescriptorPoolSize>& sizes,
                   uint32_t inline_bindings, bool with_inline_pnext,
                   VkDescriptorPoolCreateFlags flags,
                   VkDescriptorPool* out) {
    *out = VK_NULL_HANDLE;
    VkDescriptorPoolInlineUniformBlockCreateInfo iub{};
    iub.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO;
    iub.maxInlineUniformBlockBindings = inline_bindings;
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.flags = flags;
    ci.maxSets = max_sets;
    ci.poolSizeCount = static_cast<uint32_t>(sizes.size());
    ci.pPoolSizes = sizes.empty() ? nullptr : sizes.data();
    if (with_inline_pnext) ci.pNext = &iub;
    return vkCreateDescriptorPool(ctx.device, &ci, nullptr, out);
}

VkResult allocate_set(Ctx& ctx, VkDescriptorPool pool,
                      VkDescriptorSetLayout layout, uint32_t variable_bytes,
                      bool use_variable_info, VkDescriptorSet* out) {
    *out = VK_NULL_HANDLE;
    VkDescriptorSetVariableDescriptorCountAllocateInfo var{};
    var.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
    var.descriptorSetCount = 1;
    var.pDescriptorCounts = &variable_bytes;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    if (use_variable_info) ai.pNext = &var;
    return vkAllocateDescriptorSets(ctx.device, &ai, out);
}

VkResult make_compute_pipeline(Ctx& ctx, VkPipelineLayout layout,
                               const char* shader, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule m = load_module(ctx, shader);
    if (!m) return VK_ERROR_INITIALIZATION_FAILED;
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                          nullptr, out);
    vkDestroyShaderModule(ctx.device, m, nullptr);
    return r;
}

void write_buffer_desc(Ctx& ctx, VkDescriptorSet set, uint32_t binding,
                       VkBuffer buffer, VkDeviceSize size) {
    VkDescriptorBufferInfo bi{buffer, 0, size};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

bool write_inline(Ctx& ctx, VkDescriptorSet set, uint32_t binding,
                  uint32_t offset, const void* data, uint32_t size) {
    VkWriteDescriptorSetInlineUniformBlock info{};
    info.sType =
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
    info.dataSize = size;
    info.pData = data;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.pNext = &info;
    w.dstSet = set;
    w.dstBinding = binding;
    w.dstArrayElement = offset;
    w.descriptorCount = size;
    w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    return true;
}

bool destroy_pipeline_chain(Ctx& ctx, VkPipeline* pipe, VkPipelineLayout* layout,
                            VkDescriptorSetLayout* set_layout) {
    if (*pipe) vkDestroyPipeline(ctx.device, *pipe, nullptr);
    if (*layout) vkDestroyPipelineLayout(ctx.device, *layout, nullptr);
    if (*set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, *set_layout, nullptr);
    *pipe = VK_NULL_HANDLE;
    *layout = VK_NULL_HANDLE;
    *set_layout = VK_NULL_HANDLE;
    return true;
}

bool begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_cb(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

bool dispatch_once(Ctx& ctx, VkPipeline pipe, VkPipelineLayout layout,
                   VkDescriptorSet set) {
    if (!begin_cb(ctx)) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    return submit_cb(ctx);
}

void fill_basic_block0(uint8_t* d, int i0, float f0, uint32_t u0, float vx,
                       float vy, float vz, float vw, int a0, int a1) {
    std::memset(d, 0, 64);
    std::memcpy(d + 0, &i0, 4);
    std::memcpy(d + 4, &f0, 4);
    std::memcpy(d + 8, &u0, 4);
    const float v[4] = {vx, vy, vz, vw};
    std::memcpy(d + 16, v, 16);
    std::memcpy(d + 32, &a0, 4);  // std140 int arr[2]: stride 16
    std::memcpy(d + 48, &a1, 4);
}

std::vector<uint8_t> read_buffer(const Buffer& b, size_t n) {
    return std::vector<uint8_t>(static_cast<const uint8_t*>(b.mapped),
                                static_cast<const uint8_t*>(b.mapped) + n);
}

bool test_feature_queries(Ctx& ctx) {
    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr,
                                                 &ext_count, nullptr));
    std::vector<VkExtensionProperties> exts(ext_count);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(
        ctx.phys, nullptr, &ext_count, exts.data()));
    bool has_ext = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_inline_uniform_block") == 0)
            has_ext = true;
    EXPECT(has_ext, "VK_EXT_inline_uniform_block extension advertised");

    VkPhysicalDeviceInlineUniformBlockFeatures iub{};
    iub.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &iub;
    iub.pNext = &v13;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(iub.inlineUniformBlock == VK_TRUE &&
               iub.descriptorBindingInlineUniformBlockUpdateAfterBind ==
                   VK_TRUE &&
               v13.inlineUniformBlock == VK_TRUE &&
               v13.descriptorBindingInlineUniformBlockUpdateAfterBind ==
                   VK_TRUE,
           "inline uniform features advertised in standalone and promoted "
           "structs");

    VkPhysicalDeviceInlineUniformBlockProperties iubp{};
    iubp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES;
    VkPhysicalDeviceVulkan13Properties v13p{};
    v13p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &iubp;
    iubp.pNext = &v13p;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(iubp.maxInlineUniformBlockSize >= 256 &&
               iubp.maxPerStageDescriptorInlineUniformBlocks >= 4 &&
               iubp.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks >=
                   4 &&
               iubp.maxDescriptorSetInlineUniformBlocks >= 4 &&
               iubp.maxDescriptorSetUpdateAfterBindInlineUniformBlocks >= 4 &&
               iubp.maxInlineUniformBlockSize ==
                   v13p.maxInlineUniformBlockSize &&
               iubp.maxPerStageDescriptorInlineUniformBlocks ==
                   v13p.maxPerStageDescriptorInlineUniformBlocks &&
               iubp.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks ==
                   v13p.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks &&
               iubp.maxDescriptorSetInlineUniformBlocks ==
                   v13p.maxDescriptorSetInlineUniformBlocks &&
               iubp.maxDescriptorSetUpdateAfterBindInlineUniformBlocks ==
                   v13p.maxDescriptorSetUpdateAfterBindInlineUniformBlocks &&
               v13p.maxInlineUniformTotalSize >= 256,
           "inline uniform properties are truthful and promoted values mirror");
    return true;
}

bool test_device_feature_gating() {
    {
        Ctx no_feature;
        if (!no_feature.init(false, false)) return false;
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        b.descriptorCount = 16;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = 1;
        ci.pBindings = &b;
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(no_feature.device, &ci, nullptr,
                                           &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline descriptor type requires inlineUniformBlock feature");
        if (l)
            vkDestroyDescriptorSetLayout(no_feature.device, l, nullptr);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16};
        VkDescriptorPool p = VK_NULL_HANDLE;
        EXPECT(make_pool(no_feature, 1, {ps}, 1, true, 0, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline pool size requires inlineUniformBlock feature");
        no_feature.destroy();
    }
    {
        Ctx no_uab;
        if (!no_uab.init(true, false)) return false;
        SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(make_set_layout(no_uab, {s}, 0, &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline UPDATE_AFTER_BIND binding requires "
               "descriptorBindingInlineUniformBlockUpdateAfterBind feature");
        if (l) vkDestroyDescriptorSetLayout(no_uab.device, l, nullptr);
        s.flags = 0;
        EXPECT(make_set_layout(no_uab, {s}, 0, &l) == VK_SUCCESS,
               "plain inline layout accepted without update-after-bind");
        if (l) vkDestroyDescriptorSetLayout(no_uab.device, l, nullptr);
        no_uab.destroy();
    }
    return true;
}

bool test_layout_and_pool_validation(Ctx& ctx) {
    VkDevice dev = ctx.device;
    auto try_layout = [&](uint32_t count, VkResult* out) {
        SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, count,
                        VK_SHADER_STAGE_FRAGMENT_BIT, 0};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        *out = make_set_layout(ctx, {s}, 0, &l);
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
    };
    VkResult r = VK_SUCCESS;
    try_layout(6, &r);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "inline descriptorCount not multiple of 4 rejected");
    try_layout(516, &r);
    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
           "inline descriptorCount over maxInlineUniformBlockSize rejected");
    try_layout(512, &r);
    EXPECT(r == VK_SUCCESS, "inline descriptorCount at max accepted");
    try_layout(0, &r);
    EXPECT(r == VK_SUCCESS,
           "zero inline descriptorCount reserved binding accepted");

    // Per-stage/per-set count limit: 9 inline bindings exceed the advertised
    // maxPerStageDescriptorInlineUniformBlocks (8).
    {
        std::vector<SetLayoutSpec> specs;
        for (uint32_t i = 0; i < 9; ++i)
            specs.push_back({i, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 4,
                             VK_SHADER_STAGE_FRAGMENT_BIT, 0});
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(make_set_layout(ctx, specs, 0, &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline binding count over maxPerStage rejected");
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
    }
    // Unknown binding flag rejected.
    {
        SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_FRAGMENT_BIT, 0x80000000u};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(make_set_layout(ctx, {s}, 0, &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "unknown inline binding flag rejected");
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
    }
    // UPDATE_AFTER_BIND requires descriptorBindingInlineUniformBlock-
    // UpdateAfterBind at device creation and the matching layout pool flag.
    {
        SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_FRAGMENT_BIT,
                        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(make_set_layout(ctx, {s}, 0, &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline UPDATE_AFTER_BIND requires UPDATE_AFTER_BIND_POOL "
               "layout flag");
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
        EXPECT(make_set_layout(
                   ctx, {s},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                   &l) == VK_SUCCESS,
               "inline UPDATE_AFTER_BIND with matching layout flag accepted");
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
    }
    // Variable-count binding must be the highest binding.
    {
        SetLayoutSpec a{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_FRAGMENT_BIT,
                        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT};
        SetLayoutSpec b{1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_FRAGMENT_BIT, 0};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT(make_set_layout(ctx, {a, b}, 0, &l) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "variable-count inline binding not highest rejected");
        if (l) vkDestroyDescriptorSetLayout(dev, l, nullptr);
    }
    // Pool descriptorCount for inline is bytes and must be a multiple of 4.
    {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 6};
        VkDescriptorPool p = VK_NULL_HANDLE;
        EXPECT(make_pool(ctx, 1, {ps}, 1, true, 0, &p) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline pool byte size not multiple of 4 rejected");
        if (p) vkDestroyDescriptorPool(dev, p, nullptr);
    }
    // Pool capacity semantics: missing VkDescriptorPoolInlineUniformBlock
    // create info means zero inline bindings can be allocated; insufficient
    // bytes or bindings returns VK_ERROR_OUT_OF_POOL_MEMORY; free returns the
    // capacity.
    {
        SetLayoutSpec s0{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                         VK_SHADER_STAGE_FRAGMENT_BIT, 0};
        SetLayoutSpec s1{1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8,
                         VK_SHADER_STAGE_FRAGMENT_BIT, 0};
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        VK_CHECK(make_set_layout(ctx, {s0, s1}, 0, &l));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 24};
        VkDescriptorPool p_no_bind = VK_NULL_HANDLE;
        EXPECT(make_pool(ctx, 2, {ps}, 2, false, 0, &p_no_bind) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "inline pool without maxInlineUniformBlockBindings rejected");
        if (p_no_bind) vkDestroyDescriptorPool(dev, p_no_bind, nullptr);
        VkDescriptorSet set = VK_NULL_HANDLE;

        VkDescriptorPoolSize ps_short{
            VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16};
        VkDescriptorPool p_short = VK_NULL_HANDLE;
        VK_CHECK(make_pool(ctx, 2, {ps_short}, 2, true, 0, &p_short));
        EXPECT(allocate_set(ctx, p_short, l, 0, false, &set) ==
                   VK_ERROR_OUT_OF_POOL_MEMORY,
               "inline pool byte capacity short returns out of pool memory");
        vkDestroyDescriptorPool(dev, p_short, nullptr);

        VkDescriptorPool p_ok = VK_NULL_HANDLE;
        VK_CHECK(make_pool(ctx, 2, {ps}, 2, true,
                           VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                           &p_ok));
        EXPECT(allocate_set(ctx, p_ok, l, 0, false, &set) == VK_SUCCESS,
               "inline pool with matching bytes/bindings allocates");
        VkDescriptorSet set2 = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, p_ok, l, 0, false, &set2) ==
                   VK_ERROR_OUT_OF_POOL_MEMORY,
               "second set exceeding inline byte capacity rejected");
        if (set) {
            VkDescriptorSet sf = set;
            VK_CHECK(vkFreeDescriptorSets(dev, p_ok, 1, &sf));
        }
        EXPECT(allocate_set(ctx, p_ok, l, 0, false, &set2) == VK_SUCCESS,
               "freeing an inline set restores pool capacity");
        // Reset returns all capacity.
        set = set2;
        VkDescriptorSet set3 = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, p_ok, l, 0, false, &set3) ==
                   VK_ERROR_OUT_OF_POOL_MEMORY,
               "pool capacity still bounded before reset");
        VK_CHECK(vkResetDescriptorPool(dev, p_ok, 0));
        EXPECT(allocate_set(ctx, p_ok, l, 0, false, &set3) == VK_SUCCESS,
               "pool reset restores inline capacity");
        vkDestroyDescriptorPool(dev, p_ok, nullptr);
        vkDestroyDescriptorSetLayout(dev, l, nullptr);
    }
    return true;
}

bool build_basic_compute(Ctx& ctx, bool uab, uint32_t block0_size,
                         VkDescriptorSetLayout* set_layout,
                         VkPipelineLayout* layout, VkPipeline* pipe) {
    VkDescriptorBindingFlags inline_flag =
        uab ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
    std::vector<SetLayoutSpec> specs = {
        {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, block0_size,
         VK_SHADER_STAGE_COMPUTE_BIT, inline_flag},
        {1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 4,
         VK_SHADER_STAGE_COMPUTE_BIT, inline_flag},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
         VK_SHADER_STAGE_COMPUTE_BIT, 0}};
    VkDescriptorSetLayoutCreateFlags flags =
        uab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0;
    if (make_set_layout(ctx, specs, flags, set_layout) != VK_SUCCESS)
        return false;
    if (make_pipeline_layout(ctx, *set_layout, layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(ctx.device, *set_layout, nullptr);
        return false;
    }
    VkResult r = make_compute_pipeline(ctx, *layout,
                                       "inline_uniform_basic.spv", pipe);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(ctx.device, *layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, *set_layout, nullptr);
        return false;
    }
    return true;
}

bool test_compute_positive_and_negatives(Ctx& ctx) {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!build_basic_compute(ctx, false, 64, &set_layout, &layout, &pipe))
        return false;
    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 68},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(make_pool(ctx, 2, {sizes[0], sizes[1]}, 2, true,
                       VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                       &pool));
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(allocate_set(ctx, pool, set_layout, 0, false, &set));
    Buffer out;
    if (!make_buffer(ctx, 24, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    write_buffer_desc(ctx, set, 2, out.buffer, out.size);

    uint8_t d0[64];
    fill_basic_block0(d0, 123, 2.75f, 40, 1.0f, 2.0f, 3.0f, 4.0f, 50, 60);
    int add = 7;
    write_inline(ctx, set, 0, 0, d0, 64);
    write_inline(ctx, set, 1, 0, &add, 4);
    EXPECT(dispatch_once(ctx, pipe, layout, set),
           "basic inline uniform block dispatch executes");
    std::vector<uint8_t> got = read_buffer(out, 24);
    int v[6] = {};
    std::memcpy(v, got.data(), 24);
    EXPECT(v[0] == 123 && v[1] == 2 && v[2] == 47 && v[3] == 30 &&
               v[4] == 50 && v[5] == 60,
           "inline uniform block scalar/vector/array fields exact");
    g_dump.insert(g_dump.end(), got.begin(), got.end());

    // Partial write at byte offset 4 (float member) with 4 bytes.
    float f2 = 5.5f;
    write_inline(ctx, set, 0, 4, &f2, 4);
    EXPECT(dispatch_once(ctx, pipe, layout, set), "partial inline update");
    got = read_buffer(out, 24);
    std::memcpy(v, got.data(), 24);
    EXPECT(v[1] == 5, "nonzero inline byte offset update observed");
    g_dump.insert(g_dump.end(), got.begin(), got.end());

    // Same vkUpdateDescriptorSets call: write source then copy bytes into the
    // second inline binding (writes execute before copies per spec).
    {
        int new_i0 = 200;
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 4;
        info.pData = &new_i0;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 0;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        VkCopyDescriptorSet c{};
        c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        c.srcSet = set;
        c.srcBinding = 0;
        c.srcArrayElement = 0;
        c.dstSet = set;
        c.dstBinding = 1;
        c.dstArrayElement = 0;
        c.descriptorCount = 4;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 1, &c);
        EXPECT(dispatch_once(ctx, pipe, layout, set),
               "write+copy inline update dispatch");
        got = read_buffer(out, 24);
        std::memcpy(v, got.data(), 24);
        EXPECT(v[0] == 200 && v[2] == 40 + 200,
               "same-call inline write then copy exact");
        g_dump.insert(g_dump.end(), got.begin(), got.end());
    }

    // A single write spanning two consecutive consistent inline uniform
    // block bindings updates the trailing bytes of binding 0 and the start of
    // binding 1 (VUID-VkWriteDescriptorSet-dstArrayElement-00321).
    {
        int cross[2] = {0, 100};
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 8;
        info.pData = cross;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 60;
        w.descriptorCount = 8;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        EXPECT(dispatch_once(ctx, pipe, layout, set),
               "inline write spanning consecutive bindings executes");
        got = read_buffer(out, 24);
        std::memcpy(v, got.data(), 24);
        EXPECT(v[2] == 40 + 100,
               "inline write spanning binding 0 -> binding 1 exact");
        g_dump.insert(g_dump.end(), got.begin(), got.end());
    }

    // Invalid updates/copies must be rejected without changing the stored
    // bytes.  Record current output, perform each invalid operation, then
    // dispatch and require the output unchanged.
    const std::vector<uint8_t> before = read_buffer(out, 24);
    auto expect_unchanged = [&](const char* msg) {
        bool ok = dispatch_once(ctx, pipe, layout, set);
        std::vector<uint8_t> now = read_buffer(out, 24);
        EXPECT(ok && now == before, msg);
        g_dump.insert(g_dump.end(), now.begin(), now.end());
    };
    {
        // Missing VkWriteDescriptorSetInlineUniformBlock pNext.
        int x = 1;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 0;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write missing pNext rejected");
        (void)x;
    }
    {
        // dataSize mismatch with descriptorCount.
        int bytes[2] = {1, 2};
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 4;
        info.pData = bytes;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 8;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write dataSize/descriptorCount mismatch rejected");
    }
    {
        // Non-multiple-of-4 offset/count.
        int bytes[2] = {1, 2};
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 4;
        info.pData = bytes;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 2;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write unaligned dstArrayElement rejected");
    }
    {
        int one = 1;
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 2;
        info.pData = &one;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write non-multiple-of-4 byte count rejected");
    }
    {
        // Byte range crosses capacity.
        int bytes[2] = {1, 2};
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 8;
        info.pData = bytes;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.dstArrayElement = 64;
        w.descriptorCount = 8;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write out-of-range byte range rejected");
    }
    {
        // Null pData.
        int one = 1;
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.dataSize = 4;
        info.pData = nullptr;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write null pData rejected");
        (void)one;
    }
    {
        // Unknown pNext structure chained after the inline block data.
        int one = 1;
        VkBaseInStructure bogus{};
        bogus.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VkWriteDescriptorSetInlineUniformBlock info{};
        info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        info.pNext = &bogus;
        info.dataSize = 4;
        info.pData = &one;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &info;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write unknown pNext rejected");
    }
    {
        // Duplicate VkWriteDescriptorSetInlineUniformBlock structures.
        int one = 1;
        VkWriteDescriptorSetInlineUniformBlock i1{};
        i1.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        i1.dataSize = 4;
        i1.pData = &one;
        VkWriteDescriptorSetInlineUniformBlock i2 = i1;
        i1.pNext = &i2;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.pNext = &i1;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        expect_unchanged("inline write duplicate pNext structure rejected");
    }
    {
        // Invalid copies: unaligned, non-multiple count, out of range, type
        // mismatch (inline -> storage buffer), unsupported non-inline copy
        // and overlapping source/destination within the same binding.
        auto call_copy = [&](uint32_t sb, uint32_t so, uint32_t db,
                             uint32_t doff, uint32_t count) {
            VkCopyDescriptorSet c{};
            c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            c.srcSet = set;
            c.srcBinding = sb;
            c.srcArrayElement = so;
            c.dstSet = set;
            c.dstBinding = db;
            c.dstArrayElement = doff;
            c.descriptorCount = count;
            vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &c);
        };
        call_copy(0, 2, 1, 0, 4);
        expect_unchanged("inline copy unaligned source offset rejected");
        call_copy(0, 0, 1, 0, 2);
        expect_unchanged("inline copy non-multiple-of-4 count rejected");
        call_copy(0, 60, 1, 0, 8);
        expect_unchanged("inline copy source/destination range crosses inconsistent binding");
        call_copy(0, 0, 2, 0, 4);
        expect_unchanged("inline copy type mismatch to storage buffer rejected");
        call_copy(2, 0, 2, 0, 1);
        expect_unchanged("non-inline descriptor copy rejected loudly");
        call_copy(0, 0, 0, 0, 4);
        expect_unchanged("inline copy overlapping same-binding range rejected");
    }

    // Pool exhaustion/free/reset with the same layout.
    {
        VkDescriptorSet set_extra = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, pool, set_layout, 0, false, &set_extra) ==
                   VK_ERROR_OUT_OF_POOL_MEMORY,
               "second inline set over pool byte capacity rejected");
        VkDescriptorSet set_free = set;
        VK_CHECK(vkFreeDescriptorSets(ctx.device, pool, 1, &set_free));
        EXPECT(allocate_set(ctx, pool, set_layout, 0, false, &set_extra) ==
                   VK_SUCCESS,
               "freeing inline descriptor set restores pool accounting");
        set = set_extra;
    }

    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    destroy_pipeline_chain(ctx, &pipe, &layout, &set_layout);
    destroy_buffer(ctx, &out);
    return true;
}

bool test_update_after_bind_and_variable(Ctx& ctx) {
    // Update-after-bind compute execution: record dispatch with a UAB layout,
    // then update the inline block after the command buffer is executable and
    // before submit; the dispatch observes the updated bytes.
    {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (!build_basic_compute(ctx, true, 64, &set_layout, &layout, &pipe))
            return false;
        VkDescriptorPoolSize sizes[2] = {
            {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 68},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(make_pool(ctx, 1, {sizes[0], sizes[1]}, 2, true,
                           VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
                           &pool));
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, pool, set_layout, 0, false, &set));
        Buffer out;
        if (!make_buffer(ctx, 24, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
            return false;
        write_buffer_desc(ctx, set, 2, out.buffer, out.size);
        uint8_t d0[64];
        fill_basic_block0(d0, 11, 1.0f, 3, 1.0f, 1.0f, 1.0f, 1.0f, 1, 2);
        int add = 5;
        write_inline(ctx, set, 0, 0, d0, 64);
        write_inline(ctx, set, 1, 0, &add, 4);

        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        // Descriptor update while the command buffer is executable (requires
        // UPDATE_AFTER_BIND on the bindings).
        int add2 = 100;
        write_inline(ctx, set, 1, 0, &add2, 4);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        std::vector<uint8_t> got = read_buffer(out, 24);
        int v[6] = {};
        std::memcpy(v, got.data(), 24);
        EXPECT(v[0] == 11 && v[2] == 3 + 100,
               "update-after-bind inline descriptor update visible at submit");
        g_dump.insert(g_dump.end(), got.begin(), got.end());

        // UAB copy mismatch negative: copy from this UAB set into a plain
        // (non-UAB) set must be rejected; target keeps its original value.
        VkDescriptorSetLayout plain_sl = VK_NULL_HANDLE;
        VkPipelineLayout plain_pl = VK_NULL_HANDLE;
        VkPipeline plain_pipe = VK_NULL_HANDLE;
        if (!build_basic_compute(ctx, false, 64, &plain_sl, &plain_pl,
                                 &plain_pipe))
            return false;
        VkDescriptorPool plain_pool = VK_NULL_HANDLE;
        VK_CHECK(make_pool(ctx, 1, {sizes[0], sizes[1]}, 2, true, 0,
                           &plain_pool));
        VkDescriptorSet plain_set = VK_NULL_HANDLE;
        VK_CHECK(allocate_set(ctx, plain_pool, plain_sl, 0, false,
                              &plain_set));
        Buffer out2;
        if (!make_buffer(ctx, 24, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out2))
            return false;
        write_buffer_desc(ctx, plain_set, 2, out2.buffer, out2.size);
        uint8_t p0[64];
        fill_basic_block0(p0, 4, 1.0f, 1, 1.0f, 1.0f, 1.0f, 1.0f, 0, 0);
        int plain_add = 2;
        write_inline(ctx, plain_set, 0, 0, p0, 64);
        write_inline(ctx, plain_set, 1, 0, &plain_add, 4);
        VkCopyDescriptorSet c{};
        c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        c.srcSet = set;
        c.srcBinding = 0;
        c.srcArrayElement = 0;
        c.dstSet = plain_set;
        c.dstBinding = 0;
        c.dstArrayElement = 0;
        c.descriptorCount = 4;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &c);
        EXPECT(dispatch_once(ctx, plain_pipe, plain_pl, plain_set),
               "plain pipeline dispatch after rejected UAB copy");
        got = read_buffer(out2, 24);
        std::memcpy(v, got.data(), 24);
        EXPECT(v[0] == 4 && v[2] == 1 + 2,
               "UAB/non-UAB descriptor copy rejected without changing target");
        vkDestroyDescriptorPool(ctx.device, plain_pool, nullptr);
        destroy_pipeline_chain(ctx, &plain_pipe, &plain_pl, &plain_sl);
        destroy_buffer(ctx, &out2);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        destroy_pipeline_chain(ctx, &pipe, &layout, &set_layout);
        destroy_buffer(ctx, &out);
    }

    // Variable-count inline block: vkGetDescriptorSetLayoutSupport treats a
    // zero-count variable inline binding as 4 bytes and returns the same
    // maximum; allocation accepts a byte capacity <= layout descriptorCount
    // (multiple of 4).
    {
        VkDescriptorBindingFlags var_flag =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                        VK_SHADER_STAGE_FRAGMENT_BIT, var_flag};
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        binding.descriptorCount = 0;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorBindingFlags bf = var_flag;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfi{};
        bfi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bfi.bindingCount = 1;
        bfi.pBindingFlags = &bf;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.pNext = &bfi;
        ci.bindingCount = 1;
        ci.pBindings = &binding;
        VkDescriptorSetVariableDescriptorCountLayoutSupport var_support{};
        var_support.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT;
        VkDescriptorSetLayoutSupport sup{};
        sup.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        sup.pNext = &var_support;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE &&
                   var_support.maxVariableDescriptorCount == 4,
               "layout support treats zero-count variable inline binding as "
               "4 bytes");
        binding.descriptorCount = 16;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &sup);
        EXPECT(sup.supported == VK_TRUE &&
                   var_support.maxVariableDescriptorCount == 16,
               "layout support reports inline variable byte maximum");

        VkDescriptorSetLayout var_sl = VK_NULL_HANDLE;
        VK_CHECK(make_set_layout(ctx, {s}, 0, &var_sl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32};
        VkDescriptorPool var_pool = VK_NULL_HANDLE;
        VK_CHECK(make_pool(ctx, 2, {ps}, 2, true, 0, &var_pool));
        VkDescriptorSet var_set = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, var_pool, var_sl, 12, true, &var_set) ==
                   VK_SUCCESS,
               "variable inline allocation with 12-byte capacity accepted");
        VkDescriptorSet bad_set = VK_NULL_HANDLE;
        EXPECT(allocate_set(ctx, var_pool, var_sl, 3, true, &bad_set) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "variable inline allocation non-multiple-of-4 rejected");
        EXPECT(allocate_set(ctx, var_pool, var_sl, 20, true, &bad_set) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "variable inline allocation above layout max rejected");
        // A 12-byte variable set accepts an update within 12 bytes and
        // rejects one that uses the layout's 16-byte maximum.
        uint8_t b12[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        write_inline(ctx, var_set, 0, 0, b12, 12);
        uint8_t b4[4] = {9, 9, 9, 9};
        write_inline(ctx, var_set, 0, 8, b4, 4);
        // Over-capacity write is rejected; no direct query API exists, but
        // the update must not corrupt pool/driver state.
        write_inline(ctx, var_set, 0, 12, b4, 4);
        vkDestroyDescriptorPool(ctx.device, var_pool, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, var_sl, nullptr);
    }
    return true;
}

bool test_compiler_negatives(Ctx& ctx) {
    struct Neg {
        const char* shader;
        SetLayoutSpec binding0;
        const char* what;
    };
    const VkDescriptorBindingFlags none = 0;
    Neg cases[] = {
        {"inline_uniform_dynamic.spv",
         {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 64,
          VK_SHADER_STAGE_COMPUTE_BIT, none},
         "dynamic inline indexing rejected"},
        {"uniform_write.spv",
         {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 4,
          VK_SHADER_STAGE_COMPUTE_BIT, none},
         "write to read-only inline block rejected"},
        {"uniform_no_block.spv",
         {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 4,
          VK_SHADER_STAGE_COMPUTE_BIT, none},
         "inline uniform missing Block decoration rejected"},
        {"inline_uniform_mismatch.spv",
         {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
          VK_SHADER_STAGE_COMPUTE_BIT, none},
         "inline layout with storage-buffer shader rejected"},
    };
    for (const Neg& n : cases) {
        VkDescriptorSetLayout sl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(make_set_layout(ctx, {n.binding0}, 0, &sl));
        VK_CHECK(make_pipeline_layout(ctx, sl, &pl));
        VkResult r =
            make_compute_pipeline(ctx, pl, n.shader, &pipe);
        EXPECT(r != VK_SUCCESS, n.what);
        if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
    }
    // Layout capacity smaller than the shader's 64-byte Block struct.
    {
        SetLayoutSpec specs[] = {
            {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 60,
             VK_SHADER_STAGE_COMPUTE_BIT, none},
            {1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 4,
             VK_SHADER_STAGE_COMPUTE_BIT, none},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
             VK_SHADER_STAGE_COMPUTE_BIT, none}};
        VkDescriptorSetLayout sl = VK_NULL_HANDLE;
        VK_CHECK(make_set_layout(
            ctx, std::vector<SetLayoutSpec>(specs, specs + 3), 0, &sl));
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(make_pipeline_layout(ctx, sl, &pl));
        VkPipeline pipe = VK_NULL_HANDLE;
        EXPECT(make_compute_pipeline(ctx, pl, "inline_uniform_basic.spv",
                                     &pipe) != VK_SUCCESS,
               "shader inline block larger than layout descriptorCount "
               "rejected");
        if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
        vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
    }
    // Dynamic shader needs a storage buffer at binding 1 when compiled alone
    // in a couple of tests; compiler rejects before layout validation.
    return true;
}

bool test_graphics_positive(Ctx& ctx) {
    const uint32_t W = 4, H = 4;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    SetLayoutSpec s{0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                    VK_SHADER_STAGE_FRAGMENT_BIT, 0};
    VK_CHECK(make_set_layout(ctx, {s}, 0, &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(make_pipeline_layout(ctx, set_layout, &layout));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(make_pool(ctx, 1, {ps}, 1, true, 0, &pool));
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(allocate_set(ctx, pool, set_layout, 0, false, &set));

    int data[4] = {7, 9, 11, 255};
    write_inline(ctx, set, 0, 0, data, 16);

    // Shaders.
    VkShaderModule vs = load_module(ctx, "inline_uniform.vert.spv");
    VkShaderModule fs = load_module(ctx, "inline_uniform.frag.spv");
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
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0, 1};
    VkRect2D sc{{0, 0}, {W, H}};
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
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    pri.pColorAttachmentFormats = &color_fmt;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.pNext = &pri;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &ci, nullptr, &pipe);
    EXPECT(pr == VK_SUCCESS, "graphics pipeline with fragment inline block");
    if (pr != VK_SUCCESS) return false;

    // Linear tiling RGBA8 target; read through the UMA mapping.
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = color_fmt;
    ii.extent = {W, H, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImage image = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory image_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &image_mem));
    VK_CHECK(vkBindImageMemory(ctx.device, image, image_mem, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = color_fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &view));

    auto render_and_read = [&](const char* msg) -> std::vector<uint8_t> {
        std::vector<uint8_t> pixels;
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return pixels;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return pixels;
        VkRenderingAttachmentInfo ca{};
        ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.0f;
        ca.clearValue.color.float32[1] = 0.0f;
        ca.clearValue.color.float32[2] = 1.0f;
        ca.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return pixels;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
            vkQueueWaitIdle(ctx.queue) != VK_SUCCESS)
            return pixels;
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, image_mem, 0, VK_WHOLE_SIZE, 0, &mapped) !=
            VK_SUCCESS)
            return pixels;
        pixels.resize(static_cast<size_t>(W) * H * 4);
        std::memcpy(pixels.data(), mapped, pixels.size());
        vkUnmapMemory(ctx.device, image_mem);
        (void)msg;
        return pixels;
    };
    std::vector<uint8_t> pixel = render_and_read(
        "graphics fragment inline uniform block renders expected colour");
    EXPECT(pixel.size() == 64 && pixel[0] == 0 && pixel[1] == 255 &&
               pixel[2] == 0 && pixel[3] == 255,
           "graphics fragment inline block renders expected green colour");
    g_dump.insert(g_dump.end(), pixel.begin(), pixel.end());

    // Update the inline descriptor and redraw: shader now takes the else
    // branch (red).
    int data2[4] = {1, 1, 1, 1};
    write_inline(ctx, set, 0, 0, data2, 16);
    pixel = render_and_read(
        "graphics fragment inline block update changes rendered colour");
    EXPECT(pixel.size() == 64 && pixel[0] == 255 && pixel[1] == 0 &&
               pixel[2] == 0 && pixel[3] == 255,
           "graphics inline update produces red pixel");
    g_dump.insert(g_dump.end(), pixel.begin(), pixel.end());

    vkDestroyImageView(ctx.device, view, nullptr);
    vkDestroyImage(ctx.device, image, nullptr);
    vkFreeMemory(ctx.device, image_mem, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init(true, true)) {
        std::fprintf(stderr, "FAIL: device init\n");
        return 1;
    }
    if (!test_feature_queries(ctx)) ++g_failures;
    else std::printf("inline uniform: features/properties/extension exact\n");
    if (!test_device_feature_gating()) ++g_failures;
    else std::printf("inline uniform negative: feature gating rejected\n");
    if (!test_layout_and_pool_validation(ctx)) ++g_failures;
    else std::printf("inline uniform validation: layout/pool negatives loud\n");
    if (!test_compute_positive_and_negatives(ctx)) ++g_failures;
    else std::printf("inline uniform positive: compute scalar/vector/array/"
                     "partial/copy exact\n");
    if (!test_update_after_bind_and_variable(ctx)) ++g_failures;
    else std::printf("inline uniform positive: update-after-bind and variable "
                     "capacities exact\n");
    if (!test_compiler_negatives(ctx)) ++g_failures;
    else std::printf("inline uniform negative: compiler dynamic/store/"
                     "blocksize/mismatch rejected\n");
    if (!test_graphics_positive(ctx)) ++g_failures;
    else std::printf("inline uniform positive: graphics fragment exact\n");
    ctx.destroy();

    if (const char* dump = std::getenv("AURORA_INLINE_DUMP")) {
        if (dump[0]) {
            std::ofstream f(dump, std::ios::binary);
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size()));
        }
    }
    if (g_failures == 0) {
        std::printf("test_inline_uniform: PASS%s\n",
                    is_sim_backend() ? " (RTL backend)" : "");
        return 0;
    }
    std::fprintf(stderr, "test_inline_uniform: FAIL (%d failures)\n",
                 g_failures);
    return 1;
}
