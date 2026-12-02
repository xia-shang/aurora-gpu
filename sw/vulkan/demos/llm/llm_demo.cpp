// LLM-shaped Vulkan compute demo: quantized INT8 and FP16 GEMV (decode M=1).
//
// The demo goes through the system Vulkan loader and the Aurora ICD, enabling
// the LLM-oriented device extensions the ICD advertises
// (VK_KHR_shader_float16_int8, VK_KHR_16bit_storage, VK_KHR_8bit_storage,
// VK_KHR_shader_integer_dot_product, VK_KHR_timeline_semaphore and
// VK_KHR_synchronization2).  It verifies both kernels against CPU references
// and reports median dispatch latency.
//
// Layout:
//   INT8: y[row] = (sum_k wq[row][k] * xq[k]) * wscale[row] * xscale
//   FP16: y[row] = sum_k half_to_float(w[row][k]) * half_to_float(x[k])
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "llm-demo FAIL: ");                        \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, " (%s:%d)\n", __FILE__, __LINE__);         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "llm-demo: %s -> %d\n", #expr,             \
                         static_cast<int>(r_));                             \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kRows = 1024;   // output features (decode M = 1)
constexpr uint32_t kK = 128;       // reduction depth
constexpr uint32_t kBlock = 64;    // local_size_x of both kernels
constexpr int kWarmup = 2;
constexpr int kIterations = 7;

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t lcg_state = 0x12345678u;
uint32_t next_rand() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
int8_t rand_i8() { return static_cast<int8_t>((next_rand() >> 16) & 0xFFu); }
float rand_f32(float lo, float hi) {
    const float u = static_cast<float>(next_rand() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u |
                                                   (mant ? 0x200u : 0u));
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) |
                   (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

Buffer create_buffer(Context& c, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(c.device, &bi, nullptr, &b.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.device, b.buffer, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < c.mem_props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (c.mem_props.memoryTypes[i].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            type = i;
            break;
        }
    }
    EXPECT(type != UINT32_MAX, "no host-visible memory type");
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(c.device, &ai, nullptr, &b.memory));
    VK_CHECK(vkBindBufferMemory(c.device, b.buffer, b.memory, 0));
    VK_CHECK(vkMapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    std::memset(b.mapped, 0, static_cast<size_t>(size));
    return b;
}

void destroy_buffer(Context& c, Buffer& b) {
    if (b.mapped) vkUnmapMemory(c.device, b.memory);
    if (b.buffer) vkDestroyBuffer(c.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(c.device, b.memory, nullptr);
    b = {};
}

void init_context(Context& c) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-llm-demo";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &c.instance));

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(c.instance, &count, nullptr));
    EXPECT(count >= 1, "no physical device");
    std::vector<VkPhysicalDevice> devices(count);
    VK_CHECK(vkEnumeratePhysicalDevices(c.instance, &count, devices.data()));
    c.phys = devices[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.phys, &props);
    std::printf("physical device: %s\n", props.deviceName);
    vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem_props);

    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &families, nullptr);
    std::vector<VkQueueFamilyProperties> qp(families);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &families, qp.data());
    for (uint32_t i = 0; i < families; ++i)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            c.queue_family = i;
            break;
        }

    const char* extensions[] = {
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_KHR_8bit_storage",
        "VK_KHR_storage_buffer_storage_class",
        "VK_KHR_shader_float_controls",
        "VK_KHR_shader_integer_dot_product",
        "VK_KHR_timeline_semaphore",
        "VK_KHR_synchronization2",
    };
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8.shaderFloat16 = VK_TRUE;
    f16i8.shaderInt8 = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16.storageBuffer16BitAccess = VK_TRUE;
    s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    s8.storageBuffer8BitAccess = VK_TRUE;
    s8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
    dot.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    dot.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{};
    timeline.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    timeline.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceSynchronization2Features sync2{};
    sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sync2.synchronization2 = VK_TRUE;
    f16i8.pNext = &s16;
    s16.pNext = &s8;
    s8.pNext = &dot;
    dot.pNext = &timeline;
    timeline.pNext = &sync2;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = c.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f16i8;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount =
        sizeof(extensions) / sizeof(extensions[0]);
    dci.ppEnabledExtensionNames = extensions;
    VK_CHECK(vkCreateDevice(c.phys, &dci, nullptr, &c.device));
    vkGetDeviceQueue(c.device, c.queue_family, 0, &c.queue);
    std::printf("device extensions enabled: %u\n", dci.enabledExtensionCount);
}

VkShaderModule load_shader(Context& c, const std::string& path) {
    const std::vector<uint8_t> code = read_file(path);
    EXPECT(!code.empty(), "cannot read shader %s", path.c_str());
    EXPECT(code.size() % 4 == 0, "shader %s is not word aligned", path.c_str());
    if (code.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(c.device, &ci, nullptr, &module));
    return module;
}

VkPipeline make_pipeline(Context& c, VkPipelineLayout layout,
                         const std::string& spv) {
    VkShaderModule module = load_shader(c, spv);
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &ci,
                                      nullptr, &pipeline));
    vkDestroyShaderModule(c.device, module, nullptr);
    return pipeline;
}

double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <gemv_int8.spv> <gemv_fp16.spv>\n",
                     argv[0]);
        return 2;
    }
    Context c;
    init_context(c);

    // ---- buffers ---------------------------------------------------------
    Buffer wq = create_buffer(c, kRows * kK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer xq = create_buffer(c, kK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer yq = create_buffer(c, kRows * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer sq = create_buffer(c, kRows * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer wh = create_buffer(c, kRows * kK * 2,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer xh = create_buffer(c, kK * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer yh = create_buffer(c, kRows * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // ---- data / CPU reference -------------------------------------------
    std::vector<int8_t> wq_host(kRows * kK), xq_host(kK);
    std::vector<float> scale_host(kRows), ref_int8(kRows);
    const float input_scale = 1.0f / 127.0f;
    for (uint32_t i = 0; i < kK; ++i) xq_host[i] = rand_i8();
    for (uint32_t r = 0; r < kRows; ++r) {
        scale_host[r] = 0.001f + static_cast<float>(r % 13) * 0.0002f;
        for (uint32_t k = 0; k < kK; ++k)
            wq_host[r * kK + k] = rand_i8();
    }
    auto* wq_words = static_cast<uint32_t*>(wq.mapped);
    auto* xq_words = static_cast<uint32_t*>(xq.mapped);
    for (uint32_t i = 0; i < kK / 4; ++i) {
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j)
            v |= static_cast<uint32_t>(
                     static_cast<uint8_t>(xq_host[4 * i + j]))
                 << (8 * j);
        xq_words[i] = v;
    }
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t i = 0; i < kK / 4; ++i) {
            uint32_t v = 0;
            for (int j = 0; j < 4; ++j)
                v |= static_cast<uint32_t>(
                         static_cast<uint8_t>(wq_host[r * kK + 4 * i + j]))
                     << (8 * j);
            wq_words[r * (kK / 4) + i] = v;
        }
        int32_t acc = 0;
        for (uint32_t k = 0; k < kK; ++k)
            acc += static_cast<int32_t>(wq_host[r * kK + k]) *
                   static_cast<int32_t>(xq_host[k]);
        ref_int8[r] = static_cast<float>(acc) * scale_host[r] * input_scale;
    }
    std::memcpy(sq.mapped, scale_host.data(), kRows * 4);

    std::vector<uint16_t> wh_host(kRows * kK), xh_host(kK);
    std::vector<float> wh_f(kRows * kK), xh_f(kK), ref_fp16(kRows);
    for (uint32_t i = 0; i < kK; ++i) {
        const float v = rand_f32(-2.0f, 2.0f);
        xh_host[i] = f32_to_f16(v);
        xh_f[i] = f16_to_f32(xh_host[i]);
    }
    for (uint32_t r = 0; r < kRows; ++r) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kK; ++k) {
            const float v = rand_f32(-2.0f, 2.0f);
            wh_host[r * kK + k] = f32_to_f16(v);
            wh_f[r * kK + k] = f16_to_f32(wh_host[r * kK + k]);
            acc += wh_f[r * kK + k] * xh_f[k];
        }
        ref_fp16[r] = acc;
    }
    std::memcpy(wh.mapped, wh_host.data(), wh_host.size() * 2);
    std::memcpy(xh.mapped, xh_host.data(), xh_host.size() * 2);

    // ---- descriptors / pipelines ----------------------------------------
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(c.device, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &plci, nullptr, &layout));

    VkPipeline p_int8 = make_pipeline(c, layout, argv[1]);
    VkPipeline p_fp16 = make_pipeline(c, layout, argv[2]);

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 8;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(c.device, &dpci, nullptr, &pool));
    VkDescriptorSetLayout layouts[2] = {dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts = layouts;
    VkDescriptorSet sets[2]{};
    VK_CHECK(vkAllocateDescriptorSets(c.device, &dsai, sets));

    auto write_set = [&](VkDescriptorSet set, Buffer* buffers[4],
                         uint32_t n) {
        VkDescriptorBufferInfo info[4]{};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < n; ++i) {
            info[i].buffer = buffers[i]->buffer;
            info[i].offset = 0;
            info[i].range = buffers[i]->size;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(c.device, n, writes, 0, nullptr);
    };
    Buffer* int8_buffers[4] = {&wq, &xq, &yq, &sq};
    Buffer* fp16_buffers[4] = {&wh, &xh, &yh, nullptr};
    write_set(sets[0], int8_buffers, 4);
    write_set(sets[1], fp16_buffers, 3);

    // ---- command buffers ------------------------------------------------
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = c.queue_family;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(c.device, &cpci, nullptr, &cmd_pool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2;
    VkCommandBuffer cbs[2]{};
    VK_CHECK(vkAllocateCommandBuffers(c.device, &cbai, cbs));

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    struct Int8Push {
        uint32_t k4;
        float input_scale;
    } int8_push{kK / 4, input_scale};
    uint32_t fp16_push = kK;

    VK_CHECK(vkBeginCommandBuffer(cbs[0], &cbbi));
    vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, p_int8);
    vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &sets[0], 0, nullptr);
    vkCmdPushConstants(cbs[0], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof int8_push, &int8_push);
    vkCmdDispatch(cbs[0], kRows / kBlock, 1, 1);
    VK_CHECK(vkEndCommandBuffer(cbs[0]));

    VK_CHECK(vkBeginCommandBuffer(cbs[1], &cbbi));
    vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, p_fp16);
    vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &sets[1], 0, nullptr);
    vkCmdPushConstants(cbs[1], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof fp16_push, &fp16_push);
    vkCmdDispatch(cbs[1], kRows / kBlock, 1, 1);
    VK_CHECK(vkEndCommandBuffer(cbs[1]));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(c.device, &fci, nullptr, &fence));

    // Timeline semaphore used by the FP16 submit2 path.
    VkSemaphoreTypeCreateInfo tci{};
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;
    VkSemaphore sem = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(c.device, &sci, nullptr, &sem));

    auto run_int8 = [&]() {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cbs[0];
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(c.device, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(c.device, 1, &fence));
    };
    auto run_fp16 = [&](uint64_t timeline_value) {
        // Exercise VK_KHR_synchronization2 through the loader: submit2 with a
        // timeline-semaphore signal.
        VkSemaphoreSubmitInfo signal{};
        signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signal.semaphore = sem;
        signal.value = timeline_value;
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cbs[1];
        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbsi;
        si.signalSemaphoreInfoCount = 1;
        si.pSignalSemaphoreInfos = &signal;
        VK_CHECK(vkQueueSubmit2(c.queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(c.device, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(c.device, 1, &fence));
    };

    for (int i = 0; i < kWarmup; ++i) {
        run_int8();
        run_fp16(static_cast<uint64_t>(i + 1));
    }
    std::vector<double> int8_us, fp16_us;
    for (int i = 0; i < kIterations; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run_int8();
        auto t1 = std::chrono::steady_clock::now();
        int8_us.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
        t0 = std::chrono::steady_clock::now();
        run_fp16(static_cast<uint64_t>(kWarmup + i + 1));
        t1 = std::chrono::steady_clock::now();
        fp16_us.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    uint64_t counter = 0;
    VK_CHECK(vkGetSemaphoreCounterValue(c.device, sem, &counter));
    EXPECT(counter == static_cast<uint64_t>(kWarmup + kIterations),
           "timeline counter %llu != %d",
           static_cast<unsigned long long>(counter), kWarmup + kIterations);

    // ---- verify ----------------------------------------------------------
    const auto* got8 = static_cast<const float*>(yq.mapped);
    const auto* goth = static_cast<const float*>(yh.mapped);
    int bad8 = 0, badh = 0;
    double max8 = 0.0, maxh = 0.0;
    for (uint32_t r = 0; r < kRows; ++r) {
        const double e8 = std::fabs(static_cast<double>(got8[r]) -
                                    static_cast<double>(ref_int8[r]));
        const double eh = std::fabs(static_cast<double>(goth[r]) -
                                    static_cast<double>(ref_fp16[r]));
        max8 = std::max(max8, e8);
        maxh = std::max(maxh, eh);
        if (e8 > 1e-4 * std::max(1.0, static_cast<double>(std::fabs(ref_int8[r])))) ++bad8;
        if (eh > 2e-3 * std::max(1.0, static_cast<double>(std::fabs(ref_fp16[r])))) ++badh;
    }
    EXPECT(bad8 == 0, "int8 GEMV: %d/%u rows mismatch (max err %g)", bad8,
           kRows, max8);
    EXPECT(badh == 0, "fp16 GEMV: %d/%u rows mismatch (max err %g)", badh,
           kRows, maxh);
    std::printf("int8 GEMV: rows=%u K=%u M=1  %s (max abs err %.3g)\n", kRows,
                kK, bad8 == 0 ? "PASS" : "FAIL", max8);
    std::printf("int8 latency: median %.1f us, min %.1f us  (%d iters)\n",
                median_us(int8_us),
                *std::min_element(int8_us.begin(), int8_us.end()),
                kIterations);
    std::printf("fp16 GEMV: rows=%u K=%u M=1  %s (max abs err %.3g)\n", kRows,
                kK, badh == 0 ? "PASS" : "FAIL", maxh);
    std::printf("fp16 latency: median %.1f us, min %.1f us  (%d iters)\n",
                median_us(fp16_us),
                *std::min_element(fp16_us.begin(), fp16_us.end()),
                kIterations);
    std::printf("int8 throughput: %.2f Gop/s (2 MACs/output)\n",
                2.0 * kRows * kK / (median_us(int8_us) * 1e-6) / 1e9);

    // ---- teardown --------------------------------------------------------
    vkDestroyFence(c.device, fence, nullptr);
    vkDestroySemaphore(c.device, sem, nullptr);
    vkDestroyCommandPool(c.device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(c.device, pool, nullptr);
    vkDestroyPipeline(c.device, p_int8, nullptr);
    vkDestroyPipeline(c.device, p_fp16, nullptr);
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
    for (Buffer* b : {&wq, &xq, &yq, &sq, &wh, &xh, &yh})
        destroy_buffer(c, *b);
    vkDestroyDevice(c.device, nullptr);
    vkDestroyInstance(c.instance, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "llm demo: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("llm demo: PASS\n");
    return 0;
}
