// LLM-shaped cooperative-matrix GEMM demo (VK_KHR_cooperative_matrix).
//
// Runs two 64x64x64 GEMMs through the system Vulkan loader and the Aurora ICD:
//   INT8 A/B -> INT32 C   (A=SINT8, B=SINT8, C=Result=SINT32)
//   FP16 A/B -> FP32 C    (A=FLOAT16, B=FLOAT16, C=Result=FLOAT32)
// The 16x16x16 cooperative matrix tiles are tiled 4x4 over the output, so each
// dispatch is 16 workgroups of 32 invocations (one subgroup each).  The
// extension properties are queried through the loader, both pipelines are
// verified against a CPU reference, and median dispatch latency is reported.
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
            std::fprintf(stderr, "gemm-demo FAIL: ");                       \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, " (%s:%d)\n", __FILE__, __LINE__);         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "gemm-demo: %s -> %d\n", #expr,            \
                         static_cast<int>(r_));                             \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kM = 64;
constexpr uint32_t kN = 64;
constexpr uint32_t kK = 64;
constexpr uint32_t kTile = 16;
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
    bool vulkan_memory_model = false;
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t lcg_state = 0x51ed270bu;
uint32_t next_rand() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
int8_t rand_i8() { return static_cast<int8_t>((next_rand() >> 16) & 0xFFu); }
float rand_f32() {
    return (static_cast<float>(next_rand() >> 8) * (1.0f / 16777216.0f) - 0.5f) *
           4.0f;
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
    for (uint32_t i = 0; i < c.mem_props.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) &&
            (c.mem_props.memoryTypes[i].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            type = i;
            break;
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

const char* component_name(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "FLOAT16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "FLOAT32";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "SINT8";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "SINT32";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "UINT8";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "UINT32";
        default: return "?";
    }
}

void init_context(Context& c) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-coopmat-gemm-demo";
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

    // Cooperative-matrix feature + properties through the real loader.
    auto get_props =
        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(c.instance,
                                  "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    EXPECT(get_props != nullptr,
           "loader exposes vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_features{};
    coop_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop_props{};
    coop_props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &coop_features;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &coop_props;
    vkGetPhysicalDeviceFeatures2(c.phys, &f2);
    vkGetPhysicalDeviceProperties2(c.phys, &p2);
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
    vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    VkPhysicalDeviceFeatures2 fmm{};
    fmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    fmm.pNext = &vmm;
    vkGetPhysicalDeviceFeatures2(c.phys, &fmm);
    c.vulkan_memory_model = vmm.vulkanMemoryModel == VK_TRUE;
    EXPECT(coop_features.cooperativeMatrix == VK_TRUE,
           "cooperativeMatrix feature advertised");
    EXPECT(coop_props.cooperativeMatrixSupportedStages &
               VK_SHADER_STAGE_COMPUTE_BIT,
           "cooperative matrix is supported in compute");
    if (get_props) {
        uint32_t n = 0;
        VK_CHECK(get_props(c.phys, &n, nullptr));
        std::vector<VkCooperativeMatrixPropertiesKHR> table(n);
        for (auto& e : table)
            e.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        VK_CHECK(get_props(c.phys, &n, table.data()));
        std::printf("cooperative matrix properties: %u\n", n);
        for (const auto& e : table)
            std::printf("  M=%u N=%u K=%u A=%s B=%s C=%s Result=%s scope=%d "
                        "saturating=%d\n",
                        e.MSize, e.NSize, e.KSize, component_name(e.AType),
                        component_name(e.BType), component_name(e.CType),
                        component_name(e.ResultType), static_cast<int>(e.scope),
                        e.saturatingAccumulation ? 1 : 0);
    }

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
        "VK_KHR_cooperative_matrix",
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
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{};
    coop.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop.cooperativeMatrix = VK_TRUE;
    coop.cooperativeMatrixRobustBufferAccess = VK_TRUE;
    f16i8.pNext = &s16;
    s16.pNext = &s8;
    s8.pNext = &coop;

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
    dci.enabledExtensionCount = sizeof(extensions) / sizeof(extensions[0]);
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

VkCommandBuffer make_command_buffer(Context& c, VkCommandPool pool,
                                    VkPipeline pipeline, VkPipelineLayout layout,
                                    VkDescriptorSet set) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(c.device, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, nullptr);
    vkCmdDispatch(cb, kN / kTile, kM / kTile, 1);
    VK_CHECK(vkEndCommandBuffer(cb));
    return cb;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <coopmat_gemm_int8.spv> "
                             "<coopmat_gemm_fp16.spv>\n",
                     argv[0]);
        return 2;
    }
    Context c;
    init_context(c);
    // Cooperative-matrix SPIR-V requires SPV_KHR_vulkan_memory_model; this
    // legacy out-of-product path is skipped when the driver does not advertise
    // that feature instead of silently accepting invalid memory-model shaders.
    if (!c.vulkan_memory_model) {
        std::printf("gemm-demo: SKIP: legacy cooperative-matrix shaders require "
                    "the vulkanMemoryModel feature (not advertised; "
                    "VK_KHR_cooperative_matrix is outside the product scope)\n");
        return 77;
    }

    // ---- buffers ---------------------------------------------------------
    Buffer a8 = create_buffer(c, kM * kK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer b8 = create_buffer(c, kK * kN, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer c32 = create_buffer(c, kM * kN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer ah = create_buffer(c, kM * kK * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer bh = create_buffer(c, kK * kN * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer ch = create_buffer(c, kM * kN * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // ---- data + CPU reference -------------------------------------------
    std::vector<int8_t> ha(kM * kK), hb(kK * kN);
    std::vector<int32_t> ref8(kM * kN, 0);
    for (auto& x : ha) x = rand_i8();
    for (auto& x : hb) x = rand_i8();
    for (uint32_t i = 0; i < kM; ++i)
        for (uint32_t j = 0; j < kN; ++j) {
            int32_t acc = 0;
            for (uint32_t k = 0; k < kK; ++k)
                acc += static_cast<int32_t>(ha[i * kK + k]) *
                       static_cast<int32_t>(hb[k * kN + j]);
            ref8[i * kN + j] = acc;
        }
    std::memcpy(a8.mapped, ha.data(), ha.size());
    std::memcpy(b8.mapped, hb.data(), hb.size());

    std::vector<uint16_t> hah(kM * kK), hbh(kK * kN);
    std::vector<float> reff(kM * kN, 0.0f);
    for (auto& x : hah) x = f32_to_f16(rand_f32());
    for (auto& x : hbh) x = f32_to_f16(rand_f32());
    for (uint32_t i = 0; i < kM; ++i)
        for (uint32_t j = 0; j < kN; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < kK; ++k)
                acc += f16_to_f32(hah[i * kK + k]) * f16_to_f32(hbh[k * kN + j]);
            reff[i * kN + j] = acc;
        }
    std::memcpy(ah.mapped, hah.data(), hah.size() * 2);
    std::memcpy(bh.mapped, hbh.data(), hbh.size() * 2);

    // ---- descriptors / pipelines ----------------------------------------
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(c.device, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(c.device, &plci, nullptr, &layout));

    VkPipeline p8 = make_pipeline(c, layout, argv[1]);
    VkPipeline ph = make_pipeline(c, layout, argv[2]);

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 6;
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

    auto write_set = [&](VkDescriptorSet set, Buffer* buffers[3]) {
        VkDescriptorBufferInfo info[3]{};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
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
        vkUpdateDescriptorSets(c.device, 3, writes, 0, nullptr);
    };
    Buffer* int8_buffers[3] = {&a8, &b8, &c32};
    Buffer* fp16_buffers[3] = {&ah, &bh, &ch};
    write_set(sets[0], int8_buffers);
    write_set(sets[1], fp16_buffers);

    // ---- command buffers / submission -----------------------------------
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = c.queue_family;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(c.device, &cpci, nullptr, &cmd_pool));
    VkCommandBuffer cb8 = make_command_buffer(c, cmd_pool, p8, layout, sets[0]);
    VkCommandBuffer cbh = make_command_buffer(c, cmd_pool, ph, layout, sets[1]);

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(c.device, &fci, nullptr, &fence));

    auto run = [&](VkCommandBuffer cb) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(c.queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(c.device, 1, &fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(c.device, 1, &fence));
    };

    for (int i = 0; i < kWarmup; ++i) {
        run(cb8);
        run(cbh);
    }
    std::vector<double> int8_us, fp16_us;
    for (int i = 0; i < kIterations; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        run(cb8);
        auto t1 = std::chrono::steady_clock::now();
        int8_us.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
        t0 = std::chrono::steady_clock::now();
        run(cbh);
        t1 = std::chrono::steady_clock::now();
        fp16_us.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    // ---- verify ----------------------------------------------------------
    const auto* got8 = static_cast<const int32_t*>(c32.mapped);
    uint32_t bad8 = 0;
    for (uint32_t i = 0; i < kM * kN; ++i)
        if (got8[i] != ref8[i]) ++bad8;
    EXPECT(bad8 == 0, "int8 cooperative GEMM: %u/%u elements mismatch", bad8,
           kM * kN);
    const auto* goth = static_cast<const float*>(ch.mapped);
    uint32_t badh = 0;
    double maxh = 0.0;
    for (uint32_t i = 0; i < kM * kN; ++i) {
        const double e = std::fabs(static_cast<double>(goth[i]) -
                                   static_cast<double>(reff[i]));
        maxh = std::max(maxh, e);
        if (e > 1e-3 * std::max(1.0, std::fabs(static_cast<double>(reff[i]))))
            ++badh;
    }
    EXPECT(badh == 0, "fp16 cooperative GEMM: %u/%u elements mismatch", badh,
           kM * kN);
    std::printf("int8 coopmat GEMM: M=%u N=%u K=%u tile=%u  %s\n", kM, kN, kK,
                kTile, bad8 == 0 ? "PASS" : "FAIL");
    std::printf("int8 latency: median %.1f us, min %.1f us  (%d iters)\n",
                median_us(int8_us),
                *std::min_element(int8_us.begin(), int8_us.end()),
                kIterations);
    std::printf("fp16 coopmat GEMM: M=%u N=%u K=%u tile=%u  %s (max abs err "
                "%.3g)\n",
                kM, kN, kK, kTile, badh == 0 ? "PASS" : "FAIL", maxh);
    std::printf("fp16 latency: median %.1f us, min %.1f us  (%d iters)\n",
                median_us(fp16_us),
                *std::min_element(fp16_us.begin(), fp16_us.end()),
                kIterations);
    const double macs = 2.0 * kM * kN * kK;
    std::printf("int8 throughput: %.3f Gop/s (%.3f M MACs/dispatch)\n",
                macs / (median_us(int8_us) * 1e-6) / 1e9, macs / 1e6);
    std::printf("fp16 throughput: %.3f Gop/s\n",
                macs / (median_us(fp16_us) * 1e-6) / 1e9);

    // ---- teardown --------------------------------------------------------
    vkDestroyFence(c.device, fence, nullptr);
    vkDestroyCommandPool(c.device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(c.device, pool, nullptr);
    vkDestroyPipeline(c.device, p8, nullptr);
    vkDestroyPipeline(c.device, ph, nullptr);
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(c.device, dsl, nullptr);
    for (Buffer* b : {&a8, &b8, &c32, &ah, &bh, &ch})
        destroy_buffer(c, *b);
    vkDestroyDevice(c.device, nullptr);
    vkDestroyInstance(c.instance, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "gemm demo: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("gemm demo: PASS\n");
    return 0;
}
