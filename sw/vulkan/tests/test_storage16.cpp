// Vulkan 1.1 16-bit storage completeness: StorageBuffer16BitAccess,
// UniformAndStorageBuffer16BitAccess, StoragePushConstant16 and
// StorageInputOutput16.  Covers feature advertisement/creation, SPIR-V
// capability enforcement, pipeline feature gating, all scalar/vector/matrix/
// array/struct memory paths, FPRoundingMode RTE/RTZ, dynamically indexed push
// constants and RefBackend-vs-RTL byte-exact output dumps.
//
// AURORA_VK_STORAGE16_OUT names a directory for the compute output dumps used
// by run_storage16_rtl.py.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "aurora/compiler.hpp"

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

std::string g_spv_dir;
std::string g_outdir;

void write_dump(const std::string& name, const void* data, size_t bytes) {
    if (g_outdir.empty()) return;
    std::ofstream f(g_outdir + "/" + name, std::ios::binary);
    f.write(static_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
}

uint32_t bits_of_float(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
float float_of_bits(uint32_t b) {
    float f = 0;
    std::memcpy(&f, &b, 4);
    return f;
}
void put_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xff);
    p[1] = static_cast<uint8_t>(v >> 8);
}
uint16_t get_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}
uint32_t f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ffu;
        return sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
    if (exp == 31) return sign | 0x7f800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}
double f16_to_double(uint16_t h) {
    return static_cast<double>(float_of_bits(f16_to_f32_bits(h)));
}
bool is_nan_half(uint16_t h) {
    return ((h >> 10) & 0x1fu) == 31 && (h & 0x3ffu) != 0;
}
// Independent binary32 -> binary16 model, matching the IEEE RNE/RTZ rules
// (including RTZ finite overflow to the largest finite magnitude).
uint16_t ref_f32_to_f16(uint32_t x, bool rtz) {
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0) return static_cast<uint16_t>(sign);
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u);
    }
    const int e = static_cast<int>(exp) - 112;
    if (e < -10) return static_cast<uint16_t>(sign);
    if (e <= 0) {
        mant |= 0x800000u;
        const int sh = 14 - e;
        uint32_t half = mant >> sh;
        if (!rtz) {
            const uint32_t rem = mant & ((1u << sh) - 1u);
            const uint32_t halfway = 1u << (sh - 1);
            if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }
    if (e <= 30) {
        uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
        if (!rtz) {
            const uint32_t rem = mant & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
        }
        return static_cast<uint16_t>(sign | (half & 0xffffu));
    }
    return static_cast<uint16_t>(sign | (rtz ? 0x7bffu : 0x7c00u));
}
uint16_t encode_half(double v) {
    return ref_f32_to_f16(bits_of_float(static_cast<float>(v)), false);
}
float u32_as_float(uint32_t v) {
    float f = 0;
    std::memcpy(&f, &v, 4);
    return f;
}

struct DeviceConfig {
    bool storage_buffer = true;
    bool uniform_storage_buffer = true;
    bool storage_push_constant = true;
    bool storage_input_output = true;
    bool shader_float16 = true;
    bool shader_int16 = true;
};

VkResult create_device_raw(VkPhysicalDevice phys, const DeviceConfig& cfg,
                           VkDevice* out) {
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8.shaderFloat16 = cfg.shader_float16 ? VK_TRUE : VK_FALSE;
    f16i8.shaderInt8 = VK_FALSE;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16.storageBuffer16BitAccess =
        cfg.storage_buffer ? VK_TRUE : VK_FALSE;
    s16.uniformAndStorageBuffer16BitAccess =
        cfg.uniform_storage_buffer ? VK_TRUE : VK_FALSE;
    s16.storagePushConstant16 =
        cfg.storage_push_constant ? VK_TRUE : VK_FALSE;
    s16.storageInputOutput16 =
        cfg.storage_input_output ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.features.shaderInt16 = cfg.shader_int16 ? VK_TRUE : VK_FALSE;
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
    return vkCreateDevice(phys, &dci, nullptr, out);
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with no live objects");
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
        DeviceConfig all;
        VkResult r = create_device_raw(phys, all, &device);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: main device create -> %d\n",
                         static_cast<int>(r));
            return false;
        }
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

struct Pipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

void destroy_pipe(VkDevice dev, Pipe* p) {
    if (p->pipeline) vkDestroyPipeline(dev, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(dev, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(dev, p->layout, nullptr);
    if (p->dsl) vkDestroyDescriptorSetLayout(dev, p->dsl, nullptr);
    *p = Pipe{};
}

VkResult create_compute_pipe(VkDevice dev, const std::string& spv_name,
                             const std::vector<VkDescriptorType>& types,
                             uint32_t push_size, Pipe* p) {
    *p = Pipe{};
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = types[i];
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(binds.size());
    sli.pBindings = binds.data();
    VkResult r = vkCreateDescriptorSetLayout(dev, &sli, nullptr, &p->dsl);
    if (r != VK_SUCCESS) return r;
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_size;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->dsl;
    pli.pushConstantRangeCount = push_size ? 1u : 0u;
    pli.pPushConstantRanges = push_size ? &pcr : nullptr;
    r = vkCreatePipelineLayout(dev, &pli, nullptr, &p->layout);
    if (r != VK_SUCCESS) {
        destroy_pipe(dev, p);
        return r;
    }
    std::vector<VkDescriptorPoolSize> sizes;
    for (VkDescriptorType t : types) {
        bool found = false;
        for (auto& e : sizes)
            if (e.type == t) {
                e.descriptorCount += 4;
                found = true;
            }
        if (!found) sizes.push_back({t, 4});
    }
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    dpi.pPoolSizes = sizes.data();
    r = vkCreateDescriptorPool(dev, &dpi, nullptr, &p->pool);
    if (r != VK_SUCCESS) {
        destroy_pipe(dev, p);
        return r;
    }
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = p->pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p->dsl;
    r = vkAllocateDescriptorSets(dev, &dai, &p->set);
    if (r != VK_SUCCESS) {
        destroy_pipe(dev, p);
        return r;
    }
    const std::string path = g_spv_dir + "/" + spv_name;
    std::vector<uint8_t> blob = read_file_bytes(path);
    if (blob.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
        destroy_pipe(dev, p);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule module = VK_NULL_HANDLE;
    r = vkCreateShaderModule(dev, &smi, nullptr, &module);
    if (r != VK_SUCCESS) {
        destroy_pipe(dev, p);
        return r;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                 &p->pipeline);
    vkDestroyShaderModule(dev, module, nullptr);
    if (r != VK_SUCCESS) destroy_pipe(dev, p);
    return r;
}

void write_buffer_desc(Ctx& ctx, Pipe& p, uint32_t binding,
                       VkDescriptorType type, const Buffer& b,
                       VkDeviceSize range = 0) {
    VkDescriptorBufferInfo bi{b.buffer, 0, range ? range : b.size};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

bool run_dispatch(Ctx& ctx, Pipe& p, uint32_t groups,
                  const void* push = nullptr, uint32_t push_size = 0) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
                            0, 1, &p.set, 0, nullptr);
    if (push && push_size)
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           push_size, push);
    vkCmdDispatch(ctx.cb, groups, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool compile_ok(const std::string& name, aurora::CompileResult* out,
                std::string* err) {
    const std::string path = g_spv_dir + "/" + name;
    std::vector<uint8_t> blob = read_file_bytes(path);
    if (blob.empty()) {
        *err = "cannot read " + path;
        return false;
    }
    *out = aurora::compile_spirv(blob.data(), blob.size(), {});
    if (!out->ok) {
        *err = out->error;
        return false;
    }
    return true;
}

bool test_features_and_compile() {
    bool ok = true;
    // Feature queries advertise all four 16-bit storage bits in both the flat
    // VkPhysicalDevice16BitStorageFeatures and the Vulkan 1.1 aggregate.
    VkPhysicalDevice16BitStorageFeatures q16{};
    q16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceVulkan11Features q11{};
    q11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    q11.pNext = &q16;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q11;
    // Need an instance for the query; create a temporary one through Ctx.
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        EXPECT(false, "temporary instance for feature query");
        return false;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (count == 1) vkEnumeratePhysicalDevices(inst, &count, &phys);
    if (phys) vkGetPhysicalDeviceFeatures2(phys, &qf2);
    EXPECT(phys != VK_NULL_HANDLE, "feature query physical device");
    EXPECT(q16.storageBuffer16BitAccess == VK_TRUE &&
               q16.uniformAndStorageBuffer16BitAccess == VK_TRUE &&
               q16.storagePushConstant16 == VK_TRUE &&
               q16.storageInputOutput16 == VK_TRUE,
           "flat 16-bit storage features advertised");
    EXPECT(q11.storageBuffer16BitAccess == VK_TRUE &&
               q11.uniformAndStorageBuffer16BitAccess == VK_TRUE &&
               q11.storagePushConstant16 == VK_TRUE &&
               q11.storageInputOutput16 == VK_TRUE,
           "Vulkan11 aggregate advertises 16-bit storage features");

    // Device creation through VkPhysicalDeviceVulkan11Features.
    if (phys) {
        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11.storageBuffer16BitAccess = VK_TRUE;
        v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        v11.storagePushConstant16 = VK_TRUE;
        v11.storageInputOutput16 = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &v11;
        f2.features.shaderInt16 = VK_TRUE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &f2;
        VkDevice dev = VK_NULL_HANDLE;
        const VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
        EXPECT(r == VK_SUCCESS,
               "Vulkan11Features enables all four 16-bit storage bits");
        if (dev) vkDestroyDevice(dev, nullptr);
    }
    if (inst) vkDestroyInstance(inst, nullptr);

    auto positive = [&](const char* name, aurora::CompileResult* cr) {
        std::string err;
        const bool good = compile_ok(name, cr, &err);
        EXPECT(good, (std::string("compile ") + name + ": " + err).c_str());
        return good;
    };
    aurora::CompileResult round, ubo, pc, compute, io;
    if (positive("storage16_round.comp.spv", &round)) {
        EXPECT(round.uses_storage_buffer_16bit_access &&
                   !round.uses_uniform_and_storage_buffer_16bit_access &&
                   !round.uses_storage_push_constant_16 &&
                   !round.uses_storage_input_output_16,
               "round shader requires only StorageBuffer16BitAccess");
        EXPECT(!round.uses_int16_capability &&
                   !round.uses_float16_capability,
               "storage-only shader needs no Int16/Float16 capability");
    }
    if (positive("storage16_ubo_only.comp.spv", &ubo)) {
        EXPECT(!ubo.uses_storage_buffer_16bit_access &&
                   ubo.uses_uniform_and_storage_buffer_16bit_access &&
                   !ubo.uses_storage_push_constant_16 &&
                   !ubo.uses_storage_input_output_16,
               "ubo shader requires only UniformAndStorageBuffer16BitAccess");
    }
    if (positive("storage16_pc_only.comp.spv", &pc)) {
        EXPECT(!pc.uses_storage_buffer_16bit_access &&
                   !pc.uses_uniform_and_storage_buffer_16bit_access &&
                   pc.uses_storage_push_constant_16 &&
                   !pc.uses_storage_input_output_16,
               "push shader requires only StoragePushConstant16");
    }
    if (positive("storage16_compute.comp.spv", &compute)) {
        EXPECT(compute.uses_storage_buffer_16bit_access &&
                   compute.uses_uniform_and_storage_buffer_16bit_access &&
                   compute.uses_storage_push_constant_16 &&
                   !compute.uses_storage_input_output_16,
               "compute shader records all three storage classes");
        EXPECT(compute.uses_int16_capability &&
                   compute.uses_float16_capability,
               "compute shader records Int16/Float16 capabilities");
    }
    if (positive("io16_flat.vert.spv", &io)) {
        EXPECT(io.uses_storage_input_output_16,
               "io16 vertex shader records StorageInputOutput16");
        EXPECT(io.graphics.vertex_outputs.size() == 10,
               "io16 vertex metadata preserved");
    }

    struct Neg {
        const char* file;
        const char* needle;
        const char* label;
    };
    const Neg negatives[] = {
        {"storage16_bad_nocap_ssbo.comp.spv",
         "StorageBuffer16BitAccess capability",
         "missing StorageBuffer16BitAccess capability rejected"},
        {"storage16_bad_nocap_ubo.comp.spv",
         "UniformAndStorageBuffer16BitAccess capability",
         "missing UniformAndStorageBuffer16BitAccess capability rejected"},
        {"storage16_bad_nocap_pc.comp.spv",
         "StoragePushConstant16 capability",
         "missing StoragePushConstant16 capability rejected"},
        {"storage16_bad_nocap_type.comp.spv",
         "16-bit float type requires SPIR-V Float16 or a 16-bit storage "
         "capability",
         "16-bit type without any capability rejected"},
        {"storage16_bad_rtp.comp.spv",
         "FPRoundingMode 2 is not supported",
         "unsupported FPRoundingMode RTP rejected"},
        {"storage16_bad_noext.comp.spv",
         "SPV_KHR_16bit_storage",
         "16-bit storage capability without extension on SPIR-V 1.0 rejected"},
        {"storage16_bad_ssbo_offset.comp.spv",
         "is not aligned to 4",
         "misaligned std430 16-bit vector member rejected"},
        {"storage16_bad_ubo_stride.comp.spv",
         "ArrayStride 2 is not aligned to 16",
         "std140 16-bit array stride mismatch rejected"},
        {"io16_bad_nocap.vert.spv",
         "StorageInputOutput16 capability",
         "missing StorageInputOutput16 capability rejected"},
    };
    for (const Neg& n : negatives) {
        aurora::CompileResult cr;
        std::string err;
        const bool good = compile_ok(n.file, &cr, &err);
        if (good) {
            std::fprintf(stderr, "FAIL: negative %s compiled\n", n.file);
            ++g_failures;
            ok = false;
            continue;
        }
        if (err.find(n.needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL: %s diagnostic '%s' missing '%s'\n",
                         n.label, err.c_str(), n.needle);
            ++g_failures;
            ok = false;
        }
    }
    if (ok)
        std::printf("storage16: features/capabilities/negatives PASS\n");
    return ok;
}

void expect_pipe(const Ctx& ctx, const DeviceConfig& cfg, const char* shader,
                 const std::vector<VkDescriptorType>& types,
                 uint32_t push_size, VkResult expected, const char* label) {
    VkDevice dev = VK_NULL_HANDLE;
    const VkResult dr = create_device_raw(ctx.phys, cfg, &dev);
    EXPECT(dr == VK_SUCCESS, (std::string(label) + ": device create").c_str());
    if (dr != VK_SUCCESS) return;
    Pipe p;
    const VkResult r =
        create_compute_pipe(dev, shader, types, push_size, &p);
    if (r != expected) {
        std::fprintf(stderr,
                     "FAIL: %s: pipeline result %d, expected %d\n", label,
                     static_cast<int>(r), static_cast<int>(expected));
        ++g_failures;
    }
    destroy_pipe(dev, &p);
    vkDestroyDevice(dev, nullptr);
}

bool test_feature_gating(const Ctx& ctx) {
    const std::vector<VkDescriptorType> buf_pair{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    const std::vector<VkDescriptorType> ubo_buf{
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    const std::vector<VkDescriptorType> out_buf{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    const std::vector<VkDescriptorType> compute_types{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};

    DeviceConfig sb_only;
    sb_only.storage_buffer = true;
    sb_only.uniform_storage_buffer = false;
    sb_only.storage_push_constant = false;
    sb_only.storage_input_output = false;
    sb_only.shader_float16 = false;
    sb_only.shader_int16 = false;
    expect_pipe(ctx, sb_only, "storage16_round.comp.spv", buf_pair, 0,
                VK_SUCCESS,
                "StorageBuffer16BitAccess alone runs storage-only kernel");

    DeviceConfig none{};
    none.storage_buffer = none.uniform_storage_buffer =
        none.storage_push_constant = none.storage_input_output = false;
    none.shader_float16 = none.shader_int16 = false;
    expect_pipe(ctx, none, "storage16_round.comp.spv", buf_pair, 0,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "storageBuffer16BitAccess disabled rejects StorageBuffer16");
    expect_pipe(ctx, none, "storage16_ubo_only.comp.spv", ubo_buf, 0,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "uniformAndStorageBuffer16BitAccess disabled rejects Uniform16");
    expect_pipe(ctx, none, "storage16_pc_only.comp.spv", out_buf, 4,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "storagePushConstant16 disabled rejects PushConstant16");

    DeviceConfig ub_only = none;
    ub_only.uniform_storage_buffer = true;
    expect_pipe(ctx, ub_only, "storage16_ubo_only.comp.spv", ubo_buf, 0,
                VK_SUCCESS, "Uniform16 works without storageBuffer16BitAccess");
    DeviceConfig pc_only = none;
    pc_only.storage_push_constant = true;
    expect_pipe(ctx, pc_only, "storage16_pc_only.comp.spv", out_buf, 4,
                VK_SUCCESS,
                "PushConstant16 works without other 16-bit storage features");
    expect_pipe(ctx, pc_only, "storage16_ubo_only.comp.spv", ubo_buf, 0,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "Uniform16 rejected with only PushConstant16 enabled");

    DeviceConfig all;
    expect_pipe(ctx, all, "storage16_compute.comp.spv", compute_types, 32,
                VK_SUCCESS, "all 16-bit storage + scalar features accept "
                            "compute kernel");
    DeviceConfig no_sb = all;
    no_sb.storage_buffer = false;
    expect_pipe(ctx, no_sb, "storage16_compute.comp.spv", compute_types, 32,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "compute kernel gated on storageBuffer16BitAccess");
    DeviceConfig no_ub = all;
    no_ub.uniform_storage_buffer = false;
    expect_pipe(ctx, no_ub, "storage16_compute.comp.spv", compute_types, 32,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "compute kernel gated on uniformAndStorageBuffer16BitAccess");
    DeviceConfig no_pc = all;
    no_pc.storage_push_constant = false;
    expect_pipe(ctx, no_pc, "storage16_compute.comp.spv", compute_types, 32,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "compute kernel gated on storagePushConstant16");
    DeviceConfig no_f16 = all;
    no_f16.shader_float16 = false;
    expect_pipe(ctx, no_f16, "storage16_compute.comp.spv", compute_types, 32,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "compute kernel gated on shaderFloat16 capability");
    DeviceConfig no_i16 = all;
    no_i16.shader_int16 = false;
    expect_pipe(ctx, no_i16, "storage16_compute.comp.spv", compute_types, 32,
                VK_ERROR_FEATURE_NOT_PRESENT,
                "compute kernel gated on shaderInt16 capability");
    if (g_failures == 0)
        std::printf("storage16: feature gating PASS\n");
    return g_failures == 0;
}

bool test_rounding_dispatch(Ctx& ctx) {
    Pipe p;
    if (create_compute_pipe(ctx.device, "storage16_round.comp.spv",
                            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            0, &p) != VK_SUCCESS) {
        EXPECT(false, "round pipeline create");
        destroy_pipe(ctx.device, &p);
        return false;
    }
    Buffer in, out;
    if (!make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in) ||
        !make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out)) {
        destroy_pipe(ctx.device, &p);
        return false;
    }
    float* f = static_cast<float*>(in.mapped);
    f[0] = 0.0f;
    f[1] = -0.0f;
    f[2] = INFINITY;
    f[3] = -INFINITY;
    f[4] = NAN;
    f[5] = -NAN;
    f[6] = 1.0f;
    f[7] = -1.0f;
    f[8] = 1.0f + 1.0f / 2048.0f;
    f[9] = 1.0f + 3.0f / 2048.0f;
    f[10] = 1.0f + 1.0f / 1024.0f + 1.0f / 2048.0f;
    f[11] = 65504.0f;
    f[12] = 65519.0f;
    f[13] = 65520.0f;
    f[14] = 70000.0f;
    f[15] = -70000.0f;
    f[16] = std::ldexp(1.0f, -24);
    f[17] = std::ldexp(1.0f, -25);
    f[18] = std::ldexp(1.0f, -14);
    f[19] = std::ldexp(1.0f, -15);
    f[20] = std::ldexp(1.0f, -24) * 1.5f;
    f[21] = std::ldexp(1.0f, -127);
    f[22] = std::ldexp(1.0f, -100);
    f[23] = 123.456789f;
    f[24] = -123.456789f;
    for (int i = 25; i < 32; ++i)
        f[i] = static_cast<float>(i - 28) * 37.37f + 0.1234567f;
    write_buffer_desc(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, in);
    write_buffer_desc(ctx, p, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out);
    bool ok = run_dispatch(ctx, p, 1);
    EXPECT(ok, "round kernel dispatch");
    const uint8_t* ob = static_cast<const uint8_t*>(out.mapped);
    int mismatches = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const bool rtz = mode == 1;
        for (int i = 0; i < 32; ++i) {
            const uint16_t got = get_u16(ob + mode * 64 + 2 * i);
            const uint16_t want = ref_f32_to_f16(bits_of_float(f[i]), rtz);
            bool same = got == want;
            if (is_nan_half(got) && is_nan_half(want)) same = true;
            if (!same) {
                if (mismatches < 8)
                    std::fprintf(stderr,
                                 "FAIL: round %s lane %d in=%#x got=%#x "
                                 "want=%#x\n",
                                 rtz ? "RTZ" : "RTE", i,
                                 bits_of_float(f[i]), got, want);
                ++mismatches;
            }
        }
    }
    EXPECT(mismatches == 0, "RTE/RTZ binary16 conversion exact");
    if (ok && mismatches == 0) {
        write_dump("storage16_round.bin", ob, 128);
        std::printf("storage16: FPRoundingMode RTE/RTZ exact\n");
    }
    destroy_buffer(ctx, &in);
    destroy_buffer(ctx, &out);
    destroy_pipe(ctx.device, &p);
    return ok && mismatches == 0;
}

int16_t get_s16(const uint8_t* p) {
    return static_cast<int16_t>(get_u16(p));
}

bool test_compute_dispatch(Ctx& ctx) {
    Pipe p;
    const std::vector<VkDescriptorType> types{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    if (create_compute_pipe(ctx.device, "storage16_compute.comp.spv", types,
                            32, &p) != VK_SUCCESS) {
        EXPECT(false, "storage16 compute pipeline create");
        destroy_pipe(ctx.device, &p);
        return false;
    }
    Buffer in, ubo, out32, out16;
    if (!make_buffer(ctx, 1280, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in) ||
        !make_buffer(ctx, 160, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo) ||
        !make_buffer(ctx, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out32) ||
        !make_buffer(ctx, 832, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out16)) {
        destroy_pipe(ctx.device, &p);
        return false;
    }
    uint8_t* ip = static_cast<uint8_t*>(in.mapped);
    uint8_t* up = static_cast<uint8_t*>(ubo.mapped);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        put_u16(ip + 0 + 2 * lane, encode_half(-4.0 + 0.25 * lane));
        put_u16(ip + 64 + 2 * lane,
                static_cast<uint16_t>(static_cast<int16_t>(-1200 +
                                                           73 * int(lane))));
        put_u16(ip + 128 + 2 * lane,
                static_cast<uint16_t>(50000u + 541u * lane));
        put_u16(ip + 192 + 4 * lane, encode_half(0.5 * lane - 7.5));
        put_u16(ip + 192 + 4 * lane + 2, encode_half(10.0 - 0.375 * lane));
        const int16_t iv[4] = {
            static_cast<int16_t>(-300 + 11 * int(lane)),
            static_cast<int16_t>(200 - 13 * int(lane)),
            static_cast<int16_t>(17 * int(lane) - 500),
            static_cast<int16_t>(1000 - 23 * int(lane))};
        for (int c = 0; c < 4; ++c)
            put_u16(ip + 320 + 8 * lane + 2 * c,
                    static_cast<uint16_t>(iv[c]));
        put_u16(ip + 576 + 8 * lane, encode_half(1.0 + 0.125 * lane));
        put_u16(ip + 576 + 8 * lane + 2, encode_half(-2.0 - 0.25 * lane));
        put_u16(ip + 576 + 8 * lane + 4, encode_half(4.0 - 0.125 * lane));
        put_u16(ip + 576 + 8 * lane + 6, encode_half(0.5 + 0.0625 * lane));
        const uint32_t nb = 832 + 12 * lane;
        put_u16(ip + nb, encode_half(2.0 + 0.5 * lane));
        put_u16(ip + nb + 2,
                static_cast<uint16_t>(static_cast<int16_t>(3000 -
                                                           37 * int(lane))));
        put_u16(ip + nb + 4,
                static_cast<uint16_t>(100u + 777u * lane));
        put_u16(ip + nb + 8, encode_half(-1.5 + 0.25 * lane));
        put_u16(ip + nb + 10, encode_half(6.0 - 0.125 * lane));
    }
    for (uint32_t k = 0; k < 4; ++k) {
        put_u16(up + 16 * k, encode_half(-2.0 + 1.5 * k));
        put_u16(up + 64 + 16 * k, encode_half(0.25 + k));
        put_u16(up + 64 + 16 * k + 2, encode_half(-3.0 - 0.5 * k));
    }
    put_u16(up + 128, static_cast<uint16_t>(static_cast<int16_t>(-2048)));
    put_u16(up + 130, 60000u);
    put_u16(up + 132, encode_half(1.25));
    put_u16(up + 134, encode_half(-1.75));
    const int16_t uivv[4] = {-1000, 2000, -3000, 4000};
    for (int c = 0; c < 4; ++c)
        put_u16(up + 136 + 2 * c, static_cast<uint16_t>(uivv[c]));
    uint8_t push[32] = {};
    put_u16(push + 0, static_cast<uint16_t>(static_cast<int16_t>(-1234)));
    put_u16(push + 2, 54321u);
    put_u16(push + 4, encode_half(2.5));
    put_u16(push + 6, encode_half(-1.25));
    put_u16(push + 8, encode_half(0.125));
    put_u16(push + 10, encode_half(-0.5));
    for (uint32_t k = 0; k < 8; ++k)
        put_u16(push + 12 + 2 * k,
                static_cast<uint16_t>(static_cast<int16_t>(-800 +
                                                           333 * int(k))));

    write_buffer_desc(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, in);
    write_buffer_desc(ctx, p, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo);
    write_buffer_desc(ctx, p, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out32);
    write_buffer_desc(ctx, p, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out16);
    bool ok = run_dispatch(ctx, p, 1, push, 32);
    EXPECT(ok, "storage16 compute dispatch");
    const uint32_t* o32 = static_cast<const uint32_t*>(out32.mapped);
    const uint8_t* o16 = static_cast<const uint8_t*>(out16.mapped);
    int mismatches = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t base = lane * 32;
        const uint16_t hbits = get_u16(ip + 0 + 2 * lane);
        const int16_t ival = get_s16(ip + 64 + 2 * lane);
        const uint16_t uval = get_u16(ip + 128 + 2 * lane);
        const uint16_t hvx = get_u16(ip + 192 + 4 * lane);
        const uint16_t hvy = get_u16(ip + 192 + 4 * lane + 2);
        int16_t iv[4];
        for (int c = 0; c < 4; ++c)
            iv[c] = get_s16(ip + 320 + 8 * lane + 2 * c);
        const uint16_t m0 = get_u16(ip + 576 + 8 * lane);
        const uint16_t m1 = get_u16(ip + 576 + 8 * lane + 2);
        const uint16_t m2 = get_u16(ip + 576 + 8 * lane + 4);
        const uint16_t m3 = get_u16(ip + 576 + 8 * lane + 6);
        const uint32_t nb = 832 + 12 * lane;
        const uint16_t nh = get_u16(ip + nb);
        const int16_t ns = get_s16(ip + nb + 2);
        const uint16_t nu = get_u16(ip + nb + 4);
        const uint16_t nvx = get_u16(ip + nb + 8);
        const uint16_t nvy = get_u16(ip + nb + 10);
        const uint32_t ui = lane & 3u;
        const uint16_t uh = get_u16(up + 16 * ui);
        const uint16_t uvx = get_u16(up + 64 + 16 * ui);
        const uint16_t uvy = get_u16(up + 64 + 16 * ui + 2);
        const int16_t us = get_s16(up + 128);
        const uint16_t uu = get_u16(up + 130);
        const uint16_t uvvx = get_u16(up + 132);
        const uint16_t uvvy = get_u16(up + 134);
        int16_t uivv[4];
        for (int c = 0; c < 4; ++c)
            uivv[c] = get_s16(up + 136 + 2 * c);
        const int16_t pa = get_s16(push + 0);
        const uint16_t pb = get_u16(push + 2);
        const uint16_t pcbits = get_u16(push + 4);
        const uint16_t pd = get_u16(push + 6);
        const uint16_t pvx = get_u16(push + 8);
        const uint16_t pvy = get_u16(push + 10);
        const int16_t pa_i = get_s16(push + 12 + 2 * ((lane * 3u) & 7u));

        uint32_t want[32];
        want[0] = hbits;
        want[1] = static_cast<uint32_t>(static_cast<int32_t>(ival));
        want[2] = uval;
        want[3] = uint32_t(hvx) | (uint32_t(hvy) << 16);
        for (int c = 0; c < 4; ++c)
            want[4 + c] = static_cast<uint32_t>(static_cast<int32_t>(iv[c]));
        want[8] = uint32_t(m0) | (uint32_t(m1) << 16);
        want[9] = uint32_t(m2) | (uint32_t(m3) << 16);
        want[10] = nh;
        want[11] = static_cast<uint32_t>(static_cast<int32_t>(ns));
        want[12] = nu;
        want[13] = uint32_t(nvx) | (uint32_t(nvy) << 16);
        want[14] = uh;
        want[15] = uint32_t(uvx) | (uint32_t(uvy) << 16);
        want[16] = static_cast<uint32_t>(static_cast<int32_t>(us));
        want[17] = uu;
        want[18] = uint32_t(uvvx) | (uint32_t(uvvy) << 16);
        for (int c = 0; c < 4; ++c)
            want[19 + c] =
                static_cast<uint32_t>(static_cast<int32_t>(uivv[c]));
        want[23] = static_cast<uint32_t>(static_cast<int32_t>(pa));
        want[24] = pb;
        want[25] = uint32_t(pcbits) | (uint32_t(pd) << 16);
        want[26] = uint32_t(pvx) | (uint32_t(pvy) << 16);
        want[27] = static_cast<uint32_t>(static_cast<int32_t>(pa_i));
        want[28] = bits_of_float(
            float_of_bits(f16_to_f32_bits(hbits)));
        want[29] = bits_of_float(
            float_of_bits(f16_to_f32_bits(pcbits)));
        want[30] = bits_of_float(static_cast<float>(
            static_cast<int32_t>(ival)));
        want[31] = bits_of_float(static_cast<float>(uval));
        for (int c = 0; c < 32; ++c) {
            if (o32[base + c] != want[c]) {
                if (mismatches < 8)
                    std::fprintf(stderr,
                                 "FAIL: compute lane %u out[%d] got %#x "
                                 "want %#x\n",
                                 lane, c, o32[base + c], want[c]);
                ++mismatches;
            }
        }
        const uint32_t got16[4] = {get_u16(o16 + 0 + 2 * lane),
                                   get_u16(o16 + 64 + 2 * lane),
                                   get_u16(o16 + 128 + 2 * lane),
                                   get_u16(o16 + 192 + 4 * lane)};
        const uint16_t want16v[4] = {hbits,
                                     static_cast<uint16_t>(ival),
                                     uval,
                                     hbits};
        for (int c = 0; c < 4; ++c) {
            if (got16[c] != want16v[c]) {
                if (mismatches < 8)
                    std::fprintf(stderr,
                                 "FAIL: compute lane %u out16[%d] got %#x "
                                 "want %#x\n",
                                 lane, c, got16[c], want16v[c]);
                ++mismatches;
            }
        }
        // out16.v[i].y comes from hv.x; the packed vector output is checked
        // through the scalar fields above plus the second component here.
        const uint16_t got_vy = get_u16(o16 + 192 + 4 * lane + 2);
        if (got_vy != hvx) {
            if (mismatches < 8)
                std::fprintf(stderr,
                             "FAIL: compute lane %u out16.v.y got %#x "
                             "want %#x\n",
                             lane, got_vy, hvx);
            ++mismatches;
        }
        const uint16_t hv_out[2] = {get_u16(o16 + 320 + 4 * lane),
                                    get_u16(o16 + 320 + 4 * lane + 2)};
        if (hv_out[0] != hvx || hv_out[1] != hvy) {
            if (mismatches < 8)
                std::fprintf(stderr,
                             "FAIL: compute lane %u out16.hv got %#x/%#x "
                             "want %#x/%#x\n",
                             lane, hv_out[0], hv_out[1], hvx, hvy);
            ++mismatches;
        }
        const uint16_t mm_out[4] = {get_u16(o16 + 448 + 8 * lane),
                                    get_u16(o16 + 448 + 8 * lane + 2),
                                    get_u16(o16 + 448 + 8 * lane + 4),
                                    get_u16(o16 + 448 + 8 * lane + 6)};
        const uint16_t mm_want[4] = {m0, m1, m2, m3};
        for (int c = 0; c < 4; ++c) {
            if (mm_out[c] != mm_want[c]) {
                if (mismatches < 8)
                    std::fprintf(stderr,
                                 "FAIL: compute lane %u out16.mm[%d] got %#x "
                                 "want %#x\n",
                                 lane, c, mm_out[c], mm_want[c]);
                ++mismatches;
            }
        }
        const uint16_t pv_out[2] = {get_u16(o16 + 704 + 4 * lane),
                                    get_u16(o16 + 704 + 4 * lane + 2)};
        if (pv_out[0] != pvx || pv_out[1] != pvy) {
            if (mismatches < 8)
                std::fprintf(stderr,
                             "FAIL: compute lane %u out16.pv got %#x/%#x "
                             "want %#x/%#x\n",
                             lane, pv_out[0], pv_out[1], pvx, pvy);
            ++mismatches;
        }
    }
    EXPECT(mismatches == 0, "storage16 compute SSBO/UBO/push outputs exact");
    if (ok && mismatches == 0) {
        write_dump("storage16_compute_out32.bin", o32, 4096);
        write_dump("storage16_compute_out16.bin", o16, 832);
        std::printf("storage16: compute SSBO/UBO/push exact\n");
    }
    destroy_buffer(ctx, &in);
    destroy_buffer(ctx, &ubo);
    destroy_buffer(ctx, &out32);
    destroy_buffer(ctx, &out16);
    destroy_pipe(ctx.device, &p);
    return ok && mismatches == 0;
}

}  // namespace

int main() {
    g_spv_dir = AURORA_SPV_DIR;
    if (const char* out = std::getenv("AURORA_VK_STORAGE16_OUT")) {
        g_outdir = out;
        mkdir(g_outdir.c_str(), 0777);
    }
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_storage16: context init failed\n");
        return 1;
    }
    bool ok = true;
    ok = test_features_and_compile() && ok;
    ok = test_feature_gating(ctx) && ok;
    ok = test_rounding_dispatch(ctx) && ok;
    ok = test_compute_dispatch(ctx) && ok;
    ctx.destroy();
    if (!ok || g_failures != 0) {
        std::fprintf(stderr, "test_storage16: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_storage16: PASS\n");
    return 0;
}
