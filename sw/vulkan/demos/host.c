// Aurora Vulkan compute demo.
//
// Runs a real SPIR-V compute shader through the system Vulkan loader on the
// Aurora ICD:
//
//   phase 1: vecadd over 1024 floats using three SSBOs + push constants, or
//            a plain 16x16x16 FP32 GEMM (C = A*B) with the same SSBOs
//   phase 2: vkCmdFillBuffer / vkCmdUpdateBuffer / vkCmdCopyBuffer round trip
//
// Build: cmake (see sw/vulkan/README.md)
// Run:   VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
#include <vulkan/vulkan.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 1024
#define BUF_BYTES (N * sizeof(float))
#define CHECK(expr)                                                          \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s -> VkResult %d (%s:%d)\n", #expr,      \
                    (int)_r, __FILE__, __LINE__);                            \
            fail_cleanup();                                                  \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static VkInstance g_instance;
static VkDevice g_device;
static VkPhysicalDevice g_phys;
static VkBuffer g_buffers[3];
static VkDeviceMemory g_memories[3];
static VkDescriptorSetLayout g_dsl;
static VkPipelineLayout g_pl;
static VkShaderModule g_sm;
static VkPipeline g_pipeline;
static VkDescriptorPool g_dpool;
static VkDescriptorSet g_dset;
static VkCommandPool g_cpool;
static VkCommandBuffer g_cbuf;

static void fail_cleanup(void) {
    if (g_instance) {
        vkDestroyInstance(g_instance, NULL);
        g_instance = VK_NULL_HANDLE;
    }
}

static uint32_t* read_file(const char* path, size_t* size_out) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open shader '%s'\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0 || (n % 4) != 0) {
        fclose(f);
        fprintf(stderr, "shader '%s' is not a SPIR-V word stream\n", path);
        return NULL;
    }
    uint32_t* data = (uint32_t*)malloc((size_t)n);
    if (!data) {
        fclose(f);
        return NULL;
    }
    if (fread(data, 1, (size_t)n, f) != (size_t)n) {
        free(data);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *size_out = (size_t)n;
    return data;
}

static void print_device_info(void) {
    uint32_t count = 0;
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, NULL));
    VkPhysicalDevice devs[4] = {0};
    if (count > 4) count = 4;
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, devs));
    if (count == 0) {
        fprintf(stderr, "FAIL: no Vulkan physical devices\n");
        exit(1);
    }
    g_phys = devs[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_phys, &props);
    printf("physical device: %s\n", props.deviceName);
    printf("apiVersion: %u.%u.%u, driverVersion: 0x%08x\n",
           VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion), props.driverVersion);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qf_count, NULL);
    VkQueueFamilyProperties qf[4] = {0};
    if (qf_count > 4) qf_count = 4;
    vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &qf_count, qf);
    printf("queue families: %u (first: %u queue(s), flags 0x%x)\n", qf_count,
           qf[0].queueCount, qf[0].queueFlags);
    if (qf_count == 0 || !(qf[0].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        fprintf(stderr, "FAIL: no compute queue family\n");
        exit(1);
    }
}

static VkBuffer create_buffer(VkDeviceSize size, VkDeviceMemory* mem_out) {
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    CHECK(vkCreateBuffer(g_device, &bi, NULL, &buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_device, buf, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;  // the only type: host visible + coherent
    VkDeviceMemory mem = VK_NULL_HANDLE;
    CHECK(vkAllocateMemory(g_device, &ai, NULL, &mem));
    CHECK(vkBindBufferMemory(g_device, buf, mem, 0));
    *mem_out = mem;
    return buf;
}

static void* map_memory(VkDeviceMemory mem, VkDeviceSize size) {
    void* p = NULL;
    CHECK(vkMapMemory(g_device, mem, 0, size, 0, &p));
    return p;
}

static void create_descriptors(uint32_t binding_count) {
    VkDescriptorSetLayoutBinding bindings[3];
    memset(bindings, 0, sizeof bindings);
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li;
    memset(&li, 0, sizeof li);
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = binding_count;
    li.pBindings = bindings;
    CHECK(vkCreateDescriptorSetLayout(g_device, &li, NULL, &g_dsl));

    VkPushConstantRange pc;
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = 8;  // uint n; float scale
    VkPipelineLayoutCreateInfo pli;
    memset(&pli, 0, sizeof pli);
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pc;
    CHECK(vkCreatePipelineLayout(g_device, &pli, NULL, &g_pl));

    VkDescriptorPoolSize sizes[1];
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[0].descriptorCount = binding_count;
    VkDescriptorPoolCreateInfo dpi;
    memset(&dpi, 0, sizeof dpi);
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = sizes;
    CHECK(vkCreateDescriptorPool(g_device, &dpi, NULL, &g_dpool));

    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = g_dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_dsl;
    CHECK(vkAllocateDescriptorSets(g_device, &ai, &g_dset));

    VkDescriptorBufferInfo infos[3];
    VkWriteDescriptorSet writes[3];
    memset(infos, 0, sizeof infos);
    memset(writes, 0, sizeof writes);
    for (uint32_t i = 0; i < binding_count; ++i) {
        infos[i].buffer = g_buffers[i];
        infos[i].offset = 0;
        infos[i].range = BUF_BYTES;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = g_dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(g_device, binding_count, writes, 0, NULL);
}

static void create_pipeline(const char* shader_path) {
    size_t spv_size = 0;
    uint32_t* spv = read_file(shader_path, &spv_size);
    if (!spv) exit(1);
    VkShaderModuleCreateInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = spv_size;
    si.pCode = spv;
    VkResult r = vkCreateShaderModule(g_device, &si, NULL, &g_sm);
    free(spv);
    CHECK(r);

    VkComputePipelineCreateInfo ci;
    memset(&ci, 0, sizeof ci);
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = g_sm;
    ci.stage.pName = "main";
    ci.layout = g_pl;
    CHECK(vkCreateComputePipelines(g_device, VK_NULL_HANDLE, 1, &ci, NULL,
                                   &g_pipeline));
}

static void create_command_pool(void) {
    VkCommandPoolCreateInfo cpi;
    memset(&cpi, 0, sizeof cpi);
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex = 0;
    CHECK(vkCreateCommandPool(g_device, &cpi, NULL, &g_cpool));
    VkCommandBufferAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = g_cpool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    CHECK(vkAllocateCommandBuffers(g_device, &ai, &g_cbuf));
}

static VkResult submit_and_wait(void) {
    VkFenceCreateInfo fi;
    memset(&fi, 0, sizeof fi);
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VkResult r = vkCreateFence(g_device, &fi, NULL, &fence);
    if (r != VK_SUCCESS) return r;
    VkSubmitInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cbuf;
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(g_device, 0, 0, &queue);
    r = vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(g_device, 1, &fence, VK_TRUE,
                                             UINT64_C(1000000000));
    if (r == VK_SUCCESS)
        r = vkResetFences(g_device, 1, &fence);  // exercise reset
    vkDestroyFence(g_device, fence, NULL);
    return r;
}

static int run_vecadd(void) {
    // Host-side inputs.
    float* a = (float*)map_memory(g_memories[0], BUF_BYTES);
    float* b = (float*)map_memory(g_memories[1], BUF_BYTES);
    for (uint32_t i = 0; i < N; ++i) {
        a[i] = (float)i;
        b[i] = 1000.0f + (float)i;
    }
    vkUnmapMemory(g_device, g_memories[0]);
    vkUnmapMemory(g_device, g_memories[1]);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cbuf, &bi));
    vkCmdBindPipeline(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    vkCmdBindDescriptorSets(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1,
                            &g_dset, 0, NULL);
    struct {
        uint32_t n;
        float scale;
    } pc = {N, 2.0f};
    vkCmdPushConstants(g_cbuf, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, &pc);
    vkCmdDispatch(g_cbuf, N / 64, 1, 1);
    CHECK(vkEndCommandBuffer(g_cbuf));
    CHECK(submit_and_wait());

    float* c = (float*)map_memory(g_memories[2], BUF_BYTES);
    int failures = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const float expect = 2.0f * (float)i + (1000.0f + (float)i);
        if (c[i] != expect) {
            if (failures < 5)
                fprintf(stderr, "mismatch at %u: got %f expected %f\n", i, c[i],
                        expect);
            ++failures;
        }
    }
    vkUnmapMemory(g_device, g_memories[2]);
    if (failures) {
        fprintf(stderr, "FAIL: vecadd: %d/%d elements wrong\n", failures, N);
        return 1;
    }
    printf("phase 1 vecadd: PASS (%d elements, C = 2*A + B)\n", N);
    return 0;
}

static int run_saxpy(void) {
    // y[i] = 2*x[i] computed by a 4-iteration loop in the shader.
    float* x = (float*)map_memory(g_memories[0], BUF_BYTES);
    float* y = (float*)map_memory(g_memories[1], BUF_BYTES);
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = (float)i;
        y[i] = 0.0f;
    }
    vkUnmapMemory(g_device, g_memories[0]);
    vkUnmapMemory(g_device, g_memories[1]);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cbuf, &bi));
    vkCmdBindPipeline(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    vkCmdBindDescriptorSets(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1,
                            &g_dset, 0, NULL);
    struct {
        uint32_t n;
        float alpha;
    } pc = {N, 2.0f};
    vkCmdPushConstants(g_cbuf, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, &pc);
    vkCmdDispatch(g_cbuf, N / 64, 1, 1);
    CHECK(vkEndCommandBuffer(g_cbuf));
    CHECK(submit_and_wait());

    float* out = (float*)map_memory(g_memories[1], BUF_BYTES);
    int failures = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const float expect = 2.0f * (float)i;
        if (out[i] != expect) {
            if (failures < 5)
                fprintf(stderr, "saxpy mismatch at %u: got %f expected %f\n", i,
                        out[i], expect);
            ++failures;
        }
    }
    vkUnmapMemory(g_device, g_memories[1]);
    if (failures) {
        fprintf(stderr, "FAIL: saxpy: %d/%d elements wrong\n", failures, N);
        return 1;
    }
    printf("phase 1 saxpy loop: PASS (%d elements, y = 2*x)\n", N);
    return 0;
}

// Plain 16x16x16 FP32 GEMM: C = A * B.  The shader uses no cooperative-matrix
// extension; it is the generic Vulkan compute shader path.
#define GEMM_N 16
#define GEMM_ELEMS (GEMM_N * GEMM_N)

static int run_matmul(void) {
    // Small integer-valued inputs make every product and partial sum exactly
    // representable in binary32, so the comparison is exact.
    float* a = (float*)map_memory(g_memories[0], BUF_BYTES);
    float* b = (float*)map_memory(g_memories[1], BUF_BYTES);
    float* c = (float*)map_memory(g_memories[2], BUF_BYTES);
    for (uint32_t i = 0; i < GEMM_ELEMS; ++i) {
        a[i] = (float)((int)(i % 7) - 3);
        b[i] = (float)((int)(i % 5) - 2);
        c[i] = 0.0f;
    }
    vkUnmapMemory(g_device, g_memories[0]);
    vkUnmapMemory(g_device, g_memories[1]);
    vkUnmapMemory(g_device, g_memories[2]);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cbuf, &bi));
    vkCmdBindPipeline(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    vkCmdBindDescriptorSets(g_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1,
                            &g_dset, 0, NULL);
    vkCmdDispatch(g_cbuf, GEMM_ELEMS / 64, 1, 1);
    CHECK(vkEndCommandBuffer(g_cbuf));
    CHECK(submit_and_wait());

    const float* out = (const float*)map_memory(g_memories[2], BUF_BYTES);
    int failures = 0;
    for (uint32_t i = 0; i < GEMM_N; ++i) {
        for (uint32_t j = 0; j < GEMM_N; ++j) {
            float expect = 0.0f;
            for (uint32_t k = 0; k < GEMM_N; ++k) {
                const float av = (float)((int)((i * GEMM_N + k) % 7) - 3);
                const float bv = (float)((int)((k * GEMM_N + j) % 5) - 2);
                expect += av * bv;
            }
            if (out[i * GEMM_N + j] != expect) {
                if (failures < 5)
                    fprintf(stderr,
                            "matmul mismatch at C[%u][%u]: got %f expected %f\n",
                            i, j, out[i * GEMM_N + j], expect);
                ++failures;
            }
        }
    }
    vkUnmapMemory(g_device, g_memories[2]);
    if (failures) {
        fprintf(stderr, "FAIL: matmul: %d/%d elements wrong\n", failures,
                GEMM_ELEMS);
        return 1;
    }
    printf("phase 1 matmul: PASS (%d elements, C = A*B %dx%dx%d)\n",
           GEMM_ELEMS, GEMM_N, GEMM_N, GEMM_N);
    return 0;
}

static int run_transfer(void) {
    const uint32_t pattern[4] = {0x3F800000u, 0x40000000u, 0x40400000u,
                                 0x40800000u};  // 1.0, 2.0, 3.0, 4.0
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cbuf, &bi));
    vkCmdFillBuffer(g_cbuf, g_buffers[2], 0, BUF_BYTES, 0x3F800000u);
    vkCmdUpdateBuffer(g_cbuf, g_buffers[2], 16, sizeof pattern, pattern);
    vkCmdCopyBuffer(g_cbuf, g_buffers[2], g_buffers[0], 1, &(VkBufferCopy){
        .srcOffset = 0, .dstOffset = 0, .size = BUF_BYTES});
    vkCmdPipelineBarrier(g_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 0,
                         NULL);
    CHECK(vkEndCommandBuffer(g_cbuf));
    CHECK(submit_and_wait());

    float* a = (float*)map_memory(g_memories[0], BUF_BYTES);
    int failures = 0;
    for (uint32_t i = 0; i < N; ++i) {
        float expect = 1.0f;
        if (i >= 4 && i < 8) expect = (float)(i - 3);  // 1,2,3,4 at floats 4..7
        if (a[i] != expect) {
            if (failures < 5)
                fprintf(stderr, "transfer mismatch at %u: got %f expected %f\n",
                        i, a[i], expect);
            ++failures;
        }
    }
    vkUnmapMemory(g_device, g_memories[0]);
    if (failures) {
        fprintf(stderr, "FAIL: transfer round trip: %d/%d wrong\n", failures, N);
        return 1;
    }
    printf("phase 2 fill/update/copy: PASS (%d elements)\n", N);
    return 0;
}

int main(int argc, char** argv) {
    const char* shader = argc > 1 ? argv[1] : "shaders/vecadd.spv";
    const int saxpy_mode = argc > 2 && strcmp(argv[2], "saxpy") == 0;
    const int matmul_mode = argc > 2 && strcmp(argv[2], "matmul") == 0;

    VkApplicationInfo app;
    memset(&app, 0, sizeof app);
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-vulkan-demo";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    CHECK(vkCreateInstance(&ici, NULL, &g_instance));

    print_device_info();

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof qci);
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof dci);
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    CHECK(vkCreateDevice(g_phys, &dci, NULL, &g_device));

    for (int i = 0; i < 3; ++i)
        g_buffers[i] = create_buffer(BUF_BYTES, &g_memories[i]);
    create_descriptors(saxpy_mode ? 2 : 3);
    create_pipeline(shader);
    create_command_pool();

    int rc = 0;
    if (saxpy_mode) {
        if (run_saxpy()) rc = 1;
    } else if (matmul_mode) {
        if (run_matmul()) rc = 1;
    } else if (run_vecadd()) {
        rc = 1;
    }
    if (!rc && run_transfer()) rc = 1;

    // Cleanup.
    vkDeviceWaitIdle(g_device);
    vkDestroyCommandPool(g_device, g_cpool, NULL);
    vkDestroyPipeline(g_device, g_pipeline, NULL);
    vkDestroyShaderModule(g_device, g_sm, NULL);
    vkDestroyDescriptorPool(g_device, g_dpool, NULL);
    vkDestroyPipelineLayout(g_device, g_pl, NULL);
    vkDestroyDescriptorSetLayout(g_device, g_dsl, NULL);
    vkDestroyBuffer(g_device, g_buffers[0], NULL);
    vkDestroyBuffer(g_device, g_buffers[1], NULL);
    vkDestroyBuffer(g_device, g_buffers[2], NULL);
    vkFreeMemory(g_device, g_memories[0], NULL);
    vkFreeMemory(g_device, g_memories[1], NULL);
    vkFreeMemory(g_device, g_memories[2], NULL);
    vkDestroyDevice(g_device, NULL);
    vkDestroyInstance(g_instance, NULL);
    g_instance = VK_NULL_HANDLE;
    g_device = VK_NULL_HANDLE;

    if (rc) {
        fprintf(stderr, "demo: FAILED\n");
        return rc;
    }
    printf("demo: PASS\n");
    return 0;
}
