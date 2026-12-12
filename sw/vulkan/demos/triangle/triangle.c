// Aurora Vulkan graphics demo: draw one RGBA8 triangle through the loader.
//
// Runs on the Aurora ICD through the system Vulkan loader:
//   * 256x256 linear RGBA8 colour attachment + image view;
//   * a render pass with loadOp CLEAR and storeOp STORE;
//   * a graphics pipeline consuming triangle.vert.spv / triangle.frag.spv,
//     translated to AISA and executed on RefBackend with a software
//     rasterizer in between;
//   * vkCmdCopyImageToBuffer readback and a from-scratch PNG writer.
// The program asserts a plausible coverage count and the three vertex colours,
// then writes build/vulkan/triangle.png.
//
// Build: cmake (see sw/vulkan/README.md)
// Run:   VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json
//          build/vulkan/aurora_vk_triangle build/vulkan/triangle.png
#include <vulkan/vulkan.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_W 256
#define DEFAULT_H 256
// `AURORA_VK_GRAPHICS_SIZE=<n>` overrides both dimensions (16..1024);
// the RTL tests use 64 to bound the Verilator run.
static int g_width = DEFAULT_W;
static int g_height = DEFAULT_H;

static void read_graphics_size_env(void) {
    const char* env = getenv("AURORA_VK_GRAPHICS_SIZE");
    if (!env || env[0] == '\0') return;
    char* end = NULL;
    long v = strtol(env, &end, 10);
    if (end && *end == '\0' && v >= 16 && v <= 1024) {
        g_width = (int)v;
        g_height = (int)v;
    }
}
#define CHECK(expr)                                                          \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s -> VkResult %d (%s:%d)\n", #expr,      \
                    (int)_r, __FILE__, __LINE__);                            \
            cleanup();                                                       \
            return 1;                                                        \
        }                                                                    \
    } while (0)

typedef struct {
    float pos[2];
    float color[3];
} Vertex;

static const Vertex kVertices[3] = {
    {{-0.8f, -0.8f}, {1.0f, 0.0f, 0.0f}},
    {{0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
    {{0.0f, 0.8f}, {0.0f, 0.0f, 1.0f}},
};

static VkInstance g_instance;
static VkDevice g_device;
static VkPhysicalDevice g_phys;
static VkQueue g_queue;
static VkCommandPool g_pool;
static VkCommandBuffer g_cb;
static VkImage g_image;
static VkDeviceMemory g_image_memory;
static VkImageView g_view;
static VkRenderPass g_render_pass;
static VkFramebuffer g_framebuffer;
static VkPipelineLayout g_pipeline_layout;
static VkPipeline g_pipeline;
static VkShaderModule g_vs;
static VkShaderModule g_fs;
static VkBuffer g_vbuf;
static VkDeviceMemory g_vbuf_memory;
static VkBuffer g_readback;
static VkDeviceMemory g_readback_memory;

static void destroy_if(VkDevice d, VkBuffer b, VkDeviceMemory m) {
    if (b) vkDestroyBuffer(d, b, NULL);
    if (m) vkFreeMemory(d, m, NULL);
}

static void cleanup(void) {
    if (g_device) {
        vkDeviceWaitIdle(g_device);
        destroy_if(g_device, g_vbuf, g_vbuf_memory);
        destroy_if(g_device, g_readback, g_readback_memory);
        if (g_pipeline) vkDestroyPipeline(g_device, g_pipeline, NULL);
        if (g_pipeline_layout)
            vkDestroyPipelineLayout(g_device, g_pipeline_layout, NULL);
        if (g_vs) vkDestroyShaderModule(g_device, g_vs, NULL);
        if (g_fs) vkDestroyShaderModule(g_device, g_fs, NULL);
        if (g_framebuffer) vkDestroyFramebuffer(g_device, g_framebuffer, NULL);
        if (g_render_pass) vkDestroyRenderPass(g_device, g_render_pass, NULL);
        if (g_view) vkDestroyImageView(g_device, g_view, NULL);
        if (g_image) vkDestroyImage(g_device, g_image, NULL);
        if (g_image_memory) vkFreeMemory(g_device, g_image_memory, NULL);
        if (g_pool) vkDestroyCommandPool(g_device, g_pool, NULL);
        vkDestroyDevice(g_device, NULL);
    }
    if (g_instance) vkDestroyInstance(g_instance, NULL);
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

// ---------------------------------------------------------------------------
// Minimal PNG writer (uncompressed deflate blocks, no external dependency)
// ---------------------------------------------------------------------------

static uint32_t crc32_bytes(const uint8_t* data, size_t n,
                            uint32_t crc) {
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static uint32_t adler32_bytes(const uint8_t* data, size_t n) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

static void put_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static int write_chunk(FILE* f, const char type[4], const uint8_t* data,
                       uint32_t n) {
    uint8_t hdr[8];
    put_be32(hdr, n);
    memcpy(hdr + 4, type, 4);
    if (fwrite(hdr, 1, 8, f) != 8) return 0;
    if (n && fwrite(data, 1, n, f) != n) return 0;
    uint32_t crc = crc32_bytes((const uint8_t*)type, 4, 0);
    if (n) crc = crc32_bytes(data, n, crc);
    uint8_t c[4];
    put_be32(c, crc);
    return fwrite(c, 1, 4, f) == 4;
}

static int write_png(const char* path, const uint8_t* rgba, int width,
                     int height) {
    const size_t raw_size = (size_t)height * (1 + (size_t)width * 4);
    uint8_t* raw = (uint8_t*)malloc(raw_size);
    if (!raw) return 0;
    for (int y = 0; y < height; ++y) {
        uint8_t* row = raw + (size_t)y * (1 + (size_t)width * 4);
        row[0] = 0;  // filter: none
        memcpy(row + 1, rgba + (size_t)y * width * 4, (size_t)width * 4);
    }
    const size_t blocks = (raw_size + 65534) / 65535;
    const size_t zlib_size = 2 + raw_size + blocks * 5 + 4;
    uint8_t* z = (uint8_t*)malloc(zlib_size);
    if (!z) {
        free(raw);
        return 0;
    }
    size_t out = 0;
    z[out++] = 0x78;
    z[out++] = 0x01;
    size_t pos = 0;
    while (pos < raw_size) {
        size_t chunk = raw_size - pos;
        if (chunk > 65535) chunk = 65535;
        const int last = (pos + chunk == raw_size);
        z[out++] = (uint8_t)(last ? 1 : 0);
        z[out++] = (uint8_t)(chunk & 0xFF);
        z[out++] = (uint8_t)(chunk >> 8);
        z[out++] = (uint8_t)(~chunk & 0xFF);
        z[out++] = (uint8_t)((~chunk >> 8) & 0xFF);
        memcpy(z + out, raw + pos, chunk);
        out += chunk;
        pos += chunk;
    }
    put_be32(z + out, adler32_bytes(raw, raw_size));
    out += 4;

    FILE* f = fopen(path, "wb");
    if (!f) {
        free(z);
        free(raw);
        fprintf(stderr, "cannot write '%s'\n", path);
        return 0;
    }
    static const uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    int ok = fwrite(signature, 1, 8, f) == 8;
    uint8_t ihdr[13];
    put_be32(ihdr, (uint32_t)width);
    put_be32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8;   // bit depth
    ihdr[9] = 6;   // colour type RGBA
    ihdr[10] = 0;  // compression
    ihdr[11] = 0;  // filter
    ihdr[12] = 0;  // interlace
    ok = ok && write_chunk(f, "IHDR", ihdr, sizeof ihdr);
    ok = ok && write_chunk(f, "IDAT", z, (uint32_t)out);
    ok = ok && write_chunk(f, "IEND", NULL, 0);
    ok = ok && fflush(f) == 0;
    fclose(f);
    free(z);
    free(raw);
    return ok;
}

// ---------------------------------------------------------------------------
// Vulkan setup
// ---------------------------------------------------------------------------

static VkShaderModule make_module(const char* path) {
    size_t size = 0;
    uint32_t* code = read_file(path, &size);
    if (!code) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = size;
    si.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(g_device, &si, NULL, &m);
    free(code);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateShaderModule('%s') -> %d\n", path, (int)r);
        return VK_NULL_HANDLE;
    }
    return m;
}

static int create_vertex_buffer(void) {
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sizeof kVertices;
    bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK(vkCreateBuffer(g_device, &bi, NULL, &g_vbuf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_device, g_vbuf, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    CHECK(vkAllocateMemory(g_device, &ai, NULL, &g_vbuf_memory));
    CHECK(vkBindBufferMemory(g_device, g_vbuf, g_vbuf_memory, 0));
    void* mapped = NULL;
    CHECK(vkMapMemory(g_device, g_vbuf_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    memcpy(mapped, kVertices, sizeof kVertices);
    vkUnmapMemory(g_device, g_vbuf_memory);
    return 0;
}

static int create_readback_buffer(void) {
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = (VkDeviceSize)g_width * g_height * 4;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK(vkCreateBuffer(g_device, &bi, NULL, &g_readback));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_device, g_readback, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    CHECK(vkAllocateMemory(g_device, &ai, NULL, &g_readback_memory));
    CHECK(vkBindBufferMemory(g_device, g_readback, g_readback_memory, 0));
    return 0;
}

static int create_image(void) {
    VkImageCreateInfo ii;
    memset(&ii, 0, sizeof ii);
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = (VkExtent3D){g_width, g_height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    CHECK(vkCreateImage(g_device, &ii, NULL, &g_image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g_device, g_image, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    CHECK(vkAllocateMemory(g_device, &ai, NULL, &g_image_memory));
    CHECK(vkBindImageMemory(g_device, g_image, g_image_memory, 0));

    VkImageViewCreateInfo vi;
    memset(&vi, 0, sizeof vi);
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = g_image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ii.format;
    vi.subresourceRange = (VkImageSubresourceRange){
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    CHECK(vkCreateImageView(g_device, &vi, NULL, &g_view));
    return 0;
}

static int create_render_pass(void) {
    VkAttachmentDescription att;
    memset(&att, 0, sizeof att);
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref = {0,
                                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub;
    memset(&sub, 0, sizeof sub);
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep;
    memset(&dep, 0, sizeof dep);
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi;
    memset(&rpi, 0, sizeof rpi);
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    CHECK(vkCreateRenderPass(g_device, &rpi, NULL, &g_render_pass));

    VkFramebufferCreateInfo fbi;
    memset(&fbi, 0, sizeof fbi);
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = g_render_pass;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &g_view;
    fbi.width = g_width;
    fbi.height = g_height;
    fbi.layers = 1;
    CHECK(vkCreateFramebuffer(g_device, &fbi, NULL, &g_framebuffer));
    return 0;
}

static int create_pipeline(void) {
    const char* dir = AURORA_SHADER_DIR;
    char vs_path[1024], fs_path[1024];
    snprintf(vs_path, sizeof vs_path, "%s/triangle.vert.spv", dir);
    snprintf(fs_path, sizeof fs_path, "%s/triangle.frag.spv", dir);
    g_vs = make_module(vs_path);
    g_fs = make_module(fs_path);
    if (!g_vs || !g_fs) {
        cleanup();
        return 1;
    }

    VkPipelineLayoutCreateInfo pli;
    memset(&pli, 0, sizeof pli);
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    CHECK(vkCreatePipelineLayout(g_device, &pli, NULL, &g_pipeline_layout));

    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof stages);
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = g_vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = g_fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding = {
        0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2];
    attrs[0] = (VkVertexInputAttributeDescription){
        0, 0, VK_FORMAT_R32G32_SFLOAT, (uint32_t)offsetof(Vertex, pos)};
    attrs[1] = (VkVertexInputAttributeDescription){
        1, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, color)};
    VkPipelineVertexInputStateCreateInfo vis;
    memset(&vis, 0, sizeof vis);
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ias;
    memset(&ias, 0, sizeof ias);
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp = {0.0f, 0.0f, (float)g_width, (float)g_height, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {g_width, g_height}};
    VkPipelineViewportStateCreateInfo vps;
    memset(&vps, 0, sizeof vps);
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;

    VkPipelineRasterizationStateCreateInfo rs;
    memset(&rs, 0, sizeof rs);
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    // G6.1 test hook: the RTL culling/winding test drives the same demo with
    // every cull mode and front-face convention. Unset keeps the historical
    // cull-none / counter-clockwise state used by the reference comparison.
    rs.cullMode = VK_CULL_MODE_NONE;
    const char* cull = getenv("AURORA_VK_CULL");
    if (cull && !strcmp(cull, "front")) rs.cullMode = VK_CULL_MODE_FRONT_BIT;
    if (cull && !strcmp(cull, "back")) rs.cullMode = VK_CULL_MODE_BACK_BIT;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    const char* front = getenv("AURORA_VK_FRONT");
    if (front && !strcmp(front, "cw"))
        rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof ms);
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof cba);
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs;
    memset(&cbs, 0, sizeof cbs);
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;

    VkGraphicsPipelineCreateInfo ci;
    memset(&ci, 0, sizeof ci);
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = g_pipeline_layout;
    ci.renderPass = g_render_pass;
    CHECK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, NULL,
                                    &g_pipeline));
    return 0;
}

static int render(void) {
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));

    VkImageMemoryBarrier ib;
    memset(&ib, 0, sizeof ib);
    ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    ib.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = g_image;
    ib.subresourceRange = (VkImageSubresourceRange){
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof mb);
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 1,
                         &ib);

    VkClearValue clear;
    memset(&clear, 0, sizeof clear);
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rbi;
    memset(&rbi, 0, sizeof rbi);
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = g_render_pass;
    rbi.framebuffer = g_framebuffer;
    rbi.renderArea = (VkRect2D){{0, 0}, {g_width, g_height}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(g_cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipeline);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(g_cb, 0, 1, &g_vbuf, &offset);
    vkCmdDraw(g_cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(g_cb);

    VkBufferImageCopy region;
    memset(&region, 0, sizeof region);
    region.imageSubresource = (VkImageSubresourceLayers){
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = (VkExtent3D){g_width, g_height, 1};
    vkCmdCopyImageToBuffer(g_cb, g_image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_readback, 1,
                           &region);
    CHECK(vkEndCommandBuffer(g_cb));

    VkSubmitInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cb;
    CHECK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(g_queue));
    return 0;
}

static void sample_point(int vertex, int* px, int* py) {
    const float vx[3] = {0.1f * g_width, 0.9f * g_width, 0.5f * g_width};
    const float vy[3] = {0.1f * g_height, 0.1f * g_height, 0.9f * g_height};
    const float cx = (vx[0] + vx[1] + vx[2]) / 3.0f;
    const float cy = (vy[0] + vy[1] + vy[2]) / 3.0f;
    *px = (int)(vx[vertex] + 0.15f * (cx - vx[vertex]) + 0.5f);
    *py = (int)(vy[vertex] + 0.15f * (cy - vy[vertex]) + 0.5f);
}

int main(int argc, char** argv) {
    read_graphics_size_env();
    const char* out_path = argc > 1 ? argv[1] : "triangle.png";

    VkApplicationInfo app;
    memset(&app, 0, sizeof app);
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    CHECK(vkCreateInstance(&ici, NULL, &g_instance));

    uint32_t count = 0;
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, NULL));
    if (count != 1) {
        fprintf(stderr, "FAIL: expected one physical device, got %u\n", count);
        cleanup();
        return 1;
    }
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_phys, &props);
    printf("physical device: %s\n", props.deviceName);
    printf("apiVersion: %u.%u.%u\n", VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion));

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
    vkGetDeviceQueue(g_device, 0, 0, &g_queue);

    VkCommandPoolCreateInfo pci;
    memset(&pci, 0, sizeof pci);
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    CHECK(vkCreateCommandPool(g_device, &pci, NULL, &g_pool));
    VkCommandBufferAllocateInfo cbi;
    memset(&cbi, 0, sizeof cbi);
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = g_pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    CHECK(vkAllocateCommandBuffers(g_device, &cbi, &g_cb));

    if (create_image() || create_render_pass() || create_vertex_buffer() ||
        create_readback_buffer() || create_pipeline() || render()) {
        cleanup();
        return 1;
    }

    void* mapped = NULL;
    CHECK(vkMapMemory(g_device, g_readback_memory, 0, VK_WHOLE_SIZE, 0,
                      &mapped));
    const uint8_t* px = (const uint8_t*)mapped;

    uint32_t nonblack = 0;
    for (int y = 0; y < g_height; ++y)
        for (int x = 0; x < g_width; ++x) {
            const size_t i = ((size_t)y * g_width + x) * 4;
            if (px[i] || px[i + 1] || px[i + 2]) ++nonblack;
        }
    printf("triangle: %u non-black pixels\n", nonblack);
    if (nonblack < (uint32_t)(0.05 * g_width * g_height)) {
        fprintf(stderr, "FAIL: expected at least 5%% covered pixels\n");
        vkUnmapMemory(g_device, g_readback_memory);
        cleanup();
        return 1;
    }

    static const int channel[3] = {0, 1, 2};
    static const char* names[3] = {"red", "green", "blue"};
    int failures = 0;
    for (int v = 0; v < 3; ++v) {
        int x = 0, y = 0;
        sample_point(v, &x, &y);
        const size_t i = ((size_t)y * g_width + x) * 4;
        const int c = channel[v];
        const int o0 = (c + 1) % 3, o1 = (c + 2) % 3;
        const int dominant = px[i + c] > 150 && px[i + c] > px[i + o0] * 2 &&
                             px[i + c] > px[i + o1] * 2;
        printf("vertex %d (%d,%d): %u,%u,%u,%u -> %s\n", v, x, y, px[i],
               px[i + 1], px[i + 2], px[i + 3], dominant ? names[v] : "WRONG");
        if (!dominant || px[i + 3] != 255) ++failures;
    }

    // Copy the framebuffer out before unmapping.
    uint8_t* bgra = (uint8_t*)malloc((size_t)g_width * g_height * 4);
    if (!bgra) {
        vkUnmapMemory(g_device, g_readback_memory);
        cleanup();
        return 1;
    }
    memcpy(bgra, px, (size_t)g_width * g_height * 4);
    vkUnmapMemory(g_device, g_readback_memory);
    if (!write_png(out_path, bgra, g_width, g_height)) {
        free(bgra);
        fprintf(stderr, "FAIL: could not write %s\n", out_path);
        cleanup();
        return 1;
    }
    free(bgra);
    printf("wrote %s\n", out_path);
    cleanup();
    if (failures) {
        fprintf(stderr, "FAIL: %d vertex-colour checks failed\n", failures);
        return 1;
    }
    printf("triangle: PASS\n");
    return 0;
}
