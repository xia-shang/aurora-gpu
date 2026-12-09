// Aurora G6.5 demo: the same flat-colour triangle rendered at 1x and at
// fixed-pattern 4x MSAA, with the 4x colour attachment resolved to a 1x
// image.  Writes three PNGs (1x, 4x and a side-by-side comparison) and checks
// the images:
//   * every 1x pixel is either the background or the exact triangle colour --
//     no intermediate edge colours;
//   * the 4x resolve is exactly round((s0+s1+s2+s3)/4) of the four stored
//     samples for every texel;
//   * fully covered 4x pixels match the 1x image exactly (shading happens once
//     per pixel at the pixel centre; no sample shading);
//   * partially covered edge pixels are intermediate colours, at least 50 of
//     them, proving coverage + resolve actually antialias the edge.
//
// The 4x path uses a render-pass resolve attachment; vkCmdResolveImage is
// covered by tests/test_msaa.cpp.
//
// Build: cmake (see sw/vulkan/README.md)
// Run:   VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json
//          build/vulkan/aurora_vk_msaa_triangle build/vulkan
#include <vulkan/vulkan.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 256
#define H 256

#ifndef AURORA_MSAA_OUTPUT_DIR
#define AURORA_MSAA_OUTPUT_DIR "build/vulkan"
#endif

static int g_failures = 0;
static void cleanup(void);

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

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

typedef struct {
    float pos[2];
    float color[3];
} Vertex;

// A single flat-colour triangle.  The colour is identical at all three
// vertices so every covered pixel has exactly the same shading result; any
// colour between it and the background can only come from MSAA coverage.
static const Vertex kVertices[3] = {
    {{-0.8f, -0.8f}, {0.2f, 0.8f, 1.0f}},
    {{0.8f, -0.8f}, {0.2f, 0.8f, 1.0f}},
    {{0.0f, 0.8f}, {0.2f, 0.8f, 1.0f}},
};

static VkInstance g_instance;
static VkPhysicalDevice g_phys;
static VkDevice g_device;
static VkQueue g_queue;
static VkCommandPool g_pool;
static VkCommandBuffer g_cb;

static VkRenderPass g_rp_1x;
static VkRenderPass g_rp_4x;
static VkFramebuffer g_fb_1x;
static VkFramebuffer g_fb_4x;
static VkPipeline g_pipe_1x;
static VkPipeline g_pipe_4x;
static VkPipelineLayout g_layout;
static VkShaderModule g_vs;
static VkShaderModule g_fs;

static VkImage g_color_1x;
static VkDeviceMemory g_color_1x_mem;
static VkImageView g_color_1x_view;
static VkImage g_color_4x;
static VkDeviceMemory g_color_4x_mem;
static VkImageView g_color_4x_view;
static VkImage g_resolve_4x;
static VkDeviceMemory g_resolve_4x_mem;
static VkImageView g_resolve_4x_view;

static VkBuffer g_vbuf;
static VkDeviceMemory g_vbuf_mem;
static VkBuffer g_read_1x;
static VkDeviceMemory g_read_1x_mem;
static VkBuffer g_read_4x;
static VkDeviceMemory g_read_4x_mem;

// ---------------------------------------------------------------------------
// PNG writer (no external image library)
// ---------------------------------------------------------------------------

static uint32_t crc32_bytes(const uint8_t* data, size_t n, uint32_t crc) {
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
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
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
// Vulkan helpers
// ---------------------------------------------------------------------------

static uint8_t unorm8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)lroundf(v * 255.0f);
}

static int create_image(VkFormat format, uint32_t samples,
                        VkImageUsageFlags usage, VkImageAspectFlags aspect,
                        VkImage* image, VkDeviceMemory* memory,
                        VkImageView* view) {
    VkImageCreateInfo ii;
    memset(&ii, 0, sizeof ii);
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = (VkExtent3D){W, H, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    CHECK(vkCreateImage(g_device, &ii, NULL, image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g_device, *image, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    CHECK(vkAllocateMemory(g_device, &ai, NULL, memory));
    CHECK(vkBindImageMemory(g_device, *image, *memory, 0));
    VkImageViewCreateInfo vi;
    memset(&vi, 0, sizeof vi);
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = *image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = (VkImageSubresourceRange){aspect, 0, 1, 0, 1};
    CHECK(vkCreateImageView(g_device, &vi, NULL, view));
    return 0;
}

static VkShaderModule make_module(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open shader '%s'\n", path);
        return VK_NULL_HANDLE;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t* code = (uint32_t*)malloc((size_t)n);
    if (!code || fread(code, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(code);
        return VK_NULL_HANDLE;
    }
    fclose(f);
    VkShaderModuleCreateInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = (size_t)n;
    si.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    const VkResult r = vkCreateShaderModule(g_device, &si, NULL, &m);
    free(code);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateShaderModule('%s') -> %d\n", path, (int)r);
        return VK_NULL_HANDLE;
    }
    return m;
}

static int create_render_pass(uint32_t samples, int resolve,
                              VkRenderPass* out) {
    VkAttachmentDescription att[2];
    memset(att, 0, sizeof att);
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                  : VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    uint32_t count = 1;
    if (resolve) {
        att[1].format = VK_FORMAT_R8G8B8A8_UNORM;
        att[1].samples = VK_SAMPLE_COUNT_1_BIT;
        att[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ++count;
    }
    VkAttachmentReference color_ref = {
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference resolve_ref = {
        1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub;
    memset(&sub, 0, sizeof sub);
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    if (resolve) sub.pResolveAttachments = &resolve_ref;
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
    rpi.attachmentCount = count;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    CHECK(vkCreateRenderPass(g_device, &rpi, NULL, out));
    return 0;
}

static int create_pipeline(VkRenderPass rp, uint32_t samples,
                           VkPipeline* out) {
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
        0, 0, VK_FORMAT_R32G32_SFLOAT,
        (uint32_t)offsetof(Vertex, pos)};
    attrs[1] = (VkVertexInputAttributeDescription){
        1, 0, VK_FORMAT_R32G32B32_SFLOAT,
        (uint32_t)offsetof(Vertex, color)};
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

    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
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
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof ms);
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples == 4 ? VK_SAMPLE_COUNT_4_BIT
                                           : VK_SAMPLE_COUNT_1_BIT;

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
    ci.layout = g_layout;
    ci.renderPass = rp;
    CHECK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, NULL,
                                    out));
    return 0;
}

static int make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                       VkDeviceMemory* mem, VkBuffer* out) {
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(g_device, &bi, NULL, &buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_device, buf, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(g_device, &ai, NULL, mem) != VK_SUCCESS) return 0;
    if (vkBindBufferMemory(g_device, buf, *mem, 0) != VK_SUCCESS) return 0;
    *out = buf;
    return 1;
}

static int record_pass(VkRenderPass rp, VkFramebuffer fb, VkPipeline pipe,
                       VkImage copy_src, VkBuffer copy_dst,
                       const VkClearValue* clear) {
    VkRenderPassBeginInfo rbi;
    memset(&rbi, 0, sizeof rbi);
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = (VkRect2D){{0, 0}, {W, H}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = clear;
    vkCmdBeginRenderPass(g_cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(g_cb, 0, 1, &g_vbuf, &offset);
    vkCmdDraw(g_cb, 3, 1, 0, 0);
    vkCmdEndRenderPass(g_cb);
    VkBufferImageCopy region;
    memset(&region, 0, sizeof region);
    region.imageSubresource =
        (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = (VkExtent3D){W, H, 1};
    vkCmdCopyImageToBuffer(g_cb, copy_src,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_dst, 1,
                           &region);
    return 0;
}

static void cleanup(void) {
    if (g_device) {
        vkDeviceWaitIdle(g_device);
        if (g_read_1x) vkDestroyBuffer(g_device, g_read_1x, NULL);
        if (g_read_1x_mem) vkFreeMemory(g_device, g_read_1x_mem, NULL);
        if (g_read_4x) vkDestroyBuffer(g_device, g_read_4x, NULL);
        if (g_read_4x_mem) vkFreeMemory(g_device, g_read_4x_mem, NULL);
        if (g_vbuf) vkDestroyBuffer(g_device, g_vbuf, NULL);
        if (g_vbuf_mem) vkFreeMemory(g_device, g_vbuf_mem, NULL);
        if (g_pipe_1x) vkDestroyPipeline(g_device, g_pipe_1x, NULL);
        if (g_pipe_4x) vkDestroyPipeline(g_device, g_pipe_4x, NULL);
        if (g_layout) vkDestroyPipelineLayout(g_device, g_layout, NULL);
        if (g_vs) vkDestroyShaderModule(g_device, g_vs, NULL);
        if (g_fs) vkDestroyShaderModule(g_device, g_fs, NULL);
        if (g_fb_1x) vkDestroyFramebuffer(g_device, g_fb_1x, NULL);
        if (g_fb_4x) vkDestroyFramebuffer(g_device, g_fb_4x, NULL);
        if (g_rp_1x) vkDestroyRenderPass(g_device, g_rp_1x, NULL);
        if (g_rp_4x) vkDestroyRenderPass(g_device, g_rp_4x, NULL);
        if (g_color_1x_view) vkDestroyImageView(g_device, g_color_1x_view, NULL);
        if (g_color_1x) vkDestroyImage(g_device, g_color_1x, NULL);
        if (g_color_1x_mem) vkFreeMemory(g_device, g_color_1x_mem, NULL);
        if (g_color_4x_view) vkDestroyImageView(g_device, g_color_4x_view, NULL);
        if (g_color_4x) vkDestroyImage(g_device, g_color_4x, NULL);
        if (g_color_4x_mem) vkFreeMemory(g_device, g_color_4x_mem, NULL);
        if (g_resolve_4x_view)
            vkDestroyImageView(g_device, g_resolve_4x_view, NULL);
        if (g_resolve_4x) vkDestroyImage(g_device, g_resolve_4x, NULL);
        if (g_resolve_4x_mem) vkFreeMemory(g_device, g_resolve_4x_mem, NULL);
        if (g_cb) vkFreeCommandBuffers(g_device, g_pool, 1, &g_cb);
        if (g_pool) vkDestroyCommandPool(g_device, g_pool, NULL);
        vkDestroyDevice(g_device, NULL);
    }
    if (g_instance) vkDestroyInstance(g_instance, NULL);
}

int main(int argc, char** argv) {
    char outdir[1024];
    if (argc > 1)
        snprintf(outdir, sizeof outdir, "%s", argv[1]);
    else
        snprintf(outdir, sizeof outdir, "%s", AURORA_MSAA_OUTPUT_DIR);
    char png_1x[1200], png_4x[1200], png_cmp[1200];
    snprintf(png_1x, sizeof png_1x, "%s/msaa_triangle_1x.png", outdir);
    snprintf(png_4x, sizeof png_4x, "%s/msaa_triangle_4x.png", outdir);
    snprintf(png_cmp, sizeof png_cmp, "%s/msaa_triangle_compare.png", outdir);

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
    EXPECT((props.limits.framebufferColorSampleCounts &
            VK_SAMPLE_COUNT_4_BIT) != 0,
           "physical device advertises 4x framebuffer colour samples");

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
    VkCommandBufferAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = g_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    CHECK(vkAllocateCommandBuffers(g_device, &ai, &g_cb));

    char vs_path[1024], fs_path[1024];
    snprintf(vs_path, sizeof vs_path, "%s/triangle.vert.spv",
             AURORA_SHADER_DIR);
    snprintf(fs_path, sizeof fs_path, "%s/triangle.frag.spv",
             AURORA_SHADER_DIR);
    g_vs = make_module(vs_path);
    g_fs = make_module(fs_path);
    if (!g_vs || !g_fs) {
        cleanup();
        return 1;
    }
    VkPipelineLayoutCreateInfo pli;
    memset(&pli, 0, sizeof pli);
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    CHECK(vkCreatePipelineLayout(g_device, &pli, NULL, &g_layout));

    if (create_image(VK_FORMAT_R8G8B8A8_UNORM, 1,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_color_1x,
                     &g_color_1x_mem, &g_color_1x_view))
        return 1;
    if (create_image(VK_FORMAT_R8G8B8A8_UNORM, 4,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_color_4x,
                     &g_color_4x_mem, &g_color_4x_view))
        return 1;
    if (create_image(VK_FORMAT_R8G8B8A8_UNORM, 1,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_resolve_4x,
                     &g_resolve_4x_mem, &g_resolve_4x_view))
        return 1;
    if (create_render_pass(1, 0, &g_rp_1x)) return 1;
    if (create_render_pass(4, 1, &g_rp_4x)) return 1;

    VkFramebufferCreateInfo fbi;
    memset(&fbi, 0, sizeof fbi);
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = g_rp_1x;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &g_color_1x_view;
    fbi.width = W;
    fbi.height = H;
    fbi.layers = 1;
    CHECK(vkCreateFramebuffer(g_device, &fbi, NULL, &g_fb_1x));

    VkImageView views_4x[2] = {g_color_4x_view, g_resolve_4x_view};
    fbi.renderPass = g_rp_4x;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views_4x;
    CHECK(vkCreateFramebuffer(g_device, &fbi, NULL, &g_fb_4x));

    if (create_pipeline(g_rp_1x, 1, &g_pipe_1x)) return 1;
    if (create_pipeline(g_rp_4x, 4, &g_pipe_4x)) return 1;

    if (!make_buffer(sizeof kVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     &g_vbuf_mem, &g_vbuf)) {
        cleanup();
        return 1;
    }
    void* vb_map = NULL;
    CHECK(vkMapMemory(g_device, g_vbuf_mem, 0, VK_WHOLE_SIZE, 0, &vb_map));
    memcpy(vb_map, kVertices, sizeof kVertices);
    vkUnmapMemory(g_device, g_vbuf_mem);
    if (!make_buffer((VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &g_read_1x_mem, &g_read_1x) ||
        !make_buffer((VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &g_read_4x_mem, &g_read_4x)) {
        cleanup();
        return 1;
    }

    const VkClearValue clear = {
        .color = {.float32 = {0.045f, 0.05f, 0.07f, 1.0f}}};
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    record_pass(g_rp_1x, g_fb_1x, g_pipe_1x, g_color_1x, g_read_1x, &clear);
    record_pass(g_rp_4x, g_fb_4x, g_pipe_4x, g_resolve_4x, g_read_4x, &clear);
    CHECK(vkEndCommandBuffer(g_cb));
    VkSubmitInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cb;
    CHECK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(g_queue));

    void* r1 = NULL;
    void* r4 = NULL;
    void* msaa_px = NULL;
    CHECK(vkMapMemory(g_device, g_read_1x_mem, 0, VK_WHOLE_SIZE, 0, &r1));
    CHECK(vkMapMemory(g_device, g_read_4x_mem, 0, VK_WHOLE_SIZE, 0, &r4));
    CHECK(vkMapMemory(g_device, g_color_4x_mem, 0, VK_WHOLE_SIZE, 0,
                      &msaa_px));
    const uint8_t* px1 = (const uint8_t*)r1;
    const uint8_t* px4 = (const uint8_t*)r4;
    const uint8_t* samples = (const uint8_t*)msaa_px;

    const uint8_t bg[4] = {unorm8(0.045f), unorm8(0.05f), unorm8(0.07f),
                           255};
    const uint8_t tri[4] = {unorm8(0.2f), unorm8(0.8f), unorm8(1.0f), 255};
    uint32_t covered_1x = 0, covered_4x = 0;
    uint32_t intermediate_1x = 0, intermediate_4x = 0;
    uint32_t interior_4x = 0, interior_mismatch = 0;
    uint32_t average_mismatch = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (size_t)y * W + x;
            const uint8_t* p1 = px1 + 4 * i;
            const uint8_t* p4 = px4 + 4 * i;
            const bool one_bg = memcmp(p1, bg, 4) == 0;
            const bool one_tri = memcmp(p1, tri, 4) == 0;
            if (!one_bg) ++covered_1x;
            if (!one_bg && !one_tri) ++intermediate_1x;

            uint32_t n_tri = 0;
            for (uint32_t s = 0; s < 4; ++s) {
                const uint8_t* sp = samples + (i * 4 + s) * 4;
                if (memcmp(sp, tri, 4) == 0)
                    ++n_tri;
                else if (memcmp(sp, bg, 4) != 0)
                    EXPECT(0, "4x sample is neither triangle colour nor "
                              "background");
            }
            if (n_tri > 0) ++covered_4x;
            bool four_bg = true, four_tri = true;
            for (int c = 0; c < 4; ++c) {
                if (p4[c] != bg[c]) four_bg = false;
                if (p4[c] != tri[c]) four_tri = false;
                uint32_t sum = 0;
                for (uint32_t s = 0; s < 4; ++s)
                    sum += samples[(i * 4 + s) * 4 + c];
                if (p4[c] != (uint8_t)((sum + 2) / 4)) ++average_mismatch;
            }
            if (n_tri == 4) {
                ++interior_4x;
                if (memcmp(p4, p1, 4) != 0) ++interior_mismatch;
            }
            if (n_tri == 0) {
                if (!four_bg) ++average_mismatch;
            } else if (n_tri < 4) {
                ++intermediate_4x;
                if (four_bg || four_tri) ++average_mismatch;
            } else {
                if (!four_tri) ++average_mismatch;
            }
        }
    }
    EXPECT(average_mismatch == 0,
           "4x resolve equals the sample average and fully covered / "
           "uncovered texels take the exact colour");
    EXPECT(interior_mismatch == 0,
           "fully covered 4x texels are identical to the 1x render");
    EXPECT(intermediate_1x == 0,
           "1x render has no intermediate edge colours");
    EXPECT(intermediate_4x >= 50,
           "4x resolve produces intermediate edge colours");
    EXPECT(covered_4x >= covered_1x,
           "4x coverage is at least the 1x pixel-centre coverage");

    printf("msaa_triangle: %dx%d flat triangle, 1x vs 4x resolve attachment\n",
           W, H);
    printf("msaa_triangle: 1x covered=%u intermediate=%u\n", covered_1x,
           intermediate_1x);
    printf("msaa_triangle: 4x covered=%u interior=%u intermediate(edge)=%u\n",
           covered_4x, interior_4x, intermediate_4x);
    printf("msaa_triangle: sample-average mismatches=%u, interior mismatches "
           "vs 1x=%u\n", average_mismatch, interior_mismatch);
    printf("msaa_triangle: background=%u,%u,%u triangle=%u,%u,%u\n", bg[0],
           bg[1], bg[2], tri[0], tri[1], tri[2]);

    // Side-by-side comparison: 1x on the left, 4x on the right.
    uint8_t* cmp = (uint8_t*)malloc((size_t)W * 2 * H * 4);
    if (!cmp) {
        fprintf(stderr, "FAIL: out of memory for the comparison image\n");
        ++g_failures;
    } else {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                memcpy(cmp + ((size_t)y * 2 * W + x) * 4, px1 + ((size_t)y * W + x) * 4, 4);
                memcpy(cmp + ((size_t)y * 2 * W + W + x) * 4,
                       px4 + ((size_t)y * W + x) * 4, 4);
            }
        if (!write_png(png_1x, px1, W, H)) {
            fprintf(stderr, "FAIL: cannot write '%s'\n", png_1x);
            ++g_failures;
        }
        if (!write_png(png_4x, px4, W, H)) {
            fprintf(stderr, "FAIL: cannot write '%s'\n", png_4x);
            ++g_failures;
        }
        if (!write_png(png_cmp, cmp, W * 2, H)) {
            fprintf(stderr, "FAIL: cannot write '%s'\n", png_cmp);
            ++g_failures;
        }
        free(cmp);
        printf("msaa_triangle: wrote %s, %s and %s (1x | 4x)\n", png_1x,
               png_4x, png_cmp);
    }

    vkUnmapMemory(g_device, g_read_1x_mem);
    vkUnmapMemory(g_device, g_read_4x_mem);
    vkUnmapMemory(g_device, g_color_4x_mem);
    cleanup();
    if (g_failures) {
        fprintf(stderr, "msaa_triangle: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("msaa_triangle: PASS\n");
    return 0;
}
