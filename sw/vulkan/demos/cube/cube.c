// Aurora Vulkan depth demo: render a 3D cube through the loader, with a real
// VK_FORMAT_D32_SFLOAT depth attachment and depth testing.
//
// Pipeline:
//   * 512x512 linear RGBA8 colour image + linear D32_SFLOAT depth image;
//   * render pass: colour attachment 0 (CLEAR/STORE) + depth attachment 1
//     (CLEAR to 1.0/STORE), one subpass, colour -> TRANSFER_SRC;
//   * graphics pipeline from cube.vert.spv / cube.frag.spv with
//     depthTestEnable/depthWriteEnable/depthCompareOp = LESS;
//   * 36 vertices (12 triangles, six per-face colours) fed through a vertex
//     buffer; the model-view-projection matrix is passed as 64 bytes of push
//     constants (four vec4 rows -- the SPIR-V subset has no matrix types);
//   * back-face culling is DISABLED and the six camera-facing triangles are
//     drawn first, then the six hidden triangles.  Without depth testing the
//     hidden faces would overwrite the visible ones, so the test is real.
//
// The host also runs an independent CPU reference rasterizer with the same
// MVP, viewport and z-buffer, then verifies the GPU image against it per
// pixel, checks face visibility analytically, and checks the depth buffer was
// cleared to 1.0 and holds interpolated depth where the cube is.
//
// Build: cmake (see sw/vulkan/README.md)
// Run:   VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json
//          build/vulkan/aurora_vk_cube build/vulkan/cube.png
#include <vulkan/vulkan.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_W 512
#define DEFAULT_H 512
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
#ifndef AURORA_CUBE_OUTPUT_DIR
#define AURORA_CUBE_OUTPUT_DIR "build/vulkan"
#endif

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
    float pos[3];
    float color[3];
} Vertex;

// Six faces in draw order: the three camera-facing faces (+X, +Y, +Z) first,
// then the three hidden faces (-X, -Y, -Z).  Each face is two CCW triangles.
static const Vertex kVertices[36] = {
    // +X: red
    {{1, -1, -1}, {1.0f, 0.15f, 0.15f}},
    {{1, -1, 1}, {1.0f, 0.15f, 0.15f}},
    {{1, 1, 1}, {1.0f, 0.15f, 0.15f}},
    {{1, -1, -1}, {1.0f, 0.15f, 0.15f}},
    {{1, 1, 1}, {1.0f, 0.15f, 0.15f}},
    {{1, 1, -1}, {1.0f, 0.15f, 0.15f}},
    // +Y: green
    {{-1, 1, -1}, {0.15f, 0.9f, 0.2f}},
    {{1, 1, -1}, {0.15f, 0.9f, 0.2f}},
    {{1, 1, 1}, {0.15f, 0.9f, 0.2f}},
    {{-1, 1, -1}, {0.15f, 0.9f, 0.2f}},
    {{1, 1, 1}, {0.15f, 0.9f, 0.2f}},
    {{-1, 1, 1}, {0.15f, 0.9f, 0.2f}},
    // +Z: blue
    {{-1, -1, 1}, {0.2f, 0.3f, 1.0f}},
    {{1, -1, 1}, {0.2f, 0.3f, 1.0f}},
    {{1, 1, 1}, {0.2f, 0.3f, 1.0f}},
    {{-1, -1, 1}, {0.2f, 0.3f, 1.0f}},
    {{1, 1, 1}, {0.2f, 0.3f, 1.0f}},
    {{-1, 1, 1}, {0.2f, 0.3f, 1.0f}},
    // -X: cyan (hidden from the default 3/4 camera)
    {{-1, -1, 1}, {0.1f, 0.8f, 0.8f}},
    {{-1, -1, -1}, {0.1f, 0.8f, 0.8f}},
    {{-1, 1, -1}, {0.1f, 0.8f, 0.8f}},
    {{-1, -1, 1}, {0.1f, 0.8f, 0.8f}},
    {{-1, 1, -1}, {0.1f, 0.8f, 0.8f}},
    {{-1, 1, 1}, {0.1f, 0.8f, 0.8f}},
    // -Y: magenta
    {{-1, -1, 1}, {0.9f, 0.2f, 0.9f}},
    {{1, -1, 1}, {0.9f, 0.2f, 0.9f}},
    {{1, -1, -1}, {0.9f, 0.2f, 0.9f}},
    {{-1, -1, 1}, {0.9f, 0.2f, 0.9f}},
    {{1, -1, -1}, {0.9f, 0.2f, 0.9f}},
    {{-1, -1, -1}, {0.9f, 0.2f, 0.9f}},
    // -Z: yellow
    {{1, -1, -1}, {0.95f, 0.9f, 0.2f}},
    {{-1, -1, -1}, {0.95f, 0.9f, 0.2f}},
    {{-1, 1, -1}, {0.95f, 0.9f, 0.2f}},
    {{1, -1, -1}, {0.95f, 0.9f, 0.2f}},
    {{-1, 1, -1}, {0.95f, 0.9f, 0.2f}},
    {{1, 1, -1}, {0.95f, 0.9f, 0.2f}},
};

// Face groups follow kVertices: +X, +Y, +Z, then the hidden -X, -Y, -Z.
static const char* kFaceName[6] = {"+X", "+Y", "+Z", "-X", "-Y", "-Z"};
static const float kFaceNormal[6][3] = {
    {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};

static VkInstance g_instance;
static VkDevice g_device;
static VkPhysicalDevice g_phys;
static VkQueue g_queue;
static VkCommandPool g_pool;
static VkCommandBuffer g_cb;
static VkImage g_color_image;
static VkDeviceMemory g_color_memory;
static VkImageView g_color_view;
static VkImage g_depth_image;
static VkDeviceMemory g_depth_memory;
static VkImageView g_depth_view;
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

static int g_failures = 0;
#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Minimal row-major mat4 helpers (projection with Vulkan [0,1] depth)
// ---------------------------------------------------------------------------

typedef struct {
    float m[4][4];
} Mat4;

static Mat4 mat_identity(void) {
    Mat4 r;
    memset(&r, 0, sizeof r);
    r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.0f;
    return r;
}

static Mat4 mat_mul(Mat4 a, Mat4 b) {
    Mat4 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) sum += a.m[i][k] * b.m[k][j];
            r.m[i][j] = sum;
        }
    return r;
}

static void mat_apply(const Mat4* a, const float p[3], float clip[4]) {
    for (int i = 0; i < 4; ++i)
        clip[i] = a->m[i][0] * p[0] + a->m[i][1] * p[1] + a->m[i][2] * p[2] +
                  a->m[i][3];
}

static void vec3_sub(const float a[3], const float b[3], float out[3]) {
    for (int i = 0; i < 3; ++i) out[i] = a[i] - b[i];
}
static void vec3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}
static float vec3_dot(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static float vec3_len(const float a[3]) { return sqrtf(vec3_dot(a, a)); }
static void vec3_norm(float a[3]) {
    const float l = vec3_len(a);
    if (l > 0.0f)
        for (int i = 0; i < 3; ++i) a[i] /= l;
}

// Right-handed lookAt, camera looking down its local -Z.
static Mat4 mat_look_at(const float eye[3], const float target[3],
                        const float up[3]) {
    float f[3], s[3], u[3];
    vec3_sub(target, eye, f);
    vec3_norm(f);
    vec3_cross(f, up, s);
    vec3_norm(s);
    vec3_cross(s, f, u);
    Mat4 r = mat_identity();
    r.m[0][0] = s[0];
    r.m[0][1] = s[1];
    r.m[0][2] = s[2];
    r.m[0][3] = -vec3_dot(s, eye);
    r.m[1][0] = u[0];
    r.m[1][1] = u[1];
    r.m[1][2] = u[2];
    r.m[1][3] = -vec3_dot(u, eye);
    r.m[2][0] = -f[0];
    r.m[2][1] = -f[1];
    r.m[2][2] = -f[2];
    r.m[2][3] = vec3_dot(f, eye);
    return r;
}

// Vulkan projection: clip-space z in [0, 1] (near -> 0, far -> 1).  The Y row
// is negated because Vulkan framebuffer coordinates grow downwards while the
// camera's up vector is +Y.
static Mat4 mat_perspective(float fovy_radians, float aspect, float znear,
                            float zfar) {
    const float f = 1.0f / tanf(fovy_radians * 0.5f);
    Mat4 r;
    memset(&r, 0, sizeof r);
    r.m[0][0] = f / aspect;
    r.m[1][1] = -f;
    r.m[2][2] = zfar / (znear - zfar);
    r.m[2][3] = (zfar * znear) / (znear - zfar);
    r.m[3][2] = -1.0f;
    return r;
}

// ---------------------------------------------------------------------------
// PNG / PPM writers (no external image library)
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

static int write_ppm(const char* path, const uint8_t* rgba, int width,
                     int height) {
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    fprintf(f, "P6\n%d %d\n255\n", width, height);
    for (int i = 0; i < width * height; ++i) {
        if (fwrite(rgba + 4 * i, 1, 3, f) != 3) {
            fclose(f);
            return 0;
        }
    }
    fclose(f);
    return 1;
}

static int check_png_header(const char* path, uint32_t* out_w,
                            uint32_t* out_h) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t hdr[24];
    const size_t n = fread(hdr, 1, sizeof hdr, f);
    fclose(f);
    if (n != sizeof hdr) return 0;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (memcmp(hdr, sig, 8) != 0) return 0;
    if (memcmp(hdr + 12, "IHDR", 4) != 0) return 0;
    *out_w = ((uint32_t)hdr[16] << 24) | ((uint32_t)hdr[17] << 16) |
             ((uint32_t)hdr[18] << 8) | hdr[19];
    *out_h = ((uint32_t)hdr[20] << 24) | ((uint32_t)hdr[21] << 16) |
             ((uint32_t)hdr[22] << 8) | hdr[23];
    return 1;
}

// ---------------------------------------------------------------------------
// Cleanup
// ---------------------------------------------------------------------------

static void destroy_buf(VkBuffer b, VkDeviceMemory m) {
    if (b) vkDestroyBuffer(g_device, b, NULL);
    if (m) vkFreeMemory(g_device, m, NULL);
}

static void cleanup(void) {
    if (g_device) {
        vkDeviceWaitIdle(g_device);
        destroy_buf(g_vbuf, g_vbuf_memory);
        destroy_buf(g_readback, g_readback_memory);
        if (g_pipeline) vkDestroyPipeline(g_device, g_pipeline, NULL);
        if (g_pipeline_layout)
            vkDestroyPipelineLayout(g_device, g_pipeline_layout, NULL);
        if (g_vs) vkDestroyShaderModule(g_device, g_vs, NULL);
        if (g_fs) vkDestroyShaderModule(g_device, g_fs, NULL);
        if (g_framebuffer) vkDestroyFramebuffer(g_device, g_framebuffer, NULL);
        if (g_render_pass) vkDestroyRenderPass(g_device, g_render_pass, NULL);
        if (g_color_view) vkDestroyImageView(g_device, g_color_view, NULL);
        if (g_depth_view) vkDestroyImageView(g_device, g_depth_view, NULL);
        if (g_color_image) vkDestroyImage(g_device, g_color_image, NULL);
        if (g_depth_image) vkDestroyImage(g_device, g_depth_image, NULL);
        if (g_color_memory) vkFreeMemory(g_device, g_color_memory, NULL);
        if (g_depth_memory) vkFreeMemory(g_device, g_depth_memory, NULL);
        if (g_pool) vkDestroyCommandPool(g_device, g_pool, NULL);
        vkDestroyDevice(g_device, NULL);
    }
    if (g_instance) vkDestroyInstance(g_instance, NULL);
}

// ---------------------------------------------------------------------------
// Vulkan setup
// ---------------------------------------------------------------------------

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

static int create_image(VkFormat format, VkImageUsageFlags usage,
                        VkImageAspectFlags aspect, VkImage* image,
                        VkDeviceMemory* memory, VkImageView* view) {
    VkImageCreateInfo ii;
    memset(&ii, 0, sizeof ii);
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = (VkExtent3D){g_width, g_height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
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
    vi.subresourceRange =
        (VkImageSubresourceRange){aspect, 0, 1, 0, 1};
    CHECK(vkCreateImageView(g_device, &vi, NULL, view));
    return 0;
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

static int create_render_pass(void) {
    VkAttachmentDescription att[2];
    memset(att, 0, sizeof att);
    att[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    att[1].format = VK_FORMAT_D32_SFLOAT;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref = {
        0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref = {
        1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub;
    memset(&sub, 0, sizeof sub);
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    sub.pDepthStencilAttachment = &depth_ref;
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
    rpi.attachmentCount = 2;
    rpi.pAttachments = att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    CHECK(vkCreateRenderPass(g_device, &rpi, NULL, &g_render_pass));

    VkImageView views[2] = {g_color_view, g_depth_view};
    VkFramebufferCreateInfo fbi;
    memset(&fbi, 0, sizeof fbi);
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = g_render_pass;
    fbi.attachmentCount = 2;
    fbi.pAttachments = views;
    fbi.width = g_width;
    fbi.height = g_height;
    fbi.layers = 1;
    CHECK(vkCreateFramebuffer(g_device, &fbi, NULL, &g_framebuffer));
    return 0;
}

static int create_pipeline(void) {
    const char* dir = AURORA_SHADER_DIR;
    char vs_path[1024], fs_path[1024];
    snprintf(vs_path, sizeof vs_path, "%s/cube.vert.spv", dir);
    snprintf(fs_path, sizeof fs_path, "%s/cube.frag.spv", dir);
    g_vs = make_module(vs_path);
    g_fs = make_module(fs_path);
    if (!g_vs || !g_fs) {
        cleanup();
        return 1;
    }

    VkPushConstantRange push;
    memset(&push, 0, sizeof push);
    push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    push.offset = 0;
    push.size = 16 * sizeof(float);
    VkPipelineLayoutCreateInfo pli;
    memset(&pli, 0, sizeof pli);
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &push;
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
        0, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, pos)};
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
    rs.cullMode = VK_CULL_MODE_NONE;  // both sides drawn; depth must resolve
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof ms);
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds;
    memset(&ds, 0, sizeof ds);
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    ds.depthBoundsTestEnable = VK_FALSE;
    ds.stencilTestEnable = VK_FALSE;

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
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cbs;
    ci.layout = g_pipeline_layout;
    ci.renderPass = g_render_pass;
    CHECK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, NULL,
                                    &g_pipeline));
    return 0;
}

// ---------------------------------------------------------------------------
// CPU reference rasterizer (same MVP, viewport and z-buffer as the GPU path)
// ---------------------------------------------------------------------------

static void project(const Mat4* mvp, const float pos[3], double* sx,
                    double* sy, double* z) {
    float clip[4];
    mat_apply(mvp, pos, clip);  // identical to the vertex shader expression
    const double invw = 1.0 / (double)clip[3];
    const double ndc_x = (double)clip[0] * invw;
    const double ndc_y = (double)clip[1] * invw;
    const double ndc_z = (double)clip[2] * invw;
    *sx = (ndc_x * 0.5 + 0.5) * (double)g_width;
    *sy = (ndc_y * 0.5 + 0.5) * (double)g_height;
    *z = ndc_z;
}

static double edge_fn(double ax, double ay, double bx, double by, double px,
                      double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

static uint8_t unorm8(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 255;
    return (uint8_t)lroundf(value * 255.0f);
}

// Renders kVertices (36) with the same order and depth rule as the GPU.
static void cpu_reference(const Mat4* mvp, uint8_t* rgb, float* depth,
                          int8_t* face_id, uint32_t* covered) {
    for (int i = 0; i < g_width * g_height; ++i) {
        depth[i] = 1.0f;
        face_id[i] = -1;
        rgb[3 * i + 0] = 0;
        rgb[3 * i + 1] = 0;
        rgb[3 * i + 2] = 0;
    }
    *covered = 0;
    for (int t = 0; t < 36 / 3; ++t) {
        double sx[3], sy[3], z[3];
        for (int k = 0; k < 3; ++k)
            project(mvp, kVertices[t * 3 + k].pos, &sx[k], &sy[k], &z[k]);
        const double area2 =
            edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
        if (fabs(area2) < 1e-12) continue;
        const bool positive = area2 > 0.0;
        double minx = sx[0], maxx = sx[0], miny = sy[0], maxy = sy[0];
        for (int k = 1; k < 3; ++k) {
            if (sx[k] < minx) minx = sx[k];
            if (sx[k] > maxx) maxx = sx[k];
            if (sy[k] < miny) miny = sy[k];
            if (sy[k] > maxy) maxy = sy[k];
        }
        int bx0 = (int)floor(minx), bx1 = (int)ceil(maxx);
        int by0 = (int)floor(miny), by1 = (int)ceil(maxy);
        if (bx0 < 0) bx0 = 0;
        if (by0 < 0) by0 = 0;
        if (bx1 >= g_width) bx1 = g_width - 1;
        if (by1 >= g_height) by1 = g_height - 1;
        // Vertex-buffer face order: +X, +Y, +Z (visible) then -X, -Y, -Z.
        // kVertices stores one colour per face group in that same order.
        const int color_index = (t < 6) ? (t / 2) : 3 + (t - 6) / 2;
        const Vertex* v0 = &kVertices[t * 3];
        const uint8_t cr = unorm8(v0->color[0]);
        const uint8_t cg = unorm8(v0->color[1]);
        const uint8_t cb = unorm8(v0->color[2]);
        for (int py = by0; py <= by1; ++py) {
            const double dy = (double)py + 0.5;
            for (int px = bx0; px <= bx1; ++px) {
                const double dx = (double)px + 0.5;
                const double e0 =
                    edge_fn(sx[1], sy[1], sx[2], sy[2], dx, dy);
                const double e1 =
                    edge_fn(sx[2], sy[2], sx[0], sy[0], dx, dy);
                const double e2 =
                    edge_fn(sx[0], sy[0], sx[1], sy[1], dx, dy);
                const bool inside =
                    positive ? (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0)
                             : (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0);
                if (!inside) continue;
                const double l0 = e0 / area2;
                const double l1 = e1 / area2;
                const double l2 = e2 / area2;
                const double frag_z = l0 * z[0] + l1 * z[1] + l2 * z[2];
                const int idx = py * g_width + px;
                if (frag_z < (double)depth[idx]) {
                    if (face_id[idx] < 0) ++*covered;
                    depth[idx] = (float)frag_z;
                    face_id[idx] = (int8_t)color_index;
                    rgb[3 * idx + 0] = cr;
                    rgb[3 * idx + 1] = cg;
                    rgb[3 * idx + 2] = cb;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    read_graphics_size_env();
    char png_path[1024];
    char ppm_path[1024];
    if (argc > 1) {
        snprintf(png_path, sizeof png_path, "%s", argv[1]);
    } else {
        snprintf(png_path, sizeof png_path, "%s/cube.png",
                 AURORA_CUBE_OUTPUT_DIR);
    }
    if (argc > 2) {
        snprintf(ppm_path, sizeof ppm_path, "%s", argv[2]);
    } else {
        snprintf(ppm_path, sizeof ppm_path, "%s", png_path);
        char* dot = strrchr(ppm_path, '.');
        if (dot) *dot = '\0';
        strncat(ppm_path, ".ppm", sizeof ppm_path - strlen(ppm_path) - 1);
    }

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
        fprintf(stderr, "FAIL: expected exactly one physical device, got %u\n",
                count);
        cleanup();
        return 1;
    }
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_phys, &props);
    printf("physical device: %s\n", props.deviceName);
    printf("apiVersion: %u.%u.%u\n", VK_API_VERSION_MAJOR(props.apiVersion),
           VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion));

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

    if (create_image(VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, &g_color_image, &g_color_memory,
                     &g_color_view))
        return 1;
    if (create_image(VK_FORMAT_D32_SFLOAT,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT, &g_depth_image, &g_depth_memory,
                     &g_depth_view))
        return 1;
    if (create_vertex_buffer()) return 1;
    if (create_readback_buffer()) return 1;
    if (create_render_pass()) return 1;
    if (create_pipeline()) return 1;

    // ------------------------------------------------------------------
    // Camera + MVP (computed on the host, passed as four vec4 push constants)
    // ------------------------------------------------------------------
    const float eye[3] = {3.2f, 2.4f, 4.0f};
    const float target[3] = {0.0f, 0.0f, 0.0f};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    const float fovy = 40.0f * 3.14159265358979323846f / 180.0f;
    const float aspect = (float)g_width / (float)g_height;
    const float znear = 1.0f, zfar = 20.0f;
    Mat4 proj = mat_perspective(fovy, aspect, znear, zfar);
    Mat4 view = mat_look_at(eye, target, up);
    Mat4 mvp = mat_mul(proj, view);
    float push[16];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) push[4 * r + c] = mvp.m[r][c];

    printf("cube: %dx%d, 36 vertices / 12 triangles, depth VK_FORMAT_D32_SFLOAT\n",
           g_width, g_height);
    // Analytic face visibility: a face is front-facing when the vector from
    // its centre to the camera points along its outward normal.
    int visible[6] = {0, 0, 0, 0, 0, 0};
    int visible_count = 0;
    for (int f = 0; f < 6; ++f) {
        float to_eye[3];
        const float centre[3] = {kFaceNormal[f][0], kFaceNormal[f][1],
                                 kFaceNormal[f][2]};
        vec3_sub(eye, centre, to_eye);
        if (vec3_dot(to_eye, kFaceNormal[f]) > 0.0f) {
            visible[f] = 1;
            ++visible_count;
        }
    }
    printf("cube: camera-facing faces:");
    for (int f = 0; f < 6; ++f)
        if (visible[f]) printf(" %s", kFaceName[f]);
    printf(" (drawn first; hidden faces drawn last so depth testing is "
           "observable)\n");
    if (visible_count != 3) {
        fprintf(stderr, "FAIL: expected 3 camera-facing faces, got %d\n",
                visible_count);
        cleanup();
        return 1;
    }

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    VkClearValue clears[2];
    memset(clears, 0, sizeof clears);
    clears[0].color.float32[0] = 0.045f;
    clears[0].color.float32[1] = 0.05f;
    clears[0].color.float32[2] = 0.07f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    VkRenderPassBeginInfo rbi;
    memset(&rbi, 0, sizeof rbi);
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = g_render_pass;
    rbi.framebuffer = g_framebuffer;
    rbi.renderArea = (VkRect2D){{0, 0}, {g_width, g_height}};
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(g_cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipeline);
    vkCmdPushConstants(g_cb, g_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                       sizeof push, push);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(g_cb, 0, 1, &g_vbuf, &offset);
    // First the six camera-facing triangles, then the six hidden ones.
    vkCmdDraw(g_cb, 18, 1, 0, 0);
    vkCmdDraw(g_cb, 18, 1, 18, 0);
    vkCmdEndRenderPass(g_cb);
    VkBufferImageCopy region;
    memset(&region, 0, sizeof region);
    region.imageSubresource = (VkImageSubresourceLayers){
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = (VkOffset3D){0, 0, 0};
    region.imageExtent = (VkExtent3D){g_width, g_height, 1};
    vkCmdCopyImageToBuffer(g_cb, g_color_image,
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

    // ------------------------------------------------------------------
    // Readback and verification
    // ------------------------------------------------------------------
    void* rb = NULL;
    CHECK(vkMapMemory(g_device, g_readback_memory, 0, VK_WHOLE_SIZE, 0, &rb));
    const uint8_t* gpu = (const uint8_t*)rb;

    uint8_t* cpu_rgb = (uint8_t*)malloc((size_t)g_width * g_height * 3);
    float* cpu_depth = (float*)malloc((size_t)g_width * g_height * sizeof(float));
    int8_t* cpu_face = (int8_t*)malloc((size_t)g_width * g_height);
    if (!cpu_rgb || !cpu_depth || !cpu_face) {
        fprintf(stderr, "FAIL: out of host memory for the reference buffers\n");
        cleanup();
        return 1;
    }
    uint32_t cpu_covered = 0;
    cpu_reference(&mvp, cpu_rgb, cpu_depth, cpu_face, &cpu_covered);

    const uint8_t bg[3] = {unorm8(clears[0].color.float32[0]),
                           unorm8(clears[0].color.float32[1]),
                           unorm8(clears[0].color.float32[2])};
    uint32_t gpu_covered = 0;
    uint32_t mismatch = 0;
    uint32_t hidden_color_pixels = 0;
    for (int i = 0; i < g_width * g_height; ++i) {
        const uint8_t* p = gpu + 4 * i;
        const bool is_bg = p[0] == bg[0] && p[1] == bg[1] && p[2] == bg[2];
        if (!is_bg) ++gpu_covered;
        if (cpu_face[i] >= 0) {
            const uint8_t* expected = cpu_rgb + 3 * i;
            if (p[0] != expected[0] || p[1] != expected[1] ||
                p[2] != expected[2])
                ++mismatch;
        } else if (!is_bg) {
            ++mismatch;  // GPU drew outside the reference cube
        }
        // Hidden faces must never win a pixel: with depth test LESS every
        // hidden-face fragment is behind a camera-facing one.
        for (int f = 3; f < 6; ++f) {
            const Vertex* v = &kVertices[f * 6];
            if (p[0] == unorm8(v->color[0]) &&
                p[1] == unorm8(v->color[1]) &&
                p[2] == unorm8(v->color[2]))
                ++hidden_color_pixels;
        }
    }
    EXPECT(gpu_covered == cpu_covered ||
               (gpu_covered > cpu_covered ? gpu_covered - cpu_covered
                                          : cpu_covered - gpu_covered) <=
                   cpu_covered / 100 + 16,
           "GPU coverage matches the CPU reference");
    EXPECT(cpu_covered > (uint32_t)(0.20 * g_width * g_height) &&
               cpu_covered < (uint32_t)(0.85 * g_width * g_height),
           "cube covers a sensible fraction of the framebuffer");
    EXPECT(mismatch <= cpu_covered / 200 + 500,
           "GPU image matches the CPU reference rasterizer");
    EXPECT(hidden_color_pixels == 0,
           "no hidden-face colour wins a pixel (depth test removes back faces)");
    printf("cube: coverage gpu=%u cpu=%u (%.1f%% of %d pixels), background %u\n",
           gpu_covered, cpu_covered,
           100.0 * (double)gpu_covered / (double)(g_width * g_height), g_width * g_height,
           (uint32_t)(g_width * g_height) - gpu_covered);
    printf("cube: reference mismatches %u / %u covered (%.3f%%)\n", mismatch,
           cpu_covered,
           100.0 * (double)mismatch / (double)(cpu_covered ? cpu_covered : 1));
    printf("cube: hidden-face colour pixels: %u\n", hidden_color_pixels);

    // Explicit per-face samples: find an interior pixel of each visible face
    // in the reference image and check the GPU wrote exactly that face colour.
    for (int f = 0; f < 6; ++f) {
        if (!visible[f]) continue;
        const Vertex* v = &kVertices[f * 6];
        const uint8_t want[3] = {unorm8(v->color[0]), unorm8(v->color[1]),
                                 unorm8(v->color[2])};
        // Face centre in world space projects near the middle of the face.
        const float centre[3] = {kFaceNormal[f][0], kFaceNormal[f][1],
                                 kFaceNormal[f][2]};
        double cx, cy, cz;
        project(&mvp, centre, &cx, &cy, &cz);
        int found = 0;
        for (int radius = 0; radius < 200 && !found; radius += 2) {
            for (int dy = -radius; dy <= radius && !found; dy += 2) {
                for (int dx = -radius; dx <= radius && !found; dx += 2) {
                    const int x = (int)cx + dx;
                    const int y = (int)cy + dy;
                    if (x < 1 || y < 1 || x >= g_width - 1 || y >= g_height - 1) continue;
                    const int i = y * g_width + x;
                    if (cpu_face[i] != f) continue;
                    bool interior = true;
                    for (int oy = -1; oy <= 1 && interior; ++oy)
                        for (int ox = -1; ox <= 1; ++ox)
                            if (cpu_face[(y + oy) * g_width + x + ox] != f)
                                interior = false;
                    if (!interior) continue;
                    const uint8_t* p = gpu + 4 * i;
                    const bool color_ok =
                        p[0] == want[0] && p[1] == want[1] && p[2] == want[2];
                    EXPECT(color_ok,
                           "visible face sample has the expected face colour");
                    printf("cube: face %s sample (%d,%d) = %u,%u,%u (want "
                           "%u,%u,%u) %s\n",
                           kFaceName[f], x, y, p[0], p[1], p[2], want[0],
                           want[1], want[2], color_ok ? "ok" : "MISMATCH");
                    found = 1;
                }
            }
        }
        if (!found)
            printf("cube: face %s has no interior pixel (skipped)\n",
                   kFaceName[f]);
    }

    // Depth buffer checks: cleared to 1.0 outside the cube, interpolated and
    // written on it, and equal to the CPU reference depth on sampled pixels.
    void* dm = NULL;
    CHECK(vkMapMemory(g_device, g_depth_memory, 0, VK_WHOLE_SIZE, 0, &dm));
    const float* dv = (const float*)dm;
    uint32_t depth_written = 0;
    for (int i = 0; i < g_width * g_height; ++i)
        if (dv[i] < 1.0f) ++depth_written;
    EXPECT(fabsf(dv[0] - 1.0f) < 1e-6f,
           "depth buffer was cleared to 1.0 outside the cube");
    EXPECT(dv[(g_height / 2) * g_width + g_width / 2] < 1.0f,
           "depth buffer was written where the cube is");
    EXPECT(depth_written <= cpu_covered + cpu_covered / 100 + 16 &&
               depth_written + 16 >= cpu_covered,
           "depth writes match the covered pixel count");
    uint32_t depth_checked = 0;
    uint32_t depth_mismatch = 0;
    for (int y = 0; y < g_height; y += 7) {
        for (int x = 0; x < g_width; x += 7) {
            const int i = y * g_width + x;
            if (cpu_face[i] < 0) continue;
            const uint8_t* p = gpu + 4 * i;
            const uint8_t* e = cpu_rgb + 3 * i;
            if (p[0] != e[0] || p[1] != e[1] || p[2] != e[2]) continue;
            ++depth_checked;
            if (fabsf(dv[i] - cpu_depth[i]) > 1e-4f) ++depth_mismatch;
        }
    }
    EXPECT(depth_checked > (uint32_t)(g_width * g_height) / 250,
           "sampled enough GPU pixels for depth checks");
    EXPECT(depth_mismatch == 0,
           "GPU depth matches the CPU reference at sampled pixels");
    printf("cube: depth buffer %dx%d, centre z=%.6f, corner z=%.6f, "
           "written=%u, sampled=%u mismatches=%u\n",
           g_width, g_height,
           dv[(g_height / 2) * g_width + g_width / 2], dv[0], depth_written, depth_checked,
           depth_mismatch);
    vkUnmapMemory(g_device, g_depth_memory);
    vkUnmapMemory(g_device, g_readback_memory);

    if (!write_png(png_path, gpu, g_width, g_height)) {
        fprintf(stderr, "FAIL: cannot write '%s'\n", png_path);
        cleanup();
        return 1;
    }
    if (!write_ppm(ppm_path, gpu, g_width, g_height)) {
        fprintf(stderr, "FAIL: cannot write '%s'\n", ppm_path);
        cleanup();
        return 1;
    }
    uint32_t pw = 0, ph = 0;
    if (!check_png_header(png_path, &pw, &ph)) {
        fprintf(stderr, "FAIL: '%s' is not a readable PNG\n", png_path);
        cleanup();
        return 1;
    }
    EXPECT((int)pw == g_width && (int)ph == g_height,
           "written PNG has the expected dimensions");
    printf("wrote %s (%ux%u PNG)\n", png_path, pw, ph);
    printf("wrote %s (P6 PPM)\n", ppm_path);

    free(cpu_rgb);
    free(cpu_depth);
    free(cpu_face);
    cleanup();
    if (g_failures) {
        fprintf(stderr, "cube: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("cube: PASS\n");
    return 0;
}
