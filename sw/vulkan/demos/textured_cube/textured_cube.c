// Aurora Vulkan textured-cube demo: a depth-tested 3D cube rendered through
// the loader, with a procedurally generated RGBA8 checkerboard sampled by the
// fragment shader (OpImageSampleImplicitLod -> class-5 TEX).
//
// Pipeline:
//   * 512x512 linear RGBA8 colour image + linear D32_SFLOAT depth image;
//   * 64x64 procedural checker texture, uploaded with vkCmdCopyBufferToImage
//     and transitioned to SHADER_READ_ONLY_OPTIMAL;
//   * combined image sampler (set 0, binding 0), linear filtering,
//     CLAMP_TO_EDGE, in the graphics pipeline layout;
//   * cube.vert/textured_cube.vert with per-face UV + the same 64-byte MVP
//     push constants as the untextured cube;
//   * the rasterizer interpolates UV perspective-correctly and the RefBackend
//     TEX unit does the bilinear lookup.
//
// The host also runs an independent CPU reference rasterizer with the same
// MVP, viewport, z-buffer and float TEX math, then verifies the GPU image
// pixel by pixel, checks that both checker tones appear, and writes PNG/PPM.
//
// Build: cmake (see sw/vulkan/README.md)
// Run:   VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json \
//          build/vulkan/aurora_vk_textured_cube build/vulkan/textured_cube.png
#include <vulkan/vulkan.h>

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_W 512
#define DEFAULT_H 512
#define TEX_W 64
#define TEX_H 64
#define CHECKER_BLOCK 8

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
    float pos[3];
    float uv[2];
} Vertex;

// Six faces (two CCW triangles each).  UVs map the unit square onto each face.
// The three camera-facing faces (+X, +Y, +Z) are drawn first, then the three
// hidden faces, so depth testing is observable.
static const Vertex kVertices[36] = {
    // +X
    {{1, -1, -1}, {0, 0}}, {{1, -1, 1}, {1, 0}}, {{1, 1, 1}, {1, 1}},
    {{1, -1, -1}, {0, 0}}, {{1, 1, 1}, {1, 1}}, {{1, 1, -1}, {0, 1}},
    // +Y
    {{-1, 1, -1}, {0, 0}}, {{1, 1, -1}, {1, 0}}, {{1, 1, 1}, {1, 1}},
    {{-1, 1, -1}, {0, 0}}, {{1, 1, 1}, {1, 1}}, {{-1, 1, 1}, {0, 1}},
    // +Z
    {{-1, -1, 1}, {0, 0}}, {{1, -1, 1}, {1, 0}}, {{1, 1, 1}, {1, 1}},
    {{-1, -1, 1}, {0, 0}}, {{1, 1, 1}, {1, 1}}, {{-1, 1, 1}, {0, 1}},
    // -X (hidden from the default camera)
    {{-1, -1, 1}, {0, 0}}, {{-1, -1, -1}, {1, 0}}, {{-1, 1, -1}, {1, 1}},
    {{-1, -1, 1}, {0, 0}}, {{-1, 1, -1}, {1, 1}}, {{-1, 1, 1}, {0, 1}},
    // -Y
    {{-1, -1, 1}, {0, 0}}, {{1, -1, 1}, {1, 0}}, {{1, -1, -1}, {1, 1}},
    {{-1, -1, 1}, {0, 0}}, {{1, -1, -1}, {1, 1}}, {{-1, -1, -1}, {0, 1}},
    // -Z
    {{1, -1, -1}, {0, 0}}, {{-1, -1, -1}, {1, 0}}, {{-1, 1, -1}, {1, 1}},
    {{1, -1, -1}, {0, 0}}, {{-1, 1, -1}, {1, 1}}, {{1, 1, -1}, {0, 1}},
};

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
static VkSampler g_sampler;
static VkDescriptorSetLayout g_set_layout;
static VkDescriptorPool g_desc_pool;
static VkDescriptorSet g_desc_set;
static VkImage g_tex_image;
static VkDeviceMemory g_tex_memory;
static VkImageView g_tex_view;
static VkBuffer g_tex_staging;
static VkDeviceMemory g_tex_staging_memory;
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
// Matrix helpers (Vulkan [0,1] depth, same conventions as the cube demo)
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
static void vec3_norm(float a[3]) {
    const float l = sqrtf(vec3_dot(a, a));
    if (l > 0.0f)
        for (int i = 0; i < 3; ++i) a[i] /= l;
}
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
        row[0] = 0;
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
// Procedural checker texture and the CPU-side TEX model
// ---------------------------------------------------------------------------

static uint8_t g_tex[TEX_W * TEX_H * 4];

static void make_checker(void) {
    for (int y = 0; y < TEX_H; ++y) {
        for (int x = 0; x < TEX_W; ++x) {
            const int light = ((x / CHECKER_BLOCK) + (y / CHECKER_BLOCK)) & 1;
            uint8_t* p = g_tex + (y * TEX_W + x) * 4;
            if (light) {
                p[0] = 230;
                p[1] = 96;
                p[2] = 48;
            } else {
                p[0] = 32;
                p[1] = 78;
                p[2] = 150;
            }
            p[3] = 255;
        }
    }
}

static float wrap_coord(float x, int repeat) {
    if (!(x == x)) return 0.0f;
    if (repeat) return x - floorf(x);
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}
static uint32_t clamp_index(int64_t i, uint32_t n) {
    if (i < 0) i = 0;
    if ((uint64_t)i >= n) i = n - 1;
    return (uint32_t)i;
}

// Exact Q16.16 bilinear sample, mirroring the RTL TMU / RefBackend contract
// (the fragment shader now samples with implicit LOD, so the GPU uses the
// integer path rather than the old float bilinear reference).
static void cpu_sample(float u, float v, uint8_t out[4]) {
    u = wrap_coord(u, 0);
    v = wrap_coord(v, 0);
    const uint32_t qu =
        (uint32_t)floor((double)u * 65536.0);
    const uint32_t qv =
        (uint32_t)floor((double)v * 65536.0);
    const int64_t fxs = (int64_t)qu * TEX_W - 32768;
    const int64_t fys = (int64_t)qv * TEX_H - 32768;
    const int64_t x0i = fxs >= 0 ? (fxs >> 16) : -(((-fxs) + 65535) >> 16);
    const int64_t y0i = fys >= 0 ? (fys >> 16) : -(((-fys) + 65535) >> 16);
    const uint32_t tx = (uint32_t)(fxs - (x0i << 16));
    const uint32_t ty = (uint32_t)(fys - (y0i << 16));
    const uint32_t x0 = clamp_index(x0i, TEX_W);
    const uint32_t x1 = clamp_index(x0i + 1, TEX_W);
    const uint32_t y0 = clamp_index(y0i, TEX_H);
    const uint32_t y1 = clamp_index(y0i + 1, TEX_H);
    const uint8_t* c00 = g_tex + (y0 * TEX_W + x0) * 4;
    const uint8_t* c10 = g_tex + (y0 * TEX_W + x1) * 4;
    const uint8_t* c01 = g_tex + (y1 * TEX_W + x0) * 4;
    const uint8_t* c11 = g_tex + (y1 * TEX_W + x1) * 4;
    for (int c = 0; c < 4; ++c) {
        const int64_t h0 = (int64_t)c00[c] * (65536 - tx) + (int64_t)c10[c] * tx;
        const int64_t h1 = (int64_t)c01[c] * (65536 - tx) + (int64_t)c11[c] * tx;
        const uint64_t value = (uint64_t)h0 * (65536 - ty) +
                               (uint64_t)h1 * ty;
        out[c] = (uint8_t)((value + (1ull << 31)) >> 32);
    }
}

// ---------------------------------------------------------------------------
// Cleanup / Vulkan setup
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
        destroy_buf(g_tex_staging, g_tex_staging_memory);
        if (g_pipeline) vkDestroyPipeline(g_device, g_pipeline, NULL);
        if (g_desc_pool) vkDestroyDescriptorPool(g_device, g_desc_pool, NULL);
        if (g_set_layout)
            vkDestroyDescriptorSetLayout(g_device, g_set_layout, NULL);
        if (g_pipeline_layout)
            vkDestroyPipelineLayout(g_device, g_pipeline_layout, NULL);
        if (g_sampler) vkDestroySampler(g_device, g_sampler, NULL);
        if (g_vs) vkDestroyShaderModule(g_device, g_vs, NULL);
        if (g_fs) vkDestroyShaderModule(g_device, g_fs, NULL);
        if (g_framebuffer) vkDestroyFramebuffer(g_device, g_framebuffer, NULL);
        if (g_render_pass) vkDestroyRenderPass(g_device, g_render_pass, NULL);
        if (g_color_view) vkDestroyImageView(g_device, g_color_view, NULL);
        if (g_depth_view) vkDestroyImageView(g_device, g_depth_view, NULL);
        if (g_tex_view) vkDestroyImageView(g_device, g_tex_view, NULL);
        if (g_color_image) vkDestroyImage(g_device, g_color_image, NULL);
        if (g_depth_image) vkDestroyImage(g_device, g_depth_image, NULL);
        if (g_tex_image) vkDestroyImage(g_device, g_tex_image, NULL);
        if (g_color_memory) vkFreeMemory(g_device, g_color_memory, NULL);
        if (g_depth_memory) vkFreeMemory(g_device, g_depth_memory, NULL);
        if (g_tex_memory) vkFreeMemory(g_device, g_tex_memory, NULL);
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
                        VkImageAspectFlags aspect, uint32_t w, uint32_t h,
                        VkImage* image, VkDeviceMemory* memory,
                        VkImageView* view) {
    VkImageCreateInfo ii;
    memset(&ii, 0, sizeof ii);
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = (VkExtent3D){w, h, 1};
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
    vi.subresourceRange = (VkImageSubresourceRange){aspect, 0, 1, 0, 1};
    CHECK(vkCreateImageView(g_device, &vi, NULL, view));
    return 0;
}

static VkBuffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                            VkDeviceMemory* mem) {
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(g_device, &bi, NULL, &buf) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_device, buf, &req);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(g_device, &ai, NULL, mem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    if (vkBindBufferMemory(g_device, buf, *mem, 0) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return buf;
}

static int create_vertex_buffer(void) {
    g_vbuf = make_buffer(sizeof kVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         &g_vbuf_memory);
    void* mapped = NULL;
    CHECK(vkMapMemory(g_device, g_vbuf_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    memcpy(mapped, kVertices, sizeof kVertices);
    vkUnmapMemory(g_device, g_vbuf_memory);
    return 0;
}

static int create_readback_buffer(void) {
    g_readback = make_buffer((VkDeviceSize)g_width * g_height * 4,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             &g_readback_memory);
    return 0;
}

static int create_texture(void) {
    if (create_image(VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, TEX_W, TEX_H, &g_tex_image,
                     &g_tex_memory, &g_tex_view))
        return 1;
    g_tex_staging = make_buffer(sizeof g_tex, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                &g_tex_staging_memory);
    if (!g_tex_staging) {
        fprintf(stderr, "FAIL: cannot create the texture staging buffer\n");
        return 1;
    }
    void* mapped = NULL;
    CHECK(vkMapMemory(g_device, g_tex_staging_memory, 0, VK_WHOLE_SIZE, 0,
                      &mapped));
    memcpy(mapped, g_tex, sizeof g_tex);
    vkUnmapMemory(g_device, g_tex_staging_memory);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    VkBufferImageCopy region;
    memset(&region, 0, sizeof region);
    region.imageSubresource =
        (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = (VkExtent3D){TEX_W, TEX_H, 1};
    vkCmdCopyBufferToImage(g_cb, g_tex_staging, g_tex_image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    VkImageMemoryBarrier barrier;
    memset(&barrier, 0, sizeof barrier);
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.image = g_tex_image;
    barrier.subresourceRange =
        (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0,
                         NULL, 1, &barrier);
    CHECK(vkEndCommandBuffer(g_cb));
    VkSubmitInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cb;
    CHECK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(g_queue));

    // Combined image sampler with linear filtering and CLAMP_TO_EDGE.
    VkSamplerCreateInfo sci;
    memset(&sci, 0, sizeof sci);
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    CHECK(vkCreateSampler(g_device, &sci, NULL, &g_sampler));

    VkDescriptorSetLayoutBinding binding;
    memset(&binding, 0, sizeof binding);
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo sli;
    memset(&sli, 0, sizeof sli);
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &binding;
    CHECK(vkCreateDescriptorSetLayout(g_device, &sli, NULL, &g_set_layout));
    VkDescriptorPoolSize ps;
    memset(&ps, 0, sizeof ps);
    ps.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ps.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpi;
    memset(&dpi, 0, sizeof dpi);
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    CHECK(vkCreateDescriptorPool(g_device, &dpi, NULL, &g_desc_pool));
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = g_desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_set_layout;
    CHECK(vkAllocateDescriptorSets(g_device, &ai, &g_desc_set));
    VkDescriptorImageInfo ii;
    memset(&ii, 0, sizeof ii);
    ii.imageView = g_tex_view;
    ii.sampler = g_sampler;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet w;
    memset(&w, 0, sizeof w);
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = g_desc_set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(g_device, 1, &w, 0, NULL);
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
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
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
    char vs_path[1024], fs_path[1024];
    snprintf(vs_path, sizeof vs_path, "%s/textured_cube.vert.spv",
             AURORA_SHADER_DIR);
    snprintf(fs_path, sizeof fs_path, "%s/textured_cube.frag.spv",
             AURORA_SHADER_DIR);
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
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_set_layout;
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
        1, 0, VK_FORMAT_R32G32_SFLOAT, (uint32_t)offsetof(Vertex, uv)};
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
    rs.cullMode = VK_CULL_MODE_NONE;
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
// CPU reference rasterizer (same MVP, viewport, z-buffer and TEX math)
// ---------------------------------------------------------------------------

static void project(const Mat4* mvp, const float pos[3], double* sx,
                    double* sy, double* z, double* invw) {
    float clip[4];
    mat_apply(mvp, pos, clip);
    const double iw = 1.0 / (double)clip[3];
    const double ndc_x = (double)clip[0] * iw;
    const double ndc_y = (double)clip[1] * iw;
    const double ndc_z = (double)clip[2] * iw;
    *sx = (ndc_x * 0.5 + 0.5) * (double)g_width;
    *sy = (ndc_y * 0.5 + 0.5) * (double)g_height;
    *z = ndc_z;
    *invw = iw;
}

static double edge_fn(double ax, double ay, double bx, double by, double px,
                      double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

static void cpu_reference(const Mat4* mvp, uint8_t* rgb, uint32_t* covered) {
    float* depth = (float*)malloc((size_t)g_width * g_height * sizeof(float));
    if (!depth) return;
    for (int i = 0; i < g_width * g_height; ++i) {
        depth[i] = 1.0f;
        rgb[3 * i + 0] = 0;
        rgb[3 * i + 1] = 0;
        rgb[3 * i + 2] = 0;
    }
    *covered = 0;
    for (int t = 0; t < 12; ++t) {
        double sx[3], sy[3], z[3], invw[3];
        double uv[3][2];
        for (int k = 0; k < 3; ++k) {
            const Vertex* v = &kVertices[t * 3 + k];
            project(mvp, v->pos, &sx[k], &sy[k], &z[k], &invw[k]);
            uv[k][0] = (double)v->uv[0];
            uv[k][1] = (double)v->uv[1];
        }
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
                const double denom =
                    l0 * invw[0] + l1 * invw[1] + l2 * invw[2];
                if (fabs(denom) < 1e-12) continue;
                const double ndc_z = l0 * z[0] + l1 * z[1] + l2 * z[2];
                const float fz = (float)ndc_z;
                const int idx = py * g_width + px;
                if (fz < depth[idx]) {
                    if (depth[idx] == 1.0f && fz < 1.0f) ++*covered;
                    depth[idx] = fz;
                    const float fu = (float)(
                        (l0 * invw[0] * uv[0][0] + l1 * invw[1] * uv[1][0] +
                         l2 * invw[2] * uv[2][0]) /
                        denom);
                    const float fv = (float)(
                        (l0 * invw[0] * uv[0][1] + l1 * invw[1] * uv[1][1] +
                         l2 * invw[2] * uv[2][1]) /
                        denom);
                    uint8_t rgba[4];
                    cpu_sample(fu, fv, rgba);
                    rgb[3 * idx + 0] = rgba[0];
                    rgb[3 * idx + 1] = rgba[1];
                    rgb[3 * idx + 2] = rgba[2];
                }
            }
        }
    }
    free(depth);
}

int main(int argc, char** argv) {
    read_graphics_size_env();
    char png_path[1024];
    char ppm_path[1024];
    if (argc > 1) {
        snprintf(png_path, sizeof png_path, "%s", argv[1]);
    } else {
        snprintf(png_path, sizeof png_path, "textured_cube.png");
    }
    snprintf(ppm_path, sizeof ppm_path, "%s", png_path);
    char* dot = strrchr(ppm_path, '.');
    if (dot && strlen(dot) < 8)
        strcpy(dot, ".ppm");
    else
        strncat(ppm_path, ".ppm",
                sizeof ppm_path - strlen(ppm_path) - 1);

    make_checker();

    VkApplicationInfo app;
    memset(&app, 0, sizeof app);
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora_vk_textured_cube";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    CHECK(vkCreateInstance(&ici, NULL, &g_instance));
    uint32_t count = 1;
    CHECK(vkEnumeratePhysicalDevices(g_instance, &count, &g_phys));
    if (count != 1) {
        fprintf(stderr, "FAIL: expected one physical device\n");
        cleanup();
        return 1;
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_phys, &props);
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

    if (create_image(VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, g_width, g_height,
                     &g_color_image, &g_color_memory, &g_color_view))
        return 1;
    if (create_image(VK_FORMAT_D32_SFLOAT,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT, g_width, g_height,
                     &g_depth_image, &g_depth_memory, &g_depth_view))
        return 1;
    if (create_vertex_buffer()) return 1;
    if (create_readback_buffer()) return 1;
    if (create_texture()) return 1;
    if (create_render_pass()) return 1;
    if (create_pipeline()) return 1;

    // CPU matrices: camera at (3.2, 2.6, 4.2) looking at the origin.
    const float eye[3] = {3.2f, 2.4f, 4.0f};
    const float target[3] = {0.0f, 0.0f, 0.0f};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    const Mat4 view = mat_look_at(eye, target, up);
    const Mat4 proj = mat_perspective(40.0f * 3.14159265f / 180.0f,
                                      (float)g_width / (float)g_height, 1.0f,
                                      20.0f);
    const Mat4 mvp = mat_mul(proj, view);
    float push[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) push[i * 4 + j] = mvp.m[i][j];

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    VkClearValue clears[2];
    memset(clears, 0, sizeof clears);
    clears[0].color = (VkClearColorValue){{0.04f, 0.05f, 0.08f, 1.0f}};
    clears[1].depthStencil.depth = 1.0f;
    clears[1].depthStencil.stencil = 0;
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
    vkCmdBindDescriptorSets(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            g_pipeline_layout, 0, 1, &g_desc_set, 0, NULL);
    vkCmdPushConstants(g_cb, g_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                       sizeof push, push);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(g_cb, 0, 1, &g_vbuf, &offset);
    vkCmdDraw(g_cb, 36, 1, 0, 0);
    vkCmdEndRenderPass(g_cb);
    VkBufferImageCopy region;
    memset(&region, 0, sizeof region);
    region.imageSubresource =
        (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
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

    void* rb = NULL;
    CHECK(vkMapMemory(g_device, g_readback_memory, 0, VK_WHOLE_SIZE, 0, &rb));
    const uint8_t* gpu_rgba = (const uint8_t*)rb;
    uint8_t* cpu_rgb = (uint8_t*)malloc((size_t)g_width * g_height * 3);
    if (!cpu_rgb) {
        fprintf(stderr, "FAIL: out of host memory for the CPU reference\n");
        cleanup();
        return 1;
    }
    uint32_t cpu_covered = 0;
    cpu_reference(&mvp, cpu_rgb, &cpu_covered);

    // The RTL TMU uses the exact Q16.16 bilinear contract from G6.6b; on
    // bilinear edges that can differ from this host float reference by one
    // 8-bit LSB.  The default stays exact for the RefBackend.
    int tex_lsb = 0;
    {
        const char* lsb = getenv("AURORA_VK_TEXTURE_LSB");
        if (lsb && lsb[0]) {
            long v = strtol(lsb, NULL, 10);
            if (v >= 0 && v <= 2) tex_lsb = (int)v;
        }
    }
    uint64_t gpu_covered = 0;
    uint64_t mismatches = 0;
    uint64_t max_delta = 0;
    uint64_t light_pixels = 0, dark_pixels = 0;
    uint32_t first_bad_x = 0, first_bad_y = 0;
    for (int y = 0; y < g_height; ++y) {
        for (int x = 0; x < g_width; ++x) {
            const size_t i = (size_t)y * g_width + x;
            const uint8_t* g = gpu_rgba + i * 4;
            const bool background =
                g[0] == 10 && g[1] == 13 && g[2] == 20;
            if (!background) ++gpu_covered;
            if (g[0] > 128)
                ++light_pixels;
            else if (g[2] > 128)
                ++dark_pixels;
            const uint8_t* c = cpu_rgb + i * 3;
            const bool cpu_bg = c[0] == 0 && c[1] == 0 && c[2] == 0;
            if (!background && !cpu_bg) {
                const int dr = abs((int)g[0] - (int)c[0]);
                const int dg = abs((int)g[1] - (int)c[1]);
                const int db = abs((int)g[2] - (int)c[2]);
                const int delta = dr > dg ? (dr > db ? dr : db)
                                          : (dg > db ? dg : db);
                if ((uint64_t)delta > max_delta)
                    max_delta = (uint64_t)delta;
                if (delta > tex_lsb) {
                    if (!mismatches) {
                        first_bad_x = (uint32_t)x;
                        first_bad_y = (uint32_t)y;
                    }
                    ++mismatches;
                }
            } else if (background != cpu_bg) {
                if (!mismatches) {
                    first_bad_x = (uint32_t)x;
                    first_bad_y = (uint32_t)y;
                }
                ++mismatches;
            }
        }
    }
    vkUnmapMemory(g_device, g_readback_memory);
    free(cpu_rgb);

    printf("physical device: %s\n", props.deviceName);
    printf("apiVersion: %u.%u.%u\n", VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion));
    printf("textured_cube: %dx%d, 36 vertices / 12 triangles, %dx%d RGBA8 "
           "checker (linear, CLAMP_TO_EDGE), depth VK_FORMAT_D32_SFLOAT\n",
           g_width, g_height, TEX_W, TEX_H);
    printf("textured_cube: coverage gpu=%llu cpu=%u (%.1f%% of %d pixels)\n",
           (unsigned long long)gpu_covered, cpu_covered,
           100.0 * (double)gpu_covered / (double)(g_width * g_height),
           g_width * g_height);
    printf("textured_cube: reference mismatches %llu / %llu covered "
           "(%.3f%%)",
           (unsigned long long)mismatches, (unsigned long long)gpu_covered,
           gpu_covered ? 100.0 * (double)mismatches / (double)gpu_covered
                       : 0.0);
    if (mismatches)
        printf(" first at (%u,%u)", first_bad_x, first_bad_y);
    printf("\n");
    printf("textured_cube: checker tones light=%llu dark=%llu pixels\n",
           (unsigned long long)light_pixels,
           (unsigned long long)dark_pixels);
    EXPECT(gpu_covered > (uint64_t)(g_width * g_height) / 4,
           "the textured cube covers at least a quarter of the image");
    EXPECT(mismatches == 0,
           "every covered GPU pixel matches the CPU reference");
    // The 1000-pixel tone threshold is calibrated for the default 512x512
    // image; scale it for the 64x64 RTL graphics target.
    const uint64_t min_tone =
        1000ull * (uint64_t)g_width * (uint64_t)g_height / (512ull * 512ull);
    EXPECT(light_pixels > (min_tone ? min_tone : 1) &&
               dark_pixels > (min_tone ? min_tone : 1),
           "both checker tones are visible");

    if (!write_ppm(ppm_path, gpu_rgba, g_width, g_height)) {
        fprintf(stderr, "FAIL: cannot write '%s'\n", ppm_path);
        g_failures++;
    }
    if (!write_png(png_path, gpu_rgba, g_width, g_height)) {
        fprintf(stderr, "FAIL: cannot write '%s'\n", png_path);
        g_failures++;
    }
    uint32_t pw = 0, ph = 0;
    EXPECT(check_png_header(png_path, &pw, &ph) && pw == (uint32_t)g_width &&
               ph == (uint32_t)g_height,
           "written PNG has the expected dimensions");
    printf("wrote %s (%dx%d PNG)\n", png_path, g_width, g_height);
    printf("wrote %s (P6 PPM)\n", ppm_path);

    cleanup();
    if (g_failures) {
        fprintf(stderr, "textured_cube: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("textured_cube: PASS\n");
    return 0;
}
