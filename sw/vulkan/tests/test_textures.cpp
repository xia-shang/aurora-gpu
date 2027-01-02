// Sampled-image (texture) tests for the Aurora ICD, linked directly against
// libvulkan_aurora.so.
//
// Covers the G6 software/Vulkan texture increment:
//   * VK_IMAGE_USAGE_SAMPLED_BIT image + view + VkSampler (nearest/linear,
//     clamp/repeat) and vkCmdCopyBufferToImage upload;
//   * a graphics pipeline with a combined image sampler descriptor set that
//     binds the sampler2D used by the fragment SPIR-V;
//   * OpImageSampleImplicitLod nearest/linear and OpImageFetch (TLD) through
//     the software rasterizer + RefBackend texture unit, with a CPU reference
//     that reproduces the TEX math;
//   * loud rejection of unsupported sampler state and of sampling an image
//     that was never transitioned to SHADER_READ_ONLY_OPTIMAL.
#include <vulkan/vulkan.h>

#include "../src/backend/astc_decode.h"
#include "../src/backend/bc_decode.h"
#include "../../../tests/astc_test_blocks.h"
#include "../src/backend/srgb_lut.h"
#include "spirv_patch.hpp"
#include "spirv13_modules.hpp"
#include "../include/aurora/backend.hpp"
#include "../include/aurora/tex_formats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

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

constexpr uint32_t kW = 64;
constexpr uint32_t kH = 64;
constexpr uint32_t kTex = 8;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

// Hand-built SPIR-V compute fixture for bounded cube/cube-array OpImageFetch
// (glslang has no cube texelFetch spelling).  One invocation fetches the
// constant coordinate ivec3 (layer, u, v) [ivec4 with ignored trailing
// component for CubeArray] at the optional integer Lod and stores the four
// result components to the binding-1 storage buffer.  integer_image selects
// uvec4/ivec4 raw-word results.
std::vector<uint8_t> make_cube_fetch_module(bool arrayed, bool integer_image,
                                            bool signed_image, int32_t layer,
                                            int32_t u, int32_t v, int32_t lod,
                                            bool include_lod,
                                            bool const_offset = false) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t scalar_t =
        integer_image ? (signed_image ? int_t : uint_t) : float_t;
    const uint32_t coord_scalar_t = int_t;
    const uint32_t coord_comps = arrayed ? 4u : 3u;
    const uint32_t coord_t = nid();
    const uint32_t v4_t = nid();
    const uint32_t arr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_scalar_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t out_var = nid();
    const uint32_t tex_var = nid();
    const uint32_t ci0 = nid();
    const uint32_t ci1 = nid();
    const uint32_t ci2 = nid();
    const uint32_t ci3 = nid();
    const uint32_t ci4 = nid();
    const uint32_t c_layer = nid();
    const uint32_t c_u = nid();
    const uint32_t c_v = nid();
    const uint32_t c_extra = nid();
    const uint32_t coord_val = nid();
    const uint32_t lod_const = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});                    // OpCapability Shader
    if (arrayed) m.ins(17, {45});      // OpCapability SampledCubeArray
    m.ins(14, {0, 1});                 // Logical GLSL450
    m.entry_point_vec(5, mainf, "main", {out_var, tex_var});
    m.ins(16, {mainf, 17, 1, 1, 1});   // LocalSize 1 1 1
    m.ins(71, {arr_t, 6, 4});          // ArrayStride 4
    m.ins(71, {block_t, 2});           // Block
    m.ins(72, {block_t, 0, 35, 0});    // member 0 offset 0
    m.ins(71, {out_var, 34, 0});       // DescriptorSet 0
    m.ins(71, {out_var, 33, 1});       // Binding 1
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});       // Binding 0
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    m.ins(23, {coord_t, coord_scalar_t, coord_comps});
    m.ins(23, {v4_t, scalar_t, 4});
    m.ins(25, {img_t, scalar_t, 3u, 0u, arrayed ? 1u : 0u, 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(43, {int_t, ci0, 0});
    m.ins(43, {int_t, ci1, 1});
    m.ins(43, {int_t, ci2, 2});
    m.ins(43, {int_t, ci3, 3});
    m.ins(43, {int_t, ci4, 4});
    m.ins(43, {int_t, c_layer, static_cast<uint32_t>(layer)});
    m.ins(43, {int_t, c_u, static_cast<uint32_t>(u)});
    m.ins(43, {int_t, c_v, static_cast<uint32_t>(v)});
    m.ins(43, {int_t, c_extra, 9u});
    {
        std::vector<uint32_t> ca = {coord_t, coord_val, c_layer, c_u, c_v};
        if (coord_comps == 4) ca.push_back(c_extra);
        m.ins(44, ca);
    }
    m.ins(28, {arr_t, scalar_t, ci4});
    m.ins(30, {block_t, arr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_scalar_t, 12, scalar_t});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    if (include_lod)
        m.ins(43, {int_t, lod_const, static_cast<uint32_t>(lod)});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(100, {img_t, imgv, sampv});
    std::vector<uint32_t> a = {v4_t, res, imgv, coord_val};
    if (include_lod || const_offset) {
        uint32_t mask = 0;
        if (include_lod) mask |= 0x2u;
        if (const_offset) mask |= 0x8u;
        a.push_back(mask);
        if (include_lod) a.push_back(lod_const);
        if (const_offset) a.push_back(coord_val);
    }
    m.ins(95, a);
    const uint32_t idxs[4] = {ci0, ci1, ci2, ci3};
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t x = nid();
        m.ins(81, {scalar_t, x, res, c});
        const uint32_t ptr = nid();
        m.ins(65, {ptr_scalar_t, ptr, out_var, ci0, idxs[c]});
        m.ins(62, {ptr, x});
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

// Hand-built SPIR-V 2D float texelFetch probe: fetches the constant ivec2
// coordinate at Lod 0 and stores the four result floats to binding 1 (matching
// the integer/cube fetch fixture layout).  Used by the packed UFLOAT TLD
// exact-decode checks without adding a new shader file.
std::vector<uint8_t> make_tex2d_fetch_module(int32_t x, int32_t y) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t float_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t coord_t = nid();
    const uint32_t v4_t = nid();
    const uint32_t arr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_scalar_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    const uint32_t out_var = nid();
    const uint32_t tex_var = nid();
    const uint32_t ci0 = nid();
    const uint32_t ci1 = nid();
    const uint32_t ci2 = nid();
    const uint32_t ci3 = nid();
    const uint32_t ci4 = nid();
    const uint32_t c_x = nid();
    const uint32_t c_y = nid();
    const uint32_t c_lod = nid();
    const uint32_t coord_val = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t sampv = nid();
    const uint32_t imgv = nid();
    const uint32_t res = nid();

    m.ins(17, {1});                    // OpCapability Shader
    m.ins(14, {0, 1});                 // Logical GLSL450
    m.entry_point_vec(5, mainf, "main", {out_var, tex_var});
    m.ins(16, {mainf, 17, 1, 1, 1});   // LocalSize 1 1 1
    m.ins(71, {arr_t, 6, 4});          // ArrayStride 4
    m.ins(71, {block_t, 2});           // Block
    m.ins(72, {block_t, 0, 35, 0});    // member 0 offset 0
    m.ins(71, {out_var, 34, 0});       // DescriptorSet 0
    m.ins(71, {out_var, 33, 1});       // Binding 1
    m.ins(71, {tex_var, 34, 0});
    m.ins(71, {tex_var, 33, 0});       // Binding 0
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(22, {float_t, 32});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    m.ins(23, {coord_t, int_t, 2});
    m.ins(23, {v4_t, float_t, 4});
    m.ins(25, {img_t, float_t, 1u, 0u, 0u, 0u, 1u, 0u});
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(43, {int_t, ci0, 0});
    m.ins(43, {int_t, ci1, 1});
    m.ins(43, {int_t, ci2, 2});
    m.ins(43, {int_t, ci3, 3});
    m.ins(43, {int_t, ci4, 4});
    m.ins(43, {int_t, c_x, static_cast<uint32_t>(x)});
    m.ins(43, {int_t, c_y, static_cast<uint32_t>(y)});
    m.ins(43, {int_t, c_lod, 0});
    m.ins(44, {coord_t, coord_val, c_x, c_y});  // OpCompositeConstruct
    m.ins(28, {arr_t, float_t, ci4});  // float[4]
    m.ins(30, {block_t, arr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_scalar_t, 12, float_t});
    m.ins(59, {ptr_samp_t, tex_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    m.ins(61, {samp_t, sampv, tex_var});
    m.ins(100, {img_t, imgv, sampv});
    // OpImageFetch with ImageOperands Lod (0x2) pinned to Lod 0.
    m.ins(95, {v4_t, res, imgv, coord_val, 0x2u, c_lod});
    const uint32_t idxs[4] = {ci0, ci1, ci2, ci3};
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t v = nid();
        m.ins(81, {float_t, v, res, c});  // OpCompositeExtract
        const uint32_t ptr = nid();
        m.ins(65, {ptr_scalar_t, ptr, out_var, ci0, idxs[c]});
        m.ins(62, {ptr, v});
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

// Hand-built SPIR-V compute probe for bounded 3D storage images
// (image3D/uimage3D).  Binding 0 src image3D, binding 1 dst image3D,
// binding 2 storage-buffer Out { uint data[16]; }.  The probe queries the
// source image size/levels, reads a fixed in-range and fixed out-of-range
// ivec3 coordinate, and writes fixed uvec4 texels to both coordinates.
// `format` is the SPIR-V image format (33 R32ui or 32 Rgba8ui).
std::vector<uint8_t> make_storage3d_probe_module(
    uint32_t format, int32_t cx, int32_t cy, int32_t cz, int32_t ox,
    int32_t oy, int32_t oz, uint32_t w0, uint32_t w1, uint32_t w2,
    uint32_t w3, uint32_t oob_value = 0x5A5A5A5Au) {
    using aurora_spirv13_test::Module;
    Module m(aurora_spirv13_test::kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t int_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t v3i_t = nid();
    const uint32_t v3u_t = nid();
    const uint32_t v4u_t = nid();
    const uint32_t arr_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_uint_t = nid();
    const uint32_t img_t = nid();
    const uint32_t ptr_img_t = nid();
    const uint32_t src_var = nid();
    const uint32_t dst_var = nid();
    const uint32_t out_var = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();
    const uint32_t ci0 = nid();
    const uint32_t ci16 = nid();
    uint32_t ci_idx[16];
    for (uint32_t i = 0; i < 16; ++i) ci_idx[i] = nid();
    const uint32_t c_zero = nid();
    const uint32_t c_w0 = nid();
    const uint32_t c_w1 = nid();
    const uint32_t c_w2 = nid();
    const uint32_t c_w3 = nid();
    const uint32_t c_oob = nid();
    const uint32_t c_cx = nid();
    const uint32_t c_cy = nid();
    const uint32_t c_cz = nid();
    const uint32_t c_ox = nid();
    const uint32_t c_oy = nid();
    const uint32_t c_oz = nid();
    const uint32_t coord = nid();
    const uint32_t oob_coord = nid();
    const uint32_t write_texel = nid();
    const uint32_t oob_texel = nid();

    m.ins(17, {1});   // OpCapability Shader
    m.ins(17, {50});  // OpCapability ImageQuery
    m.ins(14, {0, 1});
    m.entry_point_vec(5, mainf, "main", {out_var, src_var, dst_var});
    m.ins(16, {mainf, 17, 1, 1, 1});  // LocalSize 1 1 1
    m.ins(71, {arr_t, 6, 4});         // ArrayStride 4
    m.ins(71, {block_t, 2});          // Block
    m.ins(72, {block_t, 0, 35, 0});   // member 0 offset 0
    m.ins(71, {out_var, 34, 0});
    m.ins(71, {out_var, 33, 2});
    m.ins(71, {src_var, 34, 0});
    m.ins(71, {src_var, 33, 0});
    m.ins(71, {dst_var, 34, 0});
    m.ins(71, {dst_var, 33, 1});
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(21, {int_t, 32, 1});
    m.ins(21, {uint_t, 32, 0});
    m.ins(23, {v3i_t, int_t, 3});
    m.ins(23, {v3u_t, uint_t, 3});
    m.ins(23, {v4u_t, uint_t, 4});
    m.ins(25, {img_t, uint_t, 2u, 0u, 0u, 0u, 2u, format});  // 3D storage
    m.ins(32, {ptr_img_t, 0, img_t});
    m.ins(43, {int_t, ci0, 0});
    m.ins(43, {int_t, ci16, 16});
    for (uint32_t i = 0; i < 16; ++i)
        m.ins(43, {int_t, ci_idx[i], i});
    m.ins(28, {arr_t, uint_t, ci16});
    m.ins(30, {block_t, arr_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_uint_t, 12, uint_t});
    m.ins(43, {int_t, c_zero, 0});
    m.ins(43, {uint_t, c_w0, w0});
    m.ins(43, {uint_t, c_w1, w1});
    m.ins(43, {uint_t, c_w2, w2});
    m.ins(43, {uint_t, c_w3, w3});
    m.ins(43, {uint_t, c_oob, oob_value});
    m.ins(43, {int_t, c_cx, static_cast<uint32_t>(cx)});
    m.ins(43, {int_t, c_cy, static_cast<uint32_t>(cy)});
    m.ins(43, {int_t, c_cz, static_cast<uint32_t>(cz)});
    m.ins(43, {int_t, c_ox, static_cast<uint32_t>(ox)});
    m.ins(43, {int_t, c_oy, static_cast<uint32_t>(oy)});
    m.ins(43, {int_t, c_oz, static_cast<uint32_t>(oz)});
    m.ins(44, {v3i_t, coord, c_cx, c_cy, c_cz});
    m.ins(44, {v3i_t, oob_coord, c_ox, c_oy, c_oz});
    m.ins(44, {v4u_t, write_texel, c_w0, c_w1, c_w2, c_w3});
    m.ins(44, {v4u_t, oob_texel, c_oob, c_oob, c_oob, c_oob});
    m.ins(59, {ptr_img_t, src_var, 0});
    m.ins(59, {ptr_img_t, dst_var, 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    const uint32_t src_img = nid();
    const uint32_t dst_img = nid();
    m.ins(61, {img_t, src_img, src_var});  // OpLoad source storage image
    m.ins(61, {img_t, dst_img, dst_var});  // OpLoad destination image
    auto store_u = [&](uint32_t value, uint32_t index) {
        const uint32_t ptr = nid();
        m.ins(65, {ptr_uint_t, ptr, out_var, ci0, ci_idx[index]});
        m.ins(62, {ptr, value});
    };
    const uint32_t size = nid();
    m.ins(104, {v3u_t, size, src_img});  // OpImageQuerySize
    for (uint32_t c = 0; c < 3; ++c) {
        const uint32_t comp = nid();
        m.ins(81, {uint_t, comp, size, c});
        store_u(comp, c);
    }
    const uint32_t levels = nid();
    m.ins(106, {uint_t, levels, src_img});  // OpImageQueryLevels
    store_u(levels, 3);
    auto read_store = [&](uint32_t at, uint32_t base) {
        const uint32_t rd = nid();
        m.ins(98, {v4u_t, rd, src_img, at});  // OpImageRead
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t comp = nid();
            m.ins(81, {uint_t, comp, rd, c});
            store_u(comp, base + c);
        }
    };
    read_store(coord, 4);
    read_store(oob_coord, 8);
    m.ins(99, {dst_img, coord, write_texel});      // OpImageWrite
    m.ins(99, {dst_img, oob_coord, oob_texel});    // OOB write discarded
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(nid());
    return m.bytes();
}

// Exact packed UFLOAT decode reference matching format_info.cpp.
uint32_t packed_ufloat11_ref_bits(uint32_t v) {
    const uint32_t exp = (v >> 6) & 0x1fu;
    const uint32_t mant = v & 0x3fu;
    if (exp == 0) {
        const float f = static_cast<float>(mant) / 64.0f *
                        std::ldexp(1.0f, -14);
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    }
    if (exp == 31) return mant == 0 ? 0x7f800000u : 0x7fc00000u;
    const float f = (1.0f + static_cast<float>(mant) / 64.0f) *
                    std::ldexp(1.0f, static_cast<int>(exp) - 15);
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
uint32_t packed_ufloat10_ref_bits(uint32_t v) {
    const uint32_t exp = (v >> 5) & 0x1fu;
    const uint32_t mant = v & 0x1fu;
    if (exp == 0) {
        const float f = static_cast<float>(mant) / 32.0f *
                        std::ldexp(1.0f, -14);
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    }
    if (exp == 31) return mant == 0 ? 0x7f800000u : 0x7fc00000u;
    const float f = (1.0f + static_cast<float>(mant) / 32.0f) *
                    std::ldexp(1.0f, static_cast<int>(exp) - 15);
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
uint32_t packed_e5b9_ref_bits(uint32_t word, uint32_t shift) {
    const uint32_t exp = (word >> 27) & 0x1fu;
    const uint32_t mant = (word >> shift) & 0x1ffu;
    const float f = static_cast<float>(mant) *
                    std::ldexp(1.0f, -24 + static_cast<int>(exp));
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
void packed_ufloat_ref_decode(VkFormat fmt, uint32_t word, uint32_t out[4]) {
    if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        out[0] = packed_ufloat11_ref_bits(word & 0x7ffu);
        out[1] = packed_ufloat11_ref_bits((word >> 11) & 0x7ffu);
        out[2] = packed_ufloat10_ref_bits((word >> 22) & 0x3ffu);
    } else {
        out[0] = packed_e5b9_ref_bits(word, 0);
        out[1] = packed_e5b9_ref_bits(word, 9);
        out[2] = packed_e5b9_ref_bits(word, 18);
    }
    out[3] = 0x3f800000u;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init(bool expect_empty = true, bool sampler_filter_minmax = false,
              bool sampler_mirror_clamp = false,
              bool mirror_clamp_ext = false,
              bool v12_struct_always = false,
              bool image_sliced_view = true,
              bool image_2d_view_ext = true,
              bool image_2d_view_feature = true,
              bool sampler_2d_view_feature = true) {
        EXPECT(!expect_empty || aurora_icd_live_objects() == 0,
               "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "exactly one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.samplerFilterMinmax =
            sampler_filter_minmax ? VK_TRUE : VK_FALSE;
        v12.samplerMirrorClampToEdge =
            sampler_mirror_clamp ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT rgba10x6{};
        rgba10x6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        rgba10x6.formatRgba10x6WithoutYCbCrSampler = VK_TRUE;
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced{};
        sliced.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        sliced.imageSlicedViewOf3D = image_sliced_view ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT image2dview{};
        image2dview.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        image2dview.image2DViewOf3D =
            image_2d_view_feature ? VK_TRUE : VK_FALSE;
        image2dview.sampler2DViewOf3D =
            sampler_2d_view_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod{};
        minlod.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        minlod.minLod = VK_TRUE;
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nonseamless{};
        nonseamless.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        nonseamless.nonSeamlessCubeMap = VK_TRUE;
        if (image_sliced_view) {
            rgba10x6.pNext = &sliced;
            sliced.pNext = &image2dview;
        } else {
            rgba10x6.pNext = &image2dview;
        }
        image2dview.pNext = &minlod;
        minlod.pNext = &nonseamless;
        const bool use_v12 = sampler_filter_minmax || sampler_mirror_clamp ||
                             v12_struct_always;
        const char* ext_names[9];
        uint32_t ext_count = 0;
        ext_names[ext_count++] = "VK_EXT_rgba10x6_formats";
        ext_names[ext_count++] = "VK_EXT_image_view_min_lod";
        ext_names[ext_count++] = "VK_EXT_astc_decode_mode";
        ext_names[ext_count++] = "VK_EXT_non_seamless_cube_map";
        if (image_sliced_view)
            ext_names[ext_count++] = "VK_EXT_image_sliced_view_of_3d";
        if (image_2d_view_ext)
            ext_names[ext_count++] = "VK_EXT_image_2d_view_of_3d";
        if (mirror_clamp_ext)
            ext_names[ext_count++] = "VK_KHR_sampler_mirror_clamp_to_edge";
        VkPhysicalDeviceFeatures core{};
        core.imageCubeArray = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features = core;
        if (use_v12) {
            v12.pNext = &rgba10x6;
            f2.pNext = &v12;
        } else {
            f2.pNext = &rgba10x6;
        }
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = ext_names;
        dci.pNext = &f2;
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
    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

VkBuffer make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                     VkDeviceMemory* mem);
void destroy_buffer(Ctx& ctx, VkBuffer b, VkDeviceMemory m);

bool create_image_format(Ctx& ctx, Image* out, uint32_t w, uint32_t h,
                         VkImageUsageFlags usage,
                         VkFormat format = VK_FORMAT_R8G8B8A8_UNORM,
                         uint32_t mips = 1, uint32_t samples = 1) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = mips;
    ii.arrayLayers = 1;
    ii.samples = samples >= 8   ? VK_SAMPLE_COUNT_8_BIT
                 : samples >= 4 ? VK_SAMPLE_COUNT_4_BIT
                                : VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ii.format;
    vi.subresourceRange = {
        ii.format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                          : VK_IMAGE_ASPECT_COLOR_BIT,
        0, mips, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

// Uploads one solid colour per mip level of an 8x8 image (levels 1.. are
// 4x4/2x2/1x1).  This makes the sampled level identifiable from the rendered
// colour alone, independent of the filtering path.
bool upload_mip_colors(Ctx& ctx, const Image& tex,
                       const std::vector<std::array<uint8_t, 4>>& colors) {
    std::vector<uint8_t> pixels;
    struct Region {
        VkBufferImageCopy copy{};
        size_t offset = 0;
    };
    std::vector<Region> regions;
    uint32_t w = kTex, h = kTex;
    for (size_t level = 0; level < colors.size(); ++level) {
        Region r;
        r.offset = pixels.size();
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                pixels.insert(pixels.end(), colors[level].begin(),
                              colors[level].end());
        r.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,
                                   static_cast<uint32_t>(level), 0, 1};
        r.copy.imageExtent = {w, h, 1};
        regions.push_back(r);
        w = std::max(1u, w >> 1);
        h = std::max(1u, h >> 1);
    }
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBuffer staging = make_buffer(ctx, pixels.size(),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   &staging_mem);
    if (!staging) return false;
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, staging_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, pixels.data(), pixels.size());
    vkUnmapMemory(ctx.device, staging_mem);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    for (Region& r : regions) {
        r.copy.bufferOffset = r.offset;
        vkCmdCopyBufferToImage(ctx.cb, staging, tex.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &r.copy);
    }
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.image = tex.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                static_cast<uint32_t>(colors.size()), 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &barrier);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    destroy_buffer(ctx, staging, staging_mem);
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

VkBuffer make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                     VkDeviceMemory* mem) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &buf) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    if (vkBindBufferMemory(ctx.device, buf, *mem, 0) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return buf;
}

void destroy_buffer(Ctx& ctx, VkBuffer b, VkDeviceMemory m) {
    if (b) vkDestroyBuffer(ctx.device, b, nullptr);
    if (m) vkFreeMemory(ctx.device, m, nullptr);
}

VkShaderModule make_module_blob(Ctx& ctx, const std::vector<uint8_t>& blob,
                                const std::string& label) {
    EXPECT(!blob.empty(), ("read shader " + label).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule('%s') failed\n",
                     label.c_str());
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

VkShaderModule make_module(Ctx& ctx, const std::string& path) {
    return make_module_blob(ctx, read_file(path), path);
}

bool create_render_pass(Ctx& ctx, VkRenderPass* out, uint32_t samples = 1) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = samples >= 8   ? VK_SAMPLE_COUNT_8_BIT
                  : samples >= 4 ? VK_SAMPLE_COUNT_4_BIT
                                 : VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, out));
    return true;
}

bool create_framebuffer(Ctx& ctx, VkRenderPass rp, const Image& img,
                        VkFramebuffer* out, uint32_t size = kW) {
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &img.view;
    fbi.width = size;
    fbi.height = size;
    fbi.layers = 1;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, out));
    return true;
}

struct Vertex {
    float pos[2];
    float uv[2];
};

// Full-screen quad, two CCW triangles; uv = (pos + 1) / 2.
const Vertex kQuad[6] = {
    {{-1.0f, -1.0f}, {0.0f, 0.0f}}, {{1.0f, -1.0f}, {1.0f, 0.0f}},
    {{1.0f, 1.0f}, {1.0f, 1.0f}},   {{-1.0f, -1.0f}, {0.0f, 0.0f}},
    {{1.0f, 1.0f}, {1.0f, 1.0f}},   {{-1.0f, 1.0f}, {0.0f, 1.0f}},
};

struct Pipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkShaderModule vs = VK_NULL_HANDLE;
    VkShaderModule fs = VK_NULL_HANDLE;
};

bool create_texture_pipeline(Ctx& ctx, VkRenderPass rp,
                             const std::string& frag_name, Pipeline* out,
                             uint32_t size = kW, uint32_t samples = 1,
                             VkResult* create_result = nullptr,
                             const std::vector<uint8_t>* frag_override =
                                 nullptr, uint32_t height = 0) {
    out->vs = make_module(ctx,
                          std::string(AURORA_SPV_DIR) + "/texture.vert.spv");
    out->fs = frag_override
                  ? make_module_blob(ctx, *frag_override, frag_name)
                  : make_module(ctx, std::string(AURORA_SPV_DIR) + "/" +
                                         frag_name + ".frag.spv");
    if (!out->vs || !out->fs) return false;

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &b;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &out->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &out->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &out->layout));
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ps.descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr,
                                    &out->desc_pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = out->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &out->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &out->set));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = out->vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = out->fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, uv))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const uint32_t vp_height = height ? height : size;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(size),
                  static_cast<float>(vp_height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {size, vp_height}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = samples >= 8   ? VK_SAMPLE_COUNT_8_BIT
                              : samples >= 4 ? VK_SAMPLE_COUNT_4_BIT
                                             : VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = out->layout;
    ci.renderPass = rp;
    const VkResult pipe_result =
        vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  &out->pipeline);
    if (create_result) {
        *create_result = pipe_result;
        return pipe_result == VK_SUCCESS;
    }
    VK_CHECK(pipe_result);
    return true;
}

struct QueryVertex {
    float pos[2];
    float coord[3];
    // The RTL primitive-assembly path requires a 16-byte-multiple vertex
    // stride (the host/ICD stride validation accepts any non-zero stride).
    float pad[3];
};
static_assert(sizeof(QueryVertex) == 32, "QueryVertex stride");

// Pipeline for the focused OpImageQueryLod tests: query_lod.vert passes a
// linear vec3 varying so fragment shaders can query LOD with 1D/2D/3D/cube
// coordinates and screen-space derivative planes.
bool create_query_lod_pipeline(Ctx& ctx, VkRenderPass rp,
                               const std::string& frag_name, Pipeline* out,
                               uint32_t size, VkResult* create_result = nullptr) {
    out->vs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/query_lod.vert.spv");
    out->fs = make_module(
        ctx, std::string(AURORA_SPV_DIR) + "/" + frag_name + ".frag.spv");
    if (!out->vs || !out->fs) return false;

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &b;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &out->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &out->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &out->layout));
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ps.descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr,
                                    &out->desc_pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = out->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &out->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &out->set));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = out->vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = out->fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{
        0, sizeof(QueryVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(QueryVertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(QueryVertex, coord))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(size),
                  static_cast<float>(size), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {size, size}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = out->layout;
    ci.renderPass = rp;
    const VkResult pipe_result =
        vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                  &out->pipeline);
    if (create_result) {
        *create_result = pipe_result;
        return pipe_result == VK_SUCCESS;
    }
    VK_CHECK(pipe_result);
    return true;
}

bool create_separate_pipeline(
    Ctx& ctx, VkRenderPass rp, const std::string& frag_name, Pipeline* out,
    const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t size,
    VkResult* create_result = nullptr) {
    out->vs = make_module(ctx,
                          std::string(AURORA_SPV_DIR) + "/texture.vert.spv");
    out->fs = make_module(ctx, std::string(AURORA_SPV_DIR) + "/" +
                                   frag_name + ".frag.spv");
    if (!out->vs || !out->fs) return false;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(bindings.size());
    sli.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &out->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &out->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &out->layout));
    std::map<VkDescriptorType, uint32_t> type_counts;
    for (const VkDescriptorSetLayoutBinding& b : bindings)
        type_counts[b.descriptorType] += b.descriptorCount;
    std::vector<VkDescriptorPoolSize> sizes;
    for (const auto& kv : type_counts)
        sizes.push_back({kv.first, kv.second});
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    dpi.pPoolSizes = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr,
                                    &out->desc_pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = out->desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &out->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &out->set));
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = out->vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = out->fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription binding{0, sizeof(Vertex),
                                            VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex, uv))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &binding;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0.0f, 0.0f, static_cast<float>(size),
                  static_cast<float>(size), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {size, size}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vis;
    ci.pInputAssemblyState = &ias;
    ci.pViewportState = &vps;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cbs;
    ci.layout = out->layout;
    ci.renderPass = rp;
    const VkResult pr = vkCreateGraphicsPipelines(
        ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &out->pipeline);
    if (create_result) {
        *create_result = pr;
        return pr == VK_SUCCESS;
    }
    VK_CHECK(pr);
    return true;
}

void destroy_pipeline(Ctx& ctx, Pipeline* p) {
    if (p->desc_pool) vkDestroyDescriptorPool(ctx.device, p->desc_pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->vs) vkDestroyShaderModule(ctx.device, p->vs, nullptr);
    if (p->fs) vkDestroyShaderModule(ctx.device, p->fs, nullptr);
    *p = Pipeline{};
}

bool create_sampler(Ctx& ctx, VkFilter filter, VkSamplerAddressMode wrap,
                    VkSampler* out,
                    VkBorderColor border =
                        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                    bool compare = false,
                    VkCompareOp compare_op = VK_COMPARE_OP_NEVER,
                    bool aniso_enable = false, float max_aniso = 1.0f,
                    VkSamplerCreateFlags sampler_flags = 0) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.flags = sampler_flags;
    si.magFilter = filter;
    si.minFilter = filter;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = wrap;
    si.addressModeV = wrap;
    si.addressModeW = wrap;
    si.borderColor = border;
    si.maxLod = 0.0f;
    si.compareEnable = compare ? VK_TRUE : VK_FALSE;
    si.compareOp = compare_op;
    si.anisotropyEnable = aniso_enable ? VK_TRUE : VK_FALSE;
    si.maxAnisotropy = aniso_enable ? max_aniso : 1.0f;
    VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, out));
    return true;
}

// 8x8 test image: a distinct texel per (x, y) so nearest as well as linear
// results are unambiguous.
uint8_t texel_pattern(uint32_t x, uint32_t y, uint32_t c) {
    switch (c) {
        case 0: return static_cast<uint8_t>(10 + 28 * x);
        case 1: return static_cast<uint8_t>(10 + 28 * y);
        case 2: return static_cast<uint8_t>(60 + 24 * ((x + y) & 1));
        default: return 255;
    }
}

bool upload_texture(Ctx& ctx, const Image& tex) {
    std::vector<uint8_t> pixels(kTex * kTex * 4);
    for (uint32_t y = 0; y < kTex; ++y)
        for (uint32_t x = 0; x < kTex; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                pixels[(y * kTex + x) * 4 + c] = texel_pattern(x, y, c);
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBuffer staging = make_buffer(ctx, pixels.size(),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   &staging_mem);
    if (!staging) return false;
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, staging_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, pixels.data(), pixels.size());
    vkUnmapMemory(ctx.device, staging_mem);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kTex, kTex, 1};
    vkCmdCopyBufferToImage(ctx.cb, staging, tex.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.image = tex.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &barrier);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    destroy_buffer(ctx, staging, staging_mem);
    return true;
}

// Draws the full-screen quad with the given sampler bound to the texture.
// `submit_result` receives the vkQueueSubmit result so negative tests can
// check the expected failure without treating it as a harness failure.
bool draw_textured(Ctx& ctx, Pipeline* p, VkRenderPass rp, VkFramebuffer fb,
                   const Image& target, const Image& tex, VkSampler sampler,
                   VkBuffer vb, VkBuffer readback,
                   VkDeviceMemory readback_mem, std::vector<uint8_t>* out,
                   VkResult* submit_result = nullptr, uint32_t size = kW,
                   uint32_t height = 0) {
    const uint32_t draw_h = height ? height : size;
    VkDescriptorImageInfo ii{};
    ii.imageView = tex.view;
    ii.sampler = sampler;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p->set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clear{};
    clear.color = {{0.05f, 0.10f, 0.15f, 1.0f}};
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {size, draw_h}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout,
                            0, 1, &p->set, 0, nullptr);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {size, draw_h, 1};
    vkCmdCopyImageToBuffer(ctx.cb, target.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1,
                           &region);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return true;
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, readback_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) +
                    static_cast<size_t>(size) * draw_h * 4ull);
    vkUnmapMemory(ctx.device, readback_mem);
    return true;
}

bool draw_separate(Ctx& ctx, Pipeline* p, VkRenderPass rp, VkFramebuffer fb,
                   const Image& target, VkBuffer vb, VkBuffer rb,
                   VkDeviceMemory rb_mem, uint32_t size,
                   std::vector<uint8_t>* out,
                   VkResult* submit_result = nullptr) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkClearValue clear{};
    clear.color = {{0.05f, 0.10f, 0.15f, 1.0f}};
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {size, size}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout,
                            0, 1, &p->set, 0, nullptr);
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {size, size, 1};
    vkCmdCopyImageToBuffer(ctx.cb, target.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                           &region);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return true;
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    out->assign(static_cast<const uint8_t*>(mapped),
                static_cast<const uint8_t*>(mapped) +
                    static_cast<size_t>(size) * size * 4ull);
    vkUnmapMemory(ctx.device, rb_mem);
    return true;
}

// ---------------------------------------------------------------------------
// CPU reference: the same double-precision barycentrics the software
// rasterizer uses, then the same float TEX math the RefBackend uses.
// ---------------------------------------------------------------------------

struct UV {
    float u;
    float v;
};

bool edge_inside(double e0, double e1, double e2, bool positive) {
    return positive ? (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0)
                    : (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0);
}

bool interp_uv_for_tri(uint32_t tri, uint32_t px, uint32_t py, UV* out,
                       uint32_t size = kW, float span_u = 1.0f,
                       float span_v = 1.0f) {
    double sx[3], sy[3];
    for (int k = 0; k < 3; ++k) {
        const Vertex& vert = kQuad[tri * 3 + static_cast<uint32_t>(k)];
        sx[k] = (static_cast<double>(vert.pos[0]) * 0.5 + 0.5) * size;
        sy[k] = (static_cast<double>(vert.pos[1]) * 0.5 + 0.5) * size;
    }
    const double dx = static_cast<double>(px) + 0.5;
    const double dy = static_cast<double>(py) + 0.5;
    const double area2 =
        (sx[1] - sx[0]) * (sy[2] - sy[0]) -
        (sy[1] - sy[0]) * (sx[2] - sx[0]);
    if (std::fabs(area2) < 1e-12) return false;
    const double e0 =
        (sx[2] - sx[1]) * (dy - sy[1]) - (sy[2] - sy[1]) * (dx - sx[1]);
    const double e1 =
        (sx[0] - sx[2]) * (dy - sy[2]) - (sy[0] - sy[2]) * (dx - sx[2]);
    const double e2 =
        (sx[1] - sx[0]) * (dy - sy[0]) - (sy[1] - sy[0]) * (dx - sx[0]);
    if (!edge_inside(e0, e1, e2, area2 > 0.0)) return false;
    const double l0 = e0 / area2;
    const double l1 = e1 / area2;
    const double l2 = e2 / area2;
    const double denom = l0 + l1 + l2;
    if (std::fabs(denom) < 1e-12) return false;
    out->u = span_u * static_cast<float>(
        (l0 * kQuad[tri * 3 + 0].uv[0] + l1 * kQuad[tri * 3 + 1].uv[0] +
         l2 * kQuad[tri * 3 + 2].uv[0]) /
        denom);
    out->v = span_v * static_cast<float>(
        (l0 * kQuad[tri * 3 + 0].uv[1] + l1 * kQuad[tri * 3 + 1].uv[1] +
         l2 * kQuad[tri * 3 + 2].uv[1]) /
        denom);
    return true;
}

UV interp_uv(uint32_t px, uint32_t py, uint32_t size = kW,
             float span_u = 1.0f, float span_v = 1.0f) {
    UV uv{0.0f, 0.0f};
    // The rasterizer covers the two triangles independently; the shared
    // diagonal is written twice, with triangle 1 last.
    if (interp_uv_for_tri(0, px, py, &uv, size, span_u, span_v)) {
        UV second{};
        if (interp_uv_for_tri(1, px, py, &second, size, span_u, span_v))
            uv = second;
        return uv;
    }
    if (interp_uv_for_tri(1, px, py, &uv, size, span_u, span_v)) return uv;
    return uv;
}

float wrap_coord_mode(float x, int mode) {
    if (!(x == x)) return 0.0f;
    if (mode == 1) return x - std::floor(x);
    if (mode == 2) {
        const float f = x - std::floor(x);
        return (static_cast<int64_t>(std::floor(x)) & 1) ? 1.0f - f : f;
    }
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

uint32_t clamp_index(float f, uint32_t n) {
    int64_t i = static_cast<int64_t>(std::floor(f));
    if (i < 0) i = 0;
    if (static_cast<uint64_t>(i) >= n) i = n - 1;
    return static_cast<uint32_t>(i);
}

void cpu_texel(uint32_t x, uint32_t y, uint8_t out[4]) {
    for (int c = 0; c < 4; ++c) out[c] = texel_pattern(x, y, c);
}

float lerp(float a, float b, float t) { return a + (b - a) * t; }

// Nearest/linear TEX sampling; `wrap_mode` is 0 clamp, 1 repeat, 2 mirrored
// repeat, 3 clamp-to-border (with `border_mode` 0/1/2 matching the descriptor
// flags).  `cpu_sample` reproduces the wrap.frag shader's vUV*3-1 remap when
// the caller passes that coordinate.
void cpu_sample(float u, float v, bool linear, int wrap_mode, uint8_t out[4],
                int border_mode = 0) {
    // Per-tap addressing: REPEAT wraps neighbouring taps across the seam and
    // CLAMP_TO_BORDER uses the border colour for an out-of-range tap even
    // when the filter's centre lies inside [0,1].
    auto tap_coord = [&](int64_t i, int64_t n, bool* is_border) -> uint32_t {
        *is_border = false;
        if (wrap_mode == 1) {
            i %= n;
            if (i < 0) i += n;
            return static_cast<uint32_t>(i);
        }
        if (wrap_mode == 2) {
            const int64_t period = 2 * n;
            i %= period;
            if (i < 0) i += period;
            return static_cast<uint32_t>(i < n ? i : period - 1 - i);
        }
        if (wrap_mode == 3 && (i < 0 || i >= n)) {
            *is_border = true;
            return 0;
        }
        if (i < 0) i = 0;
        if (i >= n) i = n - 1;
        return static_cast<uint32_t>(i);
    };
    auto border_px = [&](int c) -> uint8_t {
        if (border_mode == 2) return 255;
        if (c == 3 && border_mode == 1) return 255;
        return 0;
    };
    if (wrap_mode != 3) {
        u = wrap_coord_mode(u, wrap_mode);
        v = wrap_coord_mode(v, wrap_mode);
    }
    if (!linear) {
        bool bx = false, by = false;
        const uint32_t x =
            tap_coord(static_cast<int64_t>(std::floor(u * kTex)), kTex, &bx);
        const uint32_t y =
            tap_coord(static_cast<int64_t>(std::floor(v * kTex)), kTex, &by);
        if (bx || by) {
            for (int c = 0; c < 4; ++c) out[c] = border_px(c);
            return;
        }
        cpu_texel(x, y, out);
        return;
    }
    const float fx = u * static_cast<float>(kTex) - 0.5f;
    const float fy = v * static_cast<float>(kTex) - 0.5f;
    const float x0f = std::floor(fx);
    const float y0f = std::floor(fy);
    const float tx = fx - x0f;
    const float ty = fy - y0f;
    uint8_t c[2][2][4];
    for (int ky = 0; ky < 2; ++ky) {
        for (int kx = 0; kx < 2; ++kx) {
            bool bx = false, by = false;
            const uint32_t sx = tap_coord(
                static_cast<int64_t>(x0f) + kx, kTex, &bx);
            const uint32_t sy = tap_coord(
                static_cast<int64_t>(y0f) + ky, kTex, &by);
            if (bx || by) {
                for (int ch = 0; ch < 4; ++ch) c[ky][kx][ch] = border_px(ch);
            } else {
                cpu_texel(sx, sy, c[ky][kx]);
            }
        }
    }
    for (int ch = 0; ch < 4; ++ch) {
        const float top = lerp(c[0][0][ch] / 255.0f, c[0][1][ch] / 255.0f, tx);
        const float bot = lerp(c[1][0][ch] / 255.0f, c[1][1][ch] / 255.0f, tx);
        const float value = lerp(top, bot, ty);
        float scaled = value * 255.0f;
        if (!(scaled > 0.0f)) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        out[ch] = static_cast<uint8_t>(std::lround(scaled));
    }
}

void cpu_fetch(float u, float v, uint8_t out[4]) {
    const int32_t x = static_cast<int32_t>(u * static_cast<float>(kTex));
    const int32_t y = static_cast<int32_t>(v * static_cast<float>(kTex));
    EXPECT(x >= 0 && x < static_cast<int32_t>(kTex) && y >= 0 &&
               y < static_cast<int32_t>(kTex),
           "fetch coordinate inside the texture");
    cpu_texel(static_cast<uint32_t>(x), static_cast<uint32_t>(y), out);
}

std::vector<uint8_t> cpu_reference(uint32_t frag_kind, bool linear,
                                   int wrap_mode, int border_mode = 0) {
    std::vector<uint8_t> out(kW * kH * 4, 0);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const UV uv = interp_uv(x, y);
            uint8_t rgba[4] = {0, 0, 0, 0};
            if (frag_kind == 0) {
                cpu_sample(uv.u, uv.v, linear, wrap_mode, rgba, border_mode);
            } else if (frag_kind == 1) {
                cpu_sample(uv.u * 3.0f - 1.0f, uv.v * 3.0f - 1.0f, linear,
                           wrap_mode, rgba, border_mode);
            } else {
                cpu_fetch(uv.u, uv.v, rgba);
            }
            std::memcpy(out.data() + (static_cast<size_t>(y) * kW + x) * 4,
                        rgba, 4);
        }
    }
    return out;
}


// G6.6e: upload a scalar (R8/R16/D16/D32) image for depth-compare sampling.
bool upload_scalar(Ctx& ctx, const Image& tex, VkFormat fmt,
                   const std::vector<uint8_t>& pixels, uint32_t w,
                   uint32_t h) {
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBuffer staging = make_buffer(ctx, pixels.size(),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   &staging_mem);
    if (!staging) return false;
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, staging_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, pixels.data(), pixels.size());
    vkUnmapMemory(ctx.device, staging_mem);
    const bool depth = fmt == VK_FORMAT_D32_SFLOAT;
    const VkImageAspectFlags aspect =
        depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkBufferImageCopy region{};
    region.imageSubresource = {aspect, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyBufferToImage(ctx.cb, staging, tex.image,
                           depth ? VK_IMAGE_LAYOUT_GENERAL
                                 : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &region);
    if (!depth) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.image = tex.image;
        barrier.subresourceRange = {aspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &barrier);
    }
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    destroy_buffer(ctx, staging, staging_mem);
    return true;
}

// Exact G6.6e fixed-point model shared with the RTL TB and Python emulator.
uint32_t q16c(float x) {
    if (std::isnan(x)) return 0;
    if (x <= 0.0f) return 0;
    if (x >= 1.0f) return 1u << 16;
    return static_cast<uint32_t>(std::floor(static_cast<double>(x) * 65536.0));
}
uint32_t q16m(float x, int mode) {
    if (std::isnan(x) || std::isinf(x)) return 0;
    if (mode == 1) {
        const double f = static_cast<double>(x) -
                         std::floor(static_cast<double>(x));
        return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
    }
    if (mode == 2) {
        const double f = static_cast<double>(x) -
                         std::floor(static_cast<double>(x));
        const uint32_t frac =
            static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
        const int64_t period =
            static_cast<int64_t>(std::floor(static_cast<double>(x)));
        return (period & 1) ? 65536u - frac : frac;
    }
    return q16c(x);
}
bool cmp_i(uint32_t op, uint64_t a, uint64_t b) {
    switch (op) {
        case 1: return a < b;
        case 2: return a == b;
        case 3: return a <= b;
        case 4: return a > b;
        case 5: return a != b;
        case 6: return a >= b;
        case 7: return true;
        default: return false;
    }
}
uint8_t shadow_cmp_u32(uint32_t op, uint32_t ref_bits, uint32_t raw,
                       uint32_t maxv) {
    const uint64_t q = q16c([](uint32_t b) {
        float f;
        std::memcpy(&f, &b, 4);
        return f;
    }(ref_bits));
    const uint32_t refi = static_cast<uint32_t>((q * maxv + 32768) >> 16);
    return cmp_i(op, refi, raw) ? 255 : 0;
}
uint8_t shadow_cmp_f32(uint32_t op, uint32_t ref_bits, uint32_t raw) {
    const bool an = (ref_bits & 0x7f800000u) == 0x7f800000u &&
                    (ref_bits & 0x007fffffu) != 0;
    const bool bn = (raw & 0x7f800000u) == 0x7f800000u &&
                    (raw & 0x007fffffu) != 0;
    const bool az = (ref_bits & 0x7fffffffu) == 0;
    const bool bz = (raw & 0x7fffffffu) == 0;
    const bool eq = ref_bits == raw || (az && bz);
    const bool sa = (ref_bits >> 31) != 0, sb = (raw >> 31) != 0;
    const bool lt = (sa != sb)
                        ? (sa && !(az && bz))
                        : (sa ? (ref_bits & 0x7fffffffu) >
                                    (raw & 0x7fffffffu)
                              : (ref_bits & 0x7fffffffu) <
                                    (raw & 0x7fffffffu));
    const bool ordered = !an && !bn;
    switch (op) {
        case 1: return (ordered && lt) ? 255 : 0;
        case 2: return (ordered && eq) ? 255 : 0;
        case 3: return (ordered && (lt || eq)) ? 255 : 0;
        case 4: return (ordered && !lt && !eq) ? 255 : 0;
        case 5: return (!ordered || !eq) ? 255 : 0;
        case 6: return (ordered && !lt) ? 255 : 0;
        case 7: return 255;
        default: return 0;
    }
}
uint8_t shadow_cmp(uint32_t op, bool is_f32, uint32_t ref_bits,
                   uint32_t raw, uint32_t maxv) {
    return is_f32 ? shadow_cmp_f32(op, ref_bits, raw)
                  : shadow_cmp_u32(op, ref_bits, raw, maxv);
}
std::vector<uint8_t> cpu_shadow_reference(
    const std::vector<uint32_t>& raw, bool is_f32, uint32_t maxv, int bpp,
    bool linear, uint32_t op, int wrap_mode, int border_mode) {
    const float refv = 0.5f;
    uint32_t ref_bits = 0;
    std::memcpy(&ref_bits, &refv, 4);
    std::vector<uint8_t> out(kW * kH * 4, 0);
    auto at = [&](int64_t x, int64_t y) -> uint32_t {
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        if (x >= static_cast<int64_t>(kTex)) x = kTex - 1;
        if (y >= static_cast<int64_t>(kTex)) y = kTex - 1;
        return raw[static_cast<size_t>(y) * kTex +
                   static_cast<size_t>(x)];
    };
    (void)bpp;
    for (uint32_t py = 0; py < kH; ++py) {
        for (uint32_t px = 0; px < kW; ++px) {
            const UV uv = interp_uv(px, py);
            uint8_t v = 0;
            const bool outside =
                wrap_mode == 3 && (!(uv.u == uv.u) || !(uv.v == uv.v) ||
                                   uv.u < 0.0f || uv.u > 1.0f ||
                                   uv.v < 0.0f || uv.v > 1.0f);
            if (outside) {
                const uint32_t white = border_mode == 2 ? 1u : 0u;
                uint32_t raw_b = is_f32
                                     ? (white ? 0x3f800000u : 0u)
                                     : (white ? maxv : 0u);
                v = shadow_cmp(op, is_f32, ref_bits, raw_b, maxv);
            } else {
                const uint32_t qu = q16m(uv.u, wrap_mode);
                const uint32_t qv = q16m(uv.v, wrap_mode);
                if (!linear) {
                    v = shadow_cmp(op, is_f32, ref_bits,
                                   at((qu * kTex) >> 16, (qv * kTex) >> 16),
                                   maxv);
                } else {
                    const int64_t sx = static_cast<int64_t>(qu) * kTex;
                    const int64_t sy = static_cast<int64_t>(qv) * kTex;
                    const int64_t fxs = sx - 32768, fys = sy - 32768;
                    const int64_t x0 = fxs >> 16, y0 = fys >> 16;
                    const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
                    const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
                    const uint32_t c00 = shadow_cmp(
                        op, is_f32, ref_bits, at(x0, y0), maxv);
                    const uint32_t c10 = shadow_cmp(
                        op, is_f32, ref_bits, at(x0 + 1, y0), maxv);
                    const uint32_t c01 = shadow_cmp(
                        op, is_f32, ref_bits, at(x0, y0 + 1), maxv);
                    const uint32_t c11 = shadow_cmp(
                        op, is_f32, ref_bits, at(x0 + 1, y0 + 1), maxv);
                    const uint64_t h0 = static_cast<uint64_t>(c00) *
                                            (65536 - tx) +
                                        static_cast<uint64_t>(c10) * tx;
                    const uint64_t h1 = static_cast<uint64_t>(c01) *
                                            (65536 - tx) +
                                        static_cast<uint64_t>(c11) * tx;
                    const uint64_t val = h0 * (65536 - ty) + h1 * ty;
                    v = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
                }
            }
            const size_t off = (static_cast<size_t>(py) * kW + px) * 4;
            out[off + 0] = out[off + 1] = out[off + 2] = out[off + 3] = v;
        }
    }
    return out;
}

// Bounded rotated elliptical anisotropy CPU model shared with the RTL TMU,
// RefBackend and Python emulator.  The full-screen quad maps u = span_u * x
// and v = span_v * y, so the per-pixel derivatives are span_u/size and
// span_v/size.  Returns the exact 8-bit filtered texel words the render target
// receives (single mip level; exact contract from backend.hpp).
std::vector<uint8_t> cpu_aniso_reference(uint32_t aniso, bool linear,
                                         uint32_t size = kW,
                                         float span_u = 1.0f,
                                         float span_v = 1.0f) {
    auto deriv_bits = [](float d) -> uint32_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &d, 4);
        return bits;
    };
    const int32_t a = aurora::abi::texture_scaled_deriv_signed(
        deriv_bits(span_u / static_cast<float>(size)), kTex);
    const int32_t b = 0;
    const int32_t c = 0;
    const int32_t d = aurora::abi::texture_scaled_deriv_signed(
        deriv_bits(span_v / static_cast<float>(size)), kTex);
    const auto ep = aurora::abi::texture_aniso_ellipse(a, b, c, d, aniso);
    auto abs_i = [](int32_t v) { return v < 0 ? -v : v; };
    const bool magnify = std::max(abs_i(a), std::max(abs_i(b),
                                   std::max(abs_i(c), abs_i(d)))) <= 65536;
    const uint32_t eff = magnify ? 1u : ep.taps;
    const bool ellipse = aniso > 1 && !magnify;
    auto texel = [](int64_t x, int64_t y, uint8_t out[4]) {
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        if (x >= static_cast<int64_t>(kTex)) x = kTex - 1;
        if (y >= static_cast<int64_t>(kTex)) y = kTex - 1;
        cpu_texel(static_cast<uint32_t>(x), static_cast<uint32_t>(y), out);
    };
    std::vector<uint8_t> out(static_cast<size_t>(size) * size * 4, 0);
    for (uint32_t py = 0; py < size; ++py) {
        for (uint32_t px = 0; px < size; ++px) {
            const UV uv = interp_uv(px, py, size, span_u, span_v);
            const uint32_t qu = q16c(uv.u), qv = q16c(uv.v);
            uint32_t sum[4] = {0, 0, 0, 0};
            for (uint32_t s = 0; s < eff; ++s) {
                int32_t du = 0, dv = 0;
                if (ellipse) {
                    const int32_t off =
                        aurora::abi::texture_aniso_ellipse_offset(eff, s);
                    aurora::abi::texture_aniso_rotate(ep.cos_q16, ep.sin_q16,
                                                      off, &du, &dv);
                } else {
                    du = aurora::abi::texture_aniso_fixed_offset(eff, s);
                }
                const int64_t sx = static_cast<int64_t>(qu) * kTex + du;
                const int64_t sy = static_cast<int64_t>(qv) * kTex + dv;
                uint8_t c[4] = {0, 0, 0, 0};
                if (!linear) {
                    texel(sx >> 16, sy >> 16, c);
                } else {
                    const int64_t fxs = sx - 32768, fys = sy - 32768;
                    const int64_t x0 = fxs >> 16, y0 = fys >> 16;
                    const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
                    const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
                    uint8_t c00[4], c10[4], c01[4], c11[4];
                    texel(x0, y0, c00);
                    texel(x0 + 1, y0, c10);
                    texel(x0, y0 + 1, c01);
                    texel(x0 + 1, y0 + 1, c11);
                    for (int ch = 0; ch < 4; ++ch) {
                        const uint64_t h0 = static_cast<uint64_t>(c00[ch]) *
                                                (65536 - tx) +
                                            static_cast<uint64_t>(c10[ch]) * tx;
                        const uint64_t h1 = static_cast<uint64_t>(c01[ch]) *
                                                (65536 - tx) +
                                            static_cast<uint64_t>(c11[ch]) * tx;
                        const uint64_t val = h0 * (65536 - ty) + h1 * ty;
                        c[ch] = static_cast<uint8_t>(
                            (val + (1ull << 31)) >> 32);
                    }
                }
                for (int ch = 0; ch < 4; ++ch) sum[ch] += c[ch];
            }
            const size_t off = (static_cast<size_t>(py) * size + px) * 4;
            for (int ch = 0; ch < 4; ++ch)
                out[off + ch] =
                    static_cast<uint8_t>((sum[ch] + eff / 2) / eff);
        }
    }
    return out;
}

bool compare_images(const std::vector<uint8_t>& got,
                    const std::vector<uint8_t>& want, int tolerance,
                    const char* what, uint32_t* mismatches) {
    *mismatches = 0;
    if (got.size() != want.size()) {
        *mismatches = 1;
        EXPECT(false, "image size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); i += 4) {
        int worst = 0;
        for (int c = 0; c < 4; ++c) {
            const int delta = std::abs(static_cast<int>(got[i + c]) -
                                       static_cast<int>(want[i + c]));
            if (delta > worst) worst = delta;
        }
        if (worst > tolerance) {
            if (*mismatches < 5)
                std::fprintf(stderr,
                             "  %s mismatch at (%zu,%zu): got %u,%u,%u,%u "
                             "want %u,%u,%u,%u deltas=%d\n",
                             what, (i / 4) % kW, (i / 4) / kW, got[i],
                             got[i + 1], got[i + 2], got[i + 3], want[i],
                             want[i + 1], want[i + 2], want[i + 3], worst);
            ++*mismatches;
        }
    }
    return *mismatches == 0;
}

uint32_t image_difference(const std::vector<uint8_t>& a,
                          const std::vector<uint8_t>& b) {
    uint32_t diff = 0;
    for (size_t i = 0; i < a.size(); i += 4)
        if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2])
            ++diff;
    return diff;
}

// Limiting the RTL end-to-end run is a wall-clock choice: the -O0 Verilator
// fragment pass is slow.  Unset (the host RefBackend default) runs every case;
// AURORA_VK_TEXTURE_ONLY=nearest,linear,repeat,fetch selects a comma list.
bool case_on(const char* name) {
    const char* only = std::getenv("AURORA_VK_TEXTURE_ONLY");
    if (!only || !*only) return true;
    return std::strstr(only, name) != nullptr;
}

// Upload the full mip 0 of a block-compressed image (the ICD requires the
// whole level with bufferRowLength=0).
bool upload_compressed(Ctx& ctx, const Image& tex,
                       const std::vector<uint8_t>& blocks, uint32_t w,
                       uint32_t h) {
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBuffer staging = make_buffer(ctx, blocks.size(),
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   &staging_mem);
    if (!staging) return false;
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, staging_mem, 0, VK_WHOLE_SIZE, 0,
                         &mapped));
    std::memcpy(mapped, blocks.data(), blocks.size());
    vkUnmapMemory(ctx.device, staging_mem);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyBufferToImage(ctx.cb, staging, tex.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.image = tex.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &barrier);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    destroy_buffer(ctx, staging, staging_mem);
    return true;
}

static bool astc_begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
}

static bool astc_submit_cb(Ctx& ctx) {
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

static void astc_barrier(Ctx& ctx, VkImage image, VkImageLayout old_layout,
                         VkImageLayout new_layout,
                         VkPipelineStageFlags src_stage,
                         VkPipelineStageFlags dst_stage,
                         VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    bar.oldLayout = old_layout;
    bar.newLayout = new_layout;
    bar.srcAccessMask = src_access;
    bar.dstAccessMask = dst_access;
    bar.image = image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, src_stage, dst_stage, 0, 0, nullptr, 0,
                         nullptr, 1, &bar);
}

static void astc_fill_buffer(Ctx& ctx, VkDeviceMemory mem,
                             const uint8_t* data, size_t size) {
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS && mapped) {
        if (data)
            std::memcpy(mapped, data, size);
        else
            std::memset(mapped, 0xA5, size);
        vkUnmapMemory(ctx.device, mem);
    }
}

// Decode an 8x8 BC image into an RGBA8 texel array with the shared exact
// decoder, for the CPU reference.
std::vector<uint8_t> decode_bc_image(const std::vector<uint8_t>& blocks,
                                     uint32_t fmt, uint32_t w, uint32_t h) {
    const uint32_t bb = aurora::tex::bc_block_bytes(fmt);
    const uint32_t blocks_x = (w + 3) / 4;
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t off =
                (static_cast<size_t>(y / 4) * blocks_x + x / 4) * bb;
            const aurora::tex::Rgba8 c = aurora::tex::decode_bc(
                fmt, blocks.data() + off, (y & 3) * 4 + (x & 3));
            const size_t p = (static_cast<size_t>(y) * w + x) * 4;
            out[p] = c.r;
            out[p + 1] = c.g;
            out[p + 2] = c.b;
            out[p + 3] = c.a;
        }
    }
    return out;
}

std::vector<uint8_t> astc_hex(const char* hex) {
    auto nib = [](char c) -> uint8_t {
        return static_cast<uint8_t>(
            c >= '0' && c <= '9' ? c - '0'
            : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                   : c - 'A' + 10);
    };
    std::vector<uint8_t> out;
    for (size_t i = 0; hex[2 * i] && hex[2 * i + 1]; ++i)
        out.push_back(static_cast<uint8_t>((nib(hex[2 * i]) << 4) |
                                           nib(hex[2 * i + 1])));
    return out;
}

const AstcTestBlock* find_astc_block(const char* name) {
    for (const AstcTestBlock& b : kAstcTestBlocks)
        if (std::strcmp(b.name, name) == 0) return &b;
    return nullptr;
}

uint32_t astc_test_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK: return 16;
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK: return 17;
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK: return 18;
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK: return 19;
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK: return 20;
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK: return 21;
        case VK_FORMAT_ASTC_5x4_UNORM_BLOCK: return 22;
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK: return 23;
        case VK_FORMAT_ASTC_5x5_UNORM_BLOCK: return 24;
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK: return 25;
        case VK_FORMAT_ASTC_6x5_UNORM_BLOCK: return 26;
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK: return 27;
        case VK_FORMAT_ASTC_8x5_UNORM_BLOCK: return 28;
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK: return 29;
        case VK_FORMAT_ASTC_8x6_UNORM_BLOCK: return 30;
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK: return 31;
        case VK_FORMAT_ASTC_10x5_UNORM_BLOCK: return 32;
        case VK_FORMAT_ASTC_10x5_SRGB_BLOCK: return 33;
        case VK_FORMAT_ASTC_10x6_UNORM_BLOCK: return 34;
        case VK_FORMAT_ASTC_10x6_SRGB_BLOCK: return 35;
        case VK_FORMAT_ASTC_10x8_UNORM_BLOCK: return 36;
        case VK_FORMAT_ASTC_10x8_SRGB_BLOCK: return 37;
        case VK_FORMAT_ASTC_10x10_UNORM_BLOCK: return 38;
        case VK_FORMAT_ASTC_10x10_SRGB_BLOCK: return 39;
        case VK_FORMAT_ASTC_12x10_UNORM_BLOCK: return 40;
        case VK_FORMAT_ASTC_12x10_SRGB_BLOCK: return 41;
        case VK_FORMAT_ASTC_12x12_UNORM_BLOCK: return 42;
        case VK_FORMAT_ASTC_12x12_SRGB_BLOCK: return 43;
        default: return 16;
    }
}

std::vector<uint8_t> decode_astc_image(const std::vector<uint8_t>& blocks,
                                       VkFormat format, uint32_t w,
                                       uint32_t h) {
    uint32_t bw = 4, bh = 4;
    aurora::tex::astc_block_dims(astc_test_format(format), &bw, &bh);
    const uint32_t blocks_x = (w + bw - 1) / bw;
    const uint32_t dfmt = astc_test_format(format);
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t off =
                (static_cast<size_t>(y / bh) * blocks_x + x / bw) * 16;
            aurora::tex::Rgba8 c{};
            if (!aurora::tex::decode_astc(dfmt, blocks.data() + off, x % bw,
                                          y % bh, &c)) {
                EXPECT(false, "ASTC CPU reference decode");
            }
            const size_t p = (static_cast<size_t>(y) * w + x) * 4;
            out[p] = c.r;
            out[p + 1] = c.g;
            out[p + 2] = c.b;
            out[p + 3] = c.a;
        }
    }
    return out;
}

uint32_t astc_hdr_test_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK: return 64;
        case VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK: return 65;
        case VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK: return 66;
        case VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK: return 67;
        case VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK: return 68;
        case VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK: return 69;
        case VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK: return 70;
        case VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK: return 71;
        case VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK: return 72;
        case VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK: return 73;
        case VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK: return 74;
        case VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK: return 75;
        case VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK: return 76;
        case VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK: return 77;
        default: return 64;
    }
}

uint8_t astc_half_unorm8(uint16_t h) {
    const uint32_t bits = aurora::tex::astc_half_to_f32(h);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    if (!(f > 0.0f)) return 0;  // negative/NaN clamp to 0
    if (f >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(f * 255.0f));
}

std::vector<uint8_t> decode_astc_hdr_image(
    const std::vector<uint8_t>& blocks, VkFormat format, uint32_t w,
    uint32_t h) {
    uint32_t bw = 4, bh = 4;
    const uint32_t dfmt = astc_hdr_test_format(format);
    aurora::tex::astc_block_dims(dfmt, &bw, &bh);
    const uint32_t blocks_x = (w + bw - 1) / bw;
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t off =
                (static_cast<size_t>(y / bh) * blocks_x + x / bw) * 16;
            aurora::tex::AstcF16 c{};
            if (!aurora::tex::decode_astc_hdr_f16(
                    dfmt, blocks.data() + off, x % bw, y % bh, &c)) {
                EXPECT(false, "ASTC HDR CPU reference decode");
            }
            const size_t p = (static_cast<size_t>(y) * w + x) * 4;
            out[p] = astc_half_unorm8(c.r);
            out[p + 1] = astc_half_unorm8(c.g);
            out[p + 2] = astc_half_unorm8(c.b);
            out[p + 3] = astc_half_unorm8(c.a);
        }
    }
    return out;
}

void cpu_bc_sample(const std::vector<uint8_t>& t, float u, float v,
                   bool linear, int wrap_mode, uint8_t out[4],
                   int border_mode = 0) {
    auto texel = [&](uint32_t x, uint32_t y, uint8_t* dst) {
        const size_t p = (static_cast<size_t>(y) * kTex + x) * 4;
        for (int c = 0; c < 4; ++c) dst[c] = t[p + c];
    };
    if (wrap_mode == 3 && (!(u == u) || !(v == v) || u < 0.0f ||
                           u > 1.0f || v < 0.0f || v > 1.0f)) {
        out[0] = out[1] = out[2] = 0;
        out[3] = border_mode == 0 ? 0 : 255;
        if (border_mode == 2) out[0] = out[1] = out[2] = 255;
        return;
    }
    u = wrap_coord_mode(u, wrap_mode);
    v = wrap_coord_mode(v, wrap_mode);
    if (!linear) {
        const uint32_t x = clamp_index(u * static_cast<float>(kTex), kTex);
        const uint32_t y = clamp_index(v * static_cast<float>(kTex), kTex);
        texel(x, y, out);
        return;
    }
    const float fx = u * static_cast<float>(kTex) - 0.5f;
    const float fy = v * static_cast<float>(kTex) - 0.5f;
    const float x0f = std::floor(fx);
    const float y0f = std::floor(fy);
    const float tx = fx - x0f;
    const float ty = fy - y0f;
    uint8_t c00[4], c10[4], c01[4], c11[4];
    texel(clamp_index(x0f, kTex), clamp_index(y0f, kTex), c00);
    texel(clamp_index(x0f + 1.0f, kTex), clamp_index(y0f, kTex), c10);
    texel(clamp_index(x0f, kTex), clamp_index(y0f + 1.0f, kTex), c01);
    texel(clamp_index(x0f + 1.0f, kTex), clamp_index(y0f + 1.0f, kTex), c11);
    for (int c = 0; c < 4; ++c) {
        const float top = lerp(c00[c] / 255.0f, c10[c] / 255.0f, tx);
        const float bot = lerp(c01[c] / 255.0f, c11[c] / 255.0f, tx);
        const float value = lerp(top, bot, ty);
        float scaled = value * 255.0f;
        if (!(scaled > 0.0f)) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        out[c] = static_cast<uint8_t>(std::lround(scaled));
    }
}

std::vector<uint8_t> cpu_bc_reference(const std::vector<uint8_t>& texels,
                                      bool linear, int wrap_mode,
                                      int border_mode = 0) {
    std::vector<uint8_t> out(kW * kH * 4, 0);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const UV uv = interp_uv(x, y);
            uint8_t rgba[4] = {0, 0, 0, 0};
            cpu_bc_sample(texels, uv.u, uv.v, linear, wrap_mode, rgba,
                          border_mode);
            std::memcpy(out.data() + (static_cast<size_t>(y) * kW + x) * 4,
                        rgba, 4);
        }
    }
    return out;
}

std::vector<uint8_t> cpu_astc_reference(const std::vector<uint8_t>& texels,
                                        bool linear, uint32_t size) {
    std::vector<uint8_t> out(static_cast<size_t>(size) * size * 4, 0);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const UV uv = interp_uv(x, y, size);
            uint8_t rgba[4] = {0, 0, 0, 0};
            cpu_bc_sample(texels, uv.u, uv.v, linear, 0, rgba, 0);
            std::memcpy(out.data() + (static_cast<size_t>(y) * size + x) * 4,
                        rgba, 4);
        }
    }
    return out;
}

// Partial-footprint reference: arbitrary source width/height sampled with the
// same clamp-to-edge nearest/linear float contract as cpu_bc_sample.
std::vector<uint8_t> cpu_astc_reference_dims(
    const std::vector<uint8_t>& texels, uint32_t sw, uint32_t sh,
    bool linear, uint32_t size) {
    auto texel = [&](int64_t x, int64_t y, uint8_t* dst) {
        if (x < 0) x = 0;
        if (y < 0) y = 0;
        if (x >= static_cast<int64_t>(sw)) x = sw - 1;
        if (y >= static_cast<int64_t>(sh)) y = sh - 1;
        const size_t p =
            (static_cast<size_t>(y) * sw + static_cast<size_t>(x)) * 4;
        for (int c = 0; c < 4; ++c) dst[c] = texels[p + c];
    };
    std::vector<uint8_t> out(static_cast<size_t>(size) * size * 4, 0);
    for (uint32_t py = 0; py < size; ++py) {
        for (uint32_t px = 0; px < size; ++px) {
            const UV uv = interp_uv(px, py, size);
            const float u = wrap_coord_mode(uv.u, 0);
            const float v = wrap_coord_mode(uv.v, 0);
            uint8_t rgba[4] = {0, 0, 0, 0};
            if (!linear) {
                texel(clamp_index(u * static_cast<float>(sw), sw),
                      clamp_index(v * static_cast<float>(sh), sh), rgba);
            } else {
                const float fx = u * static_cast<float>(sw) - 0.5f;
                const float fy = v * static_cast<float>(sh) - 0.5f;
                const float x0f = std::floor(fx), y0f = std::floor(fy);
                const float tx = fx - x0f, ty = fy - y0f;
                uint8_t c00[4], c10[4], c01[4], c11[4];
                texel(static_cast<int64_t>(x0f),
                      static_cast<int64_t>(y0f), c00);
                texel(static_cast<int64_t>(x0f) + 1,
                      static_cast<int64_t>(y0f), c10);
                texel(static_cast<int64_t>(x0f),
                      static_cast<int64_t>(y0f) + 1, c01);
                texel(static_cast<int64_t>(x0f) + 1,
                      static_cast<int64_t>(y0f) + 1, c11);
                for (int c = 0; c < 4; ++c) {
                    const float top = lerp(c00[c] / 255.0f, c10[c] / 255.0f,
                                           tx);
                    const float bot = lerp(c01[c] / 255.0f, c11[c] / 255.0f,
                                           tx);
                    const float val = lerp(top, bot, ty);
                    float scaled = val * 255.0f;
                    if (!(scaled > 0.0f)) scaled = 0.0f;
                    if (scaled > 255.0f) scaled = 255.0f;
                    rgba[c] = static_cast<uint8_t>(std::lround(scaled));
                }
            }
            const size_t off =
                (static_cast<size_t>(py) * size + px) * 4;
            std::memcpy(out.data() + off, rgba, 4);
        }
    }
    return out;
}


// ---------------------------------------------------------------------------
// G6.6g: integer sampled images (RGBA8_UINT/SINT) through the Vulkan compute
// path.  The shaders write the raw uvec4/ivec4 result words to a storage
// buffer, so every lane and the 8->32-bit zero/sign extension are checked
// word-for-word against this CPU reference.  Runs on RefBackend and on the
// RTL SimBackend (AURORA_VK_BACKEND=sim).
// ---------------------------------------------------------------------------
struct IntPipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

bool create_int_pipeline_blob(Ctx& ctx, const std::vector<uint8_t>& blob,
                              IntPipeline* p) {
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[0].descriptorCount = 2;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 2;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));
    if (blob.empty()) return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &smi, nullptr, &module) !=
        VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    const VkResult r = vkCreateComputePipelines(
        ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

bool create_int_pipeline(Ctx& ctx, const std::string& spv, IntPipeline* p) {
    const std::vector<uint8_t> blob =
        read_file(std::string(AURORA_SPV_DIR) + "/" + spv);
    if (blob.empty()) return false;
    return create_int_pipeline_blob(ctx, blob, p);
}

void destroy_int_pipeline(Ctx& ctx, IntPipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = IntPipeline{};
}

void update_int_desc(Ctx& ctx, IntPipeline& p, VkImageView view,
                     VkSampler sampler, VkBuffer out, VkDeviceSize range) {
    VkDescriptorImageInfo ii{};
    ii.imageView = view;
    ii.sampler = sampler;
    ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out;
    bi.offset = 0;
    bi.range = range;
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = p.set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ii;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = p.set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
}

bool dispatch_int(Ctx& ctx, IntPipeline& p, VkResult* submit_result) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
                            0, 1, &p.set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

struct StoragePipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

bool create_storage_pipeline_blob(Ctx& ctx, const std::vector<uint8_t>& blob,
                                  StoragePipeline* p) {
    *p = StoragePipeline{};
    if (blob.empty()) return false;
    VkDescriptorSetLayoutBinding binds[3]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1] = binds[0];
    binds[1].binding = 1;
    binds[2].binding = 2;
    binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[2].descriptorCount = 1;
    binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 3;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                    &p->set_layout) != VK_SUCCESS)
        return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout) !=
        VK_SUCCESS)
        return false;
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[0].descriptorCount = 2;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool) !=
        VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &ai, &p->set) != VK_SUCCESS)
        return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &smi, nullptr, &mod) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    const VkResult r = vkCreateComputePipelines(
        ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    return r == VK_SUCCESS;
}

void destroy_storage_pipeline(Ctx& ctx, StoragePipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = StoragePipeline{};
}

void update_storage_desc(Ctx& ctx, StoragePipeline& p, VkImageView view,
                         VkBuffer out, VkDeviceSize range) {
    VkDescriptorImageInfo ii{};
    ii.imageView = view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorBufferInfo bi{};
    bi.buffer = out;
    bi.offset = 0;
    bi.range = range;
    VkWriteDescriptorSet w[3]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = p.set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[0].pImageInfo = &ii;
    w[1] = w[0];
    w[1].dstBinding = 1;
    w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[2].dstSet = p.set;
    w[2].dstBinding = 2;
    w[2].descriptorCount = 1;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[2].pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
}

bool dispatch_storage(Ctx& ctx, StoragePipeline& p, VkResult* submit_result) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
                            0, 1, &p.set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool create_int_sampler(Ctx& ctx, VkFilter filter,
                        VkSamplerMipmapMode mipmode, VkBorderColor border,
                        VkSampler* out) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = filter;
    si.minFilter = filter;
    si.mipmapMode = mipmode;
    si.addressModeU = si.addressModeV = si.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.borderColor = border;
    si.minLod = 0.0f;
    si.maxLod = 0.0f;
    return vkCreateSampler(ctx.device, &si, nullptr, out) == VK_SUCCESS;
}

bool test_integer(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kIntTex = 8;
    constexpr size_t kWords = kIntTex * kIntTex * 4;
    constexpr size_t kOutBytes = kWords * 4;
    std::vector<uint8_t> texels(kIntTex * kIntTex * 4);
    for (uint32_t y = 0; y < kIntTex; ++y)
        for (uint32_t x = 0; x < kIntTex; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                texels[(y * kIntTex + x) * 4 + c] =
                    static_cast<uint8_t>((x * 37u + y * 53u + c * 97u + 11u) &
                                         0xFFu);
    const uint8_t edge[8][4] = {
        {0, 255, 127, 128},   {255, 128, 127, 254},
        {1, 2, 253, 254},     {0, 128, 129, 255},
        {129, 130, 131, 132}, {126, 125, 124, 123},
        {250, 251, 5, 6},     {7, 249, 250, 1},
    };
    for (uint32_t t = 0; t < 8; ++t)
        for (uint32_t c = 0; c < 4; ++c)
            texels[t * 4 + c] = edge[t][c];

    auto expected = [&](bool is_signed) {
        std::vector<uint8_t> out(kOutBytes);
        for (size_t i = 0; i < kWords; ++i) {
            const uint8_t b = texels[i];
            const uint32_t w =
                is_signed
                    ? static_cast<uint32_t>(static_cast<int32_t>(
                          static_cast<int8_t>(b)))
                    : static_cast<uint32_t>(b);
            std::memcpy(out.data() + i * 4, &w, 4);
        }
        return out;
    };
    const std::vector<uint8_t> want_u = expected(false);
    const std::vector<uint8_t> want_i = expected(true);

    bool ok = true;
    Image tex_u{}, tex_i{}, tex_unorm{};
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ok = ok && create_image_format(ctx, &tex_u, kIntTex, kIntTex, usage,
                                   VK_FORMAT_R8G8B8A8_UINT);
    ok = ok && create_image_format(ctx, &tex_i, kIntTex, kIntTex, usage,
                                   VK_FORMAT_R8G8B8A8_SINT);
    ok = ok && create_image_format(ctx, &tex_unorm, kIntTex, kIntTex, usage,
                                   VK_FORMAT_R8G8B8A8_UNORM);
    ok = ok && upload_scalar(ctx, tex_u, VK_FORMAT_R8G8B8A8_UINT, texels,
                             kIntTex, kIntTex);
    ok = ok && upload_scalar(ctx, tex_i, VK_FORMAT_R8G8B8A8_SINT, texels,
                             kIntTex, kIntTex);
    ok = ok && upload_scalar(ctx, tex_unorm, VK_FORMAT_R8G8B8A8_UNORM, texels,
                             kIntTex, kIntTex);

    VkSampler smp_nearest = VK_NULL_HANDLE, smp_linear = VK_NULL_HANDLE;
    VkSampler smp_mip_linear = VK_NULL_HANDLE, smp_float_border = VK_NULL_HANDLE;
    ok = ok && create_int_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                  &smp_nearest);
    ok = ok && create_int_sampler(ctx, VK_FILTER_LINEAR,
                                  VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                  &smp_linear);
    ok = ok && create_int_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_MIPMAP_MODE_LINEAR,
                                  VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                  &smp_mip_linear);
    ok = ok && create_int_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                  &smp_float_border);
    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    VkBuffer out_buf =
        make_buffer(ctx, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    &out_mem);
    EXPECT(out_buf != VK_NULL_HANDLE, "integer output buffer created");
    ok = ok && out_buf != VK_NULL_HANDLE;
    if (!ok) return false;

    FILE* out_file = out_path && *out_path ? std::fopen(out_path, "wb") : nullptr;
    struct Case {
        const char* spv;
        const Image* img;
        const std::vector<uint8_t>* want;
        bool is_signed;
        const char* name;
    } cases[] = {
        {"integer_fetch_u.spv", &tex_u, &want_u, false,
         "RGBA8_UINT texelFetch"},
        {"integer_fetch_i.spv", &tex_i, &want_i, true,
         "RGBA8_SINT texelFetch"},
        {"integer_sample_u.spv", &tex_u, &want_u, false,
         "RGBA8_UINT nearest Lod-0 sample"},
        {"integer_sample_i.spv", &tex_i, &want_i, true,
         "RGBA8_SINT nearest Lod-0 sample"},
    };
    for (const Case& c : cases) {
        IntPipeline p{};
        bool made = create_int_pipeline(ctx, c.spv, &p);
        EXPECT(made, (std::string("integer pipeline created: ") + c.spv).c_str());
        if (!made) {
            destroy_int_pipeline(ctx, &p);
            ok = false;
            continue;
        }
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS) {
            std::memset(mapped, 0, kOutBytes);
            vkUnmapMemory(ctx.device, out_mem);
        }
        update_int_desc(ctx, p, c.img->view, smp_nearest, out_buf, kOutBytes);
        VkResult submit = VK_SUCCESS;
        bool good = dispatch_int(ctx, p, &submit) && submit == VK_SUCCESS;
        uint32_t mismatches = 0;
        if (good && vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
            const uint8_t* got = static_cast<const uint8_t*>(mapped);
            if (std::memcmp(got, c.want->data(), kOutBytes) != 0) {
                for (size_t i = 0; i < kWords; ++i) {
                    uint32_t g = 0, w = 0;
                    std::memcpy(&g, got + i * 4, 4);
                    std::memcpy(&w, c.want->data() + i * 4, 4);
                    if (g != w) {
                        if (mismatches < 4)
                            std::fprintf(stderr,
                                         "  %s mismatch lane %zu: got %08x "
                                         "want %08x\n",
                                         c.name, i, g, w);
                        ++mismatches;
                    }
                }
            }
            if (out_file) {
                std::fwrite(got, 1, kOutBytes, out_file);
            }
            vkUnmapMemory(ctx.device, out_mem);
        } else {
            good = false;
        }
        EXPECT(good && mismatches == 0, c.name);
        if (good && mismatches == 0)
            std::printf("ok   %s: %zu/%zu words exact (sign/zero extended)\n",
                        c.name, kWords, kWords);
        ok = ok && good && mismatches == 0;
        destroy_int_pipeline(ctx, &p);
    }

    // ---- positive: multi-mip integer RGBA8_UINT/SINT sampled images ----
    // Packed two-level ladder (8x8 -> 4x4), layout query, dynamic explicit
    // Lod texelFetch (TLD), explicit Lod nearest textureLod (TXL), and a
    // single-level view from baseMipLevel=1.
    {
        const uint32_t kMipW[2] = {kIntTex, kIntTex / 2};
        const uint32_t kMipH[2] = {kIntTex, kIntTex / 2};
        auto mip_byte = [](uint32_t mip, uint32_t x, uint32_t y, uint32_t c)
            -> uint8_t {
            return static_cast<uint8_t>(
                (x * 37u + y * 53u + mip * 101u + c * 97u + 19u) & 0xFFu);
        };
        auto upload_mips = [&](const Image& img) -> bool {
            std::vector<uint8_t> pixels;
            for (uint32_t m = 0; m < 2; ++m)
                for (uint32_t y = 0; y < kMipH[m]; ++y)
                    for (uint32_t x = 0; x < kMipW[m]; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            pixels.push_back(mip_byte(m, x, y, c));
            VkDeviceMemory staging_mem = VK_NULL_HANDLE;
            VkBuffer staging = make_buffer(
                ctx, pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                &staging_mem);
            if (!staging) return false;
            void* mapped = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, staging_mem, 0, VK_WHOLE_SIZE,
                                 0, &mapped));
            std::memcpy(mapped, pixels.data(), pixels.size());
            vkUnmapMemory(ctx.device, staging_mem);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bool good = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            size_t off = 0;
            for (uint32_t m = 0; good && m < 2; ++m) {
                VkBufferImageCopy r{};
                r.bufferOffset = off;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                r.imageExtent = {kMipW[m], kMipH[m], 1};
                vkCmdCopyBufferToImage(ctx.cb, staging, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
                off += static_cast<size_t>(kMipW[m]) * kMipH[m] * 4;
            }
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = img.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            if (good)
                good = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            if (good) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                good = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS &&
                       vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
            destroy_buffer(ctx, staging, staging_mem);
            return good;
        };
        constexpr size_t kMipOutBytes = 128 * 16;
        VkDeviceMemory mout_mem = VK_NULL_HANDLE;
        VkBuffer mout =
            make_buffer(ctx, kMipOutBytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &mout_mem);
        VkSampler smp_mip = VK_NULL_HANDLE;
        {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
            si.minLod = 0.0f;
            si.maxLod = 15.0f;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &smp_mip) ==
                       VK_SUCCESS,
                   "integer multi-mip nearest sampler created");
        }
        bool mok = mout != VK_NULL_HANDLE && smp_mip != VK_NULL_HANDLE;
        for (uint32_t fi = 0; fi < 2 && mok; ++fi) {
            const bool is_signed = fi == 1;
            const VkFormat fmt = is_signed ? VK_FORMAT_R8G8B8A8_SINT
                                           : VK_FORMAT_R8G8B8A8_UINT;
            Image mimg{};
            VkImageView mip1_view = VK_NULL_HANDLE;
            IntPipeline mp{}, vp{};
            bool good = create_image_format(ctx, &mimg, kIntTex, kIntTex,
                                            usage, fmt, 2) &&
                        upload_mips(mimg);
            EXPECT(good, is_signed ? "RGBA8_SINT multi-mip upload"
                                   : "RGBA8_UINT multi-mip upload");
            if (good) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 1, 0};
                VkSubresourceLayout lay{};
                vkGetImageSubresourceLayout(ctx.device, mimg.image, &sub,
                                            &lay);
                EXPECT(lay.offset == kIntTex * kIntTex * 4 &&
                           lay.rowPitch == (kIntTex / 2) * 4 &&
                           lay.size == (kIntTex / 2) * (kIntTex / 2) * 4,
                       "multi-mip integer layout reports packed mip 1");
            }
            good = good &&
                   create_int_pipeline(ctx,
                                       is_signed ? "integer_mip_i.spv"
                                                 : "integer_mip_u.spv",
                                       &mp);
            EXPECT(good, is_signed ? "RGBA8_SINT multi-mip pipeline"
                                   : "RGBA8_UINT multi-mip pipeline");
            VkResult submit = VK_SUCCESS;
            if (good) {
                void* m = nullptr;
                if (vkMapMemory(ctx.device, mout_mem, 0, VK_WHOLE_SIZE, 0,
                                &m) == VK_SUCCESS) {
                    std::memset(m, 0, kMipOutBytes);
                    vkUnmapMemory(ctx.device, mout_mem);
                }
                update_int_desc(ctx, mp, mimg.view, smp_mip, mout,
                                kMipOutBytes);
                good = dispatch_int(ctx, mp, &submit) &&
                       submit == VK_SUCCESS;
            }
            uint32_t mismatches = 0;
            void* m = nullptr;
            if (good && vkMapMemory(ctx.device, mout_mem, 0, VK_WHOLE_SIZE,
                                    0, &m) == VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(m);
                uint32_t words[128 * 4] = {0};
                for (uint32_t i = 0; i < 64; ++i) {
                    const uint32_t x = i & 7u, y = i >> 3;
                    const uint32_t lod = i & 1u;
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint8_t bf =
                            mip_byte(lod, x & 1u, y & 1u, c);
                        const uint8_t bl = mip_byte(
                            lod, lod ? (x >> 1) : x,
                            lod ? (y >> 1) : y, c);
                        const auto wv = [&](uint8_t b) -> uint32_t {
                            return is_signed
                                ? static_cast<uint32_t>(static_cast<int32_t>(
                                      static_cast<int8_t>(b)))
                                : static_cast<uint32_t>(b);
                        };
                        words[(i * 4 + c)] = wv(bf);
                        words[((64 + i) * 4 + c)] = wv(bl);
                    }
                }
                for (size_t k = 0; k < 128 * 4; ++k) {
                    uint32_t g = 0;
                    std::memcpy(&g, got + k * 4, 4);
                    if (g != words[k]) {
                        if (mismatches < 4)
                            std::fprintf(stderr,
                                         "  multi-mip %s word %zu: got %08x "
                                         "want %08x\n",
                                         is_signed ? "SINT" : "UINT", k, g,
                                         words[k]);
                        ++mismatches;
                    }
                }
                vkUnmapMemory(ctx.device, mout_mem);
            } else {
                good = false;
            }
            EXPECT(good && mismatches == 0,
                   is_signed ? "RGBA8_SINT multi-mip fetch/lod exact"
                             : "RGBA8_UINT multi-mip fetch/lod exact");
            if (good && mismatches == 0)
                std::printf("ok   %s multi-mip texelFetch Lod + textureLod "
                            "nearest: 512/512 words exact\n",
                            is_signed ? "RGBA8_SINT" : "RGBA8_UINT");
            mok = mok && good && mismatches == 0;
            destroy_int_pipeline(ctx, &mp);

            // Single-level view from baseMipLevel=1 (image mip 1) samples the
            // 4x4 level through the existing integer_sample shader.
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = mimg.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1};
            good = vkCreateImageView(ctx.device, &vi, nullptr, &mip1_view) ==
                       VK_SUCCESS &&
                   create_int_pipeline(ctx,
                                       is_signed ? "integer_sample_i.spv"
                                                 : "integer_sample_u.spv",
                                       &vp);
            EXPECT(good, is_signed ? "RGBA8_SINT baseMipLevel=1 view"
                                   : "RGBA8_UINT baseMipLevel=1 view");
            if (good) {
                void* mm = nullptr;
                if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                                &mm) == VK_SUCCESS) {
                    std::memset(mm, 0, kOutBytes);
                    vkUnmapMemory(ctx.device, out_mem);
                }
                update_int_desc(ctx, vp, mip1_view, smp_mip, out_buf,
                                kOutBytes);
                VkResult vs = VK_SUCCESS;
                good = dispatch_int(ctx, vp, &vs) && vs == VK_SUCCESS;
            }
            uint32_t vm = 0;
            if (good && vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                                    &m) == VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(m);
                for (uint32_t i = 0; i < kIntTex * kIntTex; ++i) {
                    const uint32_t x = i & 7u, y = i >> 3;
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint8_t b =
                            mip_byte(1, x >> 1, y >> 1, c);
                        const uint32_t wv =
                            is_signed
                                ? static_cast<uint32_t>(static_cast<int32_t>(
                                      static_cast<int8_t>(b)))
                                : static_cast<uint32_t>(b);
                        uint32_t g = 0;
                        std::memcpy(&g, got + (i * 4 + c) * 4, 4);
                        if (g != wv) ++vm;
                    }
                }
                vkUnmapMemory(ctx.device, out_mem);
            } else {
                good = false;
            }
            EXPECT(good && vm == 0,
                   is_signed ? "RGBA8_SINT baseMipLevel=1 sample exact"
                             : "RGBA8_UINT baseMipLevel=1 sample exact");
            if (good && vm == 0)
                std::printf("ok   %s baseMipLevel=1 view sample exact\n",
                            is_signed ? "RGBA8_SINT" : "RGBA8_UINT");
            mok = mok && good && vm == 0;
            if (mip1_view)
                vkDestroyImageView(ctx.device, mip1_view, nullptr);
            destroy_int_pipeline(ctx, &vp);
            destroy_image(ctx, &mimg);
        }
        destroy_buffer(ctx, mout, mout_mem);
        if (smp_mip) vkDestroySampler(ctx.device, smp_mip, nullptr);
        ok = ok && mok;
    }

    // ---- VK_EXT_image_sliced_view_of_3d spec-first view validation ------
    // Sliced views are 3D views only (VUID ...-image-07869 / viewType-07909);
    // sliceOffset/sliceCount affect storage image3D descriptors only and are
    // ignored for sampled/other descriptors.
    {
        constexpr uint32_t kSW = 4, kSH = 4, kSD = 4;
        auto px4 = [](uint32_t z, uint32_t x, uint32_t y,
                      uint32_t c) -> uint8_t {
            return static_cast<uint8_t>(
                (z * 67u + x * 11u + y * 17u + c * 31u + 5u) & 0xFFu);
        };
        auto make_3d_image = [&](Image* out, uint32_t w, uint32_t h,
                                 uint32_t d, uint32_t mips, VkFormat fmt,
                                 VkImageUsageFlags vusage,
                                 VkImageCreateFlags vflags = 0) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.flags = vflags;
            ii.imageType = VK_IMAGE_TYPE_3D;
            ii.format = fmt;
            ii.extent = {w, h, d};
            ii.mipLevels = mips;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = vusage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
                VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, out->image, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                    VK_SUCCESS ||
                vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                    VK_SUCCESS)
                return false;
            return true;
        };
        auto make_slice_3d_view =
            [&](VkDevice d, VkImage image, VkFormat fmt, VkImageViewType vt,
                uint32_t levels, uint32_t base_layer, uint32_t layer_count,
                uint32_t offset, uint32_t count, VkImageView* out,
                bool duplicate = false, bool unknown_next = false,
                uint32_t base_mip = 0) -> VkResult {
            VkImageViewSlicedCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT;
            si.sliceOffset = offset;
            si.sliceCount = count;
            VkImageViewSlicedCreateInfoEXT si2 = si;
            VkBaseInStructure unknown{};
            unknown.sType = static_cast<VkStructureType>(0x7fff0100);
            if (duplicate)
                si.pNext = &si2;
            else if (unknown_next)
                si.pNext = &unknown;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &si;
            vi.image = image;
            vi.viewType = vt;
            vi.format = fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip,
                                   levels, base_layer, layer_count};
            return vkCreateImageView(d, &vi, nullptr, out);
        };
        Image vol{};
        bool vok = make_3d_image(&vol, kSW, kSH, kSD, 1,
                                 VK_FORMAT_R8G8B8A8_UINT, usage);
        std::vector<uint8_t> vdata(static_cast<size_t>(kSW) * kSH * kSD * 4);
        for (uint32_t z = 0; z < kSD; ++z)
            for (uint32_t y = 0; y < kSH; ++y)
                for (uint32_t x = 0; x < kSW; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        vdata[((static_cast<size_t>(z) * kSH + y) * kSW + x) *
                                  4 + c] = px4(z, x, y, c);
        if (vok) {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, vdata.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            vok = sb != VK_NULL_HANDLE;
            if (vok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, vdata.data(), vdata.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {kSW, kSH, kSD};
                vkCmdCopyBufferToImage(ctx.cb, sb, vol.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT;
                bar.image = vol.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &bar);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo subst{};
                subst.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                subst.commandBufferCount = 1;
                subst.pCommandBuffers = &ctx.cb;
                vok =
                    vkQueueSubmit(ctx.queue, 1, &subst, VK_NULL_HANDLE) ==
                        VK_SUCCESS &&
                    vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
            destroy_buffer(ctx, sb, sm);
        }
        EXPECT(vok, "3D view validation volume created/uploaded");
        auto expect_slice_reject = [&](const char* what, VkImage image,
                                       VkImageViewType vt, uint32_t levels,
                                       uint32_t base_layer,
                                       uint32_t layer_count, uint32_t offset,
                                       uint32_t count, bool duplicate = false,
                                       bool unknown_next = false,
                                       uint32_t base_mip = 0) -> bool {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_slice_3d_view(
                ctx.device, image, VK_FORMAT_R8G8B8A8_UINT, vt, levels,
                base_layer, layer_count, offset, count, &v, duplicate,
                unknown_next, base_mip);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        bool content_ok = vok;
        VkImageView sliced_sampled = VK_NULL_HANDLE;
        VkImageView rem_sampled = VK_NULL_HANDLE;
        if (vok) {
            content_ok =
                make_slice_3d_view(ctx.device, vol.image,
                                   VK_FORMAT_R8G8B8A8_UINT,
                                   VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 1, 2,
                                   &sliced_sampled) == VK_SUCCESS &&
                make_slice_3d_view(ctx.device, vol.image,
                                   VK_FORMAT_R8G8B8A8_UINT,
                                   VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 1,
                                   VK_REMAINING_3D_SLICES_EXT,
                                   &rem_sampled) == VK_SUCCESS;
            EXPECT(content_ok, "3D sliced view offset/count and remaining");
            if (content_ok)
                std::printf("ok   3D sliced views: offset/count and "
                            "VK_REMAINING_3D_SLICES_EXT accepted\n");
        }
        // Sampled 3D descriptor ignores sliceOffset/sliceCount and sees the
        // full underlying volume (spec non-storage ignore rule).
        if (content_ok) {
            IntPipeline vp{};
            bool good = create_int_pipeline(ctx, "volume_fetch_u.spv", &vp);
            if (good) {
                void* mapped = nullptr;
                if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
                    std::memset(mapped, 0, kOutBytes);
                    vkUnmapMemory(ctx.device, out_mem);
                }
                update_int_desc(ctx, vp, sliced_sampled, smp_nearest, out_buf,
                                kOutBytes);
                VkResult sr = VK_SUCCESS;
                good = dispatch_int(ctx, vp, &sr) && sr == VK_SUCCESS;
            }
            uint32_t mismatches = 0;
            void* mapped = nullptr;
            if (good &&
                vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(mapped);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t x = i & 3u, y = (i >> 2) & 3u,
                                   z = i >> 4;  // 4x4x2 volume_fetch_u
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint32_t w = px4(z, x, y, c);
                        uint32_t g = 0;
                        std::memcpy(&g, got + (i * 4 + c) * 4, 4);
                        if (g != w) ++mismatches;
                    }
                }
                vkUnmapMemory(ctx.device, out_mem);
            } else {
                good = false;
            }
            EXPECT(good && mismatches == 0,
                   "3D sliced sampled view ignores slice fields");
            if (good && mismatches == 0)
                std::printf("ok   3D sliced view sampled fields ignored: "
                            "128/128 words exact (full volume)\n");
            content_ok = content_ok && good && mismatches == 0;
            destroy_int_pipeline(ctx, &vp);
        }
        if (vok) {
            Image mipped{};
            const bool mok =
                make_3d_image(&mipped, 4, 4, 2, 2,
                              VK_FORMAT_R8G8B8A8_UINT, usage);
            content_ok =
                expect_slice_reject("sliced 2D view with 3D image", vol.image,
                                    VK_IMAGE_VIEW_TYPE_2D, 1, 0, 1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced 2D_ARRAY view with 3D image",
                                    vol.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                    1, 0, 1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced 1D view with 3D image", vol.image,
                                    VK_IMAGE_VIEW_TYPE_1D, 1, 0, 1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced CUBE view with 3D image",
                                    vol.image, VK_IMAGE_VIEW_TYPE_CUBE, 1, 0,
                                    1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced 3D view on 2D image", tex_u.image,
                                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view duplicate pNext struct",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 0,
                                    1, 0, 2, true) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view unknown pNext struct",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 0,
                                    1, 0, 2, false, true) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view sliceOffset out of range",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 0,
                                    1, 4, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view zero sliceCount", vol.image,
                                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 0, 0) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view slice range overrun",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 0,
                                    1, 2, 3) &&
                content_ok;
            content_ok =
                expect_slice_reject(
                    "sliced view overflow sliceOffset+sliceCount", vol.image,
                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 2, 0xFFFFFFFEu) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view multi-mip levelCount=2",
                                    mipped.image, VK_IMAGE_VIEW_TYPE_3D, 2,
                                    0, 1, 0, 2) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view baseMip out of range",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 0,
                                    1, 0, 1, false, false, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject(
                    "sliced view mip1 depth-1 slice overrun", mipped.image,
                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 0, 2, false, false, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view baseArrayLayer=1",
                                    vol.image, VK_IMAGE_VIEW_TYPE_3D, 1, 1,
                                    1, 0, 1) &&
                content_ok;
            content_ok =
                expect_slice_reject("sliced view layerCount=2", vol.image,
                                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 2, 0, 1) &&
                content_ok;
            if (mok) {
                VkImageView miv = VK_NULL_HANDLE;
                const VkResult mr = make_slice_3d_view(
                    ctx.device, mipped.image, VK_FORMAT_R8G8B8A8_UINT,
                    VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 0, 1, &miv, false, false,
                    1);
                if (miv) vkDestroyImageView(ctx.device, miv, nullptr);
                EXPECT(mr == VK_SUCCESS,
                       "3D sliced view baseMip=1 depth-1 count=1 accepted");
                if (mr == VK_SUCCESS)
                    std::printf("ok   3D sliced view baseMip=1 depth-1 "
                                "count=1 accepted\n");
                content_ok = content_ok && mr == VK_SUCCESS;
                // A sliced 3D view with STORAGE usage is accepted and maps
                // through the bounded 3D storage path (covered below).
            }
            destroy_image(ctx, &mipped);
        }
        // Feature-off device rejects the chained struct loudly.
        {
            Ctx n;
            if (n.init(false, false, false, false, false, false)) {
                Image nimg{};
                bool made = create_image_format(
                    n, &nimg, kIntTex, kIntTex, usage,
                    VK_FORMAT_R8G8B8A8_UINT);
                if (made) {
                    VkImageView nv = VK_NULL_HANDLE;
                    const VkResult nr = make_slice_3d_view(
                        n.device, nimg.image, VK_FORMAT_R8G8B8A8_UINT,
                        VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, 0, 1, &nv);
                    if (nv) vkDestroyImageView(n.device, nv, nullptr);
                    EXPECT(nr == VK_ERROR_FEATURE_NOT_PRESENT,
                           "sliced 3D view without imageSlicedViewOf3D "
                           "feature rejected loudly");
                    if (nr == VK_ERROR_FEATURE_NOT_PRESENT)
                        std::printf("ok   sliced 3D view without "
                                    "imageSlicedViewOf3D feature rejected "
                                    "loudly (VkResult %d)\n",
                                    static_cast<int>(nr));
                    content_ok =
                        content_ok && nr == VK_ERROR_FEATURE_NOT_PRESENT;
                }
                destroy_image(n, &nimg);
            }
            n.destroy();
        }
        ok = ok && content_ok;
        if (sliced_sampled)
            vkDestroyImageView(ctx.device, sliced_sampled, nullptr);
        if (rem_sampled)
            vkDestroyImageView(ctx.device, rem_sampled, nullptr);
        destroy_image(ctx, &vol);
    }

    // ---- bounded 3D storage-image execution (R32_UINT and RGBA8_UINT) ---
    {
        auto make_storage_volume = [&](Image* out, uint32_t w, uint32_t h,
                                       uint32_t d, VkFormat fmt) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_3D;
            ii.format = fmt;
            ii.extent = {w, h, d};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
                VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, out->image, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            return vkAllocateMemory(ctx.device, &mai, nullptr,
                                    &out->memory) == VK_SUCCESS &&
                   vkBindImageMemory(ctx.device, out->image, out->memory,
                                     0) == VK_SUCCESS;
        };
        auto upload_volume = [&](Image& img, const std::vector<uint8_t>& data,
                                 uint32_t w, uint32_t h, uint32_t d) -> bool {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, data.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            if (!sb) return false;
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
            std::memcpy(map, data.data(), data.size());
            vkUnmapMemory(ctx.device, sm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bool good = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            if (good) {
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {w, h, d};
                vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT;
                bar.image = img.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &bar);
                good = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            }
            if (good) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                good = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS &&
                       vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
            destroy_buffer(ctx, sb, sm);
            return good;
        };
        auto readback_volume = [&](Image& img, uint32_t w, uint32_t h,
                                   uint32_t d, VkDeviceSize bytes,
                                   std::vector<uint8_t>* out) -> bool {
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rb = make_buffer(ctx, bytes,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            if (!rb) return false;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bool good = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            if (good) {
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bar.image = img.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &bar);
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {w, h, d};
                vkCmdCopyImageToBuffer(ctx.cb, img.image,
                                       VK_IMAGE_LAYOUT_GENERAL, rb, 1, &r);
                good = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            }
            if (good) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                good = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS &&
                       vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
            if (good) {
                void* map = nullptr;
                if (vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map) ==
                    VK_SUCCESS) {
                    out->resize(bytes);
                    std::memcpy(out->data(), map, bytes);
                    vkUnmapMemory(ctx.device, rm);
                } else {
                    good = false;
                }
            }
            destroy_buffer(ctx, rb, rm);
            return good;
        };
        auto make_storage_view = [&](VkImage image, VkFormat fmt,
                                     uint32_t offset, uint32_t count,
                                     bool sliced, VkImageView* out) -> VkResult {
            VkImageViewSlicedCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT;
            si.sliceOffset = offset;
            si.sliceCount = count;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = sliced ? &si : nullptr;
            vi.image = image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
            vi.format = fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return vkCreateImageView(ctx.device, &vi, nullptr, out);
        };
        constexpr uint32_t kDW = 4, kDH = 4, kDD = 4;
        VkDeviceMemory probe_mem = VK_NULL_HANDLE;
        VkBuffer probe_out = make_buffer(ctx, 64,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         &probe_mem);
        bool sok = probe_out != VK_NULL_HANDLE;
        auto run_probe =
            [&](VkImageView view, uint32_t format, int32_t z,
                std::array<uint32_t, 16>* out_words, const char* label) -> bool {
            // R32 writes the packed word 0x11223344; RGBA8_UINT writes one
            // clamped component per channel, producing bytes 44 33 22 11.
            const uint32_t w0 = format == 32 ? 0x44u : 0x11223344u;
            const uint32_t w1 = format == 32 ? 0x33u : 0x55667733u;
            const uint32_t w2 = format == 32 ? 0x22u : 0x99AABB22u;
            const uint32_t w3 = format == 32 ? 0x11u : 0xDDEEFF11u;
            std::vector<uint8_t> blob = make_storage3d_probe_module(
                format, 1, 1, static_cast<uint32_t>(z), 4, 0, 0,
                w0, w1, w2, w3);
            StoragePipeline sp{};
            bool made = create_storage_pipeline_blob(ctx, blob, &sp);
            EXPECT(made, (std::string("3D storage pipeline: ") + label).c_str());
            if (!made) {
                destroy_storage_pipeline(ctx, &sp);
                return false;
            }
            void* map = nullptr;
            if (vkMapMemory(ctx.device, probe_mem, 0, VK_WHOLE_SIZE, 0,
                            &map) == VK_SUCCESS) {
                std::memset(map, 0, 64);
                vkUnmapMemory(ctx.device, probe_mem);
            }
            update_storage_desc(ctx, sp, view, probe_out, 64);
            VkResult sr = VK_SUCCESS;
            bool good = dispatch_storage(ctx, sp, &sr) && sr == VK_SUCCESS;
            if (good &&
                vkMapMemory(ctx.device, probe_mem, 0, VK_WHOLE_SIZE, 0,
                            &map) == VK_SUCCESS) {
                std::memcpy(out_words->data(), map, 64);
                vkUnmapMemory(ctx.device, probe_mem);
            } else {
                good = false;
            }
            EXPECT(good, label);
            if (good) std::printf("ok   %s\n", label);
            destroy_storage_pipeline(ctx, &sp);
            return good;
        };
        // R32_UINT unsliced 3D storage image: query size/levels, read/write
        // and OOB guard.
        {
            Image img{};
            std::vector<uint8_t> data(static_cast<size_t>(kDW) * kDH * kDD * 4);
            std::vector<uint32_t> orig(kDW * kDH * kDD);
            for (uint32_t z = 0; z < kDD; ++z)
                for (uint32_t y = 0; y < kDH; ++y)
                    for (uint32_t x = 0; x < kDW; ++x) {
                        const uint32_t v =
                            0x10000000u + z * 0x10000u + y * 0x100u + x;
                        orig[(z * kDH + y) * kDW + x] = v;
                        std::memcpy(data.data() +
                                        ((static_cast<size_t>(z) * kDH + y) *
                                             kDW +
                                         x) *
                                            4,
                                    &v, 4);
                    }
            bool ok3 = make_storage_volume(&img, kDW, kDH, kDD,
                                           VK_FORMAT_R32_UINT) &&
                       upload_volume(img, data, kDW, kDH, kDD);
            VkImageView v = VK_NULL_HANDLE;
            if (ok3)
                ok3 = make_storage_view(img.image, VK_FORMAT_R32_UINT, 0, 0,
                                        false, &v) == VK_SUCCESS;
            std::array<uint32_t, 16> w{};
            if (ok3)
                ok3 = run_probe(v, 33, 2, &w,
                                "3D storage R32_UINT unsliced probe");
            const uint32_t readv = orig[(2 * kDH + 1) * kDW + 1];
            const bool words_ok =
                w[0] == kDW && w[1] == kDH && w[2] == kDD && w[3] == 1 &&
                w[4] == readv && w[5] == 0 && w[6] == 0 && w[7] == 1 &&
                w[8] == 0 && w[9] == 0 && w[10] == 0 && w[11] == 1;
            EXPECT(ok3 && words_ok,
                   "3D storage R32_UINT query/read/OOB exact");
            if (ok3 && words_ok)
                std::printf("ok   3D storage R32_UINT query/read/OOB exact: "
                            "query size=(%u,%u,%u) levels=%u read=%08x "
                            "OOB=0\n",
                            w[0], w[1], w[2], w[3], w[4]);
            std::vector<uint8_t> rb;
            bool rb_ok = ok3 && readback_volume(img, kDW, kDH, kDD,
                                                data.size(), &rb);
            if (rb_ok) {
                uint32_t got = 0;
                std::memcpy(&got, rb.data() + ((2 * kDH + 1) * kDW + 1) * 4,
                            4);
                if (got != 0x11223344u) rb_ok = false;
                for (uint32_t z = 0; z < kDD && rb_ok; ++z)
                    for (uint32_t y = 0; y < kDH && rb_ok; ++y)
                        for (uint32_t x = 0; x < kDW && rb_ok; ++x) {
                            if (z == 2 && x == 1 && y == 1) continue;
                            uint32_t g = 0;
                            std::memcpy(&g, rb.data() +
                                                ((z * kDH + y) * kDW + x) * 4,
                                        4);
                            if (g != orig[(z * kDH + y) * kDW + x])
                                rb_ok = false;
                        }
            }
            EXPECT(ok3 && rb_ok,
                   "3D storage R32_UINT write hits only in-range texel");
            if (ok3 && rb_ok)
                std::printf("ok   3D storage R32_UINT write exact, OOB "
                            "discarded\n");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            destroy_image(ctx, &img);
            sok = sok && ok3 && words_ok && rb_ok;
        }
        // RGBA8_UINT unsliced 3D storage image read/write/query.
        {
            Image img{};
            std::vector<uint8_t> data(static_cast<size_t>(kDW) * kDH * kDD * 4);
            for (size_t i = 0; i < data.size(); ++i)
                data[i] = static_cast<uint8_t>((i * 37u + 19u) & 0xFFu);
            bool ok3 = make_storage_volume(&img, kDW, kDH, kDD,
                                           VK_FORMAT_R8G8B8A8_UINT) &&
                       upload_volume(img, data, kDW, kDH, kDD);
            VkImageView v = VK_NULL_HANDLE;
            if (ok3)
                ok3 = make_storage_view(img.image, VK_FORMAT_R8G8B8A8_UINT,
                                        0, 0, false, &v) == VK_SUCCESS;
            std::array<uint32_t, 16> w{};
            if (ok3)
                ok3 = run_probe(v, 32, 1, &w,
                                "3D storage RGBA8_UINT unsliced probe");
            const size_t off =
                ((static_cast<size_t>(1) * kDH + 1) * kDW + 1) * 4;
            const bool words_ok =
                w[0] == kDW && w[1] == kDH && w[2] == kDD && w[3] == 1 &&
                w[4] == data[off + 0] && w[5] == data[off + 1] &&
                w[6] == data[off + 2] && w[7] == data[off + 3] &&
                w[8] == 0 && w[9] == 0 && w[10] == 0 && w[11] == 0;
            EXPECT(ok3 && words_ok,
                   "3D storage RGBA8_UINT query/read/OOB exact");
            if (ok3 && words_ok)
                std::printf("ok   3D storage RGBA8_UINT query/read exact\n");
            std::vector<uint8_t> rb;
            bool rb_ok = ok3 && readback_volume(img, kDW, kDH, kDD,
                                                data.size(), &rb);
            if (rb_ok) {
                const uint8_t wb[4] = {0x44, 0x33, 0x22, 0x11};
                if (std::memcmp(rb.data() + off, wb, 4) != 0) rb_ok = false;
                if (std::memcmp(rb.data(), data.data(), off) != 0 ||
                    std::memcmp(rb.data() + off + 4, data.data() + off + 4,
                                data.size() - off - 4) != 0)
                    rb_ok = false;
            }
            EXPECT(ok3 && rb_ok,
                   "3D storage RGBA8_UINT write hits only in-range texel");
            if (ok3 && rb_ok)
                std::printf("ok   3D storage RGBA8_UINT write exact, OOB "
                            "discarded\n");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            destroy_image(ctx, &img);
            sok = sok && ok3 && words_ok && rb_ok;
        }
        // Sliced 3D storage view: 4x4x4 R32_UINT image, offset=1 count=2.
        // Shader W=0 maps original z1, W=1 maps z2, W=2 is OOB and must not
        // alias original z3 (read zero, write discarded).
        {
            Image img{};
            std::vector<uint8_t> data(static_cast<size_t>(kDW) * kDH * kDD * 4);
            std::vector<uint32_t> orig(kDW * kDH * kDD);
            for (uint32_t z = 0; z < kDD; ++z)
                for (uint32_t y = 0; y < kDH; ++y)
                    for (uint32_t x = 0; x < kDW; ++x) {
                        const uint32_t v =
                            0x20000000u + z * 0x10000u + y * 0x100u + x;
                        orig[(z * kDH + y) * kDW + x] = v;
                        std::memcpy(data.data() +
                                        ((static_cast<size_t>(z) * kDH + y) *
                                             kDW +
                                         x) *
                                            4,
                                    &v, 4);
                    }
            bool ok3 = make_storage_volume(&img, kDW, kDH, kDD,
                                           VK_FORMAT_R32_UINT) &&
                       upload_volume(img, data, kDW, kDH, kDD);
            VkImageView sv = VK_NULL_HANDLE, remv = VK_NULL_HANDLE;
            if (ok3)
                ok3 = make_storage_view(img.image, VK_FORMAT_R32_UINT, 1, 2,
                                        true, &sv) == VK_SUCCESS &&
                       make_storage_view(img.image, VK_FORMAT_R32_UINT, 1,
                                         VK_REMAINING_3D_SLICES_EXT, true,
                                         &remv) == VK_SUCCESS;
            EXPECT(ok3, "3D sliced storage views created");
            auto check_slice_probe =
                [&](VkImageView view, int32_t wz, uint32_t expect_depth,
                    uint32_t expect_src_z, const char* label) -> bool {
                std::array<uint32_t, 16> w{};
                bool good = run_probe(view, 33, wz, &w, label);
                const uint32_t want_read =
                    expect_src_z < kDD
                        ? orig[(expect_src_z * kDH + 1) * kDW + 1]
                        : 0u;
                const bool words_ok =
                    w[0] == kDW && w[1] == kDH && w[2] == expect_depth &&
                    w[3] == 1 && w[4] == want_read && w[5] == 0 &&
                    w[6] == 0 && w[7] == 1 && w[8] == 0 && w[9] == 0 &&
                    w[10] == 0 && w[11] == 1;
                EXPECT(good && words_ok, label);
                if (good && words_ok)
                    std::printf("ok   %s: depth=%u read=%08x exact\n", label,
                                w[2], w[4]);
                return good && words_ok;
            };
            bool sres = ok3;
            if (ok3) {
                sres = check_slice_probe(
                           sv, 0, 2, 1,
                           "3D sliced storage W=0 maps slice1") &&
                       sres;
                sres = check_slice_probe(
                           sv, 1, 2, 2,
                           "3D sliced storage W=1 maps slice2") &&
                       sres;
                sres = check_slice_probe(
                           sv, 2, 2, kDD,
                           "3D sliced storage W=2 OOB guarded") &&
                       sres;
            }
            std::vector<uint8_t> rb;
            bool rb_ok = ok3 && readback_volume(img, kDW, kDH, kDD,
                                                data.size(), &rb);
            if (rb_ok) {
                // W=0 wrote slice1 and W=1 wrote slice2 at (1,1); W=2 was
                // discarded so slice3 and slice0 remain original.
                for (uint32_t z = 0; z < kDD && rb_ok; ++z)
                    for (uint32_t y = 0; y < kDH && rb_ok; ++y)
                        for (uint32_t x = 0; x < kDW && rb_ok; ++x) {
                            uint32_t g = 0;
                            std::memcpy(&g, rb.data() +
                                                ((z * kDH + y) * kDW + x) * 4,
                                        4);
                            const uint32_t want =
                                ((z == 1 || z == 2) && x == 1 && y == 1)
                                    ? 0x11223344u
                                    : orig[(z * kDH + y) * kDW + x];
                            if (g != want) rb_ok = false;
                        }
            }
            EXPECT(ok3 && rb_ok,
                   "3D sliced storage write hits slices 1/2 and discards W=2");
            if (ok3 && rb_ok)
                std::printf("ok   3D sliced storage write slices 1/2 exact; "
                            "W=2 OOB wrote nothing (slice3 unchanged)\n");
            // Remaining sliceCount from offset 1 exposes depth 3 (slices
            // 1..3); W=2 maps original slice3.
            if (ok3) {
                // Reset slices 1/2 changed above before checking W=2 on rem.
                std::array<uint32_t, 16> w{};
                bool rgood = check_slice_probe(
                    remv, 2, 3, 3,
                    "3D sliced storage offset=1 remaining W=2 maps slice3");
                if (rgood) {
                    ok3 = true;
                }
                (void)w;
                sres = sres && rgood;
            }
            if (sv) vkDestroyImageView(ctx.device, sv, nullptr);
            if (remv) vkDestroyImageView(ctx.device, remv, nullptr);
            destroy_image(ctx, &img);
            sok = sok && ok3 && sres && rb_ok;
        }
        destroy_buffer(ctx, probe_out, probe_mem);
        ok = ok && sok;
    }

    // ---- negative: linear filtering / mipmap linear / float border / ----
    // ---- format mismatch.  A failed submit marks the synchronous ICD device
    // ---- lost, so each rejection runs on its own fresh device context; the
    // ---- validation failure happens before any simulator dispatch.
    {
        auto expect_fresh_reject = [&](const char* name, VkFormat fmt,
                                       const char* spv, VkFilter filter,
                                       VkSamplerMipmapMode mipmode,
                                       VkBorderColor border) {
            Ctx n;
            if (!n.init(false)) {
                EXPECT(false, name);
                n.destroy();
                return;
            }
            Image img{};
            bool good = create_image_format(n, &img, kIntTex, kIntTex, usage,
                                            fmt) &&
                        upload_scalar(n, img, fmt, texels, kIntTex, kIntTex);
            VkSampler smp = VK_NULL_HANDLE;
            good = good && create_int_sampler(n, filter, mipmode, border,
                                              &smp);
            VkDeviceMemory om = VK_NULL_HANDLE;
            VkBuffer ob = make_buffer(n, kOutBytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      &om);
            IntPipeline p{};
            good = good && ob != VK_NULL_HANDLE &&
                   create_int_pipeline(n, spv, &p);
            if (good) {
                update_int_desc(n, p, img.view, smp, ob, kOutBytes);
                VkResult sr = VK_SUCCESS;
                dispatch_int(n, p, &sr);
                EXPECT(sr != VK_SUCCESS, name);
                if (sr != VK_SUCCESS)
                    std::printf("ok   %s rejected loudly (VkResult %d)\n",
                                name, static_cast<int>(sr));
            } else {
                EXPECT(false, name);
            }
            destroy_int_pipeline(n, &p);
            destroy_buffer(n, ob, om);
            if (smp) vkDestroySampler(n.device, smp, nullptr);
            destroy_image(n, &img);
            n.destroy();
        };
        expect_fresh_reject("RGBA8_UINT with linear sampler",
                            VK_FORMAT_R8G8B8A8_UINT, "integer_fetch_u.spv",
                            VK_FILTER_LINEAR,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
        expect_fresh_reject("RGBA8_SINT with linear sampler",
                            VK_FORMAT_R8G8B8A8_SINT, "integer_fetch_i.spv",
                            VK_FILTER_LINEAR,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
        expect_fresh_reject("integer image with linear mipmapMode",
                            VK_FORMAT_R8G8B8A8_UINT, "integer_fetch_u.spv",
                            VK_FILTER_NEAREST,
                            VK_SAMPLER_MIPMAP_MODE_LINEAR,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
        // Mismatched sampler borderColor type on a view is spec-defined as an
        // undefined texel result, not an invalid descriptor; the ICD accepts
        // it and uses the deterministic transparent-black mapping.  Verify the
        // dispatch still runs and produces the expected in-range fetch.
        {
            Ctx n;
            Image img{};
            VkSampler smp = VK_NULL_HANDLE;
            VkDeviceMemory obm = VK_NULL_HANDLE;
            VkBuffer ob = VK_NULL_HANDLE;
            IntPipeline p{};
            bool good = n.init(false) &&
                        create_image_format(n, &img, kIntTex, kIntTex, usage,
                                            VK_FORMAT_R8G8B8A8_UINT) &&
                        upload_scalar(n, img, VK_FORMAT_R8G8B8A8_UINT, texels,
                                      kIntTex, kIntTex) &&
                        create_int_sampler(n, VK_FILTER_NEAREST,
                                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                           VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                           &smp);
            if (good) {
                ob = make_buffer(n, kOutBytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &obm);
                good = ob != VK_NULL_HANDLE &&
                       create_int_pipeline(n, "integer_fetch_u.spv", &p);
            }
            if (good) {
                update_int_desc(n, p, img.view, smp, ob, kOutBytes);
                VkResult sr = VK_SUCCESS;
                dispatch_int(n, p, &sr);
                void* mapped = nullptr;
                good = sr == VK_SUCCESS &&
                       vkMapMemory(n.device, obm, 0, VK_WHOLE_SIZE, 0,
                                   &mapped) == VK_SUCCESS &&
                       mapped != nullptr &&
                       std::memcmp(mapped, want_u.data(), kOutBytes) == 0;
                if (mapped) vkUnmapMemory(n.device, obm);
                EXPECT(good,
                       "integer image with FLOAT border colour accepted");
                if (good)
                    std::printf("ok   integer image with FLOAT border colour "
                                "accepted (defined in-range fetch)\n");
            } else {
                EXPECT(false, "integer image with FLOAT border colour setup");
            }
            destroy_int_pipeline(n, &p);
            destroy_buffer(n, ob, obm);
            if (smp) vkDestroySampler(n.device, smp, nullptr);
            destroy_image(n, &img);
            n.destroy();
        }
        expect_fresh_reject("usampler2D bound to RGBA8_SINT image",
                            VK_FORMAT_R8G8B8A8_SINT, "integer_fetch_u.spv",
                            VK_FILTER_NEAREST,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
        expect_fresh_reject("usampler2D bound to RGBA8_UNORM image",
                            VK_FORMAT_R8G8B8A8_UNORM, "integer_fetch_u.spv",
                            VK_FILTER_NEAREST,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
        expect_fresh_reject("isampler2D bound to RGBA8_UINT image",
                            VK_FORMAT_R8G8B8A8_UINT, "integer_fetch_i.spv",
                            VK_FILTER_NEAREST,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
    }

    // ---- positive: implicit-LOD integer sampling lowers to nearest-mip --
    // ---- TEX.GRAD (single-mip descriptors clamp to mip 0) ----------------
    {
        VkRenderPass imp_rp = VK_NULL_HANDLE;
        bool rp_ok = create_render_pass(ctx, &imp_rp);
        Pipeline imp{};
        VkResult pipe_result = VK_SUCCESS;
        const bool made =
            rp_ok && create_texture_pipeline(ctx, imp_rp, "integer_implicit",
                                             &imp, kW, 1, &pipe_result);
        EXPECT(made && pipe_result == VK_SUCCESS,
               "integer implicit-LOD shader accepted at pipeline creation");
        if (made && pipe_result == VK_SUCCESS)
            std::printf("ok   integer implicit-LOD shader accepted (TEX.GRAD)\n");
        destroy_pipeline(ctx, &imp);
        if (imp_rp) vkDestroyRenderPass(ctx.device, imp_rp, nullptr);
    }

    // ---- negative: format / view / usage combinations --------------------
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_R8G8B8A8_UINT, &fp);
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) == 0,
               "RGBA8_UINT advertises sampled without linear filtering");
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = tex_u.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
        vi.format = VK_FORMAT_R8G8B8A8_UINT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView bad_view = VK_NULL_HANDLE;
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &bad_view) !=
                   VK_SUCCESS,
               "wrong image view type rejected loudly");
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &bad_view) !=
                   VK_SUCCESS,
               "integer image view with non-integer format rejected loudly");
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UINT;
        ii.extent = {kIntTex, kIntTex, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage bad_img = VK_NULL_HANDLE;
        ii.mipLevels = 2;
        ii.usage = usage;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad_img) ==
                   VK_SUCCESS,
               "legacy RGBA8_UINT multi-mip image accepted");
        if (bad_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, bad_img, nullptr);
        bad_img = VK_NULL_HANDLE;
        ii.format = VK_FORMAT_R8_UINT;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &bad_img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "non-legacy R8_UINT multi-mip image still rejected loudly");
        ii.mipLevels = 1;
        ii.format = VK_FORMAT_R8G8B8A8_UINT;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage int_att_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &int_att_img) ==
                   VK_SUCCESS,
               "mandatory integer colour-attachment image accepted");
        if (int_att_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, int_att_img, nullptr);
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        VkImage int_store_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &int_store_img) ==
                   VK_SUCCESS,
               "integer image storage usage accepted (S6.1 packed storage)");
        if (int_store_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, int_store_img, nullptr);
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImage int_mix_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &int_mix_img) ==
                   VK_SUCCESS,
               "mandatory integer storage+sampled image accepted");
        if (int_mix_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, int_mix_img, nullptr);
        ii.usage = usage;
        ii.format = VK_FORMAT_R8_UINT;
        VkImage r8u_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &r8u_img) ==
                   VK_SUCCESS,
               "mandatory R8_UINT image accepted");
        if (r8u_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, r8u_img, nullptr);
        ii.format = VK_FORMAT_R8G8_UINT;
        VkImage r8g8u_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &r8g8u_img) ==
                   VK_SUCCESS,
               "mandatory R8G8_UINT image accepted");
        if (r8g8u_img != VK_NULL_HANDLE)
            vkDestroyImage(ctx.device, r8g8u_img, nullptr);
    }

    if (out_file) std::fclose(out_file);
    if (smp_nearest) vkDestroySampler(ctx.device, smp_nearest, nullptr);
    if (smp_linear) vkDestroySampler(ctx.device, smp_linear, nullptr);
    if (smp_mip_linear)
        vkDestroySampler(ctx.device, smp_mip_linear, nullptr);
    if (smp_float_border)
        vkDestroySampler(ctx.device, smp_float_border, nullptr);
    destroy_buffer(ctx, out_buf, out_mem);
    destroy_image(ctx, &tex_unorm);
    destroy_image(ctx, &tex_i);
    destroy_image(ctx, &tex_u);
    return ok;
}

// ---------------------------------------------------------------------------
// Bounded core 1D images/views (VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D /
// 1D_ARRAY) end-to-end host + RTL test.  The TMU representation maps a 1D
// descriptor to a height-1 2D descriptor with the compiler fixing V=0, so the
// CPU reference below evaluates the same exact Q16.16 1D sampling contract.
// ---------------------------------------------------------------------------
bool test_1d(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kSize = 16;
    constexpr uint32_t kWidth = 8;
    constexpr uint32_t kMips = 4;
    constexpr uint32_t kLayers = 4;
    constexpr uint32_t kShadowLayers = 2;
    const VkImageUsageFlags sampled_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags transfer_usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxImageDimension1D == 4096,
           "maxImageDimension1D advertises the bounded 4096 limit");
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
               VK_IMAGE_TILING_LINEAR, sampled_usage, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 && ifp.maxExtent.height == 1 &&
               ifp.maxExtent.depth == 1 && ifp.maxMipLevels == 13 &&
               ifp.maxArrayLayers == 256 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT &&
               ifp.maxResourceSize >= (1ull << 31),
           "1D format properties advertise 4096x1x1, 13 mips, 256 layers");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
               &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 1 && ifp.maxMipLevels == 13,
           "1D colour-attachment query is single-layer 1x");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_1D,
               VK_IMAGE_TILING_LINEAR, sampled_usage, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 13,
           "1D integer sampled query advertises the packed mip ladder");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT, 0,
               &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256 &&
               ifp.maxExtent.height == 1,
           "1D storage usage query accepted with one mip and 256 layers");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
               VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
               &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256,
           "1D storage+SAMPLED usage query accepted with one mip and 256 "
           "layers");
    if (g_failures == 0)
        std::printf("ok   1D format properties/limits queried\n");

    auto create_1d = [&](Ctx& c, Image* out, uint32_t w, uint32_t mips,
                         uint32_t layers, VkFormat format,
                         VkImageUsageFlags usage, VkImageViewType vt,
                         uint32_t base, uint32_t count,
                         VkImageCreateFlags flags = 0) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = flags;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = format;
        ii.extent = {w, 1, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(c.device, &ii, nullptr, &out->image) !=
            VK_SUCCESS) {
            EXPECT(false, "1D image create");
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(c.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(c.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(c.device, out->image, out->memory, 0) !=
                VK_SUCCESS) {
            EXPECT(false, "1D image bind");
            return false;
        }
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = vt;
        vi.format = format;
        const VkImageAspectFlags aspect =
            format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange = {aspect, 0, mips, base, count};
        if (vkCreateImageView(c.device, &vi, nullptr, &out->view) !=
            VK_SUCCESS) {
            EXPECT(false, "1D image view create");
            return false;
        }
        return true;
    };

    auto submit_cb = [&](const char* what) -> bool {
        VkResult er = vkEndCommandBuffer(ctx.cb);
        if (er != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        return true;
    };

    auto make_sampler = [&](VkFilter filter, VkSamplerMipmapMode mipmode,
                            VkSamplerAddressMode wrap_u,
                            VkSamplerAddressMode wrap_v, VkBorderColor border,
                            bool compare,
                            VkCompareOp cmp) -> VkSampler {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = filter;
        si.minFilter = filter;
        si.mipmapMode = mipmode;
        si.addressModeU = wrap_u;
        si.addressModeV = wrap_v;
        si.addressModeW = wrap_v;
        si.borderColor = border;
        si.minLod = 0.0f;
        si.maxLod = 3.0f;
        si.compareEnable = compare ? VK_TRUE : VK_FALSE;
        si.compareOp = compare ? cmp : VK_COMPARE_OP_NEVER;
        VkSampler s = VK_NULL_HANDLE;
        if (vkCreateSampler(ctx.device, &si, nullptr, &s) != VK_SUCCESS) {
            EXPECT(false, "1D sampler create");
            return VK_NULL_HANDLE;
        }
        return s;
    };

    auto one_pixel = [](uint32_t /*layer*/, uint32_t mip, uint32_t x,
                        uint32_t c) -> uint8_t {
        const uint32_t v = 17u + mip * 37u + x * 29u + c * 43u +
                           (((x + mip) & 1u) ? 13u : 0u);
        return static_cast<uint8_t>(v & 0xFFu);
    };
    auto array_pixel = [](uint32_t layer, uint32_t mip, uint32_t x,
                          uint32_t c) -> uint8_t {
        const uint32_t v = 19u + layer * 61u + mip * 23u + x * 31u +
                           c * 47u +
                           (((layer + x + mip) & 1u) ? 11u : 0u);
        return static_cast<uint8_t>(v & 0xFFu);
    };

    auto mip_width = [](uint32_t w, uint32_t m) {
        const uint32_t d = w >> m;
        return d ? d : 1u;
    };
    auto ladder_size = [&](uint32_t w, uint32_t mips, uint32_t bpp) {
        uint64_t total = 0;
        for (uint32_t m = 0; m < mips; ++m)
            total += static_cast<uint64_t>(mip_width(w, m)) * bpp;
        return total;
    };
    auto mip_offset = [&](uint32_t w, uint32_t m, uint32_t bpp) {
        uint64_t off = 0;
        for (uint32_t i = 0; i < m; ++i)
            off += static_cast<uint64_t>(mip_width(w, i)) * bpp;
        return off;
    };
    auto build_ladder = [&](uint32_t w, uint32_t mips, uint32_t layers,
                            uint32_t bpp, auto&& pixel) {
        const uint64_t layer_bytes = ladder_size(w, mips, bpp);
        std::vector<uint8_t> data(static_cast<size_t>(layer_bytes) * layers);
        for (uint32_t l = 0; l < layers; ++l) {
            for (uint32_t m = 0; m < mips; ++m) {
                const uint32_t wm = mip_width(w, m);
                const uint64_t off = l * layer_bytes + mip_offset(w, m, bpp);
                for (uint32_t x = 0; x < wm; ++x)
                    for (uint32_t c = 0; c < bpp; ++c)
                        data[off + static_cast<uint64_t>(x) * bpp + c] =
                            pixel(l, m, x, c);
            }
        }
        return data;
    };
    auto upload_ladder = [&](Image& img, const std::vector<uint8_t>& data,
                             uint32_t w, uint32_t mips, uint32_t layers,
                             uint32_t bpp, VkImageAspectFlags aspect,
                             VkImageLayout final_layout,
                             const char* what) -> bool {
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, data.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, data.data(), data.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        const uint64_t layer_bytes = ladder_size(w, mips, bpp);
        for (uint32_t l = 0; l < layers; ++l) {
            for (uint32_t m = 0; m < mips; ++m) {
                VkBufferImageCopy r{};
                r.bufferOffset = l * layer_bytes + mip_offset(w, m, bpp);
                r.imageSubresource = {aspect, m, l, 1};
                r.imageExtent = {mip_width(w, m), 1, 1};
                vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
            }
        }
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = final_layout;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
        bar.image = img.image;
        bar.subresourceRange = {aspect, 0, mips, 0, layers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);
        const bool uok = submit_cb(what);
        destroy_buffer(ctx, sb, sm);
        return uok;
    };

    // Exact 1D sampling math shared with RefBackend/RTL (V=0, height=1).
    auto q16c = [](float x) -> uint32_t {
        if (!(x > 0.0f)) return 0;
        if (x >= 1.0f) return 1u << 16;
        return static_cast<uint32_t>(
            std::floor(static_cast<double>(x) * 65536.0));
    };
    auto q16m = [&](float x, int mode) -> uint32_t {
        if (mode == 1) {
            const double f = static_cast<double>(x) -
                             std::floor(static_cast<double>(x));
            return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
        }
        return q16c(x);
    };
    auto floor_div = [](int64_t a, int64_t b) -> int64_t {
        int64_t q = a / b;
        const int64_t rem = a % b;
        if (rem != 0 && ((rem < 0) != (b < 0))) --q;
        return q;
    };
    auto clamp_i = [](int64_t i, uint32_t n) -> uint32_t {
        if (i < 0) i = 0;
        if (static_cast<uint64_t>(i) >= n) i = n - 1u;
        return static_cast<uint32_t>(i);
    };
    auto sample_exact = [&](auto&& pixel, uint32_t layer, uint32_t mip,
                            uint32_t lw, uint32_t qu, bool linear,
                            uint8_t out[4]) {
        if (!linear) {
            const uint32_t x = clamp_i(
                static_cast<int64_t>((static_cast<uint64_t>(qu) * lw) >> 16),
                lw);
            for (uint32_t c = 0; c < 4; ++c)
                out[c] = pixel(layer, mip, x, c);
            return;
        }
        const int64_t sx = static_cast<int64_t>(qu) * lw;
        const int64_t fxs = sx - 32768;
        const int64_t x0 = floor_div(fxs, 65536);
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ix0 = clamp_i(x0, lw);
        const uint32_t ix1 = clamp_i(x0 + 1, lw);
        for (uint32_t c = 0; c < 4; ++c) {
            const int64_t h0 =
                static_cast<int64_t>(pixel(layer, mip, ix0, c)) *
                    (65536 - tx) +
                static_cast<int64_t>(pixel(layer, mip, ix1, c)) * tx;
            out[c] = static_cast<uint8_t>((h0 + 32768) >> 16);
        }
    };

    std::vector<uint8_t> out_all;
    std::vector<uint8_t> color_draw_bytes;
    std::vector<uint8_t> color_clear_bytes;

    // ---- 1D array image layout / transfer / readback ----------------------
    const std::vector<uint8_t> array_data =
        build_ladder(kWidth, kMips, kLayers, 4,
                     [&](uint32_t l, uint32_t m, uint32_t x, uint32_t c) {
                         return array_pixel(l, m, x, c);
                     });
    const uint64_t layer_bytes = ladder_size(kWidth, kMips, 4);
    Image array_img{};
    bool ok = create_1d(ctx, &array_img, kWidth, kMips, kLayers,
                        VK_FORMAT_R8G8B8A8_UNORM, sampled_usage,
                        VK_IMAGE_VIEW_TYPE_1D_ARRAY, 0, kLayers);
    if (!ok) return false;

    bool layout_ok = true;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t m = 0; m < kMips; ++m) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, l};
            VkSubresourceLayout lay{};
            vkGetImageSubresourceLayout(ctx.device, array_img.image, &sub,
                                        &lay);
            const uint32_t wm = mip_width(kWidth, m);
            const uint64_t off = l * layer_bytes + mip_offset(kWidth, m, 4);
            if (lay.offset != off || lay.rowPitch != wm * 4ull ||
                lay.size != static_cast<uint64_t>(wm) * 4ull ||
                lay.arrayPitch != layer_bytes ||
                lay.depthPitch != layer_bytes)
                layout_ok = false;
        }
    }
    EXPECT(layout_ok,
           "1D array subresource layout is tightly packed layer-major");
    if (layout_ok)
        std::printf("ok   1D image layout: %u layers x %u mips "
                    "(widths 8/4/2/1), layer stride %llu bytes\n",
                    kLayers, kMips,
                    static_cast<unsigned long long>(layer_bytes));

    std::vector<uint8_t> dense_staging;
    struct CopyAt {
        uint64_t off;
        VkBufferImageCopy r;
    };
    std::vector<CopyAt> uploads;
    for (uint32_t m = 0; m < kMips; ++m) {
        const uint32_t wm = mip_width(kWidth, m);
        CopyAt ca{};
        ca.off = dense_staging.size();
        for (uint32_t l = 0; l < kLayers; ++l) {
            const uint64_t src =
                l * layer_bytes + mip_offset(kWidth, m, 4);
            dense_staging.insert(
                dense_staging.end(), array_data.begin() + src,
                array_data.begin() + src + static_cast<size_t>(wm) * 4);
        }
        ca.r.bufferOffset = ca.off;
        ca.r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, kLayers};
        ca.r.imageExtent = {wm, 1, 1};
        uploads.push_back(ca);
    }
    {
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, dense_staging.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, dense_staging.data(), dense_staging.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (const CopyAt& ca : uploads)
            vkCmdCopyBufferToImage(ctx.cb, sb, array_img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &ca.r);
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
        bar.image = array_img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0,
                                kLayers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &bar);
        ok = ok && submit_cb("1D array upload submit");
        destroy_buffer(ctx, sb, sm);
    }

    {
        const uint32_t w0 = mip_width(kWidth, 0);
        const uint64_t mip0_bytes = static_cast<uint64_t>(w0) * kLayers * 4;
        const uint64_t single_bytes =
            static_cast<uint64_t>(mip_width(kWidth, 2)) * 4;
        const uint64_t padded_bytes = 12ull * 4;
        const uint64_t total = mip0_bytes + single_bytes + padded_bytes + 16;
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rb = make_buffer(ctx, total, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  &rm);
        if (!rb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memset(map, 0xA5, total);
        vkUnmapMemory(ctx.device, rm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        uint64_t off = 0;
        VkBufferImageCopy r{};
        r.bufferOffset = off;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers};
        r.imageExtent = {w0, 1, 1};
        vkCmdCopyImageToBuffer(ctx.cb, array_img.image,
                               VK_IMAGE_LAYOUT_GENERAL, rb, 1, &r);
        off += mip0_bytes;
        VkBufferImageCopy subr{};
        subr.bufferOffset = off;
        subr.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 1};
        subr.imageExtent = {mip_width(kWidth, 2), 1, 1};
        vkCmdCopyImageToBuffer(ctx.cb, array_img.image,
                               VK_IMAGE_LAYOUT_GENERAL, rb, 1, &subr);
        off += single_bytes;
        VkBufferImageCopy padded{};
        padded.bufferOffset = off;
        padded.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        padded.imageExtent = {w0, 1, 1};
        padded.bufferRowLength = 12;
        padded.bufferImageHeight = 1;
        vkCmdCopyImageToBuffer(ctx.cb, array_img.image,
                               VK_IMAGE_LAYOUT_GENERAL, rb, 1, &padded);
        off += padded_bytes;
        VkBufferImageCopy partial{};
        partial.bufferOffset = off;
        partial.imageOffset = {2, 0, 0};
        partial.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        partial.imageExtent = {4, 1, 1};
        vkCmdCopyImageToBuffer(ctx.cb, array_img.image,
                               VK_IMAGE_LAYOUT_GENERAL, rb, 1, &partial);
        ok = ok && submit_cb("1D array readback submit");
        if (ok) {
            VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map));
            const uint8_t* got = static_cast<const uint8_t*>(map);
            bool exact = std::memcmp(got, dense_staging.data(),
                                     static_cast<size_t>(mip0_bytes)) == 0;
            const uint64_t so = mip0_bytes;
            const uint32_t w2 = mip_width(kWidth, 2);
            const uint64_t src_off =
                1 * layer_bytes + mip_offset(kWidth, 2, 4);
            for (uint32_t i = 0; i < w2 * 4; ++i)
                if (got[so + i] != array_data[src_off + i]) exact = false;
            const uint64_t po = mip0_bytes + single_bytes;
            for (uint32_t i = 0; i < 12 * 4; ++i) {
                const uint8_t want = (i < w0 * 4) ? array_data[i] : 0xA5;
                if (got[po + i] != want) exact = false;
            }
            const uint64_t qo = mip0_bytes + single_bytes + padded_bytes;
            for (uint32_t i = 0; i < 4 * 4; ++i)
                if (got[qo + i] != array_data[2 * 4 + i]) exact = false;
            vkUnmapMemory(ctx.device, rm);
            EXPECT(exact,
                   "1D array transfer/readback, padded row and partial copy");
            if (exact)
                std::printf("ok   1D array transfer readback: %llu-byte mip0 "
                            "multi-layer + mip2 layer1 + padded + x=2 "
                            "width=4 exact\n",
                            static_cast<unsigned long long>(mip0_bytes));
            ok = ok && exact;
        }
        destroy_buffer(ctx, rb, rm);
    }
    // 1D image-to-image copy: select mip0/layer1 from the array image and
    // copy into a single-layer 1D destination.
    {
        Image cpy_dst{};
        bool cok = create_1d(ctx, &cpy_dst, kWidth, 1, 1,
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_IMAGE_VIEW_TYPE_1D, 0, 1);
        const uint32_t w0 = mip_width(kWidth, 0);
        const size_t bytes = static_cast<size_t>(w0) * 4;
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rbuf =
            make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
        cok = cok && rbuf != VK_NULL_HANDLE;
        if (cok) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1};
            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp.extent = {w0, 1, 1};
            vkCmdCopyImage(ctx.cb, array_img.image,
                           VK_IMAGE_LAYOUT_GENERAL, cpy_dst.image,
                           VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {w0, 1, 1};
            vkCmdCopyImageToBuffer(ctx.cb, cpy_dst.image,
                                   VK_IMAGE_LAYOUT_GENERAL, rbuf, 1, &r);
            cok = submit_cb("1D image copy submit");
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                const uint64_t src_off =
                    layer_bytes + mip_offset(kWidth, 0, 4);
                const bool exact = std::memcmp(
                    map, array_data.data() + src_off, bytes) == 0;
                vkUnmapMemory(ctx.device, rm);
                EXPECT(exact, "1D image-to-image copy exact");
                if (exact)
                    std::printf("ok   1D image copy: mip0 layer1 -> 1D "
                                "destination %zu bytes exact\n", bytes);
                cok = exact;
            }
        }
        destroy_buffer(ctx, rbuf, rm);
        destroy_image(ctx, &cpy_dst);
        ok = ok && cok;
    }
    {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bar.image = array_img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0,
                                kLayers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &bar);
        ok = ok && submit_cb("1D array sample transition submit");
    }
    VkImageView array_layer1_view = VK_NULL_HANDLE;
    {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = array_img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_1D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 1, 1};
        const VkResult r = vkCreateImageView(ctx.device, &vi, nullptr,
                                             &array_layer1_view);
        EXPECT(r == VK_SUCCESS, "1D view selecting array layer 1 accepted");
        if (r == VK_SUCCESS)
            std::printf("ok   1D layer view: baseArrayLayer=1 full mip range "
                        "accepted\n");
        ok = ok && r == VK_SUCCESS;
    }
    VkImageView array_subset_view = VK_NULL_HANDLE;
    {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = array_img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 1, 2};
        const VkResult r = vkCreateImageView(ctx.device, &vi, nullptr,
                                             &array_subset_view);
        EXPECT(r == VK_SUCCESS,
               "1D_ARRAY subset view base=1 layers=2 accepted");
        if (r == VK_SUCCESS)
            std::printf("ok   1D_ARRAY subset view: baseArrayLayer=1 "
                        "layerCount=2 accepted\n");
        ok = ok && r == VK_SUCCESS;
    }

    // ---- single-layer 1D image with mip ladder -----------------------------
    const std::vector<uint8_t> one_data =
        build_ladder(kWidth, kMips, 1, 4,
                     [&](uint32_t l, uint32_t m, uint32_t x, uint32_t c) {
                         return one_pixel(l, m, x, c);
                     });
    Image single_img{};
    ok = ok && create_1d(ctx, &single_img, kWidth, kMips, 1,
                         VK_FORMAT_R8G8B8A8_UNORM, sampled_usage,
                         VK_IMAGE_VIEW_TYPE_1D, 0, 1);
    ok = ok && upload_ladder(single_img, one_data, kWidth, kMips, 1, 4,
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             "1D single upload submit");

    // ---- 1D shadow images (R8_UNORM compare) -------------------------------
    const uint8_t shadow_vals0[8] = {10, 250, 60, 200, 120, 180, 128, 129};
    const uint8_t shadow_vals1[8] = {250, 10, 200, 60, 180, 120, 129, 128};
    auto shadow_one_pixel = [&](uint32_t, uint32_t, uint32_t x,
                                uint32_t) -> uint8_t {
        return shadow_vals0[x & 7u];
    };
    auto shadow_array_pixel = [&](uint32_t layer, uint32_t, uint32_t x,
                                  uint32_t) -> uint8_t {
        return layer == 0 ? shadow_vals0[x & 7u] : shadow_vals1[x & 7u];
    };
    const std::vector<uint8_t> shadow_one_data =
        build_ladder(kWidth, 1, 1, 1,
                     [&](uint32_t l, uint32_t m, uint32_t x, uint32_t) {
                         return shadow_one_pixel(l, m, x, 0);
                     });
    const std::vector<uint8_t> shadow_array_data =
        build_ladder(kWidth, 1, kShadowLayers, 1,
                     [&](uint32_t l, uint32_t m, uint32_t x, uint32_t) {
                         return shadow_array_pixel(l, m, x, 0);
                     });
    Image shadow_img{}, shadow_array_img{};
    ok = ok && create_1d(ctx, &shadow_img, kWidth, 1, 1, VK_FORMAT_R8_UNORM,
                         sampled_usage, VK_IMAGE_VIEW_TYPE_1D, 0, 1);
    ok = ok && create_1d(ctx, &shadow_array_img, kWidth, 1, kShadowLayers,
                         VK_FORMAT_R8_UNORM, sampled_usage,
                         VK_IMAGE_VIEW_TYPE_1D_ARRAY, 0, kShadowLayers);
    ok = ok && upload_ladder(shadow_img, shadow_one_data, kWidth, 1, 1, 1,
                             VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             "1D shadow upload submit");
    ok = ok && upload_ladder(shadow_array_img, shadow_array_data, kWidth, 1,
                             kShadowLayers, 1, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             "1D array shadow upload submit");

    // ---- shadow format transfer matrix (R8/R16/D16/D32) --------------------
    for (VkFormat fmt : {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_UNORM,
                         VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT}) {
        const uint32_t bpp =
            fmt == VK_FORMAT_R8_UNORM
                ? 1u
                : (fmt == VK_FORMAT_R16_UNORM || fmt == VK_FORMAT_D16_UNORM)
                      ? 2u
                      : 4u;
        const VkImageAspectFlags aspect =
            fmt == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                        : VK_IMAGE_ASPECT_COLOR_BIT;
        Image simg{};
        bool sok = create_1d(ctx, &simg, 4, 1, 1, fmt, sampled_usage,
                             VK_IMAGE_VIEW_TYPE_1D, 0, 1);
        std::vector<uint8_t> src(4 * bpp);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        if (sok) {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            bool cok = sb && rb;
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, src.data(), src.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkBufferImageCopy r{};
                r.imageSubresource = {aspect, 0, 0, 1};
                r.imageExtent = {4, 1, 1};
                vkCmdCopyBufferToImage(ctx.cb, sb, simg.image,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                VkBufferImageCopy wback{};
                wback.imageSubresource = {aspect, 0, 0, 1};
                wback.imageExtent = {4, 1, 1};
                vkCmdCopyImageToBuffer(ctx.cb, simg.image,
                                       VK_IMAGE_LAYOUT_GENERAL, rb, 1,
                                       &wback);
                cok = submit_cb("1D shadow format transfer submit");
                if (cok) {
                    VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    cok = std::memcmp(map, src.data(), src.size()) == 0;
                    vkUnmapMemory(ctx.device, rm);
                }
            }
            EXPECT(cok, "1D shadow format transfer/readback exact");
            if (cok)
                std::printf("ok   1D shadow format %d layout/transfer: "
                            "%zu bytes exact\n",
                            static_cast<int>(fmt), src.size());
            ok = ok && cok;
            destroy_buffer(ctx, sb, sm);
            destroy_buffer(ctx, rb, rm);
        }
        destroy_image(ctx, &simg);
    }

    // ---- uncompressed colour format transfer matrix -----------------------
    for (VkFormat fmt : {VK_FORMAT_R8G8B8A8_UNORM,
                         VK_FORMAT_B8G8R8A8_UNORM,
                         VK_FORMAT_R8G8B8A8_SRGB}) {
        Image cimg{};
        bool cok = create_1d(ctx, &cimg, 4, 1, 1, fmt, sampled_usage,
                             VK_IMAGE_VIEW_TYPE_1D, 0, 1);
        std::vector<uint8_t> src(16);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        if (cok) {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            cok = sb && rb;
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, src.data(), src.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {4, 1, 1};
                vkCmdCopyBufferToImage(ctx.cb, sb, cimg.image,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                VkBufferImageCopy wback = r;
                vkCmdCopyImageToBuffer(ctx.cb, cimg.image,
                                       VK_IMAGE_LAYOUT_GENERAL, rb, 1,
                                       &wback);
                cok = submit_cb("1D colour format transfer submit");
                if (cok) {
                    VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    cok = std::memcmp(map, src.data(), src.size()) == 0;
                    vkUnmapMemory(ctx.device, rm);
                }
            }
            EXPECT(cok, "1D colour format transfer/readback exact");
            if (cok)
                std::printf("ok   1D colour format %d layout/transfer: "
                            "%zu bytes exact\n",
                            static_cast<int>(fmt), src.size());
            destroy_buffer(ctx, sb, sm);
            destroy_buffer(ctx, rb, rm);
        }
        destroy_image(ctx, &cimg);
        ok = ok && cok;
    }

    // ---- render target / framebuffer + clear/readback ----------------------
    Image color_img{};
    ok = ok && create_1d(ctx, &color_img, 16, 1, 1,
                         VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | transfer_usage,
                         VK_IMAGE_VIEW_TYPE_1D, 0, 1);
    {
        VkRenderPass rp1d = VK_NULL_HANDLE;
        bool cok = ok && create_render_pass(ctx, &rp1d);
        VkFramebuffer fb1d = VK_NULL_HANDLE;
        if (cok) {
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp1d;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &color_img.view;
            fbi.width = 16;
            fbi.height = 1;
            fbi.layers = 1;
            const VkResult fr =
                vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb1d);
            EXPECT(fr == VK_SUCCESS, "1D colour attachment framebuffer");
            if (fr == VK_SUCCESS)
                std::printf("ok   1D colour attachment framebuffer 16x1 "
                            "accepted\n");
            cok = fr == VK_SUCCESS;
        }
        Pipeline p_color{};
        VkSampler smp_color = VK_NULL_HANDLE;
        if (cok)
            cok = create_texture_pipeline(ctx, rp1d, "image1d_sample",
                                          &p_color, 16, 1, nullptr, nullptr,
                                          1);
        if (cok) {
            smp_color = make_sampler(
                VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                VK_COMPARE_OP_NEVER);
            cok = smp_color != VK_NULL_HANDLE;
        }
        VkDeviceMemory vbm = VK_NULL_HANDLE, rbm = VK_NULL_HANDLE;
        VkBuffer vbuf = VK_NULL_HANDLE, rbuf = VK_NULL_HANDLE;
        if (cok) {
            vbuf = make_buffer(ctx, sizeof kQuad,
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vbm);
            rbuf = make_buffer(ctx, 16 * 4ull,
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rbm);
            cok = vbuf && rbuf;
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, vbm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, kQuad, sizeof kQuad);
                vkUnmapMemory(ctx.device, vbm);
            }
        }
        std::vector<uint8_t> got;
        if (cok)
            cok = draw_textured(ctx, &p_color, rp1d, fb1d, color_img,
                                single_img, smp_color, vbuf, rbuf, rbm, &got,
                                nullptr, 16, 1);
        if (cok) {
            std::vector<uint8_t> want(16 * 4, 0);
            for (uint32_t px = 0; px < 16; ++px) {
                const UV uv = interp_uv(px, 0, kSize);
                uint8_t rgba[4] = {0, 0, 0, 0};
                sample_exact(one_pixel, 0, 0, kWidth, q16c(uv.u), false,
                             rgba);
                std::memcpy(want.data() + px * 4, rgba, 4);
            }
            const bool exact = got == want;
            EXPECT(exact, "1D colour attachment draw/readback exact");
            if (exact) {
                std::printf("ok   1D colour attachment draw: 16x1 target "
                            "16/16 pixels exact\n");
                color_draw_bytes = got;
            }
            cok = exact;
        }
        destroy_pipeline(ctx, &p_color);
        destroy_buffer(ctx, vbuf, vbm);
        destroy_buffer(ctx, rbuf, rbm);
        if (smp_color) vkDestroySampler(ctx.device, smp_color, nullptr);
        if (fb1d) vkDestroyFramebuffer(ctx.device, fb1d, nullptr);
        if (rp1d) vkDestroyRenderPass(ctx.device, rp1d, nullptr);
        ok = ok && cok;
    }
    {
        VkClearColorValue clear{};
        clear.float32[0] = 0.25f;
        clear.float32[1] = 0.5f;
        clear.float32[2] = 0.75f;
        clear.float32[3] = 1.0f;
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rbuf = make_buffer(ctx, 16 * 4,
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
        bool cok = rbuf != VK_NULL_HANDLE;
        if (cok) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
            vkCmdClearColorImage(ctx.cb, color_img.image,
                                 VK_IMAGE_LAYOUT_GENERAL, &clear, 1,
                                 &range);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {16, 1, 1};
            vkCmdCopyImageToBuffer(ctx.cb, color_img.image,
                                   VK_IMAGE_LAYOUT_GENERAL, rbuf, 1, &r);
            cok = submit_cb("1D colour clear/readback submit");
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                const uint8_t* got = static_cast<const uint8_t*>(map);
                const uint8_t want[4] = {
                    static_cast<uint8_t>(std::lround(0.25f * 255.0f)),
                    static_cast<uint8_t>(std::lround(0.5f * 255.0f)),
                    static_cast<uint8_t>(std::lround(0.75f * 255.0f)), 255};
                bool exact = true;
                for (uint32_t x = 0; x < 16; ++x)
                    for (int c = 0; c < 4; ++c)
                        if (got[x * 4 + c] != want[c]) exact = false;
                if (exact)
                    color_clear_bytes.assign(
                        reinterpret_cast<const uint8_t*>(map),
                        reinterpret_cast<const uint8_t*>(map) + 16 * 4);
                vkUnmapMemory(ctx.device, rm);
                EXPECT(exact, "1D colour clear/readback exact");
                if (exact)
                    std::printf("ok   1D colour clear/readback: 16 texels "
                                "=%u,%u,%u,%u\n",
                                want[0], want[1], want[2], want[3]);
                cok = exact;
            }
        }
        destroy_buffer(ctx, rbuf, rm);
        ok = ok && cok;
    }

    // ---- sampled 1D / 1D_ARRAY graphics draws ------------------------------
    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    ok = ok && create_image_format(
                   ctx, &target, kSize, kSize,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kSize);
    Pipeline p_sample{}, p_grad{}, p_array{}, p_shadow{}, p_array_shadow{};
    ok = ok && create_texture_pipeline(ctx, rp, "image1d_sample", &p_sample,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "image1d_grad", &p_grad,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "image1d_array_sample",
                                       &p_array, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "image1d_shadow", &p_shadow,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "image1d_array_shadow",
                                       &p_array_shadow, kSize);

    VkSampler smp_nearest_border = make_sampler(
        VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, false, VK_COMPARE_OP_NEVER);
    VkSampler smp_linear_repeat = make_sampler(
        VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
        VK_COMPARE_OP_NEVER);
    VkSampler smp_linear_mip = make_sampler(
        VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
        VK_COMPARE_OP_NEVER);
    VkSampler smp_array_nearest = make_sampler(
        VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
        VK_COMPARE_OP_NEVER);
    VkSampler smp_array_linear_repeat = make_sampler(
        VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
        VK_COMPARE_OP_NEVER);
    VkSampler smp_shadow = make_sampler(
        VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true, VK_COMPARE_OP_LESS);
    VkSampler smp_array_shadow = make_sampler(
        VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true, VK_COMPARE_OP_LESS);
    ok = ok && smp_nearest_border && smp_linear_repeat && smp_linear_mip &&
         smp_array_nearest && smp_array_linear_repeat && smp_shadow &&
         smp_array_shadow;

    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb =
        make_buffer(ctx, kSize * kSize * 4ull,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    ok = ok && rb != VK_NULL_HANDLE;

    auto run_draw = [&](const char* name, Pipeline& pipe, const Image& tex,
                        VkSampler sampler, bool xform_uv,
                        auto&& expect) -> bool {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
            if (xform_uv)
                verts[i].uv[0] = verts[i].uv[0] * 2.0f - 1.0f;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof verts,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                  &vb_mem);
        if (!vb) return false;
        void* vb_map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &vb_map));
        std::memcpy(vb_map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
        std::vector<uint8_t> got;
        bool g = draw_textured(ctx, &pipe, rp, fb, target, tex, sampler, vb,
                               rb, rb_mem, &got, nullptr, kSize);
        std::vector<uint8_t> want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            for (uint32_t px = 0; px < kSize; ++px) {
                uint8_t rgba[4] = {0, 0, 0, 0};
                expect(px, py, rgba);
                std::memcpy(want.data() +
                                (static_cast<size_t>(py) * kSize + px) * 4,
                            rgba, 4);
            }
        }
        uint32_t mm = 0;
        if (g)
            g = compare_images(got, want, 0, name, &mm) && mm == 0;
        EXPECT(g, name);
        if (g)
            std::printf("ok   %s: %u/%u pixels exact\n", name,
                        kSize * kSize, kSize * kSize);
        if (g) out_all.insert(out_all.end(), got.begin(), got.end());
        destroy_buffer(ctx, vb, vb_mem);
        return g;
    };

    Image array_layer1 = array_img;
    array_layer1.view = array_layer1_view;

    // 1. Single 1D nearest + clamp-to-border on U + 1D view of layer 1.
    ok = ok && run_draw("1d nearest border", p_sample, array_layer1,
                        smp_nearest_border, true,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const float u = uv.u * 2.0f - 1.0f;
                            if (!(u == u) || u < 0.0f || u > 1.0f) {
                                out[0] = out[1] = out[2] = out[3] = 255;
                                return;
                            }
                            sample_exact(array_pixel, 1, 0, kWidth, q16c(u),
                                         false, out);
                        });

    // 2. Single 1D linear + U repeat (span -1..1).
    ok = ok && run_draw("1d linear repeat", p_sample, single_img,
                        smp_linear_repeat, true,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const float u = uv.u * 2.0f - 1.0f;
                            sample_exact(one_pixel, 0, 0, kWidth,
                                         q16m(u, 1), true, out);
                        });

    // 3. Single 1D explicit-gradient trilinear mip blend (bands 0..3).
    ok = ok && run_draw("1d trilinear grad mips", p_grad, single_img,
                        smp_linear_mip, false,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const uint32_t band = py / 4u;
                            const uint32_t qu = q16c(uv.u);
                            uint8_t a[4] = {0, 0, 0, 0};
                            sample_exact(one_pixel, 0, band,
                                         mip_width(kWidth, band), qu, true,
                                         a);
                            if (band < kMips - 1) {
                                uint8_t b[4] = {0, 0, 0, 0};
                                sample_exact(one_pixel, 0, band + 1,
                                             mip_width(kWidth, band + 1), qu,
                                             true, b);
                                for (int c = 0; c < 4; ++c)
                                    out[c] = static_cast<uint8_t>(
                                        (a[c] * (65536 - 38336) + b[c] * 38336 +
                                         32768) >>
                                        16);
                            } else {
                                for (int c = 0; c < 4; ++c) out[c] = a[c];
                            }
                        });

    // 4. 1D array nearest, four layer bands.
    ok = ok && run_draw("1d array nearest", p_array, array_img,
                        smp_array_nearest, false,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const uint32_t layer = py / 4u;
                            sample_exact(array_pixel, layer, 0, kWidth,
                                         q16c(uv.u), false, out);
                        });

    // 5. 1D array linear + U repeat, four layer bands.
    ok = ok && run_draw("1d array linear repeat", p_array, array_img,
                        smp_array_linear_repeat, true,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const uint32_t layer = py / 4u;
                            const float u = uv.u * 2.0f - 1.0f;
                            sample_exact(array_pixel, layer, 0, kWidth,
                                         q16m(u, 1), true, out);
                        });

    // 5b. 1D_ARRAY baseMipLevel=1 levelCount=2 relative-LOD sampling.
    {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = array_img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 2, 0, kLayers};
        VkImageView base_view = VK_NULL_HANDLE;
        const VkResult br =
            vkCreateImageView(ctx.device, &vi, nullptr, &base_view);
        EXPECT(br == VK_SUCCESS,
               "1D_ARRAY baseMip=1 levelCount=2 sample view accepted");
        if (br == VK_SUCCESS) {
            Image base_img = array_img;
            base_img.view = base_view;
            ok = ok && run_draw(
                "1d array baseMip1 levelCount2", p_array, base_img,
                smp_array_nearest, false,
                [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                    const UV uv = interp_uv(px, py, kSize);
                    const uint32_t layer = py / 4u;
                    sample_exact(array_pixel, layer, 1,
                                 mip_width(kWidth, 1), q16c(uv.u), false, out);
                });
            vkDestroyImageView(ctx.device, base_view, nullptr);
        } else {
            ok = false;
        }
    }

    // 6. 1D shadow compare (sampler1DShadow, compare LESS, ref 0.5).
    ok = ok && run_draw("1d shadow compare", p_shadow, shadow_img,
                        smp_shadow, false,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const uint32_t x = clamp_i(
                                static_cast<int64_t>(
                                    (static_cast<uint64_t>(q16c(uv.u)) *
                                     kWidth) >>
                                    16),
                                kWidth);
                            const uint8_t raw = shadow_vals0[x];
                            const uint8_t v = raw > 128 ? 255 : 0;
                            out[0] = out[1] = out[2] = out[3] = v;
                        });

    // 7. 1D array shadow compare (sampler1DArrayShadow, layers 0/1).
    ok = ok && run_draw("1d array shadow compare", p_array_shadow,
                        shadow_array_img, smp_array_shadow, false,
                        [&](uint32_t px, uint32_t py, uint8_t out[4]) {
                            const UV uv = interp_uv(px, py, kSize);
                            const uint32_t layer = py / 8u;
                            const uint32_t x = clamp_i(
                                static_cast<int64_t>(
                                    (static_cast<uint64_t>(q16c(uv.u)) *
                                     kWidth) >>
                                    16),
                                kWidth);
                            const uint8_t raw =
                                layer == 0 ? shadow_vals0[x]
                                           : shadow_vals1[x];
                            const uint8_t v = raw > 128 ? 255 : 0;
                            out[0] = out[1] = out[2] = out[3] = v;
                        });

    if (ok && color_draw_bytes.size() == 16 * 4)
        out_all.insert(out_all.end(), color_draw_bytes.begin(),
                       color_draw_bytes.end());
    if (ok && color_clear_bytes.size() == 16 * 4)
        out_all.insert(out_all.end(), color_clear_bytes.begin(),
                       color_clear_bytes.end());

    // ---- 1D integer compute fetch + explicit Lod-0 TEX ---------------------
    {
        const std::vector<uint8_t> uint_data =
            build_ladder(kWidth, 1, 1, 4,
                         [&](uint32_t, uint32_t m, uint32_t x, uint32_t c) {
                             return array_pixel(0, m, x, c);
                         });
        const std::vector<uint8_t> sint_data =
            build_ladder(kWidth, 1, kLayers, 4,
                         [&](uint32_t l, uint32_t m, uint32_t x, uint32_t c) {
                             return array_pixel(l, m, x, c);
                         });
        Image uint_img{}, sint_img{};
        bool iok = create_1d(ctx, &uint_img, kWidth, 1, 1,
                             VK_FORMAT_R8G8B8A8_UINT, sampled_usage,
                             VK_IMAGE_VIEW_TYPE_1D, 0, 1);
        iok = iok && create_1d(ctx, &sint_img, kWidth, 1, kLayers,
                               VK_FORMAT_R8G8B8A8_SINT, sampled_usage,
                               VK_IMAGE_VIEW_TYPE_1D_ARRAY, 0, kLayers);
        iok = iok && upload_ladder(uint_img, uint_data, kWidth, 1, 1, 4,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   "1D integer UINT upload submit");
        iok = iok && upload_ladder(sint_img, sint_data, kWidth, 1, kLayers,
                                   4, VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   "1D array integer SINT upload submit");
        constexpr size_t kIntBytes = 64 * 16;
        std::vector<uint8_t> want_u(kIntBytes, 0), want_i(kIntBytes, 0);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t x = i & 7u;
            const uint32_t layer = (i >> 3) & 3u;
            for (uint32_t slot = 0; slot < 2; ++slot) {
                const uint32_t lane = slot * 32u + i;
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint8_t bu = array_pixel(0, 0, x, c);
                    const uint32_t wu = bu;
                    std::memcpy(want_u.data() + (lane * 4u + c) * 4u, &wu,
                                4);
                    const uint8_t bi = array_pixel(layer, 0, x, c);
                    const uint32_t wi = static_cast<uint32_t>(
                        static_cast<int32_t>(static_cast<int8_t>(bi)));
                    std::memcpy(want_i.data() + (lane * 4u + c) * 4u, &wi,
                                4);
                }
            }
        }
        auto run_int = [&](const char* name, const char* spv,
                           const Image& img, VkFormat fmt,
                           const std::vector<uint8_t>& want) -> bool {
            (void)fmt;
            IntPipeline ip{};
            bool good = create_int_pipeline(ctx, spv, &ip);
            VkSampler ismp = VK_NULL_HANDLE;
            good = good &&
                   create_int_sampler(ctx, VK_FILTER_NEAREST,
                                      VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                      VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                      &ismp);
            VkDeviceMemory om = VK_NULL_HANDLE;
            VkBuffer ob =
                make_buffer(ctx, kIntBytes,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &om);
            good = good && ob != VK_NULL_HANDLE;
            if (good) {
                update_int_desc(ctx, ip, img.view, ismp, ob, kIntBytes);
                VkResult sr = VK_SUCCESS;
                good = dispatch_int(ctx, ip, &sr) && sr == VK_SUCCESS;
                if (good) {
                    void* map = nullptr;
                    VK_CHECK(vkMapMemory(ctx.device, om, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    const uint8_t* got = static_cast<const uint8_t*>(map);
                    const bool exact =
                        std::memcmp(got, want.data(), kIntBytes) == 0;
                    if (exact)
                        out_all.insert(out_all.end(), got,
                                       got + kIntBytes);
                    vkUnmapMemory(ctx.device, om);
                    EXPECT(exact, name);
                    if (exact)
                        std::printf("ok   %s: %zu/%zu words exact\n", name,
                                    kIntBytes / 4, kIntBytes / 4);
                    good = exact;
                }
            }
            destroy_int_pipeline(ctx, &ip);
            destroy_buffer(ctx, ob, om);
            if (ismp) vkDestroySampler(ctx.device, ismp, nullptr);
            return good;
        };
        iok = iok && run_int("1D RGBA8_UINT texelFetch + Lod-0 sample",
                             "image1d_fetch_u.spv", uint_img,
                             VK_FORMAT_R8G8B8A8_UINT, want_u);
        iok = iok &&
              run_int("1D array RGBA8_SINT texelFetch + Lod-0 sample",
                      "image1d_array_fetch_i.spv", sint_img,
                      VK_FORMAT_R8G8B8A8_SINT, want_i);
        ok = ok && iok;
        destroy_image(ctx, &uint_img);
        destroy_image(ctx, &sint_img);
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(out_all.data()),
                  static_cast<std::streamsize>(out_all.size()));
        ok = static_cast<bool>(out);
    }

    // ---- negative create/view matrix ---------------------------------------
    auto expect_image_fail = [&](const char* what, uint32_t w, uint32_t h,
                                 uint32_t d, uint32_t mips, uint32_t layers,
                                 VkSampleCountFlagBits samples,
                                 VkImageCreateFlags flags,
                                 VkImageUsageFlags usage,
                                 VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM)
        -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = fmt;
        ii.extent = {w, h, d};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.flags = flags;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r != VK_SUCCESS, what);
        if (r != VK_SUCCESS)
            std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                        static_cast<int>(r));
        return r != VK_SUCCESS;
    };
    const VkSampleCountFlagBits one = VK_SAMPLE_COUNT_1_BIT;
    ok = ok && expect_image_fail("1D height 2", 8, 2, 1, 1, 1, one, 0,
                                 sampled_usage);
    ok = ok && expect_image_fail("1D depth 2", 8, 1, 2, 1, 1, one, 0,
                                 sampled_usage);
    ok = ok && expect_image_fail("1D width 0", 0, 1, 1, 1, 1, one, 0,
                                 sampled_usage);
    ok = ok && expect_image_fail("1D width 4097", 4097, 1, 1, 1, 1, one, 0,
                                 sampled_usage);
    ok = ok && expect_image_fail("1D compressed format", 8, 1, 1, 1, 1, one,
                                 0, sampled_usage,
                                 VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
    ok = ok && expect_image_fail("1D non-colour-attachment format", 8, 1, 1,
                                 1, 1, one, 0,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_FORMAT_R16_UNORM);
    ok = ok && expect_image_fail("1D vertex-only format", 8, 1, 1, 1, 1,
                                 one, 0, sampled_usage,
                                 VK_FORMAT_R32G32B32_SFLOAT);
    ok = ok && expect_image_fail("1D non-attachment R8G8_SNORM", 8, 1, 1, 1,
                                 1, one, 0,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                 VK_FORMAT_R8G8_SNORM);
    ok = ok && expect_image_fail("1D depth D24S8", 8, 1, 1, 1, 1, one, 0,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_FORMAT_D24_UNORM_S8_UINT);
    ok = ok && expect_image_fail("1D storage+transient usage", 8, 1, 1, 1,
                                 1, one, 0,
                                 VK_IMAGE_USAGE_STORAGE_BIT |
                                     VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);
    ok = ok && expect_image_fail("1D input-attachment usage", 8, 1, 1, 1, 1,
                                 one, 0,
                                 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                                 VK_FORMAT_R16_UNORM);
    ok = ok && expect_image_fail(
                   "1D depth-attachment usage", 8, 1, 1, 1, 1, one, 0,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_FORMAT_D32_SFLOAT);
    ok = ok && expect_image_fail("1D 4x MSAA", 8, 1, 1, 1, 1,
                                 VK_SAMPLE_COUNT_4_BIT, 0,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    ok = ok && expect_image_fail("1D colour-attachment array", 8, 1, 1, 1,
                                 2, one, 0,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    ok = ok && expect_image_fail(
                   "1D cube-compatible flag", 8, 1, 1, 1, 1, one,
                   VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled_usage);
    ok = ok && expect_image_fail(
                   "1D 2D_ARRAY_COMPATIBLE flag", 8, 1, 1, 1, 1, one,
                   VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, sampled_usage);
    ok = ok && expect_image_fail("1D arrayLayers 257", 8, 1, 1, 1, 257, one, 0,
                                 sampled_usage);
    ok = ok && expect_image_fail("1D mipLevels 5", 8, 1, 1, 5, 1, one, 0,
                                 sampled_usage);
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = VK_FORMAT_R8G8B8A8_UINT;
        ii.extent = {8, 1, 1};
        ii.mipLevels = 2;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = sampled_usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        EXPECT(r == VK_SUCCESS,
               "1D integer mipLevels 2 accepted");
        if (r == VK_SUCCESS)
            std::printf("ok   1D integer mipLevels 2 accepted\n");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ok = ok && r == VK_SUCCESS;
    }

    auto make_view_fail = [&](const char* what, const Image& img,
                              VkImageViewType vt, VkFormat fmt,
                              VkImageAspectFlags aspect, uint32_t levels,
                              uint32_t base, uint32_t count,
                              uint32_t mip_base = 0) -> bool {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img.image;
        vi.viewType = vt;
        vi.format = fmt;
        vi.subresourceRange = {aspect, mip_base, levels, base, count};
        VkImageView v = VK_NULL_HANDLE;
        const VkResult r = vkCreateImageView(ctx.device, &vi, nullptr, &v);
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        EXPECT(r != VK_SUCCESS, what);
        if (r != VK_SUCCESS)
            std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                        static_cast<int>(r));
        return r != VK_SUCCESS;
    };
    Image img2d{};
    ok = ok && create_image_format(ctx, &img2d, 8, 8, sampled_usage);
    const VkImageAspectFlags ca = VK_IMAGE_ASPECT_COLOR_BIT;
    ok = ok && make_view_fail("1D view on 2D image", img2d,
                              VK_IMAGE_VIEW_TYPE_1D,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, 1, 0, 1);
    ok = ok && make_view_fail("2D view on 1D image", single_img,
                              VK_IMAGE_VIEW_TYPE_2D,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 0, 1);
    ok = ok && make_view_fail("3D view on 1D image", single_img,
                              VK_IMAGE_VIEW_TYPE_3D,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 0, 1);
    ok = ok && make_view_fail("CUBE view on 1D image", single_img,
                              VK_IMAGE_VIEW_TYPE_CUBE,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 0, 6);
    ok = ok && make_view_fail("1D_ARRAY view on 2D image", img2d,
                              VK_IMAGE_VIEW_TYPE_1D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, 1, 0, 1);
    ok = ok && make_view_fail("1D view layerCount 2", array_img,
                              VK_IMAGE_VIEW_TYPE_1D,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 0, 2);
    ok = ok && make_view_fail("1D view layer overrun", array_img,
                              VK_IMAGE_VIEW_TYPE_1D,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 4, 1);
    {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = array_img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {ca, 1, 2, 0, kLayers};
        VkImageView good = VK_NULL_HANDLE;
        const VkResult r =
            vkCreateImageView(ctx.device, &vi, nullptr, &good);
        EXPECT(r == VK_SUCCESS,
               "1D_ARRAY baseMip=1 levelCount=2 view accepted");
        if (r == VK_SUCCESS)
            std::printf("ok   1D_ARRAY baseMip=1 levelCount=2 view accepted\n");
        if (good) vkDestroyImageView(ctx.device, good, nullptr);
        ok = ok && r == VK_SUCCESS;
    }
    ok = ok && make_view_fail("1D_ARRAY base mip out of range", array_img,
                              VK_IMAGE_VIEW_TYPE_1D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, 1, 0, kLayers,
                              kMips);
    ok = ok && make_view_fail("1D_ARRAY mip range overrun", array_img,
                              VK_IMAGE_VIEW_TYPE_1D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 0,
                              kLayers, 1);
    ok = ok && make_view_fail("1D_ARRAY layer range overrun", array_img,
                              VK_IMAGE_VIEW_TYPE_1D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM, ca, kMips, 3, 2);
    ok = ok && make_view_fail("1D view format mismatch", single_img,
                              VK_IMAGE_VIEW_TYPE_1D,
                              VK_FORMAT_R8G8B8A8_SRGB, ca, kMips, 0, 1);

    // ---- negative copy region matrix ---------------------------------------
    {
        Image cpy_img{};
        bool cok = create_1d(ctx, &cpy_img, kWidth, 1, 2,
                             VK_FORMAT_R8G8B8A8_UNORM, transfer_usage,
                             VK_IMAGE_VIEW_TYPE_1D_ARRAY, 0, 2);
        const size_t bsz = 64;
        VkDeviceMemory bm = VK_NULL_HANDLE;
        VkBuffer bb =
            make_buffer(ctx, bsz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &bm);
        cok = cok && bb != VK_NULL_HANDLE;
        if (cok) {
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, bm, 0, VK_WHOLE_SIZE, 0, &map));
            std::memset(map, 0xA5, bsz);
            vkUnmapMemory(ctx.device, bm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            auto bad_copy = [&](int32_t ox, int32_t oy, int32_t oz,
                                uint32_t w, uint32_t h, uint32_t d,
                                uint32_t base, uint32_t count) {
                VkBufferImageCopy r{};
                r.imageOffset = {ox, oy, oz};
                r.imageExtent = {w, h, d};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, base,
                                      count};
                vkCmdCopyImageToBuffer(ctx.cb, cpy_img.image,
                                       VK_IMAGE_LAYOUT_GENERAL, bb, 1, &r);
            };
            bad_copy(0, 0, 0, kWidth, 2, 1, 0, 1);    // height 2 on height 1
            bad_copy(0, 0, 0, kWidth, 1, 2, 0, 1);    // depth 2
            bad_copy(0, 1, 0, kWidth, 1, 1, 0, 1);    // y offset 1
            bad_copy(0, 0, 1, kWidth, 1, 1, 0, 1);    // z offset 1
            bad_copy(2, 0, 0, kWidth, 1, 1, 0, 1);    // x overrun
            bad_copy(0, 0, 0, kWidth, 1, 1, 1, 2);    // layer overrun
            cok = submit_cb("1D bad copy submit");
            if (cok) {
                VK_CHECK(vkMapMemory(ctx.device, bm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                const uint8_t* got = static_cast<const uint8_t*>(map);
                bool untouched = true;
                for (size_t i = 0; i < bsz; ++i)
                    if (got[i] != 0xA5) untouched = false;
                vkUnmapMemory(ctx.device, bm);
                EXPECT(untouched, "1D bad copy regions rejected loudly");
                if (untouched)
                    std::printf("ok   1D bad copy matrix: height/depth/"
                                "offsets/extent/layer regions rejected, "
                                "buffer untouched\n");
                cok = untouched;
            }
        }
        destroy_buffer(ctx, bb, bm);
        destroy_image(ctx, &cpy_img);
        ok = ok && cok;
    }

    // ---- descriptor/view mismatches (fresh device per failed submit) -------
    auto fresh_draw_reject = [&](const char* what, const char* frag,
                                 bool src_is_1d, VkImageViewType vt) -> bool {
        Ctx n;
        if (!n.init(false)) return false;
        VkRenderPass nrp = VK_NULL_HANDLE;
        Image nt{}, ns{};
        VkFramebuffer nfb = VK_NULL_HANDLE;
        Pipeline np{};
        bool good =
            create_render_pass(n, &nrp) &&
            create_image_format(n, &nt, kSize, kSize,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
            create_framebuffer(n, nrp, nt, &nfb, kSize) &&
            create_texture_pipeline(n, nrp, frag, &np, kSize);
        if (good) {
            if (src_is_1d)
                good = create_1d(n, &ns, kWidth, 1, 1,
                                 VK_FORMAT_R8G8B8A8_UNORM, sampled_usage, vt,
                                 0, 1);
            else
                good = create_image_format(n, &ns, 8, 8, sampled_usage,
                                           VK_FORMAT_R8G8B8A8_UNORM);
        }
        VkSampler smp = VK_NULL_HANDLE;
        if (good)
            good = create_sampler(n, VK_FILTER_NEAREST,
                                  VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  &smp);
        VkDeviceMemory vbm = VK_NULL_HANDLE, nrm = VK_NULL_HANDLE;
        VkBuffer nvb = VK_NULL_HANDLE, nrb = VK_NULL_HANDLE;
        if (good) {
            nvb = make_buffer(n, sizeof kQuad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vbm);
            nrb = make_buffer(n, kSize * kSize * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &nrm);
            good = nvb && nrb;
            if (good) {
                void* map = nullptr;
                if (vkMapMemory(n.device, vbm, 0, VK_WHOLE_SIZE, 0, &map) ==
                    VK_SUCCESS) {
                    std::memcpy(map, kQuad, sizeof kQuad);
                    vkUnmapMemory(n.device, vbm);
                }
            }
        }
        VkResult sr = VK_SUCCESS;
        std::vector<uint8_t> got;
        if (good)
            good = draw_textured(n, &np, nrp, nfb, nt, ns, smp, nvb, nrb,
                                 nrm, &got, &sr, kSize) &&
                   sr != VK_SUCCESS;
        EXPECT(good, what);
        if (good)
            std::printf("ok   %s rejected loudly at submit (VkResult %d)\n",
                        what, static_cast<int>(sr));
        destroy_pipeline(n, &np);
        destroy_buffer(n, nvb, vbm);
        destroy_buffer(n, nrb, nrm);
        destroy_image(n, &ns);
        destroy_image(n, &nt);
        if (smp) vkDestroySampler(n.device, smp, nullptr);
        if (nfb) vkDestroyFramebuffer(n.device, nfb, nullptr);
        if (nrp) vkDestroyRenderPass(n.device, nrp, nullptr);
        n.destroy();
        return good;
    };
    ok = ok && fresh_draw_reject("sampler1D with 2D view", "image1d_sample",
                                 false, VK_IMAGE_VIEW_TYPE_2D);
    ok = ok && fresh_draw_reject("sampler2D with 1D view", "texture_sample",
                                 true, VK_IMAGE_VIEW_TYPE_1D);
    ok = ok && fresh_draw_reject("sampler1DArray with 1D view",
                                 "image1d_array_sample", true,
                                 VK_IMAGE_VIEW_TYPE_1D);

    destroy_pipeline(ctx, &p_sample);
    destroy_pipeline(ctx, &p_grad);
    destroy_pipeline(ctx, &p_array);
    destroy_pipeline(ctx, &p_shadow);
    destroy_pipeline(ctx, &p_array_shadow);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (smp_nearest_border)
        vkDestroySampler(ctx.device, smp_nearest_border, nullptr);
    if (smp_linear_repeat)
        vkDestroySampler(ctx.device, smp_linear_repeat, nullptr);
    if (smp_linear_mip)
        vkDestroySampler(ctx.device, smp_linear_mip, nullptr);
    if (smp_array_nearest)
        vkDestroySampler(ctx.device, smp_array_nearest, nullptr);
    if (smp_array_linear_repeat)
        vkDestroySampler(ctx.device, smp_array_linear_repeat, nullptr);
    if (smp_shadow) vkDestroySampler(ctx.device, smp_shadow, nullptr);
    if (smp_array_shadow)
        vkDestroySampler(ctx.device, smp_array_shadow, nullptr);
    if (array_subset_view)
        vkDestroyImageView(ctx.device, array_subset_view, nullptr);
    if (array_layer1_view)
        vkDestroyImageView(ctx.device, array_layer1_view, nullptr);
    destroy_image(ctx, &img2d);
    destroy_image(ctx, &color_img);
    destroy_image(ctx, &shadow_array_img);
    destroy_image(ctx, &shadow_img);
    destroy_image(ctx, &single_img);
    destroy_image(ctx, &array_img);
    return ok;
}

// ---------------------------------------------------------------------------
// VK_EXT_sampler_filter_minmax / core samplerFilterMinmax.
//
// The positive matrix uses 64-lane compute probes over 2D, array, cube, 3D,
// mip/trilinear, anisotropic and integer sampled images.  Each result is
// checked against an independent fixed-point CPU reference of the Vulkan
// min/max footprint rule (component-wise MIN/MAX over texels with non-zero
// linear weights, including the mipmap linear blend).  The concatenated case
// buffers are written to AURORA_VK_FILTER_MINMAX_OUT for the RefBackend-vs-RTL
// byte-exact differential.  Sampler pNext/feature/format-property negatives
// and the spec compareEnable + MIN/MAX rejection run in the same targeted row.
// ---------------------------------------------------------------------------
struct MmRefTex {
    uint32_t w = 8, h = 8, depth = 1, layers = 1, mips = 1;
    bool volume = false;
    uint8_t pixel(uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                  uint32_t z, uint32_t c) const {
        return static_cast<uint8_t>(
            (17u + layer * 53u + mip * 29u + z * 71u + x * 37u + y * 19u +
             c * 97u + ((x * y) & 0x1fu)) &
            0xFFu);
    }
    uint32_t lw(uint32_t m) const { return std::max(1u, w >> m); }
    uint32_t lh(uint32_t m) const { return std::max(1u, h >> m); }
    uint32_t ld(uint32_t m) const {
        return volume ? std::max(1u, depth >> m) : 1u;
    }
};

uint32_t mm_f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

uint32_t mm_q16_clamped(float x) {
    if (!(x == x)) return 0;
    if (x <= 0.0f) return 0;
    if (x >= 1.0f) return 1u << 16;
    return static_cast<uint32_t>(std::floor(static_cast<double>(x) * 65536.0));
}

uint32_t mm_clamp_idx(int64_t i, uint32_t n) {
    if (i < 0) i = 0;
    if (static_cast<uint64_t>(i) >= n) i = static_cast<int64_t>(n) - 1;
    return static_cast<uint32_t>(i);
}

void mm_reduce(std::array<uint8_t, 4>* acc, const std::array<uint8_t, 4>& v,
               bool is_max) {
    for (int c = 0; c < 4; ++c) {
        if (is_max)
            (*acc)[c] = std::max((*acc)[c], v[c]);
        else
            (*acc)[c] = std::min((*acc)[c], v[c]);
    }
}

std::array<uint8_t, 4> mm_texel(const MmRefTex& t, uint32_t layer,
                                uint32_t mip, uint32_t x, uint32_t y,
                                uint32_t z) {
    std::array<uint8_t, 4> v{};
    for (uint32_t c = 0; c < 4; ++c)
        v[c] = t.pixel(layer, mip, x, y, z, c);
    return v;
}

std::array<uint8_t, 4> mm_sample_level(
    const MmRefTex& t, uint32_t level, uint32_t layer, uint32_t face,
    uint32_t qu, uint32_t qv, uint32_t qw, int32_t du, int32_t dv, int32_t dw,
    bool linear, bool is_max, bool cube) {
    const uint32_t lw = t.lw(level);
    const uint32_t lh = t.lh(level);
    const uint32_t ld = t.ld(level);
    if (!linear) {
        const uint32_t x = mm_clamp_idx((static_cast<int64_t>(qu) * lw + du) >>
                                            16,
                                        lw);
        const uint32_t y = mm_clamp_idx((static_cast<int64_t>(qv) * lh + dv) >>
                                            16,
                                        lh);
        const uint32_t z = t.volume
                               ? mm_clamp_idx((static_cast<int64_t>(qw) * ld +
                                               dw) >>
                                                  16,
                                              ld)
                               : 0u;
        return mm_texel(t, cube ? face : layer, level, x, y, z);
    }
    auto tap_addr = [&](int64_t qx, int64_t qy, uint32_t* ox, uint32_t* oy,
                        uint32_t* olay) {
        if (cube) {
            const auto ct =
                aurora::abi::texture_cube_seamless_tap(face, qx, qy, lw);
            *ox = ct.x;
            *oy = ct.y;
            *olay = ct.face;
        } else {
            *ox = mm_clamp_idx(qx, lw);
            *oy = mm_clamp_idx(qy, lh);
            *olay = layer;
        }
    };
    auto tap = [&](int64_t qx, int64_t qy, uint32_t z) {
        uint32_t x = 0, y = 0, l = layer;
        tap_addr(qx, qy, &x, &y, &l);
        return mm_texel(t, l, level, x, y, z);
    };
    const int64_t sx = static_cast<int64_t>(qu) * lw + du;
    const int64_t sy = static_cast<int64_t>(qv) * lh + dv;
    if (t.volume) {
        const int64_t sz = static_cast<int64_t>(qw) * ld + dw;
        const int64_t fxs = sx - 32768, fys = sy - 32768, fzs = sz - 32768;
        const int64_t x0 = fxs >> 16, y0 = fys >> 16, z0 = fzs >> 16;
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
        const uint32_t tz = static_cast<uint32_t>(fzs) & 0xffffu;
        const uint32_t ix0 = mm_clamp_idx(x0, lw),
                       ix1 = mm_clamp_idx(x0 + 1, lw);
        const uint32_t iy0 = mm_clamp_idx(y0, lh),
                       iy1 = mm_clamp_idx(y0 + 1, lh);
        const uint32_t iz0 = mm_clamp_idx(z0, ld),
                       iz1 = mm_clamp_idx(z0 + 1, ld);
        std::array<uint8_t, 4> acc = mm_texel(t, layer, level, ix0, iy0, iz0);
        auto add = [&](uint32_t x, uint32_t y, uint32_t z, bool valid) {
            if (!valid) return;
            mm_reduce(&acc, mm_texel(t, layer, level, x, y, z), is_max);
        };
        add(ix1, iy0, iz0, tx != 0);
        add(ix0, iy1, iz0, ty != 0);
        add(ix1, iy1, iz0, tx != 0 && ty != 0);
        add(ix0, iy0, iz1, tz != 0);
        add(ix1, iy0, iz1, tz != 0 && tx != 0);
        add(ix0, iy1, iz1, tz != 0 && ty != 0);
        add(ix1, iy1, iz1, tz != 0 && tx != 0 && ty != 0);
        return acc;
    }
    const int64_t fxs = sx - 32768, fys = sy - 32768;
    const int64_t x0 = fxs >> 16, y0 = fys >> 16;
    const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
    const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
    std::array<uint8_t, 4> acc = tap(x0, y0, 0);
    if (tx != 0) mm_reduce(&acc, tap(x0 + 1, y0, 0), is_max);
    if (ty != 0) mm_reduce(&acc, tap(x0, y0 + 1, 0), is_max);
    if (tx != 0 && ty != 0)
        mm_reduce(&acc, tap(x0 + 1, y0 + 1, 0), is_max);
    return acc;
}

std::array<uint8_t, 4> mm_sample_mip(
    const MmRefTex& t, uint32_t layer, uint32_t face, uint32_t qu, uint32_t qv,
    uint32_t qw, int32_t du, int32_t dv, int32_t dw, float lod, bool linear,
    bool is_max, bool trilinear, bool cube) {
    int64_t lq = static_cast<int64_t>(std::floor(static_cast<double>(lod) *
                                                65536.0));
    lq = std::min<int64_t>(std::max<int64_t>(lq, 0),
                           static_cast<int64_t>(t.mips - 1) << 16);
    if (trilinear && t.mips > 1) {
        const uint32_t a = static_cast<uint32_t>(lq >> 16);
        uint32_t wgt = static_cast<uint32_t>(lq & 0xffff);
        const uint32_t b = std::min(a + 1, t.mips - 1);
        if (a == b) wgt = 0;
        const auto ca = mm_sample_level(t, a, layer, face, qu, qv, qw, du, dv,
                                        dw, linear, is_max, cube);
        if (wgt == 0) return ca;
        const auto cb = mm_sample_level(t, b, layer, face, qu, qv, qw, du, dv,
                                        dw, linear, is_max, cube);
        std::array<uint8_t, 4> out{};
        for (int c = 0; c < 4; ++c)
            out[c] = is_max ? std::max(ca[c], cb[c])
                            : std::min(ca[c], cb[c]);
        return out;
    }
    const uint32_t mip = std::min<uint32_t>(
        static_cast<uint32_t>((lq + 0x8000) >> 16), t.mips - 1);
    return mm_sample_level(t, mip, layer, face, qu, qv, qw, du, dv, dw,
                           linear, is_max, cube);
}

std::array<uint8_t, 4> mm_sample_aniso(
    const MmRefTex& t, uint32_t layer, uint32_t face, uint32_t qu, uint32_t qv,
    uint32_t qw, uint32_t aniso, bool linear, bool is_max, bool cube) {
    const int32_t da = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.25f), t.w);
    const int32_t db = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.0f), t.h);
    const int32_t dc = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.0f), t.w);
    const int32_t dd = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.03125f), t.h);
    const auto ep = aurora::abi::texture_aniso_ellipse(da, db, dc, dd, aniso);
    std::array<uint8_t, 4> out{};
    bool have = false;
    for (uint32_t s = 0; s < ep.taps; ++s) {
        int32_t du = 0, dv = 0;
        const int32_t off = aurora::abi::texture_aniso_ellipse_offset(
            ep.taps, s);
        aurora::abi::texture_aniso_rotate(ep.cos_q16, ep.sin_q16, off, &du,
                                          &dv);
        const auto c = mm_sample_level(t, 0, layer, face, qu, qv, qw, du, dv,
                                       0, linear, is_max, cube);
        if (!have) {
            out = c;
            have = true;
        } else {
            mm_reduce(&out, c, is_max);
        }
    }
    return out;
}

bool test_filter_minmax(Ctx& ctx, const char* out_path) {
    bool ok = true;
    // ---- extension, feature, property and format-property contract ------
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        bool found = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_sampler_filter_minmax") == 0) {
                found = true;
                EXPECT(e.specVersion == 2,
                       "VK_EXT_sampler_filter_minmax spec version 2");
            }
        }
        EXPECT(found, "VK_EXT_sampler_filter_minmax enumerated");
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f12.samplerFilterMinmax == VK_TRUE,
               "core samplerFilterMinmax feature advertised");
        VkPhysicalDeviceSamplerFilterMinmaxProperties props{};
        props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &props;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(props.filterMinmaxSingleComponentFormats == VK_FALSE,
               "filterMinmaxSingleComponentFormats truthfully false");
        EXPECT(props.filterMinmaxImageComponentMapping == VK_FALSE,
               "filterMinmaxImageComponentMapping truthfully false");

        struct FmtExpect {
            VkFormat format;
            bool minmax;
        } fmt_cases[] = {
            {VK_FORMAT_R8G8B8A8_UNORM, true},
            {VK_FORMAT_B8G8R8A8_UNORM, true},
            {VK_FORMAT_R8G8B8A8_SRGB, true},
            {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, true},
            {VK_FORMAT_ASTC_4x4_UNORM_BLOCK, true},
            {VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, true},
            {VK_FORMAT_R8G8B8A8_UINT, true},
            {VK_FORMAT_R8G8B8A8_SINT, true},
            {VK_FORMAT_R8_UNORM, false},
            {VK_FORMAT_R16_UNORM, false},
            {VK_FORMAT_D16_UNORM, false},
            {VK_FORMAT_D32_SFLOAT, false},
            {VK_FORMAT_R8G8_UNORM, false},
            {VK_FORMAT_R32G32B32A32_SFLOAT, false},
            {VK_FORMAT_R8_UINT, false},
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, false},
        };
        for (const auto& fc : fmt_cases) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(ctx.phys, fc.format, &fp);
            const bool has_mm =
                (fp.linearTilingFeatures &
                 VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
            EXPECT(has_mm == fc.minmax,
                   "format min/max feature bit matches the supported set");
            if (fc.minmax)
                EXPECT((fp.linearTilingFeatures &
                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
                       "min/max feature bit only with SAMPLED_IMAGE_BIT");
            VkFormatProperties3 fp3{};
            fp3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
            VkFormatProperties2 fp2{};
            fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
            fp2.pNext = &fp3;
            vkGetPhysicalDeviceFormatProperties2(ctx.phys, fc.format, &fp2);
            const bool has_mm2 =
                (fp3.linearTilingFeatures &
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
            EXPECT(has_mm2 == fc.minmax,
                   "FormatProperties3 mirrors the min/max feature bit");
        }
        if (found && g_failures == 0)
            std::printf("ok   filter_minmax extension/feature/properties\n");
        ok = ok && g_failures == 0;
    }

    // ---- sampler create validation --------------------------------------
    {
        auto base_sampler = [](VkSamplerCreateInfo* si) {
            *si = VkSamplerCreateInfo{};
            si->sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si->magFilter = VK_FILTER_LINEAR;
            si->minFilter = VK_FILTER_LINEAR;
            si->mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si->addressModeU = si->addressModeV = si->addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si->minLod = 0.0f;
            si->maxLod = 4.0f;
        };
        auto create_with = [&](VkSamplerCreateInfo* si, const void* pnext,
                               VkSampler* out) {
            si->pNext = pnext;
            *out = VK_NULL_HANDLE;
            return vkCreateSampler(ctx.device, si, nullptr, out);
        };
        VkSamplerCreateInfo si{};
        base_sampler(&si);
        VkSampler s = VK_NULL_HANDLE;
        VkSamplerReductionModeCreateInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_EXT;
        EXPECT(create_with(&si, &ri, &s) == VK_SUCCESS,
               "explicit WEIGHTED_AVERAGE reduction accepted");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN_EXT;
        EXPECT(create_with(&si, &ri, &s) == VK_SUCCESS,
               "sampler MIN reduction accepted with feature enabled");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX_EXT;
        EXPECT(create_with(&si, &ri, &s) == VK_SUCCESS,
               "sampler MAX reduction accepted with feature enabled");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        // Anisotropy is legal with min/max; compareEnable is not (VUID 01423).
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = 2.0f;
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
        EXPECT(create_with(&si, &ri, &s) == VK_SUCCESS,
               "MIN reduction with anisotropy accepted");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        si.anisotropyEnable = VK_FALSE;
        si.compareEnable = VK_TRUE;
        si.compareOp = VK_COMPARE_OP_LESS;
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
        EXPECT(create_with(&si, &ri, &s) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   s == VK_NULL_HANDLE,
               "compareEnable + MIN reduction rejected loudly");
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX;
        EXPECT(create_with(&si, &ri, &s) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   s == VK_NULL_HANDLE,
               "compareEnable + MAX reduction rejected loudly");
        si.compareEnable = VK_FALSE;
        // Invalid / unsupported reduction enum values.
        ri.reductionMode =
            VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_RANGECLAMP_QCOM;
        EXPECT(create_with(&si, &ri, &s) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   s == VK_NULL_HANDLE,
               "QCOM range-clamp reduction rejected loudly");
        ri.reductionMode = static_cast<VkSamplerReductionMode>(3);
        EXPECT(create_with(&si, &ri, &s) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   s == VK_NULL_HANDLE,
               "invalid reductionMode enum rejected loudly");
        // Duplicate and unsupported pNext structures.
        ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
        VkSamplerReductionModeCreateInfo ri2 = ri;
        ri.pNext = &ri2;
        EXPECT(create_with(&si, &ri, &s) == VK_ERROR_INITIALIZATION_FAILED &&
                   s == VK_NULL_HANDLE,
               "duplicate VkSamplerReductionModeCreateInfo rejected");
        ri.pNext = nullptr;
        VkSamplerCreateInfo other{};
        other.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        EXPECT(create_with(&si, &other, &s) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   s == VK_NULL_HANDLE,
               "unsupported sampler pNext structure rejected");
        // Feature-disabled device: only WEIGHTED_AVERAGE is accepted.
        Ctx n;
        if (n.init(false)) {
            VkSamplerCreateInfo nsi{};
            base_sampler(&nsi);
            nsi.pNext = &ri;
            VkSampler ns = VK_NULL_HANDLE;
            ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
            EXPECT(vkCreateSampler(n.device, &nsi, nullptr, &ns) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       ns == VK_NULL_HANDLE,
                   "MIN reduction without samplerFilterMinmax rejected");
            ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX;
            ns = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(n.device, &nsi, nullptr, &ns) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       ns == VK_NULL_HANDLE,
                   "MAX reduction without samplerFilterMinmax rejected");
            ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
            ns = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(n.device, &nsi, nullptr, &ns) ==
                       VK_SUCCESS,
                   "explicit WEIGHTED_AVERAGE without feature accepted");
            if (ns) vkDestroySampler(n.device, ns, nullptr);
            n.destroy();
        } else {
            EXPECT(false, "feature-disabled probe device created");
        }
        std::printf("ok   filter_minmax sampler create validation\n");
    }

    // ---- positive sampling semantics vs independent CPU reference -------
    auto create_image = [&](uint32_t w, uint32_t h, uint32_t depth,
                            uint32_t layers, uint32_t mips,
                            VkImageViewType vt, VkFormat fmt,
                            Image* out) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {w, h, depth};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vt == VK_IMAGE_VIEW_TYPE_CUBE ||
            vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
            ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
        VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = vt;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0,
                               layers};
        VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
        return true;
    };
    auto upload_ref = [&](Image& img, const MmRefTex& t) -> bool {
        struct Region {
            VkBufferImageCopy copy{};
            uint64_t off = 0;
        };
        std::vector<uint8_t> staging;
        std::vector<Region> regions;
        for (uint32_t m = 0; m < t.mips; ++m) {
            const uint32_t lw = t.lw(m), lh = t.lh(m), ld = t.ld(m);
            for (uint32_t l = 0; l < t.layers; ++l) {
                Region r;
                r.off = staging.size();
                r.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l,
                                           1};
                r.copy.imageExtent = {lw, lh, ld};
                for (uint32_t z = 0; z < ld; ++z)
                    for (uint32_t y = 0; y < lh; ++y)
                        for (uint32_t x = 0; x < lw; ++x)
                            for (uint32_t c = 0; c < 4; ++c)
                                staging.push_back(
                                    t.pixel(l, m, x, y, z, c));
                regions.push_back(r);
            }
        }
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, staging.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, staging.data(), staging.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (Region& r : regions) {
            r.copy.bufferOffset = r.off;
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r.copy);
        }
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bar.image = img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.mips, 0,
                                t.layers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &bar);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        destroy_buffer(ctx, sb, sm);
        return true;
    };
    auto create_mm_sampler = [&](VkFilter filter, VkSamplerMipmapMode mip,
                                 VkSamplerReductionMode reduction,
                                 bool aniso, float max_aniso,
                                 VkSampler* out) -> bool {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = filter;
        si.mipmapMode = mip;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.minLod = 0.0f;
        si.maxLod = 4.0f;
        si.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        si.maxAnisotropy = aniso ? max_aniso : 1.0f;
        VkSamplerReductionModeCreateInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        ri.reductionMode = reduction;
        si.pNext = &ri;
        *out = VK_NULL_HANDLE;
        return vkCreateSampler(ctx.device, &si, nullptr, out) == VK_SUCCESS;
    };

    FILE* out_file =
        out_path && *out_path ? std::fopen(out_path, "wb") : nullptr;
    if (out_path && *out_path) EXPECT(out_file != nullptr, "open minmax dump");
    std::vector<uint8_t> all_dump;
    constexpr uint32_t kOutWords = 64 * 4;
    auto match_words = [&](const uint8_t* got, const std::vector<uint8_t>& want,
                           const char* name) -> uint32_t {
        uint32_t mm = 0;
        for (uint32_t i = 0; i < kOutWords; ++i) {
            uint32_t g = 0, w = 0;
            std::memcpy(&g, got + i * 4, 4);
            std::memcpy(&w, want.data() + i * 4, 4);
            if (g != w) {
                if (mm < 4)
                    std::fprintf(stderr,
                                 "  %s mismatch word %u: got %08x want %08x\n",
                                 name, i, g, w);
                ++mm;
            }
        }
        return mm;
    };
    auto dispatch_case = [&](const char* name, IntPipeline& pipe,
                             const Image& img, VkSampler sampler,
                             const std::vector<uint8_t>& want,
                             VkDeviceMemory out_mem, VkBuffer out_buf,
                             bool dump) -> bool {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS) {
            std::memset(mapped, 0, want.size());
            vkUnmapMemory(ctx.device, out_mem);
        }
        update_int_desc(ctx, pipe, img.view, sampler, out_buf, want.size());
        VkResult submit = VK_SUCCESS;
        bool good = dispatch_int(ctx, pipe, &submit) &&
                    submit == VK_SUCCESS;
        uint32_t mm = kOutWords;
        if (good &&
            vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                VK_SUCCESS) {
            const uint8_t* got = static_cast<const uint8_t*>(mapped);
            mm = match_words(got, want, name);
            if (dump) all_dump.insert(all_dump.end(), got, got + want.size());
            vkUnmapMemory(ctx.device, out_mem);
        }
        EXPECT(good && mm == 0, name);
        if (good && mm == 0)
            std::printf("ok   %s: 256/256 words exact\n", name);
        return good && mm == 0;
    };

    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    VkBuffer out_buf = make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   &out_mem);
    ok = ok && out_buf != VK_NULL_HANDLE;
    // Pipelines (all compute, reusing the shared probe ABI).
    IntPipeline p2d{}, pmip{}, paniso{}, parr{}, pcube{}, pvol{};
    ok = ok && create_int_pipeline(ctx, "filter_minmax_2d.spv", &p2d);
    ok = ok && create_int_pipeline(ctx, "filter_minmax_mip.spv", &pmip);
    ok = ok && create_int_pipeline(ctx, "filter_minmax_aniso.spv", &paniso);
    ok = ok && create_int_pipeline(ctx, "filter_minmax_array.spv", &parr);
    ok = ok && create_int_pipeline(ctx, "filter_minmax_cube.spv", &pcube);
    ok = ok && create_int_pipeline(ctx, "filter_minmax_volume.spv", &pvol);

    auto encode_u8 = [](uint8_t v) -> uint32_t {
        const float f = static_cast<float>(v) / 255.0f;
        return mm_f32_bits(f);
    };
    auto want_from_bytes = [&](const std::vector<std::array<uint8_t, 4>>& px) {
        std::vector<uint8_t> w(px.size() * 16);
        for (size_t i = 0; i < px.size(); ++i)
            for (int c = 0; c < 4; ++c) {
                const uint32_t bits = encode_u8(px[i][c]);
                std::memcpy(w.data() + i * 16 + c * 4, &bits, 4);
            }
        return w;
    };

    // 2D nearest/linear MIN/MAX with zero-weight tap exclusion.
    {
        MmRefTex t{};
        Image tex{};
        ok = ok && create_image(8, 8, 1, 1, 1, VK_IMAGE_VIEW_TYPE_2D,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        struct C {
            const char* name;
            bool linear;
            bool is_max;
        } cases[] = {
            {"filter_minmax 2d nearest MIN", false, false},
            {"filter_minmax 2d linear MIN", true, false},
            {"filter_minmax 2d nearest MAX", false, true},
            {"filter_minmax 2d linear MAX", true, true},
        };
        for (const C& c : cases) {
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           c.linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           c.is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                    : VK_SAMPLER_REDUCTION_MODE_MIN,
                           false, 1.0f, &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const float ox = ((x & 1) == 0) ? 0.5f : 0.75f;
                const float oy = ((y & 1) == 0) ? 0.5f : 0.25f;
                const float u = (static_cast<float>(x) + ox) / 8.0f;
                const float v = (static_cast<float>(y) + oy) / 8.0f;
                const uint32_t qu = mm_q16_clamped(u);
                const uint32_t qv = mm_q16_clamped(v);
                want_px[i] = mm_sample_mip(t, 0, 0, qu, qv, 0, 0, 0, 0, 0.0f,
                                           c.linear, c.is_max, false, false);
            }
            ok = dispatch_case(c.name, p2d, tex, smp, want_from_bytes(want_px),
                               out_mem, out_buf, true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Mipmap nearest/trilinear MIN/MAX (including mipmapMode LINEAR with a
    // nearest filter, whose footprint is one texel per selected mip level).
    {
        MmRefTex t{};
        t.mips = 4;
        Image tex{};
        ok = ok && create_image(8, 8, 1, 1, 4, VK_IMAGE_VIEW_TYPE_2D,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        struct C {
            const char* name;
            VkFilter filter;
            VkSamplerMipmapMode mipmode;
            bool is_max;
        } cases[] = {
            {"filter_minmax mip trilinear MIN", VK_FILTER_LINEAR,
             VK_SAMPLER_MIPMAP_MODE_LINEAR, false},
            {"filter_minmax mip trilinear MAX", VK_FILTER_LINEAR,
             VK_SAMPLER_MIPMAP_MODE_LINEAR, true},
            {"filter_minmax mip nearestfilter linear-mip MIN",
             VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_LINEAR, false},
            {"filter_minmax mip nearest-mip MAX", VK_FILTER_LINEAR,
             VK_SAMPLER_MIPMAP_MODE_NEAREST, true},
        };
        for (const C& c : cases) {
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           c.filter, c.mipmode,
                           c.is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                    : VK_SAMPLER_REDUCTION_MODE_MIN,
                           false, 1.0f, &smp);
            const bool linear = c.filter == VK_FILTER_LINEAR;
            // MIN/MAX reduction blends mip levels whenever mipmapMode is
            // LINEAR, including nearest-filter footprints.
            const bool tri = c.mipmode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const float ox = ((x & 1) == 0) ? 0.5f : 0.75f;
                const float oy = ((y & 1) == 0) ? 0.5f : 0.25f;
                const float u = (static_cast<float>(x) + ox) / 8.0f;
                const float v = (static_cast<float>(y) + oy) / 8.0f;
                const float lod = ((i & 1u) == 0u) ? 0.5f : 1.5f;
                want_px[i] = mm_sample_mip(
                    t, 0, 0, mm_q16_clamped(u), mm_q16_clamped(v), 0, 0, 0, 0,
                    lod, linear, c.is_max, tri, false);
            }
            ok = dispatch_case(c.name, pmip, tex, smp, want_from_bytes(want_px),
                               out_mem, out_buf, true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Anisotropic MIN/MAX (8x ellipse footprint).
    {
        MmRefTex t{};
        Image tex{};
        ok = ok && create_image(8, 8, 1, 1, 1, VK_IMAGE_VIEW_TYPE_2D,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        for (int is_max = 0; is_max < 2; ++is_max) {
            const char* name = is_max ? "filter_minmax aniso 8x MAX"
                                      : "filter_minmax aniso 8x MIN";
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           VK_FILTER_LINEAR,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                  : VK_SAMPLER_REDUCTION_MODE_MIN,
                           true, 8.0f, &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const float ox = ((x & 1) == 0) ? 0.5f : 0.75f;
                const float oy = ((y & 1) == 0) ? 0.5f : 0.25f;
                const float u = (static_cast<float>(x) + ox) / 8.0f;
                const float v = (static_cast<float>(y) + oy) / 8.0f;
                want_px[i] = mm_sample_aniso(
                    t, 0, 0, mm_q16_clamped(u), mm_q16_clamped(v), 0, 8,
                    true, is_max != 0, false);
            }
            ok = dispatch_case(name, paniso, tex, smp,
                               want_from_bytes(want_px), out_mem, out_buf,
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // 2D array MIN/MAX.
    {
        MmRefTex t{};
        t.layers = 2;
        Image tex{};
        ok = ok && create_image(8, 8, 1, 2, 1, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        for (int is_max = 0; is_max < 2; ++is_max) {
            const char* name = is_max ? "filter_minmax array linear MAX"
                                      : "filter_minmax array linear MIN";
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           VK_FILTER_LINEAR,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                  : VK_SAMPLER_REDUCTION_MODE_MIN,
                           false, 1.0f, &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const float ox = ((x & 1) == 0) ? 0.5f : 0.75f;
                const float oy = ((y & 1) == 0) ? 0.5f : 0.25f;
                const float u = (static_cast<float>(x) + ox) / 8.0f;
                const float v = (static_cast<float>(y) + oy) / 8.0f;
                const uint32_t layer = static_cast<uint32_t>((x + y) & 1);
                want_px[i] = mm_sample_mip(
                    t, layer, 0, mm_q16_clamped(u), mm_q16_clamped(v), 0, 0, 0,
                    0, 0.0f, true, is_max != 0, false, false);
            }
            ok = dispatch_case(name, parr, tex, smp,
                               want_from_bytes(want_px), out_mem, out_buf,
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Cube MIN/MAX with seamless cross-face linear taps.
    {
        MmRefTex t{};
        t.layers = 6;
        Image tex{};
        ok = ok && create_image(8, 8, 1, 6, 1, VK_IMAGE_VIEW_TYPE_CUBE,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        for (int is_max = 0; is_max < 2; ++is_max) {
            const char* name = is_max ? "filter_minmax cube linear MAX"
                                      : "filter_minmax cube linear MIN";
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           VK_FILTER_LINEAR,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                  : VK_SAMPLER_REDUCTION_MODE_MIN,
                           false, 1.0f, &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const uint32_t xb = mm_f32_bits(static_cast<float>(x) - 3.5f);
                const uint32_t yb = mm_f32_bits(static_cast<float>(y) - 3.5f);
                const uint32_t zb = mm_f32_bits(2.0f);
                aurora::abi::TextureCubeCoord cc{};
                if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                    EXPECT(false, "cube direction valid");
                    continue;
                }
                want_px[i] = mm_sample_mip(
                    t, cc.face, cc.face, cc.s_q16, cc.t_q16, 0, 0, 0, 0, 0.0f,
                    true, is_max != 0, false, true);
            }
            ok = dispatch_case(name, pcube, tex, smp,
                               want_from_bytes(want_px), out_mem, out_buf,
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // 3D volume MIN/MAX (8-texel U/V/W footprint).
    {
        MmRefTex t{};
        t.w = 4;
        t.h = 4;
        t.depth = 4;
        t.volume = true;
        Image tex{};
        ok = ok && create_image(4, 4, 4, 1, 1, VK_IMAGE_VIEW_TYPE_3D,
                                VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_ref(tex, t);
        for (int is_max = 0; is_max < 2; ++is_max) {
            const char* name = is_max ? "filter_minmax volume linear MAX"
                                      : "filter_minmax volume linear MIN";
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mm_sampler(
                           VK_FILTER_LINEAR,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                  : VK_SAMPLER_REDUCTION_MODE_MIN,
                           false, 1.0f, &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 3u);
                const int y = static_cast<int>((i >> 2) & 3u);
                const int z = static_cast<int>((i >> 4) & 3u);
                const float ox = ((x & 1) == 0) ? 0.5f : 0.75f;
                const float oy = ((y & 1) == 0) ? 0.5f : 0.25f;
                const float u = (static_cast<float>(x) + ox) / 4.0f;
                const float v = (static_cast<float>(y) + oy) / 4.0f;
                const float w = (static_cast<float>(z) + 0.75f) / 4.0f;
                want_px[i] = mm_sample_mip(
                    t, 0, 0, mm_q16_clamped(u), mm_q16_clamped(v),
                    mm_q16_clamped(w), 0, 0, 0, 0.0f, true, is_max != 0,
                    false, false);
            }
            ok = dispatch_case(name, pvol, tex, smp,
                               want_from_bytes(want_px), out_mem, out_buf,
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Integer RGBA8_UINT nearest MIN/MAX is the identity footprint.
    {
        constexpr uint32_t kI = 8;
        std::vector<uint8_t> texels(kI * kI * 4);
        for (uint32_t y = 0; y < kI; ++y)
            for (uint32_t x = 0; x < kI; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    texels[(y * kI + x) * 4 + c] =
                        static_cast<uint8_t>((x * 37u + y * 53u + c * 97u +
                                              11u) &
                                             0xFFu);
        Image tex{};
        ok = ok && create_image_format(
                       ctx, &tex, kI, kI,
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       VK_FORMAT_R8G8B8A8_UINT, 1) &&
                   upload_scalar(ctx, tex, VK_FORMAT_R8G8B8A8_UINT, texels,
                                 kI, kI);
        IntPipeline ip{};
        ok = ok && create_int_pipeline(ctx, "integer_sample_u.spv", &ip);
        std::vector<uint8_t> want(kI * kI * 16);
        for (uint32_t i = 0; i < kI * kI; ++i) {
            const uint32_t x = i & 7u, y = i >> 3;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t v = texels[(y * kI + x) * 4 + c];
                std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
            }
        }
        for (int is_max = 0; is_max < 2; ++is_max) {
            const char* name = is_max ? "filter_minmax RGBA8_UINT MAX"
                                      : "filter_minmax RGBA8_UINT MIN";
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
            si.maxLod = 0.0f;
            VkSamplerReductionModeCreateInfo ri{};
            ri.sType =
                VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
            ri.reductionMode = is_max ? VK_SAMPLER_REDUCTION_MODE_MAX
                                      : VK_SAMPLER_REDUCTION_MODE_MIN;
            si.pNext = &ri;
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok &&
                 vkCreateSampler(ctx.device, &si, nullptr, &smp) ==
                     VK_SUCCESS;
            ok = dispatch_case(name, ip, tex, smp, want, out_mem, out_buf,
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_int_pipeline(ctx, &ip);
        destroy_image(ctx, &tex);
    }

    if (out_file) {
        if (!all_dump.empty())
            std::fwrite(all_dump.data(), 1, all_dump.size(), out_file);
        std::fclose(out_file);
    }
    destroy_int_pipeline(ctx, &pvol);
    destroy_int_pipeline(ctx, &pcube);
    destroy_int_pipeline(ctx, &parr);
    destroy_int_pipeline(ctx, &paniso);
    destroy_int_pipeline(ctx, &pmip);
    destroy_int_pipeline(ctx, &p2d);
    destroy_buffer(ctx, out_buf, out_mem);
    return ok;
}

// ---------------------------------------------------------------------------
// VK_KHR_sampler_mirror_clamp_to_edge / core samplerMirrorClampToEdge.
//
// MIRROR_CLAMP_TO_EDGE folds a normalized coordinate as clamp01(|x|): mirror
// negative coordinates once about zero, then clamp both directions to the
// edge.  The CPU reference below implements that fixed-point contract plus
// the shared TEX/TLD/TXL/TEX.GRAD bilinear/mip/cube/volume/compare rules.
// Its 64-lane compute probes are byte-for-byte dumped to
// AURORA_VK_MIRROR_CLAMP_OUT for a RefBackend-vs-RTL differential.
// ---------------------------------------------------------------------------
uint32_t mc_q16_clamped_mag(uint32_t bits) {
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu && frac != 0) return 0;  // NaN
    if (exp == 0xffu || bits > 0x3f800000u) return 1u << 16;
    float x = 0.0f;
    std::memcpy(&x, &bits, 4);
    return static_cast<uint32_t>(
        std::floor(static_cast<double>(x) * 65536.0));
}

uint32_t mc_warp_q16(uint32_t bits, uint32_t mode) {
    if (mode == 4)
        return mc_q16_clamped_mag(bits & 0x7fffffffu);
    if (mode == 1 || mode == 2) {
        float x = 0.0f;
        std::memcpy(&x, &bits, 4);
        if (std::isnan(x) || std::isinf(x)) return 0;
        const double f = static_cast<double>(x) -
                         std::floor(static_cast<double>(x));
        const uint32_t frac =
            static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
        if (mode == 1) return frac;
        const int64_t period = static_cast<int64_t>(
            std::floor(static_cast<double>(x)));
        return (period & 1) ? 65536u - frac : frac;
    }
    if (bits >> 31) return 0;
    return mc_q16_clamped_mag(bits & 0x7fffffffu);
}

bool mc_cmp_int(uint32_t op, uint64_t a, uint64_t b) {
    switch (op) {
        case 0: return false;
        case 1: return a < b;
        case 2: return a == b;
        case 3: return a <= b;
        case 4: return a > b;
        case 5: return a != b;
        case 6: return a >= b;
        case 7: return true;
        default: return false;
    }
}

std::array<uint8_t, 4> mc_tap(
    const MmRefTex& t, uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
    uint32_t z, bool compare, uint32_t cmp_op, uint32_t ref_bits) {
    const uint32_t lw = t.lw(mip), lh = t.lh(mip), ld = t.ld(mip);
    x = std::min(x, lw - 1);
    y = std::min(y, lh - 1);
    if (t.volume) z = std::min(z, ld - 1);
    if (compare) {
        const uint32_t raw = t.pixel(layer, mip, x, y, z, 0);
        const uint32_t rq = mc_warp_q16(ref_bits, 0);
        const uint32_t refi = (rq * 255u + 32768u) >> 16;
        const uint8_t b = mc_cmp_int(cmp_op, refi, raw) ? 255u : 0u;
        return {b, b, b, b};
    }
    return {t.pixel(layer, mip, x, y, z, 0), t.pixel(layer, mip, x, y, z, 1),
            t.pixel(layer, mip, x, y, z, 2), t.pixel(layer, mip, x, y, z, 3)};
}

std::array<uint8_t, 4> mc_blend4(const std::array<uint8_t, 4>& c00,
                                 const std::array<uint8_t, 4>& c10,
                                 const std::array<uint8_t, 4>& c01,
                                 const std::array<uint8_t, 4>& c11,
                                 uint32_t tx, uint32_t ty) {
    std::array<uint8_t, 4> out{};
    const uint64_t invx = 65536u - tx, invy = 65536u - ty;
    for (int c = 0; c < 4; ++c) {
        const int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                           static_cast<int64_t>(c10[c]) * tx;
        const int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                           static_cast<int64_t>(c11[c]) * tx;
        const uint64_t v = static_cast<uint64_t>(h0) * invy +
                           static_cast<uint64_t>(h1) * ty;
        out[c] = static_cast<uint8_t>((v + (1ull << 31)) >> 32);
    }
    return out;
}

std::array<uint8_t, 4> mc_sample_level(
    const MmRefTex& t, uint32_t level, uint32_t layer, uint32_t face,
    uint32_t qu, uint32_t qv, uint32_t qw, int32_t du, int32_t dv, int32_t dw,
    bool linear, bool compare, uint32_t cmp_op, uint32_t ref_bits,
    bool cube) {
    const uint32_t lw = t.lw(level), lh = t.lh(level), ld = t.ld(level);
    auto clamp_i = [](int64_t i, uint32_t n) -> uint32_t {
        if (i < 0) i = 0;
        if (static_cast<uint64_t>(i) >= n) i = static_cast<int64_t>(n) - 1;
        return static_cast<uint32_t>(i);
    };
    if (t.volume) {
        const int64_t sx = static_cast<int64_t>(qu) * lw + du;
        const int64_t sy = static_cast<int64_t>(qv) * lh + dv;
        const int64_t sz = static_cast<int64_t>(qw) * ld + dw;
        if (!linear) {
            const uint32_t x = clamp_i(sx >> 16, lw);
            const uint32_t y = clamp_i(sy >> 16, lh);
            const uint32_t z = clamp_i(sz >> 16, ld);
            return mc_tap(t, layer, level, x, y, z, compare, cmp_op,
                          ref_bits);
        }
        const int64_t fxs = sx - 32768, fys = sy - 32768,
                      fzs = sz - 32768;
        const int64_t x0 = fxs >> 16, y0 = fys >> 16, z0 = fzs >> 16;
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
        const uint32_t tz = static_cast<uint32_t>(fzs) & 0xffffu;
        const uint32_t ix0 = clamp_i(x0, lw), ix1 = clamp_i(x0 + 1, lw);
        const uint32_t iy0 = clamp_i(y0, lh), iy1 = clamp_i(y0 + 1, lh);
        const uint32_t iz0 = clamp_i(z0, ld), iz1 = clamp_i(z0 + 1, ld);
        auto slice = [&](uint32_t z) {
            return mc_blend4(
                mc_tap(t, layer, level, ix0, iy0, z, compare, cmp_op,
                       ref_bits),
                mc_tap(t, layer, level, ix1, iy0, z, compare, cmp_op,
                       ref_bits),
                mc_tap(t, layer, level, ix0, iy1, z, compare, cmp_op,
                       ref_bits),
                mc_tap(t, layer, level, ix1, iy1, z, compare, cmp_op,
                       ref_bits), tx, ty);
        };
        const auto b0 = slice(iz0), b1 = slice(iz1);
        std::array<uint8_t, 4> out{};
        for (int c = 0; c < 4; ++c)
            out[c] = static_cast<uint8_t>(
                (b0[c] * (65536u - tz) + b1[c] * tz + 32768u) >> 16);
        return out;
    }
    const int64_t sx = static_cast<int64_t>(qu) * lw + du;
    const int64_t sy = static_cast<int64_t>(qv) * lh + dv;
    if (!linear) {
        uint32_t x = clamp_i(sx >> 16, lw);
        uint32_t y = clamp_i(sy >> 16, lh);
        uint32_t l = layer;
        if (cube) {
            const auto ct = aurora::abi::texture_cube_seamless_tap(
                face, sx >> 16, sy >> 16, lw);
            x = ct.x; y = ct.y; l = (layer - (layer % 6u)) + ct.face;
        }
        return mc_tap(t, cube ? l : layer, level, x, y, 0, compare, cmp_op,
                      ref_bits);
    }
    const int64_t fxs = sx - 32768, fys = sy - 32768;
    const int64_t x0 = fxs >> 16, y0 = fys >> 16;
    const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
    const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
    auto tap = [&](int64_t qx, int64_t qy) {
        if (cube) {
            const auto ct = aurora::abi::texture_cube_seamless_tap(
                face, qx, qy, lw);
            return mc_tap(t, (layer - (layer % 6u)) + ct.face, level,
                          ct.x, ct.y, 0, compare, cmp_op, ref_bits);
        }
        return mc_tap(t, layer, level, clamp_i(qx, lw), clamp_i(qy, lh), 0,
                      compare, cmp_op, ref_bits);
    };
    return mc_blend4(tap(x0, y0), tap(x0 + 1, y0), tap(x0, y0 + 1),
                     tap(x0 + 1, y0 + 1), tx, ty);
}

std::array<uint8_t, 4> mc_sample_mip(
    const MmRefTex& t, uint32_t layer, uint32_t face, uint32_t qu,
    uint32_t qv, uint32_t qw, int32_t du, int32_t dv, int32_t dw, float lod,
    bool linear, bool compare, uint32_t cmp_op, uint32_t ref_bits,
    bool trilinear, bool cube) {
    int64_t lq = static_cast<int64_t>(std::floor(static_cast<double>(lod) *
                                                65536.0));
    lq = std::min<int64_t>(std::max<int64_t>(lq, 0),
                           static_cast<int64_t>(t.mips - 1) << 16);
    if (trilinear && t.mips > 1) {
        const uint32_t a = static_cast<uint32_t>(lq >> 16);
        uint32_t w = static_cast<uint32_t>(lq & 0xffff);
        const uint32_t b = std::min(a + 1, t.mips - 1);
        if (a == b) w = 0;
        const auto ca = mc_sample_level(t, a, layer, face, qu, qv, qw, du,
                                        dv, dw, linear, compare, cmp_op,
                                        ref_bits, cube);
        if (w == 0) return ca;
        const auto cb = mc_sample_level(t, b, layer, face, qu, qv, qw, du,
                                        dv, dw, linear, compare, cmp_op,
                                        ref_bits, cube);
        std::array<uint8_t, 4> out{};
        for (int c = 0; c < 4; ++c)
            out[c] = static_cast<uint8_t>(
                (ca[c] * (65536u - w) + cb[c] * w + 32768u) >> 16);
        return out;
    }
    const uint32_t mip = std::min<uint32_t>(
        static_cast<uint32_t>((lq + 0x8000) >> 16), t.mips - 1);
    return mc_sample_level(t, mip, layer, face, qu, qv, qw, du, dv, dw,
                           linear, compare, cmp_op, ref_bits, cube);
}

std::array<uint8_t, 4> mc_sample_aniso(const MmRefTex& t, uint32_t qu,
                                      uint32_t qv, bool linear) {
    const int32_t da = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.25f), t.w);
    const int32_t db = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.0f), t.h);
    const int32_t dc = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.0f), t.w);
    const int32_t dd = aurora::abi::texture_scaled_deriv_signed(
        mm_f32_bits(0.03125f), t.h);
    const auto ep = aurora::abi::texture_aniso_ellipse(da, db, dc, dd, 8);
    uint32_t sum[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < ep.taps; ++s) {
        int32_t du = 0, dv = 0;
        const int32_t off = aurora::abi::texture_aniso_ellipse_offset(
            ep.taps, s);
        aurora::abi::texture_aniso_rotate(ep.cos_q16, ep.sin_q16, off, &du,
                                          &dv);
        const auto c = mc_sample_level(t, 0, 0, 0, qu, qv, 0, du, dv, 0,
                                       linear, false, 0, 0, false);
        for (int ch = 0; ch < 4; ++ch) sum[ch] += c[ch];
    }
    std::array<uint8_t, 4> out{};
    for (int ch = 0; ch < 4; ++ch)
        out[ch] = static_cast<uint8_t>(
            (sum[ch] + ep.taps / 2) / ep.taps);
    return out;
}

bool test_mirror_clamp(Ctx& ctx, const char* out_path) {
    bool ok = true;
    // ---- extension, feature and sampler create validation ---------------
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        bool found = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_KHR_sampler_mirror_clamp_to_edge") == 0) {
                found = true;
                EXPECT(e.specVersion == 3,
                       "VK_KHR_sampler_mirror_clamp_to_edge spec version 3");
            }
        }
        EXPECT(found, "VK_KHR_sampler_mirror_clamp_to_edge enumerated");
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f12.samplerMirrorClampToEdge == VK_TRUE,
               "core samplerMirrorClampToEdge feature advertised");
        if (found && f12.samplerMirrorClampToEdge == VK_TRUE)
            std::printf("ok   mirror_clamp extension/feature\n");
        ok = ok && g_failures == 0;
    }
    {
        auto base_sampler = [](VkSamplerCreateInfo* si) {
            *si = VkSamplerCreateInfo{};
            si->sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si->magFilter = si->minFilter = VK_FILTER_NEAREST;
            si->mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si->addressModeU = si->addressModeV = si->addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        };
        VkSamplerCreateInfo si{};
        base_sampler(&si);
        VkSampler s = VK_NULL_HANDLE;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) == VK_SUCCESS,
               "feature-enabled mirror clamp U/V/W accepted");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        s = VK_NULL_HANDLE;
        base_sampler(&si);
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) == VK_SUCCESS,
               "feature-enabled mirror clamp V accepted");
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        s = VK_NULL_HANDLE;
        base_sampler(&si);
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) == VK_SUCCESS,
               "feature-enabled mirror clamp W accepted");
        if (s) vkDestroySampler(ctx.device, s, nullptr);

        // Feature/extension-disabled device rejects all three fields and an
        // out-of-range address enum loudly.
        Ctx dis;
        if (dis.init(false)) {
            base_sampler(&si);
            si.addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(dis.device, &si, nullptr, &s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       s == VK_NULL_HANDLE,
                   "mirror clamp U without feature/extension rejected");
            base_sampler(&si);
            si.addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(dis.device, &si, nullptr, &s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       s == VK_NULL_HANDLE,
                   "mirror clamp V without feature/extension rejected");
            base_sampler(&si);
            si.addressModeW = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(dis.device, &si, nullptr, &s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       s == VK_NULL_HANDLE,
                   "mirror clamp W without feature/extension rejected");
            base_sampler(&si);
            si.addressModeU = static_cast<VkSamplerAddressMode>(7);
            s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(dis.device, &si, nullptr, &s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       s == VK_NULL_HANDLE,
                   "invalid sampler address enum rejected");
            dis.destroy();
        } else {
            EXPECT(false, "feature-disabled probe device created");
        }

        // Extension-only device accepts the address mode without the core
        // feature struct, and the promoted VUID rejects a chained V12
        // struct that leaves the feature false.
        Ctx ext;
        if (ext.init(false, false, false, true)) {
            base_sampler(&si);
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(ext.device, &si, nullptr, &s) ==
                       VK_SUCCESS,
                   "extension-only mirror clamp sampler accepted");
            if (s) vkDestroySampler(ext.device, s, nullptr);
            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = 0;
            qci.queueCount = 1;
            qci.pQueuePriorities = &prio;
            VkPhysicalDeviceVulkan12Features false_v12{};
            false_v12.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            const char* ext_name =
                "VK_KHR_sampler_mirror_clamp_to_edge";
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &ext_name;
            dci.pNext = &false_v12;
            VkDevice bad_dev = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(ext.phys, &dci, nullptr, &bad_dev) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad_dev == VK_NULL_HANDLE,
                   "extension + V12 feature false rejected");
            ext.destroy();
        } else {
            EXPECT(false, "extension-only probe device created");
        }
        std::printf("ok   mirror_clamp sampler create validation\n");
    }

    // ---- pipelines and shared helpers -----------------------------------
    IntPipeline p2d{}, pmip{}, paniso{}, parr{}, pcube{}, pvol{}, pshadow{},
        puint{}, pint{};
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_2d.spv", &p2d);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_mip.spv", &pmip);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_aniso.spv", &paniso);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_array.spv", &parr);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_cube.spv", &pcube);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_volume.spv", &pvol);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_shadow2d.spv",
                                   &pshadow);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_integer_u.spv",
                                   &puint);
    ok = ok && create_int_pipeline(ctx, "mirror_clamp_integer_i.spv",
                                   &pint);

    VkDeviceMemory out_mem = VK_NULL_HANDLE;
    VkBuffer out_buf = make_buffer(ctx, 64 * 16,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                   &out_mem);
    ok = ok && out_buf != VK_NULL_HANDLE;
    constexpr uint32_t kOutWords = 64 * 4;
    FILE* out_file =
        out_path && *out_path ? std::fopen(out_path, "wb") : nullptr;
    if (out_path && *out_path) EXPECT(out_file != nullptr, "open mc dump");
    std::vector<uint8_t> all_dump;

    auto encode_u8 = [](uint8_t v) -> uint32_t {
        const float f = static_cast<float>(v) / 255.0f;
        return mm_f32_bits(f);
    };
    auto want_from_px = [&](const std::vector<std::array<uint8_t, 4>>& px) {
        std::vector<uint8_t> w(px.size() * 16);
        for (size_t i = 0; i < px.size(); ++i)
            for (int c = 0; c < 4; ++c) {
                const uint32_t bits = encode_u8(px[i][c]);
                std::memcpy(w.data() + i * 16 + c * 4, &bits, 4);
            }
        return w;
    };
    auto create_mc_image = [&](uint32_t w, uint32_t h, uint32_t depth,
                               uint32_t layers, uint32_t mips,
                               VkImageViewType vt, VkFormat fmt,
                               Image* out) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {w, h, depth};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vt == VK_IMAGE_VIEW_TYPE_CUBE ||
            vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
            ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
        VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = vt;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0,
                               layers};
        VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
        return true;
    };
    auto upload_mc_ref = [&](Image& img, const MmRefTex& t,
                             uint32_t bpp) -> bool {
        struct Region {
            VkBufferImageCopy copy{};
            uint64_t off = 0;
        };
        std::vector<uint8_t> staging;
        std::vector<Region> regions;
        for (uint32_t m = 0; m < t.mips; ++m) {
            const uint32_t lw = t.lw(m), lh = t.lh(m), ld = t.ld(m);
            for (uint32_t l = 0; l < t.layers; ++l) {
                Region r;
                r.off = staging.size();
                r.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l,
                                           1};
                r.copy.imageExtent = {lw, lh, ld};
                for (uint32_t z = 0; z < ld; ++z)
                    for (uint32_t y = 0; y < lh; ++y)
                        for (uint32_t x = 0; x < lw; ++x)
                            for (uint32_t c = 0; c < bpp; ++c)
                                staging.push_back(
                                    t.pixel(l, m, x, y, z, c));
                regions.push_back(r);
            }
        }
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, staging.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, staging.data(), staging.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (Region& r : regions) {
            r.copy.bufferOffset = r.off;
            r.copy.bufferRowLength = 0;
            r.copy.bufferImageHeight = 0;
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r.copy);
        }
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bar.image = img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.mips, 0,
                                t.layers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &bar);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        destroy_buffer(ctx, sb, sm);
        return true;
    };
    auto create_mc_sampler = [&](VkFilter filter, VkSamplerMipmapMode mip,
                                 bool compare, bool aniso, float max_aniso,
                                 VkBorderColor border,
                                 VkSampler* out) -> bool {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = filter;
        si.mipmapMode = mip;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        si.borderColor = border;
        si.minLod = 0.0f;
        si.maxLod = 4.0f;
        si.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        si.maxAnisotropy = aniso ? max_aniso : 1.0f;
        si.compareEnable = compare ? VK_TRUE : VK_FALSE;
        si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        *out = VK_NULL_HANDLE;
        return vkCreateSampler(ctx.device, &si, nullptr, out) == VK_SUCCESS;
    };
    auto match_words = [&](const uint8_t* got,
                           const std::vector<uint8_t>& want,
                           const char* name) -> uint32_t {
        uint32_t mm = 0;
        for (uint32_t i = 0; i < kOutWords; ++i) {
            uint32_t g = 0, w = 0;
            std::memcpy(&g, got + i * 4, 4);
            std::memcpy(&w, want.data() + i * 4, 4);
            if (g != w) {
                if (mm < 4)
                    std::fprintf(stderr,
                                 "  %s mismatch word %u: got %08x want %08x\n",
                                 name, i, g, w);
                ++mm;
            }
        }
        return mm;
    };
    auto dispatch_case = [&](const char* name, IntPipeline& pipe,
                             const Image& img, VkSampler sampler,
                             const std::vector<uint8_t>& want, bool dump)
        -> bool {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS) {
            std::memset(mapped, 0, want.size());
            vkUnmapMemory(ctx.device, out_mem);
        }
        update_int_desc(ctx, pipe, img.view, sampler, out_buf, want.size());
        VkResult submit = VK_SUCCESS;
        bool good = dispatch_int(ctx, pipe, &submit) &&
                    submit == VK_SUCCESS;
        uint32_t mm = kOutWords;
        if (good &&
            vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                VK_SUCCESS) {
            const uint8_t* got = static_cast<const uint8_t*>(mapped);
            mm = match_words(got, want, name);
            if (dump) all_dump.insert(all_dump.end(), got, got + want.size());
            vkUnmapMemory(ctx.device, out_mem);
        }
        EXPECT(good && mm == 0, name);
        if (good && mm == 0)
            std::printf("ok   %s: 256/256 words exact\n", name);
        return good && mm == 0;
    };

    const float mc_u[8] = {-1.5f, -1.125f, -0.75f, -0.375f,
                           0.0f, 0.375f, 0.75f, 1.125f};
    const float mc_v[8] = {-1.09375f, -0.78125f, -0.46875f, -0.15625f,
                           0.15625f, 0.46875f, 0.78125f, 1.09375f};

    // 2D nearest / linear.
    {
        MmRefTex t{};
        Image tex{};
        ok = ok && create_mc_image(8, 8, 1, 1, 1, VK_IMAGE_VIEW_TYPE_2D,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        for (int linear = 0; linear < 2; ++linear) {
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mc_sampler(
                           linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST, false, false,
                           1.0f, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                           &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const int x = static_cast<int>(i & 7u);
                const int y = static_cast<int>((i >> 3) & 7u);
                const uint32_t qu = mc_warp_q16(mm_f32_bits(mc_u[x]), 4);
                const uint32_t qv = mc_warp_q16(mm_f32_bits(mc_v[y]), 4);
                want_px[i] = mc_sample_level(
                    t, 0, 0, 0, qu, qv, 0, 0, 0, 0, linear != 0, false, 0,
                    0, false);
            }
            const char* name = linear ? "mirror_clamp 2d linear"
                                      : "mirror_clamp 2d nearest";
            ok = dispatch_case(name, p2d, tex, smp, want_from_px(want_px),
                               true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Mip / trilinear TXL.
    {
        MmRefTex t{};
        t.mips = 4;
        Image tex{};
        ok = ok && create_mc_image(8, 8, 1, 1, 4, VK_IMAGE_VIEW_TYPE_2D,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        VkSampler smp = VK_NULL_HANDLE;
        ok = ok && create_mc_sampler(
                       VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
                       false, false, 1.0f,
                       VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        std::vector<std::array<uint8_t, 4>> want_px(64);
        for (uint32_t i = 0; i < 64; ++i) {
            const int x = static_cast<int>(i & 7u);
            const int y = static_cast<int>((i >> 3) & 7u);
            const uint32_t qu = mc_warp_q16(mm_f32_bits(mc_u[x]), 4);
            const uint32_t qv = mc_warp_q16(mm_f32_bits(mc_v[y]), 4);
            const float lod = 0.5f + static_cast<float>(i & 1u);
            want_px[i] = mc_sample_mip(t, 0, 0, qu, qv, 0, 0, 0, 0, lod,
                                       true, false, 0, 0, true, false);
        }
        ok = dispatch_case("mirror_clamp mip trilinear", pmip, tex, smp,
                           want_from_px(want_px), true) &&
             ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &tex);
    }

    // Anisotropic TEX.GRAD (8x ellipse).
    {
        MmRefTex t{};
        Image tex{};
        ok = ok && create_mc_image(8, 8, 1, 1, 1, VK_IMAGE_VIEW_TYPE_2D,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        VkSampler smp = VK_NULL_HANDLE;
        ok = ok && create_mc_sampler(
                       VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                       false, true, 8.0f,
                       VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        std::vector<std::array<uint8_t, 4>> want_px(64);
        for (uint32_t i = 0; i < 64; ++i) {
            const int x = static_cast<int>(i & 7u);
            const int y = static_cast<int>((i >> 3) & 7u);
            const uint32_t qu = mc_warp_q16(mm_f32_bits(mc_u[x]), 4);
            const uint32_t qv = mc_warp_q16(mm_f32_bits(mc_v[y]), 4);
            want_px[i] = mc_sample_aniso(t, qu, qv, true);
        }
        ok = dispatch_case("mirror_clamp aniso 8x", paniso, tex, smp,
                           want_from_px(want_px), true) &&
             ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &tex);
    }

    // 2D array linear.
    {
        MmRefTex t{};
        t.layers = 2;
        Image tex{};
        ok = ok && create_mc_image(8, 8, 1, 2, 1,
                                   VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        VkSampler smp = VK_NULL_HANDLE;
        ok = ok && create_mc_sampler(
                       VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                       false, false, 1.0f,
                       VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        std::vector<std::array<uint8_t, 4>> want_px(64);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = (i >> 3) & 7u;
            const uint32_t qu = mc_warp_q16(mm_f32_bits(mc_u[x]), 4);
            const uint32_t qv = mc_warp_q16(mm_f32_bits(mc_v[y]), 4);
            const uint32_t layer = (x + y) & 1u;
            want_px[i] = mc_sample_level(t, 0, layer, 0, qu, qv, 0, 0, 0, 0,
                                         true, false, 0, 0, false);
        }
        ok = dispatch_case("mirror_clamp array linear", parr,
                           tex, smp, want_from_px(want_px), true) &&
             ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &tex);
    }

    // Cube linear (wrap modes ignored by cube sampling).
    {
        MmRefTex t{};
        t.layers = 6;
        Image tex{};
        ok = ok && create_mc_image(8, 8, 1, 6, 1, VK_IMAGE_VIEW_TYPE_CUBE,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        VkSampler smp = VK_NULL_HANDLE;
        ok = ok && create_mc_sampler(
                       VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                       false, false, 1.0f,
                       VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        std::vector<std::array<uint8_t, 4>> want_px(64);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 7u, y = (i >> 3) & 7u;
            const uint32_t xb = mm_f32_bits(static_cast<float>(x) - 3.5f);
            const uint32_t yb = mm_f32_bits(static_cast<float>(y) - 3.5f);
            const uint32_t zb = mm_f32_bits(2.0f);
            aurora::abi::TextureCubeCoord cc{};
            if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                EXPECT(false, "cube direction valid");
                continue;
            }
            want_px[i] = mc_sample_level(t, 0, cc.face, cc.face, cc.s_q16,
                                         cc.t_q16, 0, 0, 0, 0, true, false,
                                         0, 0, true);
        }
        ok = dispatch_case("mirror_clamp cube linear", pcube, tex, smp,
                           want_from_px(want_px), true) &&
             ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &tex);
    }

    // 3D volume linear including W mirror-clamp.
    {
        MmRefTex t{};
        t.w = 4; t.h = 4; t.depth = 4; t.volume = true;
        Image tex{};
        ok = ok && create_mc_image(4, 4, 4, 1, 1, VK_IMAGE_VIEW_TYPE_3D,
                                   VK_FORMAT_R8G8B8A8_UNORM, &tex);
        ok = ok && upload_mc_ref(tex, t, 4);
        VkSampler smp = VK_NULL_HANDLE;
        ok = ok && create_mc_sampler(
                       VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                       false, false, 1.0f,
                       VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        std::vector<std::array<uint8_t, 4>> want_px(64);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t x = i & 3u, y = (i >> 2) & 3u,
                           z = (i >> 4) & 3u;
            const float u = (static_cast<float>(x) - 1.5f);
            const float v = (static_cast<float>(y) - 1.5f);
            const float w = (static_cast<float>(z) - 1.5f);
            const uint32_t qu = mc_warp_q16(mm_f32_bits(u), 4);
            const uint32_t qv = mc_warp_q16(mm_f32_bits(v), 4);
            const uint32_t qw = mc_warp_q16(mm_f32_bits(w), 4);
            want_px[i] = mc_sample_level(t, 0, 0, 0, qu, qv, qw, 0, 0, 0,
                                         true, false, 0, 0, false);
        }
        ok = dispatch_case("mirror_clamp volume linear", pvol, tex, smp,
                           want_from_px(want_px), true) &&
             ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &tex);
    }

    // 2D shadow compare nearest and linear PCF (R8 depth).
    {
        MmRefTex t{};
        std::vector<uint8_t> depth(8 * 8);
        for (uint32_t y = 0; y < 8; ++y)
            for (uint32_t x = 0; x < 8; ++x)
                depth[y * 8 + x] = t.pixel(0, 0, x, y, 0, 0);
        Image tex{};
        ok = ok && create_image_format(
                       ctx, &tex, 8, 8,
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       VK_FORMAT_R8_UNORM, 1) &&
                   upload_scalar(ctx, tex, VK_FORMAT_R8_UNORM, depth, 8, 8);
        for (int linear = 0; linear < 2; ++linear) {
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mc_sampler(
                           linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST, true, false,
                           1.0f, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                           &smp);
            std::vector<std::array<uint8_t, 4>> want_px(64);
            for (uint32_t i = 0; i < 64; ++i) {
                const uint32_t x = i & 7u, y = (i >> 3) & 7u;
                const uint32_t qu = mc_warp_q16(mm_f32_bits(mc_u[x]), 4);
                const uint32_t qv = mc_warp_q16(mm_f32_bits(mc_v[y]), 4);
                const float ref =
                    0.25f + 0.5f * static_cast<float>((x + y) & 1u);
                want_px[i] = mc_sample_level(
                    t, 0, 0, 0, qu, qv, 0, 0, 0, 0, linear != 0, true,
                    static_cast<uint32_t>(VK_COMPARE_OP_LESS_OR_EQUAL),
                    mm_f32_bits(ref), false);
            }
            const char* name = linear ? "mirror_clamp shadow linear"
                                      : "mirror_clamp shadow nearest";
            ok = dispatch_case(name, pshadow, tex, smp,
                               want_from_px(want_px), true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        }
        destroy_image(ctx, &tex);
    }

    // Integer RGBA8_UINT / RGBA8_SINT nearest sampling.
    {
        constexpr uint32_t kI = 8;
        std::vector<uint8_t> texels(kI * kI * 4);
        for (uint32_t y = 0; y < kI; ++y)
            for (uint32_t x = 0; x < kI; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    texels[(y * kI + x) * 4 + c] =
                        static_cast<uint8_t>((x * 37u + y * 53u + c * 97u +
                                              11u) & 0xFFu);
        for (int is_signed = 0; is_signed < 2; ++is_signed) {
            Image tex{};
            const VkFormat fmt = is_signed ? VK_FORMAT_R8G8B8A8_SINT
                                           : VK_FORMAT_R8G8B8A8_UINT;
            ok = ok && create_image_format(
                           ctx, &tex, kI, kI,
                           VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           fmt, 1) &&
                       upload_scalar(ctx, tex, fmt, texels, kI, kI);
            VkSampler smp = VK_NULL_HANDLE;
            ok = ok && create_mc_sampler(
                           VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST, false, false,
                           1.0f, VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                           &smp);
            std::vector<uint8_t> want(kI * kI * 16);
            for (uint32_t i = 0; i < kI * kI; ++i) {
                const uint32_t x = i & 7u, y = i >> 3;
                const float u = (static_cast<float>(x) - 3.0f) * 0.5f;
                const float v = (static_cast<float>(y) - 3.0f) * 0.5f;
                const uint32_t qu = mc_warp_q16(mm_f32_bits(u), 4);
                const uint32_t qv = mc_warp_q16(mm_f32_bits(v), 4);
                const uint32_t lx = std::min(7u, (qu * kI) >> 16);
                const uint32_t ly = std::min(7u, (qv * kI) >> 16);
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint8_t raw = texels[(ly * kI + lx) * 4 + c];
                    uint32_t w = raw;
                    if (is_signed)
                        w = static_cast<uint32_t>(
                            static_cast<int32_t>(static_cast<int8_t>(raw)));
                    std::memcpy(want.data() + i * 16 + c * 4, &w, 4);
                }
            }
            const char* name = is_signed ? "mirror_clamp sint nearest"
                                         : "mirror_clamp uint nearest";
            ok = dispatch_case(name, is_signed ? pint : puint, tex, smp,
                               want, true) &&
                 ok;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
            destroy_image(ctx, &tex);
        }
    }

    if (out_file) {
        if (!all_dump.empty())
            std::fwrite(all_dump.data(), 1, all_dump.size(), out_file);
        std::fclose(out_file);
    }
    destroy_int_pipeline(ctx, &pint);
    destroy_int_pipeline(ctx, &puint);
    destroy_int_pipeline(ctx, &pshadow);
    destroy_int_pipeline(ctx, &pvol);
    destroy_int_pipeline(ctx, &pcube);
    destroy_int_pipeline(ctx, &parr);
    destroy_int_pipeline(ctx, &paniso);
    destroy_int_pipeline(ctx, &pmip);
    destroy_int_pipeline(ctx, &p2d);
    if (out_buf) destroy_buffer(ctx, out_buf, out_mem);
    return ok;
}

}  // namespace

// G6.6f: Vulkan pixel test for implicit texture LOD.  A full-screen quad
// samples a 4-level solid-colour mip pyramid.  The UV span sets the derivative
// (span/16 normalized UV per pixel, times the 8-texel width = rho = span/2),
// so the expected level is an exact function of the documented fixed-point
// contract; nearest, trilinear, both bias signs and the min/max LOD clamp are
// covered.  The concatenated case images are written to AURORA_VK_LOD_OUT so a
// driver can require byte-identical RefBackend and RTL results.  A 16x16
// target keeps the fully simulative RTL row inside a few minutes.
bool test_query_lod(Ctx& ctx);

bool test_lod(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kLodSize = 16;
    const std::array<std::array<uint8_t, 4>, 4> colors = {{
        {200, 10, 10, 255}, {100, 150, 200, 255},
        {30, 60, 90, 255}, {250, 240, 230, 255}}};
    struct Case {
        const char* name;
        float span;
        VkFilter filter;
        VkSamplerMipmapMode mip;
        float bias;
        float min_lod;
        float max_lod;
        int level_a;
        int level_b;
        float weight;
        float view_min_lod = 0.0f;
    };
    const Case cases[] = {
        // rho = span/2: span 2 -> LOD 0, 4 -> 1, 8 -> 2.
        {"span2 nearest level0", 2.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, 0, 0, 0.0f},
        {"span4 nearest level1", 4.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, 1, 1, 0.0f},
        {"span4 trilinear level1", 4.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, 1, 1, 0.0f},
        {"bias -0.5 blends 0/1", 4.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, -0.5f, 0.0f, 3.0f, 0, 1, 0.5f},
        {"bias +1.5 blends 1/2", 2.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 1.5f, 0.0f, 3.0f, 1, 2, 0.5f},
        {"minLod 2 clamps LOD 1", 4.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 2.0f, 3.0f, 2, 2, 0.0f},
        {"maxLod 1 clamps LOD 2", 8.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 1.0f, 1, 1, 0.0f},
        // VK_EXT_image_view_min_lod: effective min is max(view minLod,
        // sampler minLod) applied to the view-relative LOD, after the sampler
        // maxLod clamp; fractional view minLod blends in linear mip mode.
        {"view minLod 2 clamps LOD 0", 2.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, 2, 2, 0.0f, 2.0f},
        {"view minLod 1.5 blends mips 1/2", 2.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, 1, 2, 0.5f, 1.5f},
        {"view minLod 2 above sampler maxLod 1", 2.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 1.0f, 2, 2, 0.0f, 2.0f},
    };

    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp)) return false;
    Image tex{}, target{};
    if (!create_image_format(ctx, &tex, kTex, kTex,
                             VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_FORMAT_R8G8B8A8_UNORM, 4))
        return false;
    if (!create_image_format(ctx, &target, kLodSize, kLodSize,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        return false;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (!create_framebuffer(ctx, rp, target, &fb, kLodSize)) return false;
    if (!upload_mip_colors(
            ctx, tex,
            std::vector<std::array<uint8_t, 4>>(colors.begin(),
                                                colors.end())))
        return false;
    Pipeline pipe;
    if (!create_texture_pipeline(ctx, rp, "texture_sample", &pipe, kLodSize))
        return false;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, kLodSize * kLodSize * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    if (!rb) return false;

    std::vector<uint8_t> all;
    bool ok = true;
    for (const Case& c : cases) {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
            verts[i].uv[0] *= c.span;
            verts[i].uv[1] *= c.span;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof verts,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
        if (!vb) {
            ok = false;
            break;
        }
        void* vb_map = nullptr;
        vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map);
        std::memcpy(vb_map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);

        VkSampler sampler = VK_NULL_HANDLE;
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = c.filter;
        si.minFilter = c.filter;
        si.mipmapMode = c.mip;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.mipLodBias = c.bias;
        si.minLod = c.min_lod;
        si.maxLod = c.max_lod;
        if (vkCreateSampler(ctx.device, &si, nullptr, &sampler) !=
            VK_SUCCESS) {
            ok = false;
            destroy_buffer(ctx, vb, vb_mem);
            break;
        }
        VkImageView case_view = tex.view;
        if (c.view_min_lod > 0.0f) {
            VkImageViewMinLodCreateInfoEXT ml{};
            ml.sType =
                VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
            ml.minLod = c.view_min_lod;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &ml;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
            if (vkCreateImageView(ctx.device, &vi, nullptr, &case_view) !=
                VK_SUCCESS) {
                ok = false;
                case_view = VK_NULL_HANDLE;
            }
        }
        Image draw_tex = tex;
        draw_tex.view = case_view;
        std::vector<uint8_t> got;
        if (!case_view ||
            !draw_textured(ctx, &pipe, rp, fb, target, draw_tex, sampler, vb,
                           rb, rb_mem, &got, nullptr, kLodSize)) {
            ok = false;
        }
        if (case_view && case_view != tex.view)
            vkDestroyImageView(ctx.device, case_view, nullptr);
        std::array<uint8_t, 4> want{};
        const auto& ca = colors[static_cast<size_t>(c.level_a)];
        const auto& cb = colors[static_cast<size_t>(c.level_b)];
        const uint32_t f = static_cast<uint32_t>(c.weight * 65536.0f + 0.5f);
        for (int k = 0; k < 4; ++k)
            want[static_cast<size_t>(k)] = static_cast<uint8_t>(
                (ca[static_cast<size_t>(k)] * (65536 - f) +
                 cb[static_cast<size_t>(k)] * f + 32768) >> 16);
        uint32_t mismatches = 0;
        for (size_t i = 0; ok && i + 3 < got.size(); i += 4) {
            if (got[i] != want[0] || got[i + 1] != want[1] ||
                got[i + 2] != want[2] || got[i + 3] != want[3])
                ++mismatches;
        }
        EXPECT(ok && mismatches == 0, c.name);
        if (ok && mismatches == 0)
            std::printf("ok   implicit LOD %s: %u/%u pixels -> %u,%u,%u\n",
                        c.name, kLodSize * kLodSize, kLodSize * kLodSize,
                        want[0], want[1], want[2]);
        else
            ok = false;
        all.insert(all.end(), got.begin(), got.end());
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_buffer(ctx, vb, vb_mem);
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(all.data()),
                  static_cast<std::streamsize>(all.size()));
        ok = static_cast<bool>(out);
    }

    // G6.5i: implicit texture LOD consumes the same derivative area and is
    // supported at 4x/8x MSAA (line 2 of the 192-byte rasterizer record);
    // vkQueueSubmit must succeed and sample the derivative-selected mip.
    {
        VkRenderPass msaa_rp = VK_NULL_HANDLE;
        Image msaa_target{};
        VkFramebuffer msaa_fb = VK_NULL_HANDLE;
        Pipeline msaa_pipe;
        bool msaa_ok = create_render_pass(ctx, &msaa_rp, 4) &&
                       create_image_format(ctx, &msaa_target, kLodSize,
                                           kLodSize,
                                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                           VK_FORMAT_R8G8B8A8_UNORM, 1, 4) &&
                       create_framebuffer(ctx, msaa_rp, msaa_target,
                                          &msaa_fb, kLodSize) &&
                       create_texture_pipeline(ctx, msaa_rp, "texture_sample",
                                               &msaa_pipe, kLodSize, 4);
        if (msaa_ok) {
            VkSampler msaa_sampler = VK_NULL_HANDLE;
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_LINEAR;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.maxLod = 3.0f;
            msaa_ok = vkCreateSampler(ctx.device, &si, nullptr,
                                      &msaa_sampler) == VK_SUCCESS;
            VkDeviceMemory msaa_vb_mem = VK_NULL_HANDLE;
            VkBuffer msaa_vb =
                make_buffer(ctx, sizeof(Vertex) * 6,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &msaa_vb_mem);
            if (msaa_ok && msaa_vb) {
                Vertex verts[6];
                for (int i = 0; i < 6; ++i) {
                    std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
                    verts[i].uv[0] *= 2.0f;
                    verts[i].uv[1] *= 2.0f;
                }
                void* mapped = nullptr;
                vkMapMemory(ctx.device, msaa_vb_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped);
                std::memcpy(mapped, verts, sizeof verts);
                vkUnmapMemory(ctx.device, msaa_vb_mem);
                VkResult r = VK_SUCCESS;
                VkDescriptorImageInfo ii{};
                ii.imageView = tex.view;
                ii.sampler = msaa_sampler;
                ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = msaa_pipe.set;
                w.dstBinding = 0;
                w.descriptorCount = 1;
                w.descriptorType =
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &ii;
                vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkBeginCommandBuffer(ctx.cb, &bi);
                VkClearValue clear{};
                clear.color.float32[3] = 1.0f;
                VkRenderPassBeginInfo rbi{};
                rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rbi.renderPass = msaa_rp;
                rbi.framebuffer = msaa_fb;
                rbi.renderArea = {{0, 0}, {kLodSize, kLodSize}};
                rbi.clearValueCount = 1;
                rbi.pClearValues = &clear;
                vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  msaa_pipe.pipeline);
                vkCmdBindDescriptorSets(ctx.cb,
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        msaa_pipe.layout, 0, 1,
                                        &msaa_pipe.set, 0, nullptr);
                VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(ctx.cb, 0, 1, &msaa_vb, &offset);
                vkCmdDraw(ctx.cb, 6, 1, 0, 0);
                vkCmdEndRenderPass(ctx.cb);
                vkEndCommandBuffer(ctx.cb);
                VkSubmitInfo si2{};
                si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si2.commandBufferCount = 1;
                si2.pCommandBuffers = &ctx.cb;
                r = vkQueueSubmit(ctx.queue, 1, &si2, VK_NULL_HANDLE);
                EXPECT(r == VK_SUCCESS,
                       "implicit LOD with 4x MSAA succeeds at submit");
                if (r == VK_SUCCESS) {
                    vkQueueWaitIdle(ctx.queue);
                    std::printf("ok   implicit LOD + 4x MSAA accepted "
                                "with the derivative line\n");
                } else {
                    msaa_ok = false;
                }
            } else {
                msaa_ok = false;
            }
            if (msaa_vb) destroy_buffer(ctx, msaa_vb, msaa_vb_mem);
            if (msaa_sampler)
                vkDestroySampler(ctx.device, msaa_sampler, nullptr);
        } else {
            msaa_ok = false;
        }
        EXPECT(msaa_ok, "implicit-LOD MSAA 4x harness");
        destroy_pipeline(ctx, &msaa_pipe);
        if (msaa_fb) vkDestroyFramebuffer(ctx.device, msaa_fb, nullptr);
        destroy_image(ctx, &msaa_target);
        if (msaa_rp) vkDestroyRenderPass(ctx.device, msaa_rp, nullptr);
    }

    destroy_pipeline(ctx, &pipe);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);

    // OpImageQueryLod executes through the same derivative staging record and
    // bounded shader lowering on RefBackend.  The RTL SimBackend keeps the
    // historical texture_lod row wall time; its queryLod coverage runs through
    // the AURORA_VK_QUERYLOD_ONLY mode below.
    const char* backend_env = std::getenv("AURORA_VK_BACKEND");
    if (backend_env && std::string(backend_env) == "sim") {
        std::printf("skip: OpImageQueryLod in combined RTL lod row (use "
                    "AURORA_VK_QUERYLOD_ONLY)\n");
    } else {
        const bool query_lod_ok = test_query_lod(ctx);
        EXPECT(query_lod_ok, "bounded OpImageQueryLod shapes and LOD math");
        ok = ok && query_lod_ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// G6.6i: bounded major-axis anisotropy pixel test.  Runs on RefBackend and the
// RTL SimBackend.  A stretched full-screen quad drives the fragment UV
// derivatives so the derivative ratio selects the major axis (U or V) and the
// 1/2/4 tap tier; the 8x8 pattern varies by column and row so U-major and
// V-major selection produce visibly different images.  Exact fixed-point
// reference matches both backends; case images go to AURORA_VK_ANISO_OUT for
// byte-exact RefBackend-vs-RTL comparison.  Negative sampler checks reject
// maxAnisotropy above 8 and verify compare+anisotropy is accepted (G6.6p).
// ---------------------------------------------------------------------------
bool test_aniso(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kS = 16;
    struct Case {
        const char* name;
        float span_u;
        float span_v;
        VkFilter filter;
        float max_aniso;
    };
    const Case cases[] = {
        {"aniso 8x nearest U-major", 8.0f, 1.0f, VK_FILTER_NEAREST, 8.0f},
        {"aniso 8x nearest V-major", 1.0f, 8.0f, VK_FILTER_NEAREST, 8.0f},
        {"aniso 8x linear U-major", 8.0f, 1.0f, VK_FILTER_LINEAR, 8.0f},
        {"aniso 8x linear V-major", 1.0f, 8.0f, VK_FILTER_LINEAR, 8.0f},
        {"aniso 4x ratio3 U -> 2 taps", 3.0f, 1.0f,
         VK_FILTER_LINEAR, 4.0f},
        {"aniso 4x ratio3 V -> 2 taps", 1.0f, 3.0f,
         VK_FILTER_LINEAR, 4.0f},
        {"aniso 8x cap U -> 2 taps", 8.0f, 4.0f, VK_FILTER_LINEAR, 8.0f},
        {"aniso 1x isotropic -> 1 tap", 0.125f, 0.125f,
         VK_FILTER_LINEAR, 1.0f},
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!create_render_pass(ctx, &rp)) return false;
    Image tex{}, target{};
    bool ok = true;
    ok = ok && create_image_format(ctx, &tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ok = ok && create_image_format(ctx, &target, kS, kS,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kS);
    ok = ok && upload_texture(ctx, tex);
    Pipeline pipe;
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample", &pipe, kS);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, kS * kS * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    ok = ok && rb;
    if (!ok) {
        destroy_pipeline(ctx, &pipe);
        if (rb) destroy_buffer(ctx, rb, rb_mem);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        destroy_image(ctx, &tex);
        destroy_image(ctx, &target);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        return false;
    }

    std::vector<uint8_t> all;
    std::vector<uint8_t> u_linear, v_linear, u_nearest, v_nearest;
    for (const Case& c : cases) {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
            verts[i].uv[0] *= c.span_u;
            verts[i].uv[1] *= c.span_v;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof verts,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
        if (!vb) { ok = false; break; }
        void* vb_map = nullptr;
        vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vb_map);
        std::memcpy(vb_map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
        VkSampler sampler = VK_NULL_HANDLE;
        const bool aniso_en = c.max_aniso > 1.0f;
        if (!create_sampler(ctx, c.filter,
                            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &sampler,
                            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                            VK_COMPARE_OP_NEVER, aniso_en, c.max_aniso)) {
            ok = false;
            destroy_buffer(ctx, vb, vb_mem);
            break;
        }
        std::vector<uint8_t> got;
        VkResult submit = VK_SUCCESS;
        bool g = draw_textured(ctx, &pipe, rp, fb, target, tex, sampler, vb,
                               rb, rb_mem, &got, &submit, kS) &&
                 submit == VK_SUCCESS;
        const uint32_t aniso = aniso_en
                                   ? (c.max_aniso >= 8.0f ? 8u
                                      : c.max_aniso >= 4.0f ? 4u
                                      : c.max_aniso >= 2.0f ? 2u : 1u)
                                   : 1u;
        const std::vector<uint8_t> want =
            cpu_aniso_reference(aniso, c.filter == VK_FILTER_LINEAR, kS,
                                c.span_u, c.span_v);
        uint32_t mm = 0;
        g = g && compare_images(got, want, 0, c.name, &mm) && mm == 0;
        EXPECT(g, c.name);
        if (g)
            std::printf("ok   %s: %u/%u pixels exact\n", c.name,
                        kS * kS, kS * kS);
        ok = ok && g;
        all.insert(all.end(), got.begin(), got.end());
        if (std::string(c.name).find("nearest U-major") != std::string::npos)
            u_nearest = got;
        if (std::string(c.name).find("nearest V-major") != std::string::npos)
            v_nearest = got;
        if (std::string(c.name).find("linear U-major") != std::string::npos)
            u_linear = got;
        if (std::string(c.name).find("linear V-major") != std::string::npos)
            v_linear = got;
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_buffer(ctx, vb, vb_mem);
    }
    if (!u_nearest.empty() && !v_nearest.empty())
        EXPECT(image_difference(u_nearest, v_nearest) > 32,
               "major-axis U vs V selection changes nearest results");
    if (!u_linear.empty() && !v_linear.empty())
        EXPECT(image_difference(u_linear, v_linear) > 32,
               "major-axis U vs V selection changes linear results");

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(all.data()),
                  static_cast<std::streamsize>(all.size()));
        ok = static_cast<bool>(out);
    }

    // Limits and loud rejection of unsupported anisotropy ratios/combinations.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxSamplerAnisotropy == 8.0f,
           "maxSamplerAnisotropy reports 8x");
    {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VkSampler bad = VK_NULL_HANDLE;
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = 9.0f;
        VkResult r_bad = vkCreateSampler(ctx.device, &si, nullptr, &bad);
        EXPECT(r_bad == VK_ERROR_FEATURE_NOT_PRESENT,
               "maxAnisotropy above 8 rejected loudly");
        if (r_bad == VK_ERROR_FEATURE_NOT_PRESENT)
            std::printf("ok   maxAnisotropy above 8 rejected loudly\n");
        si.maxAnisotropy = 2.0f;
        si.compareEnable = VK_TRUE;
        si.compareOp = VK_COMPARE_OP_LESS;
        VkSampler both = VK_NULL_HANDLE;
        r_bad = vkCreateSampler(ctx.device, &si, nullptr, &both);
        EXPECT(r_bad == VK_SUCCESS,
               "compare + anisotropy accepted for shadow-compare sampling");
        if (r_bad == VK_SUCCESS) {
            std::printf("ok   compare + anisotropy accepted\n");
            vkDestroySampler(ctx.device, both, nullptr);
        }
    }
    if (all.size() != static_cast<size_t>(sizeof(cases) / sizeof(cases[0])) *
                          kS * kS * 4)
        ok = false;
    destroy_pipeline(ctx, &pipe);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

// ---------------------------------------------------------------------------
// G6.6h: bounded ASTC LDR Vulkan coverage.  Runs on RefBackend and on the RTL
// SimBackend in AURORA_VK_ASTC_ONLY mode.  The 16x16 target keeps the RTL row
// bounded: sampled ASTC 4x4 nearest/linear, explicit mip selection, full-level
// transfer/readback, 6x6/8x8 format/transfer acceptance, accurate format
// properties and a loud negative matrix.  The concatenated 16x16 images are
// written to AURORA_VK_ASTC_OUT for the RefBackend-vs-RTL byte comparison.
// ---------------------------------------------------------------------------
bool test_astc(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kA = 16;
    bool ok = true;
    VkFormatProperties fp{};
    for (VkFormat fmt : {VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                         VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
                         VK_FORMAT_ASTC_5x4_UNORM_BLOCK,
                         VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
                         VK_FORMAT_ASTC_5x5_UNORM_BLOCK,
                         VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
                         VK_FORMAT_ASTC_6x5_UNORM_BLOCK,
                         VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
                         VK_FORMAT_ASTC_6x6_UNORM_BLOCK,
                         VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
                         VK_FORMAT_ASTC_8x5_UNORM_BLOCK,
                         VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
                         VK_FORMAT_ASTC_8x6_UNORM_BLOCK,
                         VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
                         VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
                         VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
                         VK_FORMAT_ASTC_10x5_UNORM_BLOCK,
                         VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
                         VK_FORMAT_ASTC_10x6_UNORM_BLOCK,
                         VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
                         VK_FORMAT_ASTC_10x8_UNORM_BLOCK,
                         VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
                         VK_FORMAT_ASTC_10x10_UNORM_BLOCK,
                         VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
                         VK_FORMAT_ASTC_12x10_UNORM_BLOCK,
                         VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
                         VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
                         VK_FORMAT_ASTC_12x12_SRGB_BLOCK}) {
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        const VkFormatFeatureFlags f = fp.linearTilingFeatures;
        EXPECT((f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                   (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) !=
                       0 &&
                   (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0 &&
                   (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0,
               "ASTC format advertises sampled/linear/transfer");
        EXPECT((f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) == 0 &&
                   (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0,
               "ASTC format does not advertise attachment/storage");
    }
    // Truly unsupported compressed/float format tokens remain loud rejects;
    // the 14 ASTC HDR SFLOAT tokens are covered by test_astc_hdr.
    for (VkFormat bad_fmt : {VK_FORMAT_BC6H_UFLOAT_BLOCK,
                             VK_FORMAT_BC6H_SFLOAT_BLOCK,
                             VK_FORMAT_BC7_UNORM_BLOCK,
                             VK_FORMAT_BC7_SRGB_BLOCK,
                             VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK}) {
        VkFormatProperties bfp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, bad_fmt, &bfp);
        EXPECT(bfp.linearTilingFeatures == 0,
               "unsupported format has no format features");
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = bad_fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "unsupported format rejected by vkCreateImage");
    }
    // Attachment/storage usage for the supported ASTC 4x4 format is rejected.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "ASTC 4x4 colour attachment rejected");
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "ASTC 4x4 storage image rejected");
    }
    // Full-level block copy/readback rules across old and new footprints.
    struct CopyCase {
        VkFormat fmt;
        uint32_t w, h;
        const char* block;
    } copy_cases[] = {
        {VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 4, 4, "cem8_mixed_4x4"},
        {VK_FORMAT_ASTC_6x6_UNORM_BLOCK, 6, 6, "cem8_6x6"},
        {VK_FORMAT_ASTC_8x8_UNORM_BLOCK, 8, 8, "cem8_8x8_grid4"},
        {VK_FORMAT_ASTC_5x4_UNORM_BLOCK, 5, 4, "cem8_mixed_4x4"},
        {VK_FORMAT_ASTC_10x8_UNORM_BLOCK, 10, 8, "cem8_mixed_4x4"},
        {VK_FORMAT_ASTC_12x12_SRGB_BLOCK, 12, 12, "cem8_8x8_grid4"},
    };
    for (const CopyCase& cc : copy_cases) {
        VkFormat fmt = cc.fmt;
        const AstcTestBlock* tb = find_astc_block(cc.block);
        std::vector<uint8_t> blk =
            tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
        Image im{};
        VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ok = create_image_format(ctx, &im, cc.w, cc.h, usage, fmt) && ok;
        ok = ok && upload_compressed(ctx, im, blk, cc.w, cc.h);
        VkDeviceMemory rmem = VK_NULL_HANDLE;
        VkBuffer rb = make_buffer(ctx, blk.size(),
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rmem);
        ok = ok && rb;
        if (rb) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            ok = ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bar.image = im.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(ctx.cb,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {cc.w, cc.h, 1};
            vkCmdCopyImageToBuffer(
                ctx.cb, im.image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &reg);
            ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            ok = ok && vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS;
            ok = ok && vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            void* mapped = nullptr;
            ok = ok &&
                 vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0,
                             &mapped) == VK_SUCCESS;
            if (mapped) {
                bool same = std::memcmp(mapped, blk.data(), blk.size()) == 0;
                EXPECT(same, "ASTC full-level copy readback matches blocks");
                if (!same) ok = false;
                vkUnmapMemory(ctx.device, rmem);
            }
            destroy_buffer(ctx, rb, rmem);
        }
        destroy_image(ctx, &im);
    }
    std::printf("ok   ASTC transfer readback: legacy + new footprint full-level copies\n");

    // G6.6r.2 bounded ASTC partial compressed-copy matrix (2D/array block-
    // aligned subregions, padded buffer row/height, edge partial blocks and
    // image-to-image partial copies).
    {
        const AstcTestBlock* ztb = find_astc_block("cem8_zero_4x4");
        const AstcTestBlock* mtb = find_astc_block("cem8_mixed_4x4");
        const AstcTestBlock* ttb = find_astc_block("two_part_sel0_4x4");
        const AstcTestBlock* dtb = find_astc_block("cem12_dualplane_4x4");
        std::vector<uint8_t> zero_blk =
            ztb ? astc_hex(ztb->hex) : std::vector<uint8_t>(16, 0);
        std::vector<uint8_t> mixed_blk =
            mtb ? astc_hex(mtb->hex) : std::vector<uint8_t>(16, 0);
        std::vector<uint8_t> two_blk =
            ttb ? astc_hex(ttb->hex) : std::vector<uint8_t>(16, 0);
        std::vector<uint8_t> dual_blk =
            dtb ? astc_hex(dtb->hex) : std::vector<uint8_t>(16, 0);
        auto cat_blocks = [](const std::vector<uint8_t>& a,
                             const std::vector<uint8_t>& b) {
            std::vector<uint8_t> out = a;
            out.insert(out.end(), b.begin(), b.end());
            return out;
        };
        Image pim{};
        bool pok = create_image_format(
            ctx, &pim, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        std::vector<uint8_t> init_blocks = zero_blk;
        init_blocks = cat_blocks(init_blocks, zero_blk);
        init_blocks = cat_blocks(init_blocks, zero_blk);
        init_blocks = cat_blocks(init_blocks, zero_blk);
        pok = pok && upload_compressed(ctx, pim, init_blocks, 8, 8);
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkBuffer sbuf = make_buffer(ctx, 32, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    &smem);
        std::vector<uint8_t> staging(32, 0);
        std::memcpy(staging.data() + 16, mixed_blk.data(), 16);
        if (sbuf) astc_fill_buffer(ctx, smem, staging.data(), staging.size());
        VkDeviceMemory rmem = VK_NULL_HANDLE, pmem = VK_NULL_HANDLE;
        VkBuffer rbuf = make_buffer(ctx, 96, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &rmem);
        VkBuffer pbuf = make_buffer(ctx, 48, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &pmem);
        if (rbuf) astc_fill_buffer(ctx, rmem, nullptr, 96);
        if (pbuf) astc_fill_buffer(ctx, pmem, nullptr, 48);
        pok = pok && sbuf && rbuf && pbuf;
        if (pok) {
            pok = astc_begin_cb(ctx);
            astc_barrier(ctx, pim.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy up{};
            up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            up.imageOffset = {4, 0, 0};
            up.imageExtent = {4, 4, 1};
            up.bufferOffset = 16;
            vkCmdCopyBufferToImage(ctx.cb, sbuf, pim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &up);
            astc_barrier(ctx, pim.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy full{};
            full.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            full.imageExtent = {8, 8, 1};
            full.bufferRowLength = 12;
            full.bufferImageHeight = 8;
            vkCmdCopyImageToBuffer(
                ctx.cb, pim.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rbuf, 1, &full);
            VkBufferImageCopy part{};
            part.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            part.imageOffset = {4, 0, 0};
            part.imageExtent = {4, 4, 1};
            part.bufferOffset = 16;
            vkCmdCopyImageToBuffer(
                ctx.cb, pim.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                pbuf, 1, &part);
            pok = pok && astc_submit_cb(ctx);
        }
        bool pad_ok = false, partial_ok = false;
        if (pok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS && mapped) {
                const uint8_t* p = static_cast<const uint8_t*>(mapped);
                bool b0 = std::memcmp(p, zero_blk.data(), 16) == 0;
                bool b1 = std::memcmp(p + 16, mixed_blk.data(), 16) == 0;
                bool b2 = std::memcmp(p + 48, zero_blk.data(), 16) == 0;
                bool b3 = std::memcmp(p + 64, zero_blk.data(), 16) == 0;
                bool pad0 = true, pad1 = true;
                for (size_t i = 32; i < 48; ++i)
                    if (p[i] != 0xA5) pad0 = false;
                for (size_t i = 80; i < 96; ++i)
                    if (p[i] != 0xA5) pad1 = false;
                pad_ok = b0 && b1 && b2 && b3 && pad0 && pad1;
                vkUnmapMemory(ctx.device, rmem);
            }
            void* mapped2 = nullptr;
            if (vkMapMemory(ctx.device, pmem, 0, VK_WHOLE_SIZE, 0,
                            &mapped2) == VK_SUCCESS && mapped2) {
                const uint8_t* p = static_cast<const uint8_t*>(mapped2);
                bool pre = true;
                for (size_t i = 0; i < 16; ++i)
                    if (p[i] != 0xA5) pre = false;
                partial_ok =
                    pre && std::memcmp(p + 16, mixed_blk.data(), 16) == 0;
                vkUnmapMemory(ctx.device, pmem);
            }
        }
        EXPECT(pad_ok, "ASTC partial upload + padded row/height readback exact");
        EXPECT(partial_ok, "ASTC partial image-to-buffer subregion exact");
        if (pad_ok && partial_ok)
            std::printf("ok   ASTC partial copy: block upload + padded/partial "
                        "readbacks exact\n");
        ok = ok && pad_ok && partial_ok;
        if (sbuf) destroy_buffer(ctx, sbuf, smem);
        if (rbuf) destroy_buffer(ctx, rbuf, rmem);
        if (pbuf) destroy_buffer(ctx, pbuf, pmem);
        destroy_image(ctx, &pim);
    }
    // Edge partial block (6x5 image, 2x2 blocks): offset (4,0), extent (2,4)
    // copies the padded right-edge block row exactly.
    {
        const AstcTestBlock* ztb = find_astc_block("cem8_zero_4x4");
        const AstcTestBlock* mtb = find_astc_block("cem8_mixed_4x4");
        std::vector<uint8_t> zero_blk =
            ztb ? astc_hex(ztb->hex) : std::vector<uint8_t>(16, 0);
        std::vector<uint8_t> mixed_blk =
            mtb ? astc_hex(mtb->hex) : std::vector<uint8_t>(16, 0);
        Image eim{};
        bool eok = create_image_format(
            ctx, &eim, 6, 5,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        std::vector<uint8_t> init = zero_blk;
        init.insert(init.end(), zero_blk.begin(), zero_blk.end());
        init.insert(init.end(), zero_blk.begin(), zero_blk.end());
        init.insert(init.end(), zero_blk.begin(), zero_blk.end());
        eok = eok && upload_compressed(ctx, eim, init, 6, 5);
        VkDeviceMemory smem = VK_NULL_HANDLE, rmem = VK_NULL_HANDLE;
        VkBuffer sbuf = make_buffer(ctx, 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    &smem);
        VkBuffer rbuf = make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &rmem);
        if (sbuf) astc_fill_buffer(ctx, smem, mixed_blk.data(), 16);
        if (rbuf) astc_fill_buffer(ctx, rmem, nullptr, 64);
        eok = eok && sbuf && rbuf;
        if (eok) {
            eok = astc_begin_cb(ctx);
            astc_barrier(ctx, eim.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy up{};
            up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            up.imageOffset = {4, 0, 0};
            up.imageExtent = {2, 4, 1};  // partial edge block at x=4..6
            vkCmdCopyBufferToImage(ctx.cb, sbuf, eim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &up);
            astc_barrier(ctx, eim.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy down{};
            down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down.imageExtent = {6, 5, 1};
            vkCmdCopyImageToBuffer(
                ctx.cb, eim.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rbuf, 1, &down);
            eok = eok && astc_submit_cb(ctx);
        }
        bool edge_ok = false;
        if (eok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS && mapped) {
                const uint8_t* p = static_cast<const uint8_t*>(mapped);
                edge_ok =
                    std::memcmp(p, zero_blk.data(), 16) == 0 &&
                    std::memcmp(p + 16, mixed_blk.data(), 16) == 0 &&
                    std::memcmp(p + 32, zero_blk.data(), 16) == 0 &&
                    std::memcmp(p + 48, zero_blk.data(), 16) == 0;
                vkUnmapMemory(ctx.device, rmem);
            }
        }
        EXPECT(edge_ok, "ASTC partial edge-block copy (extent 2x4 at x=4) exact");
        if (edge_ok)
            std::printf("ok   ASTC partial copy: edge block extent 2x4 exact\n");
        ok = ok && edge_ok;
        if (sbuf) destroy_buffer(ctx, sbuf, smem);
        if (rbuf) destroy_buffer(ctx, rbuf, rmem);
        destroy_image(ctx, &eim);
    }
    // Image-to-image partial ASTC copy: block at (4,0) -> destination (0,4),
    // other blocks untouched.
    {
        const AstcTestBlock* ztb = find_astc_block("cem8_zero_4x4");
        const AstcTestBlock* mtb = find_astc_block("cem8_mixed_4x4");
        std::vector<uint8_t> zero_blk =
            ztb ? astc_hex(ztb->hex) : std::vector<uint8_t>(16, 0);
        std::vector<uint8_t> mixed_blk =
            mtb ? astc_hex(mtb->hex) : std::vector<uint8_t>(16, 0);
        Image sim{}, dim{};
        bool iok = create_image_format(
            ctx, &sim, 8, 8,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        iok = iok && create_image_format(
                        ctx, &dim, 8, 8,
                        VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        std::vector<uint8_t> sblocks = zero_blk;
        sblocks.insert(sblocks.end(), mixed_blk.begin(), mixed_blk.end());
        sblocks.insert(sblocks.end(), zero_blk.begin(), zero_blk.end());
        sblocks.insert(sblocks.end(), zero_blk.begin(), zero_blk.end());
        std::vector<uint8_t> dblocks = zero_blk;
        dblocks.insert(dblocks.end(), zero_blk.begin(), zero_blk.end());
        dblocks.insert(dblocks.end(), zero_blk.begin(), zero_blk.end());
        dblocks.insert(dblocks.end(), zero_blk.begin(), zero_blk.end());
        iok = iok && upload_compressed(ctx, sim, sblocks, 8, 8);
        iok = iok && upload_compressed(ctx, dim, dblocks, 8, 8);
        VkDeviceMemory rmem = VK_NULL_HANDLE;
        VkBuffer rbuf = make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &rmem);
        iok = iok && rbuf;
        if (iok) {
            iok = astc_begin_cb(ctx);
            astc_barrier(ctx, sim.image,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            astc_barrier(ctx, dim.image,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.srcOffset = {4, 0, 0};
            ic.dstOffset = {0, 4, 0};
            ic.extent = {4, 4, 1};
            vkCmdCopyImage(ctx.cb, sim.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dim.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
            astc_barrier(ctx, dim.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy down{};
            down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(
                ctx.cb, dim.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                rbuf, 1, &down);
            iok = iok && astc_submit_cb(ctx);
        }
        bool iimage_ok = false;
        if (iok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, rmem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS && mapped) {
                const uint8_t* p = static_cast<const uint8_t*>(mapped);
                iimage_ok =
                    std::memcmp(p, zero_blk.data(), 16) == 0 &&
                    std::memcmp(p + 16, zero_blk.data(), 16) == 0 &&
                    std::memcmp(p + 32, mixed_blk.data(), 16) == 0 &&
                    std::memcmp(p + 48, zero_blk.data(), 16) == 0;
                vkUnmapMemory(ctx.device, rmem);
            }
        }
        EXPECT(iimage_ok, "ASTC partial image-to-image block copy exact");
        if (iimage_ok)
            std::printf("ok   ASTC partial copy: image-to-image (4,0)->(0,4) "
                        "exact\n");
        ok = ok && iimage_ok;
        if (rbuf) destroy_buffer(ctx, rbuf, rmem);
        destroy_image(ctx, &sim);
        destroy_image(ctx, &dim);
    }
    // Negative copy matrix: invalid alignment/extent/stride/offset ASTC
    // copies are rejected at record time and leave the destination untouched.
    {
        std::vector<uint8_t> srcblocks;
        for (const char* bn : {"cem8_mixed_4x4", "cem8_zero_4x4",
                               "cem12_dualplane_4x4", "two_part_sel0_4x4"}) {
            const AstcTestBlock* tb = find_astc_block(bn);
            std::vector<uint8_t> blk =
                tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
            srcblocks.insert(srcblocks.end(), blk.begin(), blk.end());
        }
        Image cim{};
        bool cok = create_image_format(ctx, &cim, 8, 8,
                                       VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                       VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        cok = cok && upload_compressed(ctx, cim, srcblocks, 8, 8);
        VkDeviceMemory dmem = VK_NULL_HANDLE;
        VkBuffer dbuf = make_buffer(ctx, 128,
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dmem);
        cok = cok && dbuf;
        if (dbuf) astc_fill_buffer(ctx, dmem, nullptr, 128);
        if (cok) {
            cok = astc_begin_cb(ctx);
            astc_barrier(ctx, cim.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_SHADER_READ_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy bad{};
            bad.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bad.imageOffset = {2, 0, 0};  // non-block-aligned offset
            bad.imageExtent = {4, 8, 1};
            vkCmdCopyImageToBuffer(ctx.cb, cim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dbuf,
                                   1, &bad);
            VkBufferImageCopy bad2{};
            bad2.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bad2.imageExtent = {6, 8, 1};  // non-multiple extent, not edge
            vkCmdCopyImageToBuffer(ctx.cb, cim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dbuf,
                                   1, &bad2);
            VkBufferImageCopy bad3{};
            bad3.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bad3.imageExtent = {8, 8, 1};
            bad3.bufferOffset = 8;  // not a 16-byte block multiple
            vkCmdCopyImageToBuffer(ctx.cb, cim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dbuf,
                                   1, &bad3);
            VkBufferImageCopy bad4{};
            bad4.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bad4.imageExtent = {8, 8, 1};
            bad4.bufferRowLength = 6;  // not a multiple of block width 4
            vkCmdCopyImageToBuffer(ctx.cb, cim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dbuf,
                                   1, &bad4);
            VkBufferImageCopy bad5{};
            bad5.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bad5.imageExtent = {8, 8, 1};
            bad5.bufferImageHeight = 6;  // not a multiple of block height 4
            vkCmdCopyImageToBuffer(ctx.cb, cim.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dbuf,
                                   1, &bad5);
            cok = cok && astc_submit_cb(ctx);
            void* mapped = nullptr;
            bool untouched = false;
            if (vkMapMemory(ctx.device, dmem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS && mapped) {
                untouched = true;
                const uint8_t* p = static_cast<const uint8_t*>(mapped);
                for (size_t i = 0; i < 128; ++i)
                    if (p[i] != 0xA5) untouched = false;
                vkUnmapMemory(ctx.device, dmem);
            }
            EXPECT(cok && untouched,
                   "ASTC partial copy negative matrix rejected loudly");
            if (cok && untouched)
                std::printf("ok   ASTC negative copy matrix: alignment/extent/"
                            "stride/offset copies dropped\n");
            ok = ok && cok && untouched;
        }
        if (dbuf) destroy_buffer(ctx, dbuf, dmem);
        destroy_image(ctx, &cim);
    }

    // Build an 8x8 4x4-block ASTC image from directed blocks (G6.6r.3:
    // includes a four-partition class/M block so the RTL draw path samples
    // all four partitions; dual-plane remains covered by copy/model tests).
    std::vector<uint8_t> blocks;
    for (const char* bn : {"cem8_mixed_4x4", "cem8_zero_4x4",
                           "four_part_class_4x4", "two_part_sel0_4x4"}) {
        const AstcTestBlock* tb = find_astc_block(bn);
        std::vector<uint8_t> blk = tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
        blocks.insert(blocks.end(), blk.begin(), blk.end());
    }
    std::vector<uint8_t> texels = decode_astc_image(
        blocks, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 8, 8);

    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{}, tex{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    Pipeline pipe;
    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    VkSampler mip_sampler = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    ok = ok && create_image_format(ctx, &target, kA, kA,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kA);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample", &pipe, kA);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &nearest);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &linear);
    {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.minLod = 1.0f;
        si.maxLod = 1.0f;
        ok = ok && vkCreateSampler(ctx.device, &si, nullptr, &mip_sampler) ==
                       VK_SUCCESS;
    }
    rb_mem = VK_NULL_HANDLE;
    rb = make_buffer(ctx, kA * kA * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &rb_mem);
    ok = ok && rb;
    {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) std::memcpy(&verts[i], &kQuad[i],
                                                sizeof(Vertex));
        vb_mem = VK_NULL_HANDLE;
        vb = make_buffer(ctx, sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         &vb_mem);
        ok = ok && vb;
        if (vb) {
            void* mapped = nullptr;
            vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
            std::memcpy(mapped, verts, sizeof verts);
            vkUnmapMemory(ctx.device, vb_mem);
        }
    }
    // 8x8 single-mip ASTC 4x4 image.
    ok = ok && create_image_format(ctx, &tex, 8, 8,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
    ok = ok && upload_compressed(ctx, tex, blocks, 8, 8);
    std::vector<uint8_t> all;
    auto draw_case = [&](const char* name, VkSampler smp, const Image& img,
                         bool linear_filter, const std::vector<uint8_t>* want,
                         int tolerance) {
        std::vector<uint8_t> got;
        VkResult submit = VK_SUCCESS;
        bool g = draw_textured(ctx, &pipe, rp, fb, target, img, smp, vb, rb,
                               rb_mem, &got, &submit, kA);
        g = g && submit == VK_SUCCESS;
        if (g && want) {
            uint32_t mm = 0;
            g = compare_images(got, *want, tolerance, name, &mm) && mm == 0;
        }
        EXPECT(g, name);
        if (g)
            std::printf("ok   %s: %u/%u pixels match\n", name, kA * kA,
                        kA * kA);
        ok = ok && g;
        all.insert(all.end(), got.begin(), got.end());
    };
    std::vector<uint8_t> want_near = cpu_astc_reference(texels, false, kA);
    draw_case("ASTC 4x4 nearest matches CPU decode", nearest, tex, false,
              &want_near, 0);
    std::vector<uint8_t> want_lin = cpu_astc_reference(texels, true, kA);
    draw_case("ASTC 4x4 bilinear matches CPU decode", linear, tex, true,
              &want_lin, 1);

    // VK_EXT_astc_decode_mode: explicit decode-mode image views on the LDR
    // container sample through the shared RefBackend/RTL TMU path.  Both
    // RGBA16F and R8G8B8A8 select the existing 8-bit-precision LDR decoder
    // (the bounded default path); the explicit views must produce the same
    // exact results as the CPU reference.
    {
        auto make_decode_view = [&](VkFormat decode_mode, VkFormat view_fmt,
                                    VkImage image, VkImageView* out)
            -> VkResult {
            *out = VK_NULL_HANDLE;
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            dm.decodeMode = decode_mode;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &dm;
            vi.image = image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = view_fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return vkCreateImageView(ctx.device, &vi, nullptr, out);
        };
        VkImageView dv_unorm8 = VK_NULL_HANDLE;
        VkResult r = make_decode_view(VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                                      tex.image, &dv_unorm8);
        EXPECT(r == VK_SUCCESS && dv_unorm8 != VK_NULL_HANDLE,
               "ASTC decode-mode R8G8B8A8_UNORM view created");
        if (dv_unorm8) {
            Image dtex = tex;
            dtex.view = dv_unorm8;
            draw_case("ASTC decodeMode R8G8B8A8 matches CPU decode", nearest,
                      dtex, false, &want_near, 0);
            vkDestroyImageView(ctx.device, dv_unorm8, nullptr);
        }
        VkImageView dv_f16 = VK_NULL_HANDLE;
        r = make_decode_view(VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_FORMAT_ASTC_4x4_UNORM_BLOCK, tex.image,
                             &dv_f16);
        EXPECT(r == VK_SUCCESS && dv_f16 != VK_NULL_HANDLE,
               "ASTC decode-mode RGBA16F view created");
        if (dv_f16) {
            Image dtex = tex;
            dtex.view = dv_f16;
            draw_case("ASTC decodeMode RGBA16F matches CPU decode", nearest,
                      dtex, false, &want_near, 0);
            vkDestroyImageView(ctx.device, dv_f16, nullptr);
        }
        // Loud negative view cases (VUIDs 02230/02231/02232/04084 plus
        // malformed pNext chains).
        VkImageViewASTCDecodeModeEXT dm{};
        dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
        auto try_dm = [&](VkImage image, VkFormat view_fmt, VkFormat decode,
                          const void* pnext = nullptr) -> VkResult {
            dm.decodeMode = decode;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = pnext ? pnext : &dm;
            vi.image = image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = view_fmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            VkResult vr = vkCreateImageView(ctx.device, &vi, nullptr, &v);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            return vr;
        };
        EXPECT(try_dm(tex.image, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                      VK_FORMAT_R8G8B8A8_SRGB) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "invalid ASTC decodeMode enum rejected (VUID 02230)");
        EXPECT(try_dm(tex.image, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                      VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "E5B9G9R9 decodeMode rejected with feature false (VUID 02231)");
        EXPECT(try_dm(target.image, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_FORMAT_R16G16B16A16_SFLOAT) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "decode-mode struct on non-ASTC view format rejected "
               "(VUID 04084)");
        VkImageViewASTCDecodeModeEXT dm_dup = dm;
        dm.pNext = &dm_dup;
        EXPECT(try_dm(tex.image, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                      VK_FORMAT_R16G16B16A16_SFLOAT, nullptr) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "duplicate ASTC decode-mode struct rejected");
        dm.pNext = nullptr;
    }

    // Non-multiple source size (`8x6`) also uploads as ceil(8/4)xceil(6/4)
    // blocks; 6x6 and 8x8 footprints accept a single-block transfer.
    Image mip_tex{};
    std::vector<uint8_t> mip_blocks = blocks;
    const AstcTestBlock* vtb = find_astc_block("void_4x4");
    std::vector<uint8_t> void_blk =
        vtb ? astc_hex(vtb->hex) : std::vector<uint8_t>(16, 0);
    mip_blocks.insert(mip_blocks.end(), void_blk.begin(), void_blk.end());
    ok = ok && create_image_format(ctx, &mip_tex, 8, 8,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 2);
    if (ok && mip_tex.image) {
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkBuffer staging = make_buffer(ctx, mip_blocks.size(),
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                       &smem);
        ok = ok && staging;
        if (staging) {
            void* mapped = nullptr;
            vkMapMemory(ctx.device, smem, 0, VK_WHOLE_SIZE, 0, &mapped);
            std::memcpy(mapped, mip_blocks.data(), mip_blocks.size());
            vkUnmapMemory(ctx.device, smem);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            ok = ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            VkBufferImageCopy r0{};
            r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r0.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, staging, mip_tex.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r0);
            VkBufferImageCopy r1{};
            r1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1};
            r1.imageExtent = {4, 4, 1};
            r1.bufferOffset = 64;
            vkCmdCopyBufferToImage(ctx.cb, staging, mip_tex.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r1);
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = mip_tex.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
            ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            ok = ok && vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS;
            ok = ok && vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            destroy_buffer(ctx, staging, smem);
        }
    }
    std::vector<uint8_t> want_mip(kA * kA * 4);
    aurora::tex::Rgba8 vc{};
    if (!aurora::tex::decode_astc(16, void_blk.data(), 0, 0, &vc)) ok = false;
    for (size_t i = 0; i < kA * kA; ++i) {
        want_mip[4 * i] = vc.r; want_mip[4 * i + 1] = vc.g;
        want_mip[4 * i + 2] = vc.b; want_mip[4 * i + 3] = vc.a;
    }
    draw_case("ASTC 4x4 mip level1 selection", mip_sampler, mip_tex, false,
              &want_mip, 0);

    // G6.6r: partial-footprint edges (6x5 image with a 2x2 grid of 4x4
    // blocks) and a new 5x4 footprint image.  Full-mip upload includes the
    // padded edge block rows/columns; CPU decode matches every edge texel.
    {
        std::vector<uint8_t> pblocks;
        for (const char* bn : {"cem8_mixed_4x4", "cem8_zero_4x4",
                               "cem12_dualplane_4x4", "two_part_sel0_4x4"}) {
            const AstcTestBlock* tb = find_astc_block(bn);
            std::vector<uint8_t> blk =
                tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
            pblocks.insert(pblocks.end(), blk.begin(), blk.end());
        }
        Image ptex{};
        bool pok = create_image_format(
            ctx, &ptex, 6, 5,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        pok = pok && upload_compressed(ctx, ptex, pblocks, 6, 5);
        ok = ok && pok;
        if (pok) {
            std::vector<uint8_t> ptexels = decode_astc_image(
                pblocks, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 6, 5);
            std::vector<uint8_t> wpn =
                cpu_astc_reference_dims(ptexels, 6, 5, false, kA);
            draw_case("ASTC partial 6x5 footprint nearest", nearest, ptex,
                      false, &wpn, 0);
            std::vector<uint8_t> wpl =
                cpu_astc_reference_dims(ptexels, 6, 5, true, kA);
            draw_case("ASTC partial 6x5 footprint linear", linear, ptex, true,
                      &wpl, 1);
        }
        destroy_image(ctx, &ptex);

        const AstcTestBlock* ftb = find_astc_block("fp_5x4_cem8");
        std::vector<uint8_t> fblk =
            ftb ? astc_hex(ftb->hex) : std::vector<uint8_t>(16, 0);
        Image ftex{};
        bool fok = create_image_format(
            ctx, &ftex, 5, 4,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_5x4_UNORM_BLOCK);
        fok = fok && upload_compressed(ctx, ftex, fblk, 5, 4);
        ok = ok && fok;
        if (fok) {
            std::vector<uint8_t> ftexels =
                decode_astc_image(fblk, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, 5, 4);
            std::vector<uint8_t> wfn =
                cpu_astc_reference_dims(ftexels, 5, 4, false, kA);
            draw_case("ASTC 5x4 footprint nearest", nearest, ftex, false,
                      &wfn, 0);
        }
        destroy_image(ctx, &ftex);
    }

    // G6.6r.2 shared model decoder: 3-partition, bounded non-standard
    // footprints and the opt-in bounded HDR profile (exact bytes).
    {
        auto blk_of = [&](const char* n) {
            const AstcTestBlock* tb = find_astc_block(n);
            return tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
        };
        bool mok = true;
        aurora::tex::Rgba8 c{};
        auto chk = [&](uint32_t fmt, const std::vector<uint8_t>& blk,
                       uint32_t x, uint32_t y, bool hdr, int r, int g, int b,
                       int a, const char* label) {
            aurora::tex::Rgba8 v{};
            const bool got_ok = aurora::tex::decode_astc(fmt, blk.data(), x, y,
                                                         &v, hdr);
            if (!got_ok || v.r != r || v.g != g || v.b != b || v.a != a) {
                EXPECT(false, label);
                mok = false;
            }
        };
        chk(16, blk_of("three_part_4x4"), 0, 0, false, 153, 0, 97, 255,
            "ASTC 3-partition model bytes");
        chk(16, blk_of("three_part_alt_4x4"), 0, 0, false, 51, 153, 51, 255,
            "ASTC 3-partition alternate model bytes");
        chk(44, blk_of("cem8_mixed_4x4"), 1, 1, false, 174, 96, 97, 255,
            "ASTC 6x4 non-standard footprint model bytes");
        chk(48, blk_of("cem8_mixed_4x4"), 5, 4, false, 155, 115, 110, 255,
            "ASTC 7x5 non-standard footprint model bytes");
        const std::vector<uint8_t> hdr7 = blk_of("hdr_cem7_4x4");
        if (aurora::tex::decode_astc(16, hdr7.data(), 0, 0, &c) ||
            aurora::tex::decode_astc(60, blk_of("cem8_mixed_4x4").data(), 0,
                                     0, &c)) {
            EXPECT(false, "ASTC HDR block rejects in LDR/default decoder");
            mok = false;
        }
        chk(16, hdr7, 0, 0, true, 255, 7, 0, 255, "ASTC HDR CEM7 model bytes");
        chk(16, blk_of("hdr_cem11_4x4"), 0, 0, true, 24, 17, 10, 255,
            "ASTC HDR CEM11 model bytes");
        chk(16, blk_of("hdr_cem14_4x4"), 0, 0, true, 227, 122, 156, 103,
            "ASTC HDR CEM14 model bytes");
        chk(16, blk_of("hdr_cem15_4x4"), 0, 0, true, 227, 122, 156, 255,
            "ASTC HDR CEM15 model bytes");
        chk(16, blk_of("hdr_cem15_alpha_4x4"), 0, 0, true, 227, 120, 156, 11,
            "ASTC HDR CEM15 alpha offset-binary model bytes");
        chk(16, blk_of("hdr_void_4x4"), 0, 0, true, 255, 128, 64, 0,
            "ASTC HDR void-extent model bytes");
        // G6.6r.3: generic four-partition decode (shared and class/M CEM).
        chk(16, blk_of("four_part_shared_4x4"), 0, 0, false, 20, 20, 20, 255,
            "ASTC 4-partition shared CEM model bytes");
        chk(16, blk_of("four_part_shared_4x4"), 0, 1, false, 201, 201, 201,
            255, "ASTC 4-partition shared CEM partition 2 bytes");
        chk(16, blk_of("four_part_shared_4x4"), 1, 1, false, 241, 241, 241,
            255, "ASTC 4-partition shared CEM partition 3 bytes");
        chk(16, blk_of("four_part_class_4x4"), 0, 1, false, 85, 85, 85, 170,
            "ASTC 4-partition class/M CEM model bytes");
        chk(16, blk_of("four_part_class_4x4"), 1, 1, false, 230, 230, 230,
            247, "ASTC 4-partition class/M CEM base+offset bytes");
        chk(16, blk_of("hdr_four_part_4x4"), 1, 1, true, 255, 255, 255, 255,
            "ASTC 4-partition HDR profile model bytes");
        chk(16, blk_of("hdr_four_part_4x4"), 2, 1, true, 46, 46, 46, 255,
            "ASTC 4-partition HDR profile luminance bytes");
        for (const char* bn : {"neg_four_part_dual", "neg_four_part_endpoints",
                               "neg_4part"}) {
            const std::vector<uint8_t> nb = blk_of(bn);
            if (aurora::tex::decode_astc(16, nb.data(), 0, 0, &c) ||
                aurora::tex::decode_astc(16, nb.data(), 0, 0, &c, true)) {
                EXPECT(false, "ASTC illegal four-partition block rejected");
                mok = false;
            }
        }
        // G6.6r.4 bounded 2D-slice ASTC volume decoder contract.
        {
            const std::vector<uint8_t> mix = blk_of("cem8_mixed_4x4");
            for (uint32_t fmt = 16; fmt <= 43; ++fmt) {
                aurora::tex::Rgba8 a{}, b{};
                const bool aok = aurora::tex::decode_astc(
                    fmt, mix.data(), 0, 0, &a);
                const bool bok = aurora::tex::decode_astc(
                    fmt, mix.data(), 0, 0, &b, false, true);
                if (!aok || !bok || a.r != b.r || a.g != b.g || a.b != b.b ||
                    a.a != b.a) {
                    EXPECT(false, "ASTC volume standard footprint parity");
                    mok = false;
                }
            }
            for (const char* bn : {"cem12_dualplane_4x4",
                                   "two_part_dualplane_4x4"}) {
                const std::vector<uint8_t> db = blk_of(bn);
                if (aurora::tex::decode_astc(16, db.data(), 0, 0, &c, false,
                                             true)) {
                    EXPECT(false, "ASTC volume dual-plane block rejected");
                    mok = false;
                }
            }
            for (uint32_t fmt : {44u, 48u, 58u, 59u, 60u, 63u}) {
                if (aurora::tex::decode_astc(fmt, mix.data(), 0, 0, &c, false,
                                             true)) {
                    EXPECT(false, "ASTC volume unsupported footprint rejected");
                    mok = false;
                }
            }
            const std::vector<uint8_t> hdrv = blk_of("hdr_cem7_4x4");
            if (aurora::tex::decode_astc(16, hdrv.data(), 0, 0, &c, false,
                                         true) ||
                aurora::tex::decode_astc(16, hdrv.data(), 0, 0, &c, true,
                                         true)) {
                EXPECT(false, "ASTC volume HDR block rejected");
                mok = false;
            }
        }
        // G6.6r.6 bounded ASTC HDR RGBA16F readback decode matrix.
        {
            auto chk16 = [&](uint32_t fmt, const std::vector<uint8_t>& blk,
                             uint32_t x, uint32_t y, uint16_t r,
                             uint16_t g, uint16_t b, uint16_t a,
                             const char* label) {
                aurora::tex::AstcF16 v{};
                if (!aurora::tex::decode_astc_hdr_f16(
                        fmt, blk.data(), x, y, &v) ||
                    v.r != r || v.g != g || v.b != b || v.a != a) {
                    EXPECT(false, label);
                    mok = false;
                }
            };
            chk16(64, blk_of("hdr_cem2_4x4"), 0, 0, 0x20f2, 0x20f2, 0x20f2,
                  0x3c00, "ASTC HDR RGBA16F CEM2 model half words");
            chk16(64, hdr7, 0, 0, 0x4db4, 0x2751, 0x0ff1, 0x3c00,
                  "ASTC HDR RGBA16F CEM7 model half words");
            chk16(64, blk_of("hdr_cem14_4x4"), 0, 0, 0x3b20, 0x37af, 0x38e5,
                  0x3677, "ASTC HDR RGBA16F CEM14 linear alpha half words");
            chk16(64, blk_of("hdr_void_4x4"), 0, 0, 0x3c00, 0x3800, 0x3400,
                  0x0000, "ASTC HDR RGBA16F HDR void half words");
            chk16(64, blk_of("cem8_mixed_4x4"), 0, 0, 0x3b37, 0x3105, 0x3388,
                  0x3c00, "ASTC HDR RGBA16F LDR endpoints half words");
            chk16(64, blk_of("hdr_four_part_4x4"), 2, 1, 0x31c0, 0x31c0,
                  0x31c0, 0x3c00,
                  "ASTC HDR RGBA16F four-partition half words");
            // All 14 additive standard format IDs agree with the direct
            // standard-footprint mapping and expose standard block dims.
            for (uint32_t i = 0; i < 14; ++i) {
                aurora::tex::AstcF16 a{}, b{};
                const uint32_t add = 64 + i;
                const uint32_t std = 16 + 2 * i;
                uint32_t bw = 0, bh = 0, sw = 0, sh = 0;
                aurora::tex::astc_block_dims(add, &bw, &bh);
                aurora::tex::astc_block_dims(std, &sw, &sh);
                if (bw != sw || bh != sh ||
                    !aurora::tex::decode_astc_hdr_f16(
                        add, hdr7.data(), 0, 0, &a) ||
                    !aurora::tex::decode_astc_hdr_f16(
                        std, hdr7.data(), 0, 0, &b) ||
                    a.r != b.r || a.g != b.g || a.b != b.b || a.a != b.a) {
                    EXPECT(false, "ASTC HDR RGBA16F footprint map parity");
                    mok = false;
                }
            }
            // Exact shared FP16 <-> FP32 / UNORM16 conversion contract.
            if (aurora::tex::astc_half_to_f32(0x3c00) != 0x3f800000u ||
                aurora::tex::astc_half_to_f32(0x0001) != 0x33800000u ||
                aurora::tex::astc_half_to_f32(0x7c00) != 0x7f800000u ||
                aurora::tex::astc_half_to_f32(0x7e01) != 0x7fc02000u ||
                aurora::tex::astc_unorm16_to_half(0) != 0x0000 ||
                aurora::tex::astc_unorm16_to_half(1) != 0x0100 ||
                aurora::tex::astc_unorm16_to_half(32768) != 0x3800 ||
                aurora::tex::astc_unorm16_to_half(65535) != 0x3c00) {
                EXPECT(false, "ASTC HDR RGBA16F shared conversion contract");
                mok = false;
            }
            // Dual-plane / non-standard / reserved IDs reject loudly.
            for (const char* bn : {"cem12_dualplane_4x4",
                                   "two_part_dualplane_4x4"}) {
                const std::vector<uint8_t> db = blk_of(bn);
                aurora::tex::AstcF16 v{};
                if (aurora::tex::decode_astc_hdr_f16(64, db.data(), 0, 0,
                                                     &v)) {
                    EXPECT(false,
                           "ASTC HDR RGBA16F dual-plane block rejected");
                    mok = false;
                }
            }
            const std::vector<uint8_t> mix = blk_of("cem8_mixed_4x4");
            for (uint32_t fmt : {44u, 58u, 60u, 63u, 78u, 127u}) {
                aurora::tex::AstcF16 v{};
                if (aurora::tex::decode_astc_hdr_f16(fmt, mix.data(), 0, 0,
                                                     &v)) {
                    EXPECT(false,
                           "ASTC HDR RGBA16F unsupported format rejected");
                    mok = false;
                }
            }
        }
        EXPECT(mok, "ASTC 3-partition/non-standard/HDR model matrix exact");
        if (mok) {
            std::printf("ok   ASTC 3-partition/non-standard/HDR model bytes "
                        "exact\n");
            std::printf("ok   ASTC 4-partition model bytes exact\n");
        }
        ok = ok && mok;
    }

    // Out-of-subset HDR block modes/void-extent must fail the exact decoder
    // across every footprint-independent encoding before any submit.
    {
        bool neg_ok = true;
        for (const char* bn : {"neg_hdr_cem2", "neg_hdr_cem3",
                               "neg_hdr_cem7", "neg_hdr_cem11",
                               "neg_hdr_cem14", "neg_hdr_cem15",
                               "neg_void_hdr"}) {
            const AstcTestBlock* nb = find_astc_block(bn);
            std::vector<uint8_t> blk =
                nb ? astc_hex(nb->hex) : std::vector<uint8_t>(16, 0);
            aurora::tex::Rgba8 c{};
            if (aurora::tex::decode_astc(16, blk.data(), 0, 0, &c) ||
                aurora::tex::decode_astc(42, blk.data(), 0, 0, &c)) {
                neg_ok = false;
                EXPECT(false, "ASTC HDR block rejected by model decoder");
            }
        }
        EXPECT(neg_ok, "ASTC HDR block modes rejected by model decoder");
        if (neg_ok)
            std::printf("ok   ASTC HDR block-mode model matrix: 7 modes rejected\n");
        ok = ok && neg_ok;
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(all.data()),
                  static_cast<std::streamsize>(all.size()));
        ok = static_cast<bool>(out);
    }

    // Negative: an out-of-subset HDR endpoint block must fault loudly at
    // submit instead of returning garbage.  Done last because a failed submit
    // leaves the synchronous device in the faulted state.
    {
        const AstcTestBlock* nb = find_astc_block("neg_hdr_cem2");
        std::vector<uint8_t> badblk =
            nb ? astc_hex(nb->hex) : std::vector<uint8_t>(16, 0);
        Image bad_tex{};
        VkResult submit = VK_SUCCESS;
        bool neg_ok = create_image_format(
            ctx, &bad_tex, 4, 4,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        neg_ok = neg_ok && upload_compressed(ctx, bad_tex, badblk, 4, 4);
        std::vector<uint8_t> got;
        if (neg_ok &&
            draw_textured(ctx, &pipe, rp, fb, target, bad_tex, nearest, vb,
                          rb, rb_mem, &got, &submit, kA) &&
            submit != VK_SUCCESS) {
            std::printf("ok   ASTC HDR block faults at submit loudly\n");
        } else {
            EXPECT(false, "ASTC HDR block rejected at submit");
            ok = false;
        }
        destroy_image(ctx, &bad_tex);
    }

    if (mip_sampler) vkDestroySampler(ctx.device, mip_sampler, nullptr);
    if (nearest) vkDestroySampler(ctx.device, nearest, nullptr);
    if (linear) vkDestroySampler(ctx.device, linear, nullptr);
    destroy_pipeline(ctx, &pipe);
    if (vb) destroy_buffer(ctx, vb, vb_mem);
    if (rb) destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &mip_tex);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}


// ---------------------------------------------------------------------------
// Batch 14 X1: bounded Vulkan ASTC HDR `*_SFLOAT_BLOCK` surface (14 standard
// 2D footprints mapped to internal descriptor formats 64..77).  The exact
// shared SHARED decoder is exercised through a 2D nearest draw and transfer
// readback; format queries advertise sampled/transfer (no linear filter,
// attachment or storage) and every unsupported use/combination is loud.
// Runs on RefBackend and RTL SimBackend (AURORA_VK_ASTC_HDR_ONLY/OUT).
// ---------------------------------------------------------------------------
bool test_astc_hdr(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kA = 16;
    bool ok = true;
    const VkFormat hdr_formats[14] = {
        VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK,
        VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK,
    };
    for (VkFormat fmt : hdr_formats) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        const VkFormatFeatureFlags f = fp.linearTilingFeatures;
        EXPECT((f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                   (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0 &&
                   (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0,
               "ASTC HDR SFLOAT advertises sampled/transfer features");
        EXPECT((f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) == 0 &&
                   (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) == 0 &&
                   (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0,
               "ASTC HDR SFLOAT is nearest-only with no attachment/storage");
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   usage, 0, &ifp) == VK_SUCCESS &&
                   ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "ASTC HDR SFLOAT 2D image properties are one layer/mip/1x");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   usage, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) !=
                   VK_SUCCESS,
               "ASTC HDR SFLOAT cube query rejected");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR,
                   usage, 0, &ifp) != VK_SUCCESS,
               "ASTC HDR SFLOAT 3D query rejected");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) !=
                   VK_SUCCESS,
               "ASTC HDR SFLOAT attachment query rejected");
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_STORAGE_BIT, 0, &ifp) != VK_SUCCESS,
               "ASTC HDR SFLOAT storage query rejected");
    }
    {
        VkPhysicalDeviceTextureCompressionASTCHDRFeatures hf{};
        hf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &hf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(hf.textureCompressionASTC_HDR == VK_TRUE,
               "ASTC HDR device feature advertised");
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        bool found = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_texture_compression_astc_hdr") == 0)
                found = true;
        EXPECT(found, "VK_EXT_texture_compression_astc_hdr advertised");
    }

    auto expect_image_fail = [&](const char* what, VkImageType type,
                                 uint32_t layers, uint32_t mips,
                                 VkSampleCountFlagBits samples,
                                 VkImageCreateFlags flags,
                                 VkImageUsageFlags usage) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = type;
        ii.format = VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
        ii.extent = {8, 8, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.flags = flags;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r != VK_SUCCESS, what);
        if (r != VK_SUCCESS)
            std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                        static_cast<int>(r));
        return r != VK_SUCCESS;
    };
    const VkImageUsageFlags hdr_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ok = ok && expect_image_fail("ASTC HDR mipLevels 2",
                                 VK_IMAGE_TYPE_2D, 1, 2,
                                 VK_SAMPLE_COUNT_1_BIT, 0, hdr_usage);
    ok = ok && expect_image_fail("ASTC HDR arrayLayers 2",
                                 VK_IMAGE_TYPE_2D, 2, 1,
                                 VK_SAMPLE_COUNT_1_BIT, 0, hdr_usage);
    ok = ok && expect_image_fail(
        "ASTC HDR cube-compatible flag", VK_IMAGE_TYPE_2D, 1, 1,
        VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        hdr_usage);
    ok = ok && expect_image_fail("ASTC HDR 3D image", VK_IMAGE_TYPE_3D, 1, 1,
                                 VK_SAMPLE_COUNT_1_BIT, 0, hdr_usage);
    ok = ok && expect_image_fail(
        "ASTC HDR colour attachment usage", VK_IMAGE_TYPE_2D, 1, 1,
        VK_SAMPLE_COUNT_1_BIT, 0, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    ok = ok && expect_image_fail("ASTC HDR storage usage",
                                 VK_IMAGE_TYPE_2D, 1, 1,
                                 VK_SAMPLE_COUNT_1_BIT, 0,
                                 VK_IMAGE_USAGE_STORAGE_BIT);

    // 8x8 4x4 HDR blocks: exact shared decoder -> RGBA16F -> fragment output.
    const char* block_names[4] = {"hdr_void_4x4", "hdr_cem2_4x4",
                                  "hdr_cem7_4x4", "hdr_cem15_4x4"};
    std::vector<uint8_t> blocks;
    for (const char* bn : block_names) {
        const AstcTestBlock* tb = find_astc_block(bn);
        std::vector<uint8_t> blk =
            tb ? astc_hex(tb->hex) : std::vector<uint8_t>(16, 0);
        blocks.insert(blocks.end(), blk.begin(), blk.end());
    }
    const std::vector<uint8_t> texels = decode_astc_hdr_image(
        blocks, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8);

    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{}, tex{};
    VkFramebuffer fb = VK_NULL_HANDLE;
    Pipeline pipe;
    VkSampler nearest = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    ok = ok && create_image_format(ctx, &target, kA, kA,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kA);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample", &pipe, kA);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &nearest);
    rb_mem = VK_NULL_HANDLE;
    rb = make_buffer(ctx, kA * kA * 4ull, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &rb_mem);
    ok = ok && rb;
    {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i)
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
        vb_mem = VK_NULL_HANDLE;
        vb = make_buffer(ctx, sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         &vb_mem);
        ok = ok && vb;
        if (vb) {
            void* mapped = nullptr;
            vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped);
            std::memcpy(mapped, verts, sizeof verts);
            vkUnmapMemory(ctx.device, vb_mem);
        }
    }
    ok = ok && create_image_format(ctx, &tex, 8, 8, hdr_usage,
                                   VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK);
    // Full-level transfer/readback + subresource layout.
    if (ok && tex.image) {
        VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        VkSubresourceLayout lay{};
        vkGetImageSubresourceLayout(ctx.device, tex.image, &sub, &lay);
        EXPECT(lay.offset == 0 && lay.rowPitch == 32 && lay.size == 64 &&
                   lay.arrayPitch == 64 && lay.depthPitch == 64,
               "ASTC HDR 8x8 4x4 layout rowPitch=32 size=64");
        ok = ok && lay.rowPitch == 32 && lay.size == 64;
    }
    if (ok) {
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, blocks.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rbuf = make_buffer(ctx, blocks.size(),
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
        bool cok = sb && rbuf;
        if (cok) {
            void* map = nullptr;
            vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map);
            std::memcpy(map, blocks.data(), blocks.size());
            vkUnmapMemory(ctx.device, sm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            if (cok) {
                VkBufferImageCopy up{};
                up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                up.imageExtent = {8, 8, 1};
                vkCmdCopyBufferToImage(
                    ctx.cb, sb, tex.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &up);
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bar.image = tex.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(
                    ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                    nullptr, 1, &bar);
                VkBufferImageCopy down{};
                down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                down.imageExtent = {8, 8, 1};
                vkCmdCopyImageToBuffer(ctx.cb, tex.image,
                                       VK_IMAGE_LAYOUT_GENERAL, rbuf, 1,
                                       &down);
                cok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            }
            if (cok) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                cok = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                          VK_SUCCESS &&
                      vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
            if (cok) {
                void* map = nullptr;
                vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map);
                cok = std::memcmp(map, blocks.data(), blocks.size()) == 0;
                vkUnmapMemory(ctx.device, rm);
            }
            EXPECT(cok, "ASTC HDR transfer/readback exact");
            if (cok)
                std::printf("ok   ASTC HDR transfer readback: 64 bytes exact\n");
            ok = ok && cok;
        }
        if (sb) destroy_buffer(ctx, sb, sm);
        if (rbuf) destroy_buffer(ctx, rbuf, rm);
        if (ok) {
            // Transition GENERAL -> SHADER_READ_ONLY for sampling.
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            if (ok) {
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                bar.image = tex.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(
                    ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                    nullptr, 1, &bar);
                ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            }
            if (ok) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                ok = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                         VK_SUCCESS &&
                     vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
        }
    }

    std::vector<uint8_t> all;
    if (ok) {
        std::vector<uint8_t> got;
        VkResult submit = VK_SUCCESS;
        bool g = draw_textured(ctx, &pipe, rp, fb, target, tex, nearest, vb,
                               rb, rb_mem, &got, &submit, kA) &&
                 submit == VK_SUCCESS;
        const std::vector<uint8_t> want =
            cpu_astc_reference_dims(texels, 8, 8, false, kA);
        uint32_t mm = 0;
        if (g) g = compare_images(got, want, 0, "ASTC HDR nearest", &mm) &&
                    mm == 0;
        EXPECT(g, "ASTC HDR nearest matches CPU decode");
        if (g)
            std::printf("ok   ASTC HDR nearest matches CPU decode: %u/%u "
                        "pixels exact\n",
                        kA * kA, kA * kA);
        ok = ok && g;
        all.insert(all.end(), got.begin(), got.end());
    }

    // VK_EXT_astc_decode_mode: explicit RGBA16F view on the HDR SFLOAT
    // format executes the shared HDR half-precision path; R8G8B8A8_UNORM is
    // rejected for HDR views (VUID 02232) and E5B9G9R9 requires the
    // unsupported shared-exponent feature (VUID 02231).
    if (ok && tex.image) {
        auto make_dec_view = [&](VkFormat decode, VkImageView* out) {
            *out = VK_NULL_HANDLE;
            VkImageViewASTCDecodeModeEXT dm{};
            dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
            dm.decodeMode = decode;
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = &dm;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return vkCreateImageView(ctx.device, &vi, nullptr, out);
        };
        VkImageView dv = VK_NULL_HANDLE;
        const VkResult dr =
            make_dec_view(VK_FORMAT_R16G16B16A16_SFLOAT, &dv);
        EXPECT(dr == VK_SUCCESS && dv != VK_NULL_HANDLE,
               "ASTC HDR decodeMode RGBA16F view created");
        if (dr == VK_SUCCESS && dv) {
            Image dtex = tex;
            dtex.view = dv;
            std::vector<uint8_t> got;
            VkResult submit = VK_SUCCESS;
            bool g = draw_textured(ctx, &pipe, rp, fb, target, dtex, nearest,
                                   vb, rb, rb_mem, &got, &submit, kA) &&
                     submit == VK_SUCCESS;
            const std::vector<uint8_t> want =
                cpu_astc_reference_dims(texels, 8, 8, false, kA);
            uint32_t mm = 0;
            if (g)
                g = compare_images(got, want, 0, "ASTC HDR decodeMode RGBA16F",
                                   &mm) && mm == 0;
            EXPECT(g, "ASTC HDR decodeMode RGBA16F matches CPU decode");
            if (g)
                std::printf("ok   ASTC HDR decodeMode RGBA16F matches CPU "
                            "decode: %u/%u pixels exact\n",
                            kA * kA, kA * kA);
            ok = ok && g;
            all.insert(all.end(), got.begin(), got.end());
            vkDestroyImageView(ctx.device, dv, nullptr);
        } else if (dv) {
            vkDestroyImageView(ctx.device, dv, nullptr);
        }
        VkImageView badv = VK_NULL_HANDLE;
        VkResult r = make_dec_view(VK_FORMAT_R8G8B8A8_UNORM, &badv);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED && badv == VK_NULL_HANDLE,
               "ASTC HDR rejects decodeMode R8G8B8A8 (VUID 02232)");
        if (badv) vkDestroyImageView(ctx.device, badv, nullptr);
        badv = VK_NULL_HANDLE;
        r = make_dec_view(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, &badv);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && badv == VK_NULL_HANDLE,
               "ASTC HDR rejects E5B9G9R9 decodeMode (VUID 02231)");
        if (badv) vkDestroyImageView(ctx.device, badv, nullptr);
    }

    // Negative views on the valid 2D single-layer HDR image.
    if (ok && tex.image) {
        for (VkImageViewType vt : {VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                   VK_IMAGE_VIEW_TYPE_CUBE,
                                   VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                                   VK_IMAGE_VIEW_TYPE_3D}) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = vt;
            vi.format = VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = vkCreateImageView(ctx.device, &vi, nullptr, &v);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            EXPECT(r != VK_SUCCESS, "ASTC HDR non-2D view rejected");
        }
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(all.data()),
                  static_cast<std::streamsize>(all.size()));
        ok = static_cast<bool>(out);
    }
    if (nearest) vkDestroySampler(ctx.device, nearest, nullptr);
    destroy_pipeline(ctx, &pipe);
    if (vb) destroy_buffer(ctx, vb, vb_mem);
    if (rb) destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);

    // Loud sampler-state rejection uses a fresh context because a failed
    // submit poisons the synchronous device.
    struct BadSampler {
        const char* what;
        VkFilter filter;
        VkSamplerMipmapMode mip;
        bool compare;
        float aniso;
    } bad_samplers[] = {
        {"ASTC HDR linear filter rejected", VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, false, 1.0f},
        {"ASTC HDR linear mipmap mode rejected", VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, false, 1.0f},
        {"ASTC HDR anisotropy rejected", VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, false, 2.0f},
        {"ASTC HDR compare rejected", VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, true, 1.0f},
    };
    for (const BadSampler& bs : bad_samplers) {
        Ctx n;
        bool nok = n.init(false);
        VkRenderPass nrp = VK_NULL_HANDLE;
        Image ntarget{}, ntex{};
        VkFramebuffer nfb = VK_NULL_HANDLE;
        Pipeline np;
        VkSampler ns = VK_NULL_HANDLE;
        VkDeviceMemory nvb_mem = VK_NULL_HANDLE, nrb_mem = VK_NULL_HANDLE;
        VkBuffer nvb = VK_NULL_HANDLE, nrb = VK_NULL_HANDLE;
        nok = nok && create_render_pass(n, &nrp);
        nok = nok && create_image_format(
                        n, &ntarget, kA, kA,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        nok = nok && create_framebuffer(n, nrp, ntarget, &nfb, kA);
        nok = nok && create_texture_pipeline(n, nrp, "texture_sample", &np,
                                             kA);
        nok = nok && create_image_format(n, &ntex, 8, 8, hdr_usage,
                                         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK);
        nok = nok && upload_compressed(n, ntex, blocks, 8, 8);
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = bs.filter;
        si.mipmapMode = bs.mip;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (bs.compare) {
            si.compareEnable = VK_TRUE;
            si.compareOp = VK_COMPARE_OP_LESS;
        }
        if (bs.aniso > 1.0f) {
            si.anisotropyEnable = VK_TRUE;
            si.maxAnisotropy = bs.aniso;
        }
        nok = nok && vkCreateSampler(n.device, &si, nullptr, &ns) ==
                         VK_SUCCESS;
        nrb_mem = VK_NULL_HANDLE;
        nrb = nok ? make_buffer(n, kA * kA * 4ull,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, &nrb_mem)
                  : VK_NULL_HANDLE;
        Vertex verts[6];
        for (int i = 0; i < 6; ++i)
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
        nvb_mem = VK_NULL_HANDLE;
        nvb = nok ? make_buffer(n, sizeof verts,
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &nvb_mem)
                  : VK_NULL_HANDLE;
        if (nvb) {
            void* map = nullptr;
            vkMapMemory(n.device, nvb_mem, 0, VK_WHOLE_SIZE, 0, &map);
            std::memcpy(map, verts, sizeof verts);
            vkUnmapMemory(n.device, nvb_mem);
        }
        bool rejected = false;
        if (nok && nrb && nvb && ns) {
            std::vector<uint8_t> got;
            VkResult submit = VK_SUCCESS;
            draw_textured(n, &np, nrp, nfb, ntarget, ntex, ns, nvb, nrb,
                          nrb_mem, &got, &submit, kA);
            rejected = submit != VK_SUCCESS;
        }
        EXPECT(rejected, bs.what);
        if (rejected)
            std::printf("ok   %s at submit\n", bs.what);
        ok = ok && rejected;
        if (ns) vkDestroySampler(n.device, ns, nullptr);
        if (nvb) destroy_buffer(n, nvb, nvb_mem);
        if (nrb) destroy_buffer(n, nrb, nrb_mem);
        destroy_pipeline(n, &np);
        if (nfb) vkDestroyFramebuffer(n.device, nfb, nullptr);
        destroy_image(n, &ntex);
        destroy_image(n, &ntarget);
        if (nrp) vkDestroyRenderPass(n.device, nrp, nullptr);
        n.destroy();
    }
    return ok;
}

// ---------------------------------------------------------------------------
// G6.6r.5: bounded BC1..BC5 block-aligned partial compressed copies.
// Positive matrix: padded bufferRowLength/bufferImageHeight across a two-layer
// array, partial buffer<->image and image<->image subrects, edge blocks ending
// at non-multiple-of-4 mip extents, and UNORM/sRGB format coverage.  Negative
// matrix: non-block-aligned offsets/extents, misaligned or too-small row/height
// padding, 8/16-byte block-offset alignment, out-of-range/overlap, compressed
// array layer mismatch, UNORM<->sRGB/BC1<->BC2 image-copy format mismatch and
// compressed 3D BC volume rejection.  A deterministic dump can be written to
// AURORA_VK_BCPARTIAL_OUT for a RefBackend/SimBackend byte comparison.
// ---------------------------------------------------------------------------
bool test_bcpartial(Ctx& ctx, const char* out_path) {
    struct Fmt {
        VkFormat fmt;
        const char* name;
        uint32_t bb;
    };
    const Fmt formats[] = {
        {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, "BC1_UNORM", 8},
        {VK_FORMAT_BC1_RGBA_SRGB_BLOCK, "BC1_SRGB", 8},
        {VK_FORMAT_BC2_UNORM_BLOCK, "BC2_UNORM", 16},
        {VK_FORMAT_BC2_SRGB_BLOCK, "BC2_SRGB", 16},
        {VK_FORMAT_BC3_UNORM_BLOCK, "BC3_UNORM", 16},
        {VK_FORMAT_BC3_SRGB_BLOCK, "BC3_SRGB", 16},
        {VK_FORMAT_BC4_UNORM_BLOCK, "BC4_UNORM", 8},
        {VK_FORMAT_BC5_UNORM_BLOCK, "BC5_UNORM", 16},
    };
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = true;
    std::vector<uint8_t> dump;
    auto write_mem = [&](VkDeviceMemory mem, const std::vector<uint8_t>& v) {
        astc_fill_buffer(ctx, mem, v.data(), v.size());
    };
    auto read_mem = [&](VkDeviceMemory mem, size_t n) {
        std::vector<uint8_t> v(n, 0);
        void* p = nullptr;
        if (vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &p) ==
                VK_SUCCESS && p) {
            std::memcpy(v.data(), p, n);
            vkUnmapMemory(ctx.device, mem);
        }
        return v;
    };
    auto make_img = [&](uint32_t w, uint32_t h, uint32_t layers,
                        VkFormat fmt, Image* out) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                VK_SUCCESS)
            return false;
        return true;
    };
    auto fill_block = [](uint8_t* dst, uint32_t bb, uint32_t fi,
                         uint32_t layer, uint32_t block, uint32_t seed) {
        for (uint32_t i = 0; i < bb; ++i)
            dst[i] = static_cast<uint8_t>(
                (fi * 43 + layer * 67 + block * 19 + seed * 31 + i * 7 + 5) &
                0xFFu);
    };
    uint32_t passed = 0;
    for (uint32_t fi = 0; fi < sizeof(formats) / sizeof(formats[0]); ++fi) {
        const Fmt& f = formats[fi];
        const uint32_t bb = f.bb;
        Image src{}, dst{}, edge{};
        VkDeviceMemory smem = VK_NULL_HANDLE, rmem = VK_NULL_HANDLE;
        VkBuffer stage = make_buffer(ctx, 256,
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     &smem);
        VkBuffer readback = make_buffer(ctx, 256,
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        &rmem);
        bool fok = make_img(8, 8, 2, f.fmt, &src) &&
                   make_img(8, 8, 2, f.fmt, &dst) &&
                   make_img(6, 5, 1, f.fmt, &edge) && stage && readback;
        if (!fok) {
            ok = false;
            destroy_buffer(ctx, readback, rmem);
            destroy_buffer(ctx, stage, smem);
            destroy_image(ctx, &edge);
            destroy_image(ctx, &dst);
            destroy_image(ctx, &src);
            continue;
        }
        std::vector<uint8_t> src_dense(8 * bb);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by)
                for (uint32_t bx = 0; bx < 2; ++bx)
                    fill_block(&src_dense[((layer * 2 + by) * 2 + bx) * bb], bb,
                               fi, layer, by * 2 + bx, 1);
        std::vector<uint8_t> src_expected = src_dense;
        std::vector<uint8_t> stage_data(256, 0);
        std::memcpy(stage_data.data(), src_dense.data(), src_dense.size());
        write_mem(smem, stage_data);
        fok = astc_begin_cb(ctx);
        if (fok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            init.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            fok = astc_submit_cb(ctx);
        }
        std::fill(stage_data.begin(), stage_data.end(), 0x11);
        std::vector<uint8_t> stage_expected(256, 0x22);
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by) {
                const size_t off = bb + layer * 6 * bb + by * 2 * bb;
                fill_block(&stage_data[off], bb, fi, layer, 2 + by, 2);
                fill_block(&src_expected[((layer * 2 + by) * 2 + 1) * bb], bb,
                           fi, layer, 2 + by, 2);
                // The padded readback below copies block column x=0 (seed 1).
                std::memcpy(&stage_expected[off],
                            &src_dense[((layer * 2 + by) * 2 + 0) * bb], bb);
            }
        write_mem(smem, stage_data);
        write_mem(rmem, std::vector<uint8_t>(256, 0xCC));
        bool upload_ok = fok && astc_begin_cb(ctx);
        if (upload_ok) {
            VkBufferImageCopy up{};
            up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            up.imageOffset = {4, 0, 0};
            up.imageExtent = {4, 8, 1};
            up.bufferOffset = bb;
            up.bufferRowLength = 8;
            up.bufferImageHeight = 12;
            vkCmdCopyBufferToImage(ctx.cb, stage, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &up);
            VkBufferImageCopy rb{};
            rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            rb.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(ctx.cb, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, readback, 1, &rb);
            upload_ok = astc_submit_cb(ctx);
        }
        std::vector<uint8_t> rdata = read_mem(rmem, 256);
        upload_ok = upload_ok &&
                    std::memcmp(rdata.data(), src_expected.data(),
                                src_expected.size()) == 0;
        EXPECT(upload_ok, "BC partial upload padded row/height/layers exact");
        if (upload_ok)
            dump.insert(dump.end(), rdata.data(),
                        rdata.data() + src_expected.size());
        write_mem(smem, std::vector<uint8_t>(256, 0x22));
        bool pad_ok = fok && astc_begin_cb(ctx);
        if (pad_ok) {
            VkBufferImageCopy down{};
            down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            down.imageOffset = {0, 0, 0};
            down.imageExtent = {4, 8, 1};
            down.bufferOffset = bb;
            down.bufferRowLength = 8;
            down.bufferImageHeight = 12;
            vkCmdCopyImageToBuffer(ctx.cb, src.image,
                                   VK_IMAGE_LAYOUT_GENERAL, stage, 1, &down);
            pad_ok = astc_submit_cb(ctx);
        }
        stage_data = read_mem(smem, 256);
        pad_ok = pad_ok &&
                 std::memcmp(stage_data.data(), stage_expected.data(), 256) ==
                     0;
        EXPECT(pad_ok, "BC partial padded row/height readback exact");
        if (pad_ok) dump.insert(dump.end(), stage_data.begin(), stage_data.end());
        std::vector<uint8_t> dst_dense(8 * bb), dst_expected;
        for (uint32_t layer = 0; layer < 2; ++layer)
            for (uint32_t by = 0; by < 2; ++by)
                for (uint32_t bx = 0; bx < 2; ++bx)
                    fill_block(&dst_dense[((layer * 2 + by) * 2 + bx) * bb], bb,
                               fi, layer, by * 2 + bx, 3);
        dst_expected = dst_dense;
        for (uint32_t layer = 0; layer < 2; ++layer) {
            const size_t from = ((layer * 2 + 0) * 2 + 1) * bb;
            const size_t to = ((layer * 2 + 1) * 2 + 0) * bb;
            std::memcpy(&dst_expected[to], &src_expected[from], bb);
        }
        std::fill(stage_data.begin(), stage_data.end(), 0);
        std::memcpy(stage_data.data(), dst_dense.data(), dst_dense.size());
        write_mem(smem, stage_data);
        write_mem(rmem, std::vector<uint8_t>(256, 0xCC));
        bool i2i_ok = fok && astc_begin_cb(ctx);
        if (i2i_ok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            init.imageExtent = {8, 8, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage, dst.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            VkImageCopy2 ic{};
            ic.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            ic.srcOffset = {4, 0, 0};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            ic.dstOffset = {0, 4, 0};
            ic.extent = {4, 4, 1};
            VkCopyImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ci.srcImage = src.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.dstImage = dst.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.regionCount = 1;
            ci.pRegions = &ic;
            vkCmdCopyImage2(ctx.cb, &ci);
            VkBufferImageCopy rb{};
            rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
            rb.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                                   VK_IMAGE_LAYOUT_GENERAL, readback, 1, &rb);
            i2i_ok = astc_submit_cb(ctx);
        }
        rdata = read_mem(rmem, 256);
        i2i_ok = i2i_ok &&
                 std::memcmp(rdata.data(), dst_expected.data(),
                             dst_expected.size()) == 0;
        EXPECT(i2i_ok, "BC partial image-to-image subrect exact");
        if (i2i_ok)
            dump.insert(dump.end(), rdata.data(),
                        rdata.data() + dst_expected.size());
        // Edge blocks on a 6x5 image (partial right and bottom block rows).
        std::vector<uint8_t> edge_dense(4 * bb), edge_expected;
        for (uint32_t by = 0; by < 2; ++by)
            for (uint32_t bx = 0; bx < 2; ++bx)
                fill_block(&edge_dense[(by * 2 + bx) * bb], bb, fi, 0,
                           by * 2 + bx, 4);
        edge_expected = edge_dense;
        std::fill(stage_data.begin(), stage_data.end(), 0);
        std::memcpy(stage_data.data(), edge_dense.data(), edge_dense.size());
        fill_block(stage_data.data() + 4 * bb, bb, fi, 0, 0, 5);
        write_mem(smem, stage_data);
        bool edge_ok = fok && astc_begin_cb(ctx);
        if (edge_ok) {
            VkBufferImageCopy init{};
            init.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            init.imageExtent = {6, 5, 1};
            vkCmdCopyBufferToImage(ctx.cb, stage, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &init);
            VkBufferImageCopy right{};
            right.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            right.imageOffset = {4, 0, 0};
            right.imageExtent = {2, 4, 1};
            right.bufferOffset = 4 * bb;
            vkCmdCopyBufferToImage(ctx.cb, stage, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &right);
            edge_ok = astc_submit_cb(ctx);
        }
        if (edge_ok) {
            std::fill(stage_data.begin(), stage_data.end(), 0);
            fill_block(stage_data.data() + bb, bb, fi, 0, 0, 6);
            write_mem(smem, stage_data);
            write_mem(rmem, std::vector<uint8_t>(256, 0xCC));
            edge_ok = astc_begin_cb(ctx);
        }
        if (edge_ok) {
            VkBufferImageCopy bottom{};
            bottom.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bottom.imageOffset = {0, 4, 0};
            bottom.imageExtent = {4, 1, 1};
            bottom.bufferOffset = bb;
            vkCmdCopyBufferToImage(ctx.cb, stage, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &bottom);
            VkBufferImageCopy rb{};
            rb.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            rb.imageExtent = {6, 5, 1};
            vkCmdCopyImageToBuffer(ctx.cb, edge.image,
                                   VK_IMAGE_LAYOUT_GENERAL, readback, 1, &rb);
            edge_ok = astc_submit_cb(ctx);
        }
        fill_block(&edge_expected[(0 * 2 + 1) * bb], bb, fi, 0, 0, 5);
        fill_block(&edge_expected[(1 * 2 + 0) * bb], bb, fi, 0, 0, 6);
        rdata = read_mem(rmem, 256);
        edge_ok = edge_ok &&
                  std::memcmp(rdata.data(), edge_expected.data(),
                              edge_expected.size()) == 0;
        EXPECT(edge_ok, "BC partial edge-block copies exact");
        if (edge_ok)
            dump.insert(dump.end(), rdata.data(),
                        rdata.data() + edge_expected.size());
        if (upload_ok && pad_ok && i2i_ok && edge_ok) {
            ++passed;
        } else {
            ok = false;
            std::fprintf(stderr, "FAIL: BC partial format %s\n", f.name);
        }
        destroy_buffer(ctx, readback, rmem);
        destroy_buffer(ctx, stage, smem);
        destroy_image(ctx, &edge);
        destroy_image(ctx, &dst);
        destroy_image(ctx, &src);
    }
    EXPECT(passed == sizeof(formats) / sizeof(formats[0]),
           "BC1..BC5 UNORM/sRGB partial copy positive matrix exact");
    if (passed == sizeof(formats) / sizeof(formats[0]))
        std::printf("ok   BC partial copy: padded uploads/readbacks, "
                    "image-to-image and edge blocks exact for BC1/2/3 "
                    "UNORM+sRGB and BC4/5\n");

    // Negative matrix: all invalid BC partial copies are rejected at record
    // time and leave every destination byte untouched.  Batch 14 X1 accepts
    // BC1..BC5 3D volumes (2D-slice block grids); the 3D BC1 create is checked
    // positively here and unsupported BC6H remains rejected.
    {
        Image comp{}, comp2{}, compsrgb{}, oned{};
        bool neg_ok = make_img(8, 8, 1, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, &comp) &&
                      make_img(8, 8, 1, VK_FORMAT_BC2_UNORM_BLOCK, &comp2) &&
                      make_img(8, 8, 1, VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
                               &compsrgb) &&
                      make_img(8, 8, 2, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, &oned);
        VkDeviceMemory bmem = VK_NULL_HANDLE;
        VkBuffer buf = make_buffer(ctx, 512, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   &bmem);
        neg_ok = neg_ok && buf;
        if (buf) write_mem(bmem, std::vector<uint8_t>(512, 0x7C));
        Image* ims[4] = {&comp, &comp2, &compsrgb, &oned};
        uint8_t fills[4] = {0x5A, 0x5B, 0x5C, 0x5D};
        std::vector<std::vector<uint8_t>> img_before(4);
        if (neg_ok) {
            for (int i = 0; i < 4; ++i) {
                VkMemoryRequirements req{};
                vkGetImageMemoryRequirements(ctx.device, ims[i]->image, &req);
                std::vector<uint8_t> fill(req.size, fills[i]);
                void* p = nullptr;
                if (vkMapMemory(ctx.device, ims[i]->memory, 0, VK_WHOLE_SIZE,
                                0, &p) != VK_SUCCESS || !p) {
                    neg_ok = false;
                    break;
                }
                std::memcpy(p, fill.data(), fill.size());
                vkUnmapMemory(ctx.device, ims[i]->memory);
                img_before[i] = fill;
            }
        }
        VkImageCreateInfo vii{};
        vii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        vii.imageType = VK_IMAGE_TYPE_3D;
        vii.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        vii.extent = {8, 8, 2};
        vii.mipLevels = 1;
        vii.arrayLayers = 1;
        vii.samples = VK_SAMPLE_COUNT_1_BIT;
        vii.tiling = VK_IMAGE_TILING_LINEAR;
        vii.usage = usage;
        vii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage vol = VK_NULL_HANDLE;
        if (vkCreateImage(ctx.device, &vii, nullptr, &vol) != VK_SUCCESS) {
            EXPECT(false, "3D BC1 volume accepted by Batch 14 X1");
            neg_ok = false;
        } else {
            vkDestroyImage(ctx.device, vol, nullptr);
        }
        vii.format = VK_FORMAT_BC6H_UFLOAT_BLOCK;
        VkImage badvol = VK_NULL_HANDLE;
        if (vkCreateImage(ctx.device, &vii, nullptr, &badvol) == VK_SUCCESS) {
            EXPECT(false, "3D BC6H volume rejected loudly");
            neg_ok = false;
            vkDestroyImage(ctx.device, badvol, nullptr);
        }
        if (neg_ok && astc_begin_cb(ctx)) {
            auto bad_up = [&](VkImage target, VkBufferImageCopy r) {
                vkCmdCopyBufferToImage(ctx.cb, buf, target,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            };
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            VkBufferImageCopy bad = r;
            bad.imageOffset = {2, 0, 0};
            bad_up(comp.image, bad);
            bad = r;
            bad.imageOffset = {0, 2, 0};
            bad_up(comp.image, bad);
            bad = r;
            bad.imageExtent = {6, 4, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.imageExtent = {4, 6, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferRowLength = 6;
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferRowLength = 4;
            bad.imageExtent = {8, 8, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferImageHeight = 6;
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferImageHeight = 4;
            bad.imageExtent = {8, 8, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferOffset = 4;
            bad_up(comp.image, bad);
            bad = r;
            bad.imageOffset = {4, 0, 0};
            bad.imageExtent = {8, 4, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferOffset = 504;
            bad.imageExtent = {8, 8, 1};
            bad_up(comp.image, bad);
            bad = r;
            bad.bufferOffset = 8;
            bad_up(comp2.image, bad);
            bad = r;
            bad.imageSubresource.layerCount = 2;
            bad.imageOffset = {1, 0, 0};
            bad_up(oned.image, bad);
            VkBufferImageCopy pair[2] = {r, r};
            vkCmdCopyBufferToImage(ctx.cb, buf, comp.image,
                                   VK_IMAGE_LAYOUT_GENERAL, 2, pair);
            VkImageCopy2 ic{};
            ic.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {4, 4, 1};
            VkCopyImageInfo2 ci{};
            ci.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
            ci.srcImage = comp.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.dstImage = comp.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ci.regionCount = 1;
            VkImageCopy2 badc = ic;
            badc.srcOffset = {2, 0, 0};
            ci.pRegions = &badc;
            vkCmdCopyImage2(ctx.cb, &ci);
            badc = ic;
            badc.extent = {6, 4, 1};
            ci.pRegions = &badc;
            vkCmdCopyImage2(ctx.cb, &ci);
            badc = ic;
            badc.extent = {8, 8, 1};
            ci.dstImage = comp2.image;
            ci.pRegions = &badc;
            vkCmdCopyImage2(ctx.cb, &ci);
            badc = ic;
            badc.extent = {4, 4, 1};
            badc.srcSubresource.layerCount = 2;
            badc.dstSubresource.layerCount = 1;
            ci.srcImage = oned.image;
            ci.dstImage = comp.image;
            ci.pRegions = &badc;
            vkCmdCopyImage2(ctx.cb, &ci);
            neg_ok = astc_submit_cb(ctx);
        } else {
            neg_ok = false;
        }
        if (neg_ok) {
            for (int i = 0; i < 4; ++i) {
                VkMemoryRequirements req{};
                vkGetImageMemoryRequirements(ctx.device, ims[i]->image, &req);
                std::vector<uint8_t> got = img_before[i];
                img_before[i] = read_mem(ims[i]->memory, req.size);
                if (img_before[i] != got) neg_ok = false;
            }
            const std::vector<uint8_t> bgot = read_mem(bmem, 512);
            if (bgot != std::vector<uint8_t>(512, 0x7C)) neg_ok = false;
        }
        EXPECT(neg_ok, "BC partial copy negative matrix rejected loudly");
        if (neg_ok)
            std::printf("ok   BC partial copy negative matrix: alignment/"
                        "extent/stride/offset/overlap/format/layer/3D rejected\n");
        ok = ok && neg_ok;
        destroy_buffer(ctx, buf, bmem);
        destroy_image(ctx, &oned);
        destroy_image(ctx, &compsrgb);
        destroy_image(ctx, &comp2);
        destroy_image(ctx, &comp);
    }
    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(dump.data()),
                  static_cast<std::streamsize>(dump.size()));
        ok = static_cast<bool>(out);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// G6.6j: bounded 2D array texture Vulkan test (host RefBackend and RTL).
// ---------------------------------------------------------------------------
bool create_image_array(Ctx& ctx, Image* out, uint32_t w, uint32_t h,
                        uint32_t mips, uint32_t layers, VkFormat format,
                        VkImageUsageFlags usage, VkImageViewType view_type,
                        uint32_t base_layer, uint32_t layer_count,
                        VkImageCreateFlags flags = 0) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.flags = flags;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = mips;
    ii.arrayLayers = layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) != VK_SUCCESS) {
        EXPECT(false, "array image create");
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
            VK_SUCCESS ||
        vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
            VK_SUCCESS) {
        EXPECT(false, "array image bind");
        return false;
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = view_type;
    vi.format = format;
    vi.subresourceRange = {
        format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                       : VK_IMAGE_ASPECT_COLOR_BIT,
        0, mips, base_layer, layer_count};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) != VK_SUCCESS) {
        EXPECT(false, "array image view create");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// OpImageQueryLod: bounded shape + derivative coverage executed on RefBackend
// and the RTL SimBackend.  A 4x4 RGBA32F target exposes the exact float vec2
// result (level, lod) for 1D/1DArray/2D/2DArray/3D/Cube/CubeArray and the
// shadow 2D/cube-array variants, including linear mipmap rounding, signed
// bias, minLod/maxLod clamps and 3D W gradients.  The flat-qualified shader
// is rejected loudly at pipeline creation.
// ---------------------------------------------------------------------------
bool test_query_lod(Ctx& ctx) {
    constexpr uint32_t kS = 4;
    constexpr uint32_t kD = 8;
    constexpr uint32_t kDepth = 4;
    constexpr uint32_t kMips = 4;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
    Image target{};
    bool ok = create_image_format(ctx, &target, kS, kS,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_FORMAT_R32G32B32A32_SFLOAT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (ok) ok = create_framebuffer(ctx, rp, target, &fb, kS);

    auto create_1d = [&](Image* out, bool array, uint32_t layers,
                         VkFormat fmt) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = fmt;
        ii.extent = {kD, 1, 1};
        ii.mipLevels = kMips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
            VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = array ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                            : VK_IMAGE_VIEW_TYPE_1D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0,
                               layers};
        return vkCreateImageView(ctx.device, &vi, nullptr, &out->view) ==
               VK_SUCCESS;
    };
    auto create_3d = [&](Image* out) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_3D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {kD, kD, kDepth};
        ii.mipLevels = kMips;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
            VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
        vi.format = ii.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 1};
        return vkCreateImageView(ctx.device, &vi, nullptr, &out->view) ==
               VK_SUCCESS;
    };

    Image tex1d{}, tex1da{}, tex2d{}, tex2da{}, tex3d{}, texcube{},
        texcubear{}, tex2dshadow{}, texcubearshadow{};
    ok = ok && create_1d(&tex1d, false, 1, VK_FORMAT_R8G8B8A8_UNORM);
    ok = ok && create_1d(&tex1da, true, 4, VK_FORMAT_R8G8B8A8_UNORM);
    ok = ok && create_image_array(ctx, &tex2d, kD, kD, kMips, 1,
                                  VK_FORMAT_R8G8B8A8_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_2D, 0, 1);
    ok = ok && create_image_array(ctx, &tex2da, kD, kD, kMips, 4,
                                  VK_FORMAT_R8G8B8A8_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 4);
    ok = ok && create_3d(&tex3d);
    ok = ok && create_image_array(ctx, &texcube, kD, kD, kMips, 6,
                                  VK_FORMAT_R8G8B8A8_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_CUBE, 0, 6,
                                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    ok = ok && create_image_array(ctx, &texcubear, kD, kD, kMips, 12,
                                  VK_FORMAT_R8G8B8A8_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 12,
                                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    ok = ok && create_image_array(ctx, &tex2dshadow, kD, kD, kMips, 1,
                                  VK_FORMAT_R16_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_2D, 0, 1);
    ok = ok && create_image_array(ctx, &texcubearshadow, kD, kD, kMips, 12,
                                  VK_FORMAT_R16_UNORM, usage,
                                  VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 12,
                                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    if (!ok) {
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        destroy_image(ctx, &target);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        return false;
    }

    // Transition all sampled images to SHADER_READ_ONLY_OPTIMAL in one submit.
    struct Bar {
        VkImage image;
        uint32_t mips;
        uint32_t layers;
    };
    const Bar bars[] = {
        {tex1d.image, kMips, 1},       {tex1da.image, kMips, 4},
        {tex2d.image, kMips, 1},       {tex2da.image, kMips, 4},
        {tex3d.image, kMips, 1},       {texcube.image, kMips, 6},
        {texcubear.image, kMips, 12},  {tex2dshadow.image, kMips, 1},
        {texcubearshadow.image, kMips, 12},
    };
    {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (const Bar& b : bars) {
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = b.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, b.mips, 0,
                                    b.layers};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
        }
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
    }

    const char* pipe_names[] = {
        "query_lod_1d",          "query_lod_1darray",
        "query_lod_2d",          "query_lod_2darray",
        "query_lod_3d",          "query_lod_cube",
        "query_lod_cubearray",   "query_lod_2dshadow",
        "query_lod_cubearrayshadow",
    };
    Pipeline pipes[9]{};
    bool pipes_ok = true;
    for (size_t i = 0; i < 9; ++i)
        pipes_ok = create_query_lod_pipeline(ctx, rp, pipe_names[i], &pipes[i],
                                             kS) &&
                   pipes_ok;
    if (!pipes_ok) ok = false;

    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof(QueryVertex) * 6,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    VkBuffer rb = make_buffer(ctx, kS * kS * 16,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    if (!vb || !rb) ok = false;

    struct Coords {
        float origin[3];
        float dx[3];
        float dy[3];
    };
    const Coords c1d = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
                        {0.0f, 1.0f, 0.0f}};
    const Coords c2d = c1d;
    // W derivatives dominate the 3D texel-space magnitudes (depth 4):
    // du/dx = dv/dy = 0.125*8 = 1, while dw/dx = dw/dy = 0.5*4 = 2, so
    // omitting the W gradients would yield LOD 0 instead of 1.
    const Coords c3d = {{0.0f, 0.0f, 0.0f}, {0.5f, 0.0f, 2.0f},
                        {0.0f, 0.5f, 2.0f}};
    const Coords cspan2 = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f},
                           {0.0f, 2.0f, 0.0f}};
    const Coords ccube = {{0.0f, 0.0f, 2.0f}, {1.6f, 0.0f, 0.0f},
                          {0.0f, 1.0f, 0.0f}};
    const double kCubeLod = std::log2(0.8);
    const double kVolLod = 1.0;
    // Anisotropic footprints: U major 4:1 (minor = V = 1 texel), a larger
    // 8:2 pair for maxLod, a rotated 2x2 covariance (minor ~= 0.58579), 3D
    // cases where W or U/V supplies the minor length, and a cube face pair
    // whose projected minor axis is 0.05 texels.
    const Coords caniso2d = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f},
                             {0.0f, 0.5f, 0.0f}};
    const Coords caniso2d_max = {{0.0f, 0.0f, 0.0f}, {4.0f, 0.0f, 0.0f},
                                 {0.0f, 1.0f, 0.0f}};
    const Coords caniso_rot = {{0.0f, 0.0f, 0.0f}, {1.5f, 0.5f, 0.0f},
                               {0.5f, 0.5f, 0.0f}};
    const Coords caniso3d_w = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.25f},
                               {0.0f, 2.0f, 0.25f}};
    const Coords caniso3d_uv = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 2.0f},
                                {0.0f, 0.5f, 2.0f}};
    const Coords canisocube = {{0.0f, 0.0f, 2.0f}, {1.6f, 0.0f, 0.0f},
                               {0.0f, 0.1f, 0.0f}};
    const Coords caniso_rank1 = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
                                 {0.0f, 0.0f, 0.0f}};
    const double kCubeAnisoLod = std::log2(0.05);
    const double kAnisoRotLod = -0.7715533031636127;

    auto run_case = [&](const char* name, Pipeline& pipe, const Image& tex,
                        VkFilter filter, VkSamplerMipmapMode mip, float bias,
                        float min_lod, float max_lod, bool compare,
                        const Coords& c, double want_lod,
                        double want_level, bool aniso = false,
                        float max_aniso = 1.0f) -> bool {
        bool cok = true;
        VkSampler sampler = VK_NULL_HANDLE;
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = filter;
        si.minFilter = filter;
        si.mipmapMode = mip;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.mipLodBias = bias;
        si.minLod = min_lod;
        si.maxLod = max_lod;
        si.compareEnable = compare ? VK_TRUE : VK_FALSE;
        si.compareOp = VK_COMPARE_OP_LESS;
        si.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        si.maxAnisotropy = max_aniso;
        if (vkCreateSampler(ctx.device, &si, nullptr, &sampler) != VK_SUCCESS)
            return false;

        QueryVertex verts[6]{};
        for (int i = 0; i < 6; ++i) {
            verts[i].pos[0] = kQuad[i].pos[0];
            verts[i].pos[1] = kQuad[i].pos[1];
            const float u = kQuad[i].uv[0];
            const float v = kQuad[i].uv[1];
            for (int k = 0; k < 3; ++k)
                verts[i].coord[k] = c.origin[k] + u * c.dx[k] + v * c.dy[k];
        }
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);

        VkDescriptorImageInfo ii{};
        ii.imageView = tex.view;
        ii.sampler = sampler;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = pipe.set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkClearValue clear{};
        clear.color.float32[0] = -99.0f;
        clear.color.float32[1] = -99.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kS, kS}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipe.pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipe.layout, 0, 1, &pipe.set, 0, nullptr);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &offset);
        vkCmdDraw(ctx.cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(ctx.cb);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kS, kS, 1};
        vkCmdCopyImageToBuffer(ctx.cb, target.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1,
                               &region);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo sub_info{};
        sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub_info.commandBufferCount = 1;
        sub_info.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &sub_info, VK_NULL_HANDLE);
        if (sr == VK_SUCCESS) sr = vkQueueWaitIdle(ctx.queue);
        if (sr != VK_SUCCESS) {
            std::fprintf(stderr, "queryLod %s: submit failed %d\n", name,
                         static_cast<int>(sr));
            cok = false;
        } else {
            void* rmap = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0,
                                 &rmap));
            const float* got = static_cast<const float*>(rmap);
            double got_x = 0.0, got_y = 0.0;
            bool exact = true;
            for (uint32_t p = 0; p < kS * kS; ++p) {
                const float gx = got[p * 4 + 0];
                const float gy = got[p * 4 + 1];
                if (p == 0) {
                    got_x = gx;
                    got_y = gy;
                }
                if (!(std::fabs(static_cast<double>(gx) - want_level) <=
                          5e-3 &&
                      std::fabs(static_cast<double>(gy) - want_lod) <=
                          5e-3))
                    exact = false;
            }
            vkUnmapMemory(ctx.device, rb_mem);
            if (!exact) {
                std::fprintf(stderr,
                             "queryLod %s: got level %.5f lod %.5f, want "
                             "level %.5f lod %.5f\n",
                             name, got_x, got_y, want_level, want_lod);
                cok = false;
            } else {
                std::printf("ok   OpImageQueryLod %s: level %.4f lod %.4f\n",
                            name, got_x, got_y);
            }
        }
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        return cok;
    };

    struct Case {
        const char* name;
        size_t pipe_index;
        const Image* tex;
        VkFilter filter;
        VkSamplerMipmapMode mip;
        float bias;
        float min_lod;
        float max_lod;
        bool compare;
        const Coords* coords;
        double want_lod;
        double want_level;
        bool aniso = false;
        float max_aniso = 1.0f;
    };
    const Case cases[] = {
        {"1D", 0, &tex1d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &c1d,
         1.0, 1.0},
        {"1DArray", 1, &tex1da, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &c1d,
         1.0, 1.0},
        {"2D nearest", 2, &tex2d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &c2d,
         1.0, 1.0},
        {"2D linear bias +0.75", 2, &tex2d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.75f, 0.0f, 3.0f, false, &c2d,
         1.75, 1.75},
        {"2D nearest bias +0.75", 2, &tex2d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.75f, 0.0f, 3.0f, false, &c2d,
         1.75, 2.0},
        {"2D linear minLod 2", 2, &tex2d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 2.0f, 3.0f, false, &c2d,
         1.0, 2.0},
        {"2D linear maxLod 1", 2, &tex2d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 1.0f, false, &cspan2,
         2.0, 1.0},
        {"2DArray", 3, &tex2da, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &c2d,
         1.0, 1.0},
        {"3D W-gradient", 4, &tex3d, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &c3d,
         kVolLod, 1.0},
        {"Cube", 5, &texcube, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &ccube,
         kCubeLod, 0.0},
        {"CubeArray", 6, &texcubear, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, false, &ccube,
         kCubeLod, 0.0},
        {"2DShadow", 7, &tex2dshadow, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, true, &c2d,
         1.0, 1.0},
        {"CubeArrayShadow", 8, &texcubearshadow, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0.0f, 3.0f, true, &ccube,
         kCubeLod, 0.0},
        // Anisotropic descriptor cases: the sampler limit selects the shared
        // minor-axis footprint when > 1; limit 1 and anisotropyEnable=false
        // keep the isotropic L-infinity path.  Bias, minLod/maxLod clamps and
        // nearest-vs-linear mip rounding apply after the footprint LOD.
        {"2D aniso limit1 isotropic", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso2d,
         2.0, 2.0, true, 1.0f},
        {"2D aniso-off max8 isotropic", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso2d,
         2.0, 2.0, false, 8.0f},
        {"2D aniso 8x minor-axis", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso2d,
         0.0, 0.0, true, 8.0f},
        {"2D aniso 2x minor-axis", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso2d,
         0.0, 0.0, true, 2.0f},
        {"2D aniso 4x minor-axis", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso2d,
         0.0, 0.0, true, 4.0f},
        {"2D aniso 8x linear bias +0.75", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.75f, 0.0f, 3.0f, false, &caniso2d,
         0.75, 0.75, true, 8.0f},
        {"2D aniso 8x nearest bias +0.75", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.75f, 0.0f, 3.0f, false, &caniso2d,
         0.75, 1.0, true, 8.0f},
        {"2D aniso 8x minLod 2", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 2.0f, 3.0f, false, &caniso2d,
         0.0, 2.0, true, 8.0f},
        {"2D aniso 8x maxLod 0", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 0.0f, false,
         &caniso2d_max, 1.0, 0.0, true, 8.0f},
        {"2D aniso 8x rotated", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &caniso_rot,
         kAnisoRotLod, 0.0, true, 8.0f},
        {"2DShadow aniso 8x minor-axis", 7, &tex2dshadow, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, true, &caniso2d,
         0.0, 0.0, true, 8.0f},
        {"3D aniso 8x W minor", 4, &tex3d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false,
         &caniso3d_w, -2.0, 0.0, true, 8.0f},
        {"3D aniso 8x UV minor", 4, &tex3d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false,
         &caniso3d_uv, 0.0, 0.0, true, 8.0f},
        {"Cube aniso 8x minor-axis", 5, &texcube, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false, &canisocube,
         kCubeAnisoLod, 0.0, true, 8.0f},
        {"2D aniso 8x rank1 zero minor", 2, &tex2d, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f, 0.0f, 3.0f, false,
         &caniso_rank1, -128.0, 0.0, true, 8.0f},
    };
    const char* case_filter = std::getenv("AURORA_VK_QUERYLOD_CASES");
    bool cases_ok = pipes_ok && vb && rb;
    if (cases_ok) {
        for (const Case& c : cases) {
            if (case_filter && *case_filter &&
                std::strstr(case_filter, c.name) == nullptr)
                continue;
            cases_ok = run_case(c.name, pipes[c.pipe_index], *c.tex, c.filter,
                                c.mip, c.bias, c.min_lod, c.max_lod,
                                c.compare, *c.coords, c.want_lod,
                                c.want_level, c.aniso, c.max_aniso) &&
                       cases_ok;
        }
    }
    EXPECT(cases_ok, "OpImageQueryLod shape/derivative cases");
    ok = ok && cases_ok;

    // Negative: flat-qualified coordinates have no interpolated gradient; the
    // shader compiler must reject the pipeline loudly.
    if (pipes_ok) {
        Pipeline bad{};
        VkResult bad_res = VK_SUCCESS;
        const bool made = create_query_lod_pipeline(
            ctx, rp, "query_lod_flat_bad", &bad, kS, &bad_res);
        EXPECT(!made && bad_res != VK_SUCCESS,
               "queryLod flat-qualified coordinate pipeline rejected loudly");
        if (!made && bad_res != VK_SUCCESS)
            std::printf("ok   OpImageQueryLod flat coordinate rejected "
                        "loudly (%d)\n", static_cast<int>(bad_res));
        destroy_pipeline(ctx, &bad);
        ok = ok && !made;
    }

    // Negative: sampler anisotropy above the advertised 8x limit is rejected
    // loudly at sampler creation and never reaches the queryLod lowering.
    {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = 9.0f;
        VkSampler bad = VK_NULL_HANDLE;
        const VkResult r_bad =
            vkCreateSampler(ctx.device, &si, nullptr, &bad);
        EXPECT(r_bad == VK_ERROR_FEATURE_NOT_PRESENT,
               "queryLod anisotropic limit above 8 rejected loudly");
        if (r_bad == VK_ERROR_FEATURE_NOT_PRESENT)
            std::printf("ok   OpImageQueryLod anisotropic limit >8 rejected "
                        "loudly\n");
        if (bad) vkDestroySampler(ctx.device, bad, nullptr);
        ok = ok && r_bad == VK_ERROR_FEATURE_NOT_PRESENT;
    }

    for (Pipeline& p : pipes) destroy_pipeline(ctx, &p);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &tex1d);
    destroy_image(ctx, &tex1da);
    destroy_image(ctx, &tex2d);
    destroy_image(ctx, &tex2da);
    destroy_image(ctx, &tex3d);
    destroy_image(ctx, &texcube);
    destroy_image(ctx, &texcubear);
    destroy_image(ctx, &tex2dshadow);
    destroy_image(ctx, &texcubearshadow);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

bool test_array(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kSize = 16;
    constexpr uint32_t kTex = 8;
    constexpr uint32_t kLayers = 3;
    constexpr uint32_t kMips = 3;
    constexpr size_t kCompOutBytes = 32 * 16;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxImageArrayLayers == 256,
           "maxImageArrayLayers advertises the 256-layer limit");
    VkImageFormatProperties ifp{};
    const VkImageUsageFlags array_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
               VK_IMAGE_TILING_LINEAR, array_usage, 0,
               &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256,
           "format properties advertise 256 array layers for sampled/transfer");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
               &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256,
           "colour-attachment format properties advertise 256 array layers");

    auto pixel = [](uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                    uint32_t c) -> uint8_t {
        const uint32_t v = 13u + layer * 71u + mip * 37u + x * 19u +
                           y * 29u + c * 53u + (((x + y) & 1u) ? 23u : 0u);
        return static_cast<uint8_t>(v & 0xFFu);
    };
    auto mip_dim = [](uint32_t mip) {
        return std::max(1u, kTex >> mip);
    };
    uint64_t layer_size = 0;
    for (uint32_t m = 0; m < kMips; ++m)
        layer_size += static_cast<uint64_t>(mip_dim(m)) * mip_dim(m) * 4;
    const uint64_t image_bytes = layer_size * kLayers;

    auto submit_cb = [&](const char* what) -> bool {
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        return true;
    };

    Image tex{};
    bool ok = create_image_array(ctx, &tex, kTex, kTex, kMips, kLayers,
                                 VK_FORMAT_R8G8B8A8_UNORM, array_usage,
                                 VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, kLayers);
    if (!ok) return false;

    // Dense layer-major layout: each layer holds its complete mip ladder.
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t m = 0; m < kMips; ++m) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, l};
            VkSubresourceLayout lay{};
            vkGetImageSubresourceLayout(ctx.device, tex.image, &sub, &lay);
            uint64_t mip_off = 0;
            for (uint32_t j = 0; j < m; ++j)
                mip_off += static_cast<uint64_t>(mip_dim(j)) * mip_dim(j) * 4;
            const uint32_t w = mip_dim(m);
            EXPECT(lay.offset == l * layer_size + mip_off &&
                       lay.rowPitch == w * 4 &&
                       lay.size == static_cast<uint64_t>(w) * w * 4 &&
                       lay.arrayPitch == layer_size &&
                       lay.depthPitch == layer_size,
                   "array subresource layout is tightly packed layer-major");
        }
    }
    std::printf("ok   array image layout: %u layers x %u mips, layer stride "
                "%llu bytes\n",
                kLayers, kMips, static_cast<unsigned long long>(layer_size));

    std::vector<std::vector<uint8_t>> mip_packed(kMips);
    std::vector<uint8_t> staging;
    std::vector<uint64_t> mip_off(kMips, 0);
    for (uint32_t m = 0; m < kMips; ++m) {
        const uint32_t w = mip_dim(m);
        mip_off[m] = staging.size();
        mip_packed[m].resize(static_cast<size_t>(kLayers) * w * w * 4);
        for (uint32_t l = 0; l < kLayers; ++l)
            for (uint32_t y = 0; y < w; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        mip_packed[m][((static_cast<size_t>(l) * w * w +
                                        y * w + x) * 4) + c] =
                            pixel(l, m, x, y, c);
        staging.insert(staging.end(), mip_packed[m].begin(),
                       mip_packed[m].end());
    }
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    VkBuffer stage = make_buffer(ctx, staging.size(),
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 &stage_mem);
    if (!stage) return false;
    {
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, stage_mem, 0, VK_WHOLE_SIZE, 0,
                             &map));
        std::memcpy(map, staging.data(), staging.size());
        vkUnmapMemory(ctx.device, stage_mem);
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    for (uint32_t m = 0; m < kMips; ++m) {
        const uint32_t w = mip_dim(m);
        VkBufferImageCopy r{};
        r.bufferOffset = mip_off[m];
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, kLayers};
        r.imageExtent = {w, w, 1};
        vkCmdCopyBufferToImage(ctx.cb, stage, tex.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    VkImageMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar.image = tex.image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, kLayers};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &bar);
    ok = ok && submit_cb("array upload submit");
    destroy_buffer(ctx, stage, stage_mem);

    // Per-layer/per-mip readback and one multi-layer readback.
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, image_bytes,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    if (!rb) return false;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    uint64_t boff = 0;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t m = 0; m < kMips; ++m) {
            const uint32_t w = mip_dim(m);
            VkBufferImageCopy r{};
            r.bufferOffset = boff;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            r.imageExtent = {w, w, 1};
            vkCmdCopyImageToBuffer(ctx.cb, tex.image, VK_IMAGE_LAYOUT_GENERAL,
                                   rb, 1, &r);
            boff += static_cast<uint64_t>(w) * w * 4;
        }
    }
    ok = ok && submit_cb("array per-layer readback submit");
    {
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, rb_mem, 0, VK_WHOLE_SIZE, 0, &map));
        const uint8_t* got = static_cast<const uint8_t*>(map);
        size_t off = 0;
        bool exact = true;
        for (uint32_t l = 0; l < kLayers; ++l) {
            for (uint32_t m = 0; m < kMips; ++m) {
                const uint32_t w = mip_dim(m);
                for (uint32_t y = 0; y < w; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        for (uint32_t c = 0; c < 4; ++c) {
                            const uint8_t want = pixel(l, m, x, y, c);
                            if (got[off++] != want) exact = false;
                        }
            }
        }
        vkUnmapMemory(ctx.device, rb_mem);
        EXPECT(exact, "array per-layer/mip readback matches upload");
        if (exact)
            std::printf("ok   array transfer readback: %llu bytes across %u "
                        "layers x %u mips\n",
                        static_cast<unsigned long long>(image_bytes), kLayers,
                        kMips);
        ok = ok && exact;
    }
    {
        const uint64_t mip0_bytes =
            static_cast<uint64_t>(kLayers) * kTex * kTex * 4;
        VkDeviceMemory ml_mem = VK_NULL_HANDLE;
        VkBuffer ml = make_buffer(ctx, mip0_bytes,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &ml_mem);
        if (!ml) return false;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy r{};
        r.bufferOffset = 0;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers};
        r.imageExtent = {kTex, kTex, 1};
        vkCmdCopyImageToBuffer(ctx.cb, tex.image, VK_IMAGE_LAYOUT_GENERAL, ml,
                               1, &r);
        ok = ok && submit_cb("array multi-layer readback submit");
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, ml_mem, 0, VK_WHOLE_SIZE, 0, &map));
        const bool exact =
            std::memcmp(map, mip_packed[0].data(), mip_packed[0].size()) == 0;
        vkUnmapMemory(ctx.device, ml_mem);
        EXPECT(exact, "array layerCount=3 readback matches packed slices");
        if (exact)
            std::printf("ok   array multi-layer copy: region layerCount=3 "
                        "-> %llu dense bytes\n",
                        static_cast<unsigned long long>(mip0_bytes));
        ok = ok && exact;
        destroy_buffer(ctx, ml, ml_mem);
    }
    // Transition the sampled array image to SHADER_READ_ONLY_OPTIMAL.
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &bar);
    ok = ok && submit_cb("array sample transition submit");
    destroy_buffer(ctx, rb, rb_mem);

    // ---- layered integer texelFetch (usampler2DArray/isampler2DArray) with
    // ---- a baseArrayLayer=1, layerCount=2 subset view.
    auto int_pixel = [](uint32_t layer, uint32_t x, uint32_t y,
                        uint32_t c) -> uint8_t {
        return static_cast<uint8_t>((layer * 67u + x * 11u + y * 17u +
                                     c * 31u + 5u) & 0xFFu);
    };
    const uint32_t kIntW = 8, kIntH = 4;
    std::vector<uint8_t> int_data(static_cast<size_t>(kLayers) * kIntW *
                                  kIntH * 4);
    for (uint32_t l = 0; l < kLayers; ++l)
        for (uint32_t y = 0; y < kIntH; ++y)
            for (uint32_t x = 0; x < kIntW; ++x)
                for (uint32_t c = 0; c < 4; ++c)
                    int_data[((static_cast<size_t>(l) * kIntW * kIntH +
                               y * kIntW + x) * 4) + c] =
                        int_pixel(l, x, y, c);
    Image itex_u{}, itex_i{};
    ok = ok && create_image_array(ctx, &itex_u, kIntW, kIntH, 1, kLayers,
                                  VK_FORMAT_R8G8B8A8_UINT, array_usage,
                                  VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, kLayers);
    ok = ok && create_image_array(ctx, &itex_i, kIntW, kIntH, 1, kLayers,
                                  VK_FORMAT_R8G8B8A8_SINT, array_usage,
                                  VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, kLayers);
    VkImageView sub_u = VK_NULL_HANDLE, sub_i = VK_NULL_HANDLE;
    {
        VkDeviceMemory is_mem = VK_NULL_HANDLE;
        VkBuffer is_buf = make_buffer(ctx, int_data.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      &is_mem);
        if (!is_buf) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, is_mem, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, int_data.data(), int_data.size());
        vkUnmapMemory(ctx.device, is_mem);
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy r{};
        r.bufferOffset = 0;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, kLayers};
        r.imageExtent = {kIntW, kIntH, 1};
        vkCmdCopyBufferToImage(ctx.cb, is_buf, itex_u.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        vkCmdCopyBufferToImage(ctx.cb, is_buf, itex_i.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        for (Image* img : {&itex_u, &itex_i}) {
            VkImageMemoryBarrier b2{};
            b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b2.image = img->image;
            b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                   kLayers};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b2);
        }
        ok = ok && submit_cb("integer array upload submit");
        destroy_buffer(ctx, is_buf, is_mem);
    }
    for (Image* img : {&itex_u, &itex_i}) {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = img->image ? (img == &itex_u
                                      ? VK_FORMAT_R8G8B8A8_UINT
                                      : VK_FORMAT_R8G8B8A8_SINT)
                               : VK_FORMAT_UNDEFINED;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2};
        VkImageView* dst = img == &itex_u ? &sub_u : &sub_i;
        VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, dst));
    }
    VkSampler ismp = VK_NULL_HANDLE;
    ok = ok && create_int_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                  &ismp);
    VkDeviceMemory comp_mem = VK_NULL_HANDLE;
    VkBuffer comp_buf = make_buffer(ctx, kCompOutBytes,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    &comp_mem);
    if (!comp_buf) return false;
    std::vector<uint8_t> out_all;
    for (int is_signed = 0; is_signed < 2; ++is_signed) {
        IntPipeline ip{};
        const char* spv = is_signed ? "array_fetch_i.spv" : "array_fetch.spv";
        ok = ok && create_int_pipeline(ctx, spv, &ip);
        if (!ok) break;
        update_int_desc(ctx, ip, is_signed ? sub_i : sub_u, ismp, comp_buf,
                        kCompOutBytes);
        VkResult sr = VK_SUCCESS;
        ok = ok && dispatch_int(ctx, ip, &sr);
        EXPECT(sr == VK_SUCCESS, "array integer fetch dispatch");
        std::vector<uint8_t> got(kCompOutBytes, 0);
        {
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, comp_mem, 0, VK_WHOLE_SIZE, 0,
                                 &map));
            std::memcpy(got.data(), map, kCompOutBytes);
            vkUnmapMemory(ctx.device, comp_mem);
        }
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t x = i & 7u;
            const uint32_t y = (i >> 3) & 3u;
            const uint32_t layer = 1u + (i & 1u);  // view baseArrayLayer=1
            for (uint32_t c = 0; c < 4; ++c) {
                const uint8_t b = int_pixel(layer, x, y, c);
                const uint32_t w = is_signed
                    ? static_cast<uint32_t>(static_cast<int32_t>(
                          static_cast<int8_t>(b)))
                    : static_cast<uint32_t>(b);
                uint32_t g = 0;
                std::memcpy(&g, got.data() + i * 16 + c * 4, 4);
                if (g != w) ++mismatches;
            }
        }
        EXPECT(mismatches == 0, "array integer fetch matches CPU reference");
        if (mismatches == 0)
            std::printf("ok   array %s 2D_ARRAY subset view texelFetch: "
                        "32/32 records exact\n",
                        is_signed ? "RGBA8_SINT" : "RGBA8_UINT");
        ok = ok && mismatches == 0;
        out_all.insert(out_all.end(), got.begin(), got.end());
        destroy_int_pipeline(ctx, &ip);
    }
    destroy_buffer(ctx, comp_buf, comp_mem);
    if (ismp) vkDestroySampler(ctx.device, ismp, nullptr);
    if (sub_u) vkDestroyImageView(ctx.device, sub_u, nullptr);
    if (sub_i) vkDestroyImageView(ctx.device, sub_i, nullptr);
    destroy_image(ctx, &itex_u);
    destroy_image(ctx, &itex_i);

    // ---- graphics: nearest, linear and trilinear/mip sampling of the array.
    VkRenderPass rp = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    Image target{};
    ok = ok && create_image_format(ctx, &target, kSize, kSize,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kSize);
    Pipeline pipe{};
    ok = ok && create_texture_pipeline(ctx, rp, "array_sample", &pipe, kSize);
    VkDeviceMemory rbmem = VK_NULL_HANDLE;
    VkBuffer rb16 = make_buffer(ctx, kSize * kSize * 4ull,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rbmem);
    if (!rb16) return false;
    if (!ok) return false;

    auto texf = [&](uint32_t layer, uint32_t mip, int x, int y,
                    uint32_t c) -> float {
        const int w = static_cast<int>(mip_dim(mip));
        x = std::min(std::max(x, 0), w - 1);
        y = std::min(std::max(y, 0), w - 1);
        return static_cast<float>(pixel(layer, mip,
                                        static_cast<uint32_t>(x),
                                        static_cast<uint32_t>(y), c));
    };
    auto cpu_sample = [&](uint32_t layer, uint32_t mip, float u, float v,
                          bool linear, float out[4]) {
        u = wrap_coord_mode(u, 0);
        v = wrap_coord_mode(v, 0);
        const float w = static_cast<float>(mip_dim(mip));
        if (!linear) {
            const int x = static_cast<int>(std::floor(u * w));
            const int y = static_cast<int>(std::floor(v * w));
            for (uint32_t c = 0; c < 4; ++c) out[c] = texf(layer, mip, x, y, c);
            return;
        }
        const float fx = u * w - 0.5f;
        const float fy = v * w - 0.5f;
        const float x0f = std::floor(fx);
        const float y0f = std::floor(fy);
        const float tx = fx - x0f;
        const float ty = fy - y0f;
        const int x0 = static_cast<int>(x0f), y0 = static_cast<int>(y0f);
        for (uint32_t c = 0; c < 4; ++c) {
            const float top = lerp(texf(layer, mip, x0, y0, c),
                                   texf(layer, mip, x0 + 1, y0, c), tx);
            const float bot = lerp(texf(layer, mip, x0, y0 + 1, c),
                                   texf(layer, mip, x0 + 1, y0 + 1, c), tx);
            out[c] = lerp(top, bot, ty);
        }
    };

    struct SampleCase {
        const char* name;
        float span;
        VkFilter filter;
        VkSamplerMipmapMode mipmode;
        float bias;
        int tolerance;
        bool trilinear;
    } sample_cases[] = {
        {"array nearest level0", 1.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0, false},
        {"array linear level0", 1.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 1, false},
        {"array trilinear mip blend", 4.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, -0.5f, 2, true},
    };
    std::vector<uint8_t> nearest_image;
    for (const SampleCase& sc : sample_cases) {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
            verts[i].uv[0] *= sc.span;
            verts[i].uv[1] *= sc.span;
        }
        VkDeviceMemory vb_mem = VK_NULL_HANDLE;
        VkBuffer vb = make_buffer(ctx, sizeof verts,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                  &vb_mem);
        if (!vb) return false;
        void* vb_map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0,
                             &vb_map));
        std::memcpy(vb_map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = sc.filter;
        si.minFilter = sc.filter;
        si.mipmapMode = sc.mipmode;
        si.addressModeU = si.addressModeV = si.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.mipLodBias = sc.bias;
        si.minLod = 0.0f;
        si.maxLod = 3.0f;
        VkSampler sampler = VK_NULL_HANDLE;
        ok = ok && vkCreateSampler(ctx.device, &si, nullptr, &sampler) ==
                       VK_SUCCESS;
        std::vector<uint8_t> got;
        if (ok)
            ok = draw_textured(ctx, &pipe, rp, fb, target, tex, sampler, vb,
                               rb16, rbmem, &got, nullptr, kSize);
        std::vector<uint8_t> want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            const uint32_t layer = static_cast<uint32_t>(
                std::floor((static_cast<float>(py) + 0.5f) * 0.1875f));
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, sc.span, sc.span);
                float c0[4] = {0, 0, 0, 0};
                if (sc.trilinear) {
                    float a[4], b[4];
                    cpu_sample(layer, 0, uv.u, uv.v, true, a);
                    cpu_sample(layer, 1, uv.u, uv.v, true, b);
                    for (int c = 0; c < 4; ++c) c0[c] = 0.5f * (a[c] + b[c]);
                } else {
                    cpu_sample(layer, 0, uv.u, uv.v, sc.filter == VK_FILTER_LINEAR,
                               c0);
                }
                for (int c = 0; c < 4; ++c)
                    want[(py * kSize + px) * 4 + c] =
                        static_cast<uint8_t>(std::min(
                            255.0f, std::max(0.0f, std::floor(c0[c] + 0.5f))));
            }
        }
        uint32_t mismatches = 0;
        if (ok)
            ok = compare_images(got, want, sc.tolerance, sc.name, &mismatches) &&
                 ok;
        EXPECT(mismatches == 0, sc.name);
        if (ok && mismatches == 0)
            std::printf("ok   %s: %u/%u pixels match the CPU reference\n",
                        sc.name, kSize * kSize, kSize * kSize);
        if (sc.filter == VK_FILTER_NEAREST) nearest_image = got;
        out_all.insert(out_all.end(), got.begin(), got.end());
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_buffer(ctx, vb, vb_mem);
    }
    if (nearest_image.size() == kSize * kSize * 4) {
        auto band = [&](uint32_t y) {
            return std::array<uint8_t, 4>{
                nearest_image[(y * kSize + 4) * 4 + 0],
                nearest_image[(y * kSize + 4) * 4 + 1],
                nearest_image[(y * kSize + 4) * 4 + 2],
                nearest_image[(y * kSize + 4) * 4 + 3]};
        };
        const auto a = band(2), b = band(7), c = band(13);
        EXPECT(a != b && b != c && a != c,
               "array bands sample distinct per-layer content");
        if (a != b && b != c && a != c)
            std::printf("ok   array layer bands distinct: 0=(%u,%u,%u,%u) "
                        "1=(%u,%u,%u,%u) 2=(%u,%u,%u,%u)\n",
                        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
                        c[0], c[1], c[2], c[3]);
    }

    // ---- sampled 2D_ARRAY views with baseMipLevel > 0 / levelCount subset --
    {
        auto make_sub_view = [&](uint32_t mip_base, uint32_t mip_levels,
                                 uint32_t layer_base, uint32_t layer_count,
                                 VkImageView* out) -> VkResult {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip_base,
                                   mip_levels, layer_base, layer_count};
            return vkCreateImageView(ctx.device, &vi, nullptr, out);
        };
        VkImageView sub_view = VK_NULL_HANDLE;
        VkImageView sub_single = VK_NULL_HANDLE;
        const VkResult vr1 = make_sub_view(1, 2, 1, 2, &sub_view);
        const VkResult vr2 = make_sub_view(1, 1, 2, 1, &sub_single);
        EXPECT(vr1 == VK_SUCCESS && vr2 == VK_SUCCESS,
               "sampled 2D_ARRAY baseMip=1 mip/layer subsets accepted");
        if (vr1 == VK_SUCCESS && vr2 == VK_SUCCESS)
            std::printf("ok   sampled 2D_ARRAY views: baseMip=1 "
                        "levelCount=2/baseLayer=1/layerCount=2 and "
                        "baseMip=1 levelCount=1/baseLayer=2 accepted\n");
        ok = ok && vr1 == VK_SUCCESS && vr2 == VK_SUCCESS;

        auto run_base_draw = [&](const char* name, VkImageView view,
                                 uint32_t layer_base,
                                 uint32_t layer_span) -> bool {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.minLod = 0.0f;
            si.maxLod = 15.0f;
            VkSampler smp = VK_NULL_HANDLE;
            bool g = vkCreateSampler(ctx.device, &si, nullptr, &smp) ==
                     VK_SUCCESS;
            Image wrapped = tex;
            wrapped.view = view;
            VkDeviceMemory bvb_mem = VK_NULL_HANDLE;
            VkBuffer bvb = make_buffer(ctx, sizeof kQuad,
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                       &bvb_mem);
            g = g && bvb != VK_NULL_HANDLE;
            if (g) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, bvb_mem, 0, VK_WHOLE_SIZE,
                                     0, &map));
                std::memcpy(map, kQuad, sizeof kQuad);
                vkUnmapMemory(ctx.device, bvb_mem);
            }
            std::vector<uint8_t> got;
            if (g)
                g = draw_textured(ctx, &pipe, rp, fb, target, wrapped, smp,
                                  bvb, rb16, rbmem, &got, nullptr, kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                const uint32_t raw_layer = static_cast<uint32_t>(
                    std::floor((static_cast<float>(py) + 0.5f) * 0.1875f));
                const uint32_t view_layer = std::min(raw_layer, layer_span - 1);
                const uint32_t layer = layer_base + view_layer;
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    float c0[4] = {0, 0, 0, 0};
                    cpu_sample(layer, 1, uv.u, uv.v, false, c0);
                    for (int c = 0; c < 4; ++c)
                        want[(py * kSize + px) * 4 + c] =
                            static_cast<uint8_t>(std::min(
                                255.0f, std::max(0.0f,
                                                 std::floor(c0[c] + 0.5f))));
                }
            }
            uint32_t mismatches = 0;
            if (g)
                g = compare_images(got, want, 0, name, &mismatches) &&
                    mismatches == 0;
            EXPECT(g && mismatches == 0, name);
            if (g && mismatches == 0) {
                std::printf("ok   %s: %u/%u pixels match underlying mip 1\n",
                            name, kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && g && mismatches == 0;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
            destroy_buffer(ctx, bvb, bvb_mem);
            return g && mismatches == 0;
        };
        if (vr1 == VK_SUCCESS)
            run_base_draw("2D_ARRAY baseMip=1 levelCount=2 nearest",
                          sub_view, 1, 2);
        if (vr2 == VK_SUCCESS)
            run_base_draw("2D_ARRAY baseMip=1 levelCount=1 nearest",
                          sub_single, 2, 1);

        // Query / explicit-LOD / texelFetch relative semantics on the same
        // baseMip=1 levelCount=2 baseLayer=1 layerCount=2 view.
        if (vr1 == VK_SUCCESS) {
            IntPipeline qp{};
            bool qok = create_int_pipeline(ctx, "view_base_mip_array.spv", &qp);
            VkSampler qs = VK_NULL_HANDLE;
            if (qok) {
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = si.minFilter = VK_FILTER_NEAREST;
                si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                si.addressModeU = si.addressModeV = si.addressModeW =
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.minLod = 0.0f;
                si.maxLod = 15.0f;
                qok = vkCreateSampler(ctx.device, &si, nullptr, &qs) ==
                      VK_SUCCESS;
            }
            VkDeviceMemory qm = VK_NULL_HANDLE;
            VkBuffer qb = make_buffer(ctx, kCompOutBytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &qm);
            qok = qok && qb != VK_NULL_HANDLE;
            if (qok) {
                update_int_desc(ctx, qp, sub_view, qs, qb, kCompOutBytes);
                VkResult sr = VK_SUCCESS;
                qok = dispatch_int(ctx, qp, &sr) && sr == VK_SUCCESS;
            }
            if (qok) {
                std::vector<uint8_t> got(kCompOutBytes, 0);
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, qm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(got.data(), map, kCompOutBytes);
                vkUnmapMemory(ctx.device, qm);
                auto word = [&](uint32_t lane, uint32_t c) -> uint32_t {
                    uint32_t w = 0;
                    std::memcpy(&w, got.data() + lane * 16 + c * 4, 4);
                    return w;
                };
                auto fword = [&](uint32_t lane, uint32_t c) -> float {
                    const uint32_t w = word(lane, c);
                    float f = 0.0f;
                    std::memcpy(&f, &w, 4);
                    return f;
                };
                bool exact = word(0, 0) == 2u && word(0, 1) == 0u &&
                             word(0, 2) == 0u && word(0, 3) == 0u;
                exact = exact && word(1, 0) == 4u && word(1, 1) == 4u &&
                        word(1, 2) == 2u && word(1, 3) == 0u;
                exact = exact && word(2, 0) == 2u && word(2, 1) == 2u &&
                        word(2, 2) == 2u && word(2, 3) == 0u;
                auto check_lane = [&](uint32_t lane, uint32_t layer,
                                      uint32_t mip, uint32_t x, uint32_t y) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        const float want =
                            static_cast<float>(pixel(layer, mip, x, y, c)) /
                            255.0f;
                        if (std::fabs(fword(lane, c) - want) > 1e-6f)
                            exact = false;
                    }
                };
                check_lane(3, 2, 1, 2, 2);  // textureLod lod0 layer1
                check_lane(4, 2, 2, 1, 1);  // textureLod lod1 layer1
                check_lane(5, 1, 1, 1, 0);  // texelFetch lod0 layer0
                check_lane(6, 2, 2, 0, 1);  // texelFetch lod1 layer1
                check_lane(7, 1, 2, 1, 1);  // lod 5 clamps to view level 1
                EXPECT(exact,
                       "baseMip=1 view queries/LOD/fetch relative semantics");
                if (exact)
                    std::printf("ok   baseMip=1 view query/LOD/fetch: "
                                "Levels=2 SizeLod0=4x4x2 SizeLod1=2x2x2 and "
                                "5 sampled/fetched lanes exact\n");
                qok = exact;
            }
            ok = ok && qok;
            destroy_int_pipeline(ctx, &qp);
            destroy_buffer(ctx, qb, qm);
            if (qs) vkDestroySampler(ctx.device, qs, nullptr);
        }
        if (sub_view) vkDestroyImageView(ctx.device, sub_view, nullptr);
        if (sub_single) vkDestroyImageView(ctx.device, sub_single, nullptr);
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(out_all.data()),
                  static_cast<std::streamsize>(out_all.size()));
        ok = static_cast<bool>(out);
    }

    // ---- negative matrix: cube/3D, flags, layer counts, view mismatch,
    // ---- attachment/storage/multisample arrays and shader/view mismatches.
    {
        auto expect_image_fail = [&](const char* what, VkImageType type,
                                     uint32_t layers, VkSampleCountFlagBits
                                         samples,
                                     VkImageCreateFlags flags,
                                     VkImageUsageFlags usage,
                                     VkFormat fmt) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = type;
            ii.format = fmt;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = layers;
            ii.samples = samples;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = usage;
            ii.flags = flags;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        const VkImageType k2D = VK_IMAGE_TYPE_2D;
        const VkImageUsageFlags base_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        expect_image_fail("cube flag with 5 layers", k2D, 5,
                          VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
                          VK_FORMAT_R8G8B8A8_UNORM);
        expect_image_fail("3D image type BC6H compressed",
                          VK_IMAGE_TYPE_3D, 1, VK_SAMPLE_COUNT_1_BIT, 0,
                          base_usage, VK_FORMAT_BC6H_UFLOAT_BLOCK);
        expect_image_fail("2D_ARRAY_COMPATIBLE flag", k2D, 3,
                          VK_SAMPLE_COUNT_1_BIT,
                          VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, base_usage,
                          VK_FORMAT_R8G8B8A8_UNORM);
        expect_image_fail("arrayLayers 0", k2D, 0, VK_SAMPLE_COUNT_1_BIT, 0,
                          base_usage, VK_FORMAT_R8G8B8A8_UNORM);
        expect_image_fail("arrayLayers 257", k2D, 257, VK_SAMPLE_COUNT_1_BIT, 0,
                          base_usage, VK_FORMAT_R8G8B8A8_UNORM);
        // Sampled/transfer multisampled 2D-array images are valid image
        // creations (sampling/render operations remain bounded by the
        // descriptor/render-pass validation paths).
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 2;
            ii.samples = VK_SAMPLE_COUNT_4_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = base_usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r == VK_SUCCESS,
                   "multisampled sampled/transfer array image accepted");
        }
        // 2D array images may declare colour/depth attachment usage at
        // creation time (CTS object-management image_2d); layered render
        // targets still reject arrayLayers != 1 at framebuffer/dynamic
        // rendering time.
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 2;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(r == VK_SUCCESS,
                   "array colour attachment usage is allowed at image create");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }
        expect_image_fail("array storage usage", k2D, 2,
                          VK_SAMPLE_COUNT_1_BIT, 0,
                          VK_IMAGE_USAGE_STORAGE_BIT,
                          VK_FORMAT_R8G8B8A8_UNORM);

        auto expect_view_fail = [&](const char* what, VkImageViewType vt,
                                    uint32_t base, uint32_t count,
                                    uint32_t levels,
                                    uint32_t mip_base = 0) -> bool {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = vt;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip_base, levels,
                                   base, count};
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImageView(ctx.device, &vi, nullptr, &v);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        expect_view_fail("cube image view", VK_IMAGE_VIEW_TYPE_CUBE, 0, 1, 1);
        expect_view_fail("cube-array image view", VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                         0, 6, 1);
        expect_view_fail("3D image view", VK_IMAGE_VIEW_TYPE_3D, 0, 1, 1);
        expect_view_fail("2D_ARRAY view base layer out of range",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 3, 1, kMips);
        expect_view_fail("2D_ARRAY view layerCount overrun",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 2, 2, kMips);
        expect_view_fail("2D_ARRAY view layerCount 0",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 0, kMips);
        expect_view_fail("2D_ARRAY view base mip out of range",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 3, 1, kMips);
        expect_view_fail("2D_ARRAY view mip range overrun",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 3, kMips, 1);
        expect_view_fail("2D_ARRAY view zero levelCount at base mip",
                         VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 3, 0, 1);
        expect_view_fail("2D view with layerCount 2", VK_IMAGE_VIEW_TYPE_2D, 0,
                         2, kMips);
        expect_view_fail("2D view with layer base 3", VK_IMAGE_VIEW_TYPE_2D, 3,
                         1, 1);
        {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 1, 2};
            VkImageView good = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImageView(ctx.device, &vi, nullptr, &good);
            EXPECT(r == VK_SUCCESS, "2D_ARRAY subset view accepted");
            if (good) vkDestroyImageView(ctx.device, good, nullptr);
            if (r == VK_SUCCESS)
                std::printf("ok   2D_ARRAY subset view (baseArrayLayer=1, "
                            "layerCount=2) accepted\n");
        }

        auto expect_dispatch_reject = [&](const char* name, const char* spv,
                                          VkFormat fmt,
                                          VkImageViewType vt,
                                          uint32_t count) -> bool {
            Ctx n;
            if (!n.init(false)) {
                EXPECT(false, name);
                n.destroy();
                return false;
            }
            Image img{};
            bool good = create_image_array(n, &img, kIntW, kIntH, 1, kLayers,
                                           fmt, array_usage, vt, 0, count);
            VkSampler smp = VK_NULL_HANDLE;
            good = good && create_int_sampler(
                               n, VK_FILTER_NEAREST,
                               VK_SAMPLER_MIPMAP_MODE_NEAREST,
                               VK_BORDER_COLOR_INT_TRANSPARENT_BLACK, &smp);
            VkDeviceMemory om = VK_NULL_HANDLE;
            VkBuffer ob = make_buffer(n, kCompOutBytes,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &om);
            IntPipeline ip{};
            good = good && ob != VK_NULL_HANDLE &&
                   create_int_pipeline(n, spv, &ip);
            if (good) {
                update_int_desc(n, ip, img.view, smp, ob, kCompOutBytes);
                VkResult sr = VK_SUCCESS;
                dispatch_int(n, ip, &sr);
                EXPECT(sr != VK_SUCCESS, name);
                if (sr != VK_SUCCESS)
                    std::printf("ok   %s rejected loudly (VkResult %d)\n", name,
                                static_cast<int>(sr));
                good = sr != VK_SUCCESS;
            } else {
                EXPECT(false, name);
                good = false;
            }
            destroy_int_pipeline(n, &ip);
            destroy_buffer(n, ob, om);
            if (smp) vkDestroySampler(n.device, smp, nullptr);
            destroy_image(n, &img);
            n.destroy();
            return good;
        };
        ok = ok && expect_dispatch_reject(
                       "sampler2DArray with 2D view rejected", "array_fetch.spv",
                       VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_VIEW_TYPE_2D, 1);
        ok = ok && expect_dispatch_reject(
                       "sampler2D with 2D_ARRAY view rejected",
                       "integer_fetch_u.spv", VK_FORMAT_R8G8B8A8_UINT,
                       VK_IMAGE_VIEW_TYPE_2D_ARRAY, kLayers);
    }

    destroy_pipeline(ctx, &pipe);
    destroy_buffer(ctx, rb16, rbmem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &target);
    destroy_image(ctx, &tex);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}


// ---------------------------------------------------------------------------
// G6.6k: bounded cube / cube-array texture Vulkan test (host RefBackend + RTL).
// ---------------------------------------------------------------------------
bool test_cube(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kSize = 16;
    constexpr uint32_t kTexDim = 8;
    constexpr uint32_t kMips = 3;
    constexpr uint32_t kCubeLayers = 6;
    constexpr uint32_t kArrayLayers = 12;
    const VkImageUsageFlags cube_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxImageDimensionCube == 4096,
           "maxImageDimensionCube advertises the 4096 cube limit");
    {
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(qf2.features.imageCubeArray == VK_TRUE,
               "imageCubeArray feature advertised");
        if (qf2.features.imageCubeArray == VK_TRUE)
            std::printf("ok   imageCubeArray feature advertised\n");
    }
    EXPECT(props.limits.maxImageArrayLayers == 256,
           "maxImageArrayLayers remains the 256-layer limit");
    VkImageFormatProperties ifp{};
    const VkResult cube_query = vkGetPhysicalDeviceImageFormatProperties(
        ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_LINEAR, cube_usage,
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp);
    EXPECT(cube_query == VK_SUCCESS && ifp.maxArrayLayers == 60,
           "cube format properties advertise 60 face layers");
    const VkResult cube_attach_query =
        vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp);
    EXPECT(cube_attach_query == VK_SUCCESS &&
               ifp.maxArrayLayers == 60,
           "cube format properties accept colour-attachment usage");

    auto cube_pixel = [](uint32_t layer, uint32_t mip, uint32_t x, uint32_t y,
                         uint32_t c) -> uint8_t {
        const uint32_t v = 17u + layer * 29u + mip * 11u + x * 7u + y * 5u +
                           c * 47u;
        return static_cast<uint8_t>(v & 0xFFu);
    };
    auto mip_dim = [](uint32_t mip) {
        return std::max(1u, kTexDim >> mip);
    };
    uint64_t layer_size = 0;
    for (uint32_t m = 0; m < kMips; ++m)
        layer_size += static_cast<uint64_t>(mip_dim(m)) * mip_dim(m) * 4;
    auto mip_off_bytes = [&](uint32_t m) {
        uint64_t off = 0;
        for (uint32_t j = 0; j < m; ++j)
            off += static_cast<uint64_t>(mip_dim(j)) * mip_dim(j) * 4;
        return off;
    };

    auto submit_cb = [&](const char* what) -> bool {
        VkResult er = vkEndCommandBuffer(ctx.cb);
        if (er != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        return true;
    };

    Image cube{}, carray{};
    bool ok = create_image_array(ctx, &cube, kTexDim, kTexDim, kMips,
                                 kCubeLayers, VK_FORMAT_R8G8B8A8_UNORM,
                                 cube_usage, VK_IMAGE_VIEW_TYPE_CUBE, 0,
                                 kCubeLayers, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    ok = ok && create_image_array(ctx, &carray, kTexDim, kTexDim, kMips,
                                  kArrayLayers, VK_FORMAT_R8G8B8A8_UNORM,
                                  cube_usage, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                                  0, kArrayLayers,
                                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    if (!ok) return false;

    // Layer-major face layout matches the 2D-array contract (each face has a
    // complete packed mip ladder at layer * layer_size).
    bool layout_ok = true;
    for (uint32_t l = 0; l < kArrayLayers; ++l) {
        for (uint32_t m = 0; m < kMips; ++m) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, l};
            VkSubresourceLayout lay{};
            vkGetImageSubresourceLayout(ctx.device, carray.image, &sub, &lay);
            const uint32_t w = mip_dim(m);
            if (lay.offset != l * layer_size + mip_off_bytes(m) ||
                lay.rowPitch != static_cast<uint64_t>(w) * 4 ||
                lay.size != static_cast<uint64_t>(w) * w * 4 ||
                lay.arrayPitch != layer_size ||
                lay.depthPitch != layer_size)
                layout_ok = false;
        }
    }
    EXPECT(layout_ok, "cube/cube-array subresource layout is layer-major");
    if (layout_ok)
        std::printf("ok   cube image layout: %u faces x %u mips, layer stride "
                    "%llu bytes\n", kArrayLayers, kMips,
                    static_cast<unsigned long long>(layer_size));

    auto upload_layers = [&](Image& img, uint32_t layers) -> bool {
        std::vector<uint8_t> staging;
        std::vector<uint64_t> offsets(kMips, 0);
        for (uint32_t m = 0; m < kMips; ++m) {
            const uint32_t w = mip_dim(m);
            offsets[m] = staging.size();
            for (uint32_t l = 0; l < layers; ++l)
                for (uint32_t y = 0; y < w; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            staging.push_back(cube_pixel(l, m, x, y, c));
        }
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, staging.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, staging.data(), staging.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (uint32_t m = 0; m < kMips; ++m) {
            const uint32_t w = mip_dim(m);
            VkBufferImageCopy r{};
            r.bufferOffset = offsets[m];
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
            r.imageExtent = {w, w, 1};
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        }
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
        bar.image = img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0,
                                layers};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);
        const bool submitted = submit_cb("cube upload submit");
        destroy_buffer(ctx, sb, sm);
        return submitted;
    };
    ok = ok && upload_layers(cube, kCubeLayers);
    ok = ok && upload_layers(carray, kArrayLayers);

    auto readback_layers = [&](Image& img, uint32_t base, uint32_t layers,
                               uint32_t mip, uint32_t mip_count) -> bool {
        const uint32_t w = mip_dim(mip);
        const uint64_t bytes = static_cast<uint64_t>(layers) * w * w * 4;
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rb = make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  &rm);
        if (!rb) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, base, layers};
        r.imageExtent = {w, w, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL, rb,
                               1, &r);
        const bool submitted = submit_cb("cube readback submit");
        bool exact = submitted;
        if (exact) {
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map));
            const uint8_t* got = static_cast<const uint8_t*>(map);
            size_t off = 0;
            for (uint32_t l = 0; l < layers && exact; ++l)
                for (uint32_t y = 0; y < w && exact; ++y)
                    for (uint32_t x = 0; x < w && exact; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            if (got[off++] !=
                                cube_pixel(base + l, mip, x, y, c))
                                exact = false;
            vkUnmapMemory(ctx.device, rm);
        }
        destroy_buffer(ctx, rb, rm);
        (void)mip_count;
        return exact;
    };
    bool read_ok = readback_layers(cube, 0, kCubeLayers, 0, kMips);
    EXPECT(read_ok, "cube transfer readback matches upload (6 faces)");
    if (read_ok)
        std::printf("ok   cube transfer readback: %u faces x %llu bytes "
                    "exact\n", kCubeLayers,
                    static_cast<unsigned long long>(layer_size));
    bool array_read_ok = readback_layers(carray, 6, kCubeLayers, 0, kMips);
    EXPECT(array_read_ok,
           "cube array subset readback matches baseArrayLayer=6");
    if (array_read_ok)
        std::printf("ok   cube array transfer/readback: baseArrayLayer=6 "
                    "layerCount=6 exact\n");
    ok = ok && read_ok && array_read_ok;

    // Positive view matrix: 2D face, 2D_ARRAY, subset CUBE/CUBE_ARRAY.
    auto make_view = [&](Image& img, VkImageViewType vt, uint32_t base,
                         uint32_t count, uint32_t levels, VkImageView* out,
                         uint32_t mip_base = 0) -> VkResult {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img.image;
        vi.viewType = vt;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip_base, levels,
                               base, count};
        return vkCreateImageView(ctx.device, &vi, nullptr, out);
    };
    {
        VkImageView face_view = VK_NULL_HANDLE, arr_view = VK_NULL_HANDLE;
        VkImageView sub_cube_array = VK_NULL_HANDLE, sub_cube = VK_NULL_HANDLE;
        VkResult r1 = make_view(cube, VK_IMAGE_VIEW_TYPE_2D, 3, 1, kMips,
                                &face_view);
        VkResult r2 = make_view(cube, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0,
                                kCubeLayers, kMips, &arr_view);
        VkResult r3 = make_view(carray, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6,
                                kCubeLayers, kMips, &sub_cube_array);
        VkResult r4 = make_view(carray, VK_IMAGE_VIEW_TYPE_CUBE, 6,
                                kCubeLayers, kMips, &sub_cube);
        EXPECT(r1 == VK_SUCCESS && r2 == VK_SUCCESS &&
                   r3 == VK_SUCCESS && r4 == VK_SUCCESS,
               "2D face, 2D_ARRAY, subset CUBE/CUBE_ARRAY views accepted");
        if (r1 == VK_SUCCESS && r2 == VK_SUCCESS && r3 == VK_SUCCESS &&
            r4 == VK_SUCCESS)
            std::printf("ok   cube views: 2D face, 2D_ARRAY, subset CUBE_ARRAY "
                        "and CUBE accepted\n");
        if (face_view) vkDestroyImageView(ctx.device, face_view, nullptr);
        if (arr_view) vkDestroyImageView(ctx.device, arr_view, nullptr);
        if (sub_cube_array)
            vkDestroyImageView(ctx.device, sub_cube_array, nullptr);
        if (sub_cube) vkDestroyImageView(ctx.device, sub_cube, nullptr);
    }

    // ---- bounded cube/cube-array OpImageFetch (TLD selector 4) ------------
    // Hand-built SPIR-V OpImageFetch fixtures exercise the ICD descriptor path
    // plus the compiler/RefBackend/RTL lowering for float, CubeArray and
    // integer raw-word fetch with explicit Lod.  The bounded coordinate
    // contract is ivec3 (layer, u, v) with the flattened face-layer selector
    // in layer (CubeArray modules append an ignored trailing component).
    {
        VkSampler fetch_s = VK_NULL_HANDLE;
        bool fok = create_int_sampler(
            ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &fetch_s);
        auto run_case = [&](const char* name, const std::vector<uint8_t>& blob,
                            Image& img, bool is_int, bool is_signed,
                            uint32_t layer, uint32_t mip, uint32_t x,
                            uint32_t y) -> bool {
            IntPipeline ip{};
            bool good = fok && create_int_pipeline_blob(ctx, blob, &ip);
            VkDeviceMemory out_mem = VK_NULL_HANDLE;
            VkBuffer out = VK_NULL_HANDLE;
            if (good)
                out = make_buffer(ctx, 16,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  &out_mem);
            good = good && out != VK_NULL_HANDLE;
            if (good) {
                update_int_desc(ctx, ip, img.view, fetch_s, out, 16);
                VkResult sr = VK_SUCCESS;
                good = dispatch_int(ctx, ip, &sr) && sr == VK_SUCCESS;
            }
            if (good) {
                void* map = nullptr;
                VkResult mr = vkMapMemory(ctx.device, out_mem, 0,
                                          VK_WHOLE_SIZE, 0, &map);
                good = mr == VK_SUCCESS;
                if (good) {
                    const uint8_t* got = static_cast<const uint8_t*>(map);
                    for (uint32_t c = 0; c < 4 && good; ++c) {
                        const uint8_t b = cube_pixel(layer, mip, x, y, c);
                        if (is_int) {
                            uint32_t want =
                                is_signed
                                    ? static_cast<uint32_t>(
                                          static_cast<int32_t>(
                                              static_cast<int8_t>(b)))
                                    : static_cast<uint32_t>(b);
                            uint32_t w = 0;
                            std::memcpy(&w, got + c * 4, 4);
                            if (w != want) good = false;
                        } else {
                            float f = 0.0f;
                            std::memcpy(&f, got + c * 4, 4);
                            if (!(std::fabs(
                                      f - static_cast<float>(b) / 255.0f) <=
                                  1e-6f))
                                good = false;
                        }
                    }
                    vkUnmapMemory(ctx.device, out_mem);
                }
            }
            destroy_buffer(ctx, out, out_mem);
            destroy_int_pipeline(ctx, &ip);
            EXPECT(good, name);
            return good;
        };
        ok = ok && run_case(
            "cube float fetch mip0 layer2 (5,6)",
            make_cube_fetch_module(false, false, false, 2, 5, 6, 0, false),
            cube, false, false, 2, 0, 5, 6);
        ok = ok && run_case(
            "cube array float fetch mip2 layer7 (1,1)",
            make_cube_fetch_module(true, false, false, 7, 1, 1, 2, true),
            carray, false, false, 7, 2, 1, 1);
        // Integer cube images: raw zero-/sign-extended uvec4/ivec4 words.
        for (bool is_signed : {false, true}) {
            const VkFormat ifmt = is_signed ? VK_FORMAT_R8G8B8A8_SINT
                                            : VK_FORMAT_R8G8B8A8_UINT;
            Image icube{};
            const bool iok = create_image_array(
                ctx, &icube, kTexDim, kTexDim, kMips, kCubeLayers, ifmt,
                cube_usage, VK_IMAGE_VIEW_TYPE_CUBE, 0, kCubeLayers,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
                upload_layers(icube, kCubeLayers);
            ok = ok && iok;
            if (iok) {
                const uint32_t ilayer = is_signed ? 1u : 3u;
                const uint32_t imip = is_signed ? 0u : 1u;
                const uint32_t ix = is_signed ? 4u : 1u;
                const uint32_t iy = is_signed ? 2u : 2u;
                ok = ok && run_case(
                    is_signed ? "cube integer SINT fetch raw words"
                              : "cube integer UINT fetch raw words",
                    make_cube_fetch_module(false, true, is_signed,
                                           static_cast<int32_t>(ilayer),
                                           static_cast<int32_t>(ix),
                                           static_cast<int32_t>(iy),
                                           static_cast<int32_t>(imip), true),
                    icube, true, is_signed, ilayer, imip, ix, iy);
            }
            destroy_image(ctx, &icube);
        }
        // Cube fetch ConstOffset remains a loud compiler/pipeline reject.
        {
            IntPipeline bad{};
            const bool made = create_int_pipeline_blob(
                ctx,
                make_cube_fetch_module(false, false, false, 0, 0, 0, 0,
                                       false, true),
                &bad);
            EXPECT(!made, "cube OpImageFetch ConstOffset rejected at pipeline");
            destroy_int_pipeline(ctx, &bad);
        }
        if (fetch_s) vkDestroySampler(ctx.device, fetch_s, nullptr);
    }

    // ---- graphics sampling: six-face direction field and cube array ------
    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{};
    ok = ok && create_render_pass(ctx, &rp);
    ok = ok && create_image_format(ctx, &target, kSize, kSize,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kSize);
    Pipeline p_cube{}, p_array{}, p_lod{}, p_shadow{}, p_shadow_imp{}, p_2d{};
    Pipeline p_shadow_iso{}, p_cube_grad{};
    Pipeline p_shadow_lod{}, p_shadow_dynlod{}, p_shadow_array_lod{},
        p_shadow_array_dynlod{};
    ok = ok && create_texture_pipeline(ctx, rp, "cube_sample", &p_cube, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_array_sample",
                                       &p_array, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_lod", &p_lod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_shadow", &p_shadow,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_shadow_implicit",
                                       &p_shadow_imp, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_shadow_aniso",
                                       &p_shadow_iso, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_shadow_lod",
                                       &p_shadow_lod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_shadow_dynlod",
                                       &p_shadow_dynlod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_array_shadow_lod",
                                       &p_shadow_array_lod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_array_shadow_dynlod",
                                       &p_shadow_array_dynlod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "cube_grad", &p_cube_grad,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample", &p_2d,
                                       kSize);
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof kQuad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vb_mem);
    ok = ok && vb != VK_NULL_HANDLE;
    if (ok) {
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, kQuad, sizeof kQuad);
        vkUnmapMemory(ctx.device, vb_mem);
    }
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, kSize * kSize * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    ok = ok && rb != VK_NULL_HANDLE;
    if (!ok) return false;

    auto cpu_cube_sample = [&](uint32_t cube_idx, float u, float v, bool linear,
                               uint8_t out[4]) {
        const float dx = u * 8.0f - 4.0f;
        const float dy = v * 8.0f - 4.0f;
        const float dz = (9.0f - u * 8.0f) - v * 8.0f;
        uint32_t xb = 0, yb = 0, zb = 0;
        std::memcpy(&xb, &dx, 4);
        std::memcpy(&yb, &dy, 4);
        std::memcpy(&zb, &dz, 4);
        aurora::abi::TextureCubeCoord cc{};
        if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
            out[0] = out[1] = out[2] = out[3] = 0;
            return;
        }
        const uint32_t layer = cc.face + cube_idx * 6u;
        const uint32_t w = mip_dim(0);
        auto clamp_i = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = static_cast<int64_t>(n) - 1;
            return static_cast<uint32_t>(i);
        };
        const int64_t sx = static_cast<int64_t>(cc.s_q16) * w;
        const int64_t sy = static_cast<int64_t>(cc.t_q16) * w;
        if (!linear) {
            const uint32_t x = clamp_i(sx >> 16, w);
            const uint32_t y = clamp_i(sy >> 16, w);
            for (uint32_t c = 0; c < 4; ++c)
                out[c] = cube_pixel(layer, 0, x, y, c);
            return;
        }
        const int64_t fxs = sx - 32768;
        const int64_t fys = sy - 32768;
        const int64_t x0 = fxs >> 16;
        const int64_t y0 = fys >> 16;
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
        const uint32_t cube_base = layer - cc.face;
        auto tap_pixel = [&](int64_t x, int64_t y, uint32_t c) -> uint8_t {
            const auto ct = aurora::abi::texture_cube_seamless_tap(
                cc.face, x, y, w);
            return cube_pixel(cube_base + ct.face, 0, ct.x, ct.y, c);
        };
        const uint32_t invx = 65536u - tx, invy = 65536u - ty;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint64_t h0 =
                static_cast<uint64_t>(tap_pixel(x0, y0, c)) * invx +
                static_cast<uint64_t>(tap_pixel(x0 + 1, y0, c)) * tx;
            const uint64_t h1 =
                static_cast<uint64_t>(tap_pixel(x0, y0 + 1, c)) * invx +
                static_cast<uint64_t>(tap_pixel(x0 + 1, y0 + 1, c)) * tx;
            const uint64_t val = h0 * invy + h1 * ty;
            out[c] = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
        }
    };

    struct SampleCase {
        const char* name;
        Pipeline* pipe;
        const Image* src;
        VkFilter filter;
        bool array;
        bool lod_shader;
    } sample_cases[] = {
        {"cube nearest six faces", &p_cube, &cube, VK_FILTER_NEAREST, false,
         false},
        {"cube linear seamless edges", &p_cube, &cube, VK_FILTER_LINEAR,
         false, false},
        {"cube explicit Lod0", &p_lod, &cube, VK_FILTER_NEAREST, false, true},
        {"cube array nearest two cubes", &p_array, &carray,
         VK_FILTER_NEAREST, true, false},
        {"cube array linear two cubes", &p_array, &carray, VK_FILTER_LINEAR,
         true, false},
    };
    std::vector<uint8_t> out_all;
    std::array<uint32_t, 6> face_counts{};
    for (const SampleCase& sc : sample_cases) {
        VkSampler sampler = VK_NULL_HANDLE;
        ok = ok && create_sampler(ctx, sc.filter,
                                  VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  &sampler);
        std::vector<uint8_t> got;
        if (ok)
            ok = draw_textured(ctx, sc.pipe, rp, fb, target, *sc.src, sampler,
                               vb, rb, rb_mem, &got, nullptr, kSize);
        std::vector<uint8_t> want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                uint8_t rgba[4] = {0, 0, 0, 0};
                if (sc.lod_shader) {
                    // cube_lod.frag: dir = (1, vUV.y*2-1, 1 - vUV.x*2).
                    const float dx = 1.0f;
                    const float dy = uv.v * 2.0f - 1.0f;
                    const float dz = 1.0f - uv.u * 2.0f;
                    // Reuse the exact CPU cube sample through a tiny wrapper
                    // matching the same contract.
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    aurora::abi::texture_cube_map(xb, yb, zb, &cc);
                    const uint32_t x = std::min<uint32_t>(
                        static_cast<uint32_t>(
                            (static_cast<int64_t>(cc.s_q16) * kTexDim) >>
                            16),
                        kTexDim - 1);
                    const uint32_t y = std::min<uint32_t>(
                        static_cast<uint32_t>(
                            (static_cast<int64_t>(cc.t_q16) * kTexDim) >>
                            16),
                        kTexDim - 1);
                    for (uint32_t c = 0; c < 4; ++c)
                        rgba[c] = cube_pixel(cc.face, 0, x, y, c);
                } else {
                    const uint32_t cube_idx =
                        sc.array && py >= ((kSize + 1) / 2) ? 1u : 0u;
                    cpu_cube_sample(cube_idx, uv.u, uv.v,
                                    sc.filter == VK_FILTER_LINEAR, rgba);
                }
                std::memcpy(want.data() +
                                (static_cast<size_t>(py) * kSize + px) * 4,
                            rgba, 4);
                if (std::string(sc.name) == "cube nearest six faces") {
                    const float dx = uv.u * 8.0f - 4.0f;
                    const float dy = uv.v * 8.0f - 4.0f;
                    const float dz = (9.0f - uv.u * 8.0f) - uv.v * 8.0f;
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    if (aurora::abi::texture_cube_map(xb, yb, zb, &cc))
                        face_counts[cc.face]++;
                }
            }
        }
        uint32_t mm = 0;
        if (ok) {
            ok = compare_images(got, want, 1, sc.name, &mm) && mm == 0 && ok;
            EXPECT(mm == 0, sc.name);
            if (ok && mm == 0)
                std::printf("ok   %s: %u/%u pixels match the exact CPU "
                            "reference\n", sc.name, kSize * kSize,
                            kSize * kSize);
            out_all.insert(out_all.end(), got.begin(), got.end());
        }
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    }

    // ---- VK_EXT_non_seamless_cube_map: face-local address modes on cube ----
    {
        auto desc_wrap = [](VkSamplerAddressMode m) -> uint32_t {
            switch (m) {
                case VK_SAMPLER_ADDRESS_MODE_REPEAT:
                    return aurora::abi::TEXTURE_ADDRESS_REPEAT;
                case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
                    return aurora::abi::TEXTURE_ADDRESS_MIRROR;
                case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
                    return aurora::abi::TEXTURE_ADDRESS_BORDER;
                case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
                    return aurora::abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE;
                default:
                    return aurora::abi::TEXTURE_ADDRESS_CLAMP;
            }
        };
        auto cpu_cube_sample_ns = [&](uint32_t cube_idx, float u, float v,
                                      bool linear, VkSamplerAddressMode wrap,
                                      VkBorderColor border, uint8_t out[4]) {
            const float dx = u * 8.0f - 4.0f;
            const float dy = v * 8.0f - 4.0f;
            const float dz = (9.0f - u * 8.0f) - v * 8.0f;
            uint32_t xb = 0, yb = 0, zb = 0;
            std::memcpy(&xb, &dx, 4);
            std::memcpy(&yb, &dy, 4);
            std::memcpy(&zb, &dz, 4);
            aurora::abi::TextureCubeCoord cc{};
            if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                out[0] = out[1] = out[2] = out[3] = 0;
                return;
            }
            const uint32_t layer =
                cc.face + cube_idx * aurora::abi::TEXTURE_CUBE_FACES;
            const uint32_t w = mip_dim(0);
            const uint32_t wu = desc_wrap(wrap);
            const uint32_t wv = wu;
            auto border_byte = [&](uint32_t c) -> uint8_t {
                const bool white =
                    border == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ||
                    border == VK_BORDER_COLOR_INT_OPAQUE_WHITE;
                const bool opaque =
                    border != VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK &&
                    border != VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
                if (white) return 255;
                if (c == 3) return opaque ? 255 : 0;
                return 0;
            };
            const int64_t sx = static_cast<int64_t>(cc.s_q16) * w;
            const int64_t sy = static_cast<int64_t>(cc.t_q16) * w;
            auto tap_byte = [&](int64_t tx, int64_t ty, uint32_t c) -> uint8_t {
                bool oob = false;
                const auto ct = aurora::abi::texture_cube_face_tap(
                    cc.face, tx, ty, w, wu, wv, &oob);
                if (oob) return border_byte(c);
                return cube_pixel(layer - cc.face + ct.face, 0, ct.x, ct.y,
                                  c);
            };
            if (!linear) {
                for (uint32_t c = 0; c < 4; ++c)
                    out[c] = tap_byte(sx >> 16, sy >> 16, c);
                return;
            }
            const int64_t fxs = sx - 32768;
            const int64_t fys = sy - 32768;
            const int64_t x0 = fxs >> 16;
            const int64_t y0 = fys >> 16;
            const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
            const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
            const uint32_t invx = 65536u - tx, invy = 65536u - ty;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint64_t h0 =
                    static_cast<uint64_t>(tap_byte(x0, y0, c)) * invx +
                    static_cast<uint64_t>(tap_byte(x0 + 1, y0, c)) * tx;
                const uint64_t h1 =
                    static_cast<uint64_t>(tap_byte(x0, y0 + 1, c)) * invx +
                    static_cast<uint64_t>(tap_byte(x0 + 1, y0 + 1, c)) * tx;
                const uint64_t val = h0 * invy + h1 * ty;
                out[c] = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
            }
        };
        struct NonSeamlessCase {
            const char* name;
            Pipeline* pipe;
            const Image* src;
            VkFilter filter;
            VkSamplerAddressMode wrap;
            VkBorderColor border;
            bool array;
        } ns_cases[] = {
            {"cube non-seamless nearest clamp edges", &p_cube, &cube,
             VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
             VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false},
            {"cube non-seamless nearest repeat edges", &p_cube, &cube,
             VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT,
             VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false},
            {"cube non-seamless nearest border white", &p_cube, &cube,
             VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
             VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, false},
            {"cube non-seamless linear clamp edges", &p_cube, &cube,
             VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
             VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false},
            {"cube non-seamless linear repeat edges", &p_cube, &cube,
             VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
             VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false},
            {"cube non-seamless linear border white", &p_cube, &cube,
             VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
             VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, false},
            {"cube array non-seamless linear clamp edges", &p_array, &carray,
             VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
             VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true},
        };
        for (const NonSeamlessCase& sc : ns_cases) {
            VkSampler sampler = VK_NULL_HANDLE;
            bool g = create_sampler(
                ctx, sc.filter, sc.wrap, &sampler, sc.border, false,
                VK_COMPARE_OP_NEVER, false, 1.0f,
                VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
            ok = ok && g;
            std::vector<uint8_t> got;
            if (g)
                g = draw_textured(ctx, sc.pipe, rp, fb, target, *sc.src,
                                  sampler, vb, rb, rb_mem, &got, nullptr,
                                  kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    const uint32_t cube_idx =
                        sc.array && py >= ((kSize + 1) / 2) ? 1u : 0u;
                    uint8_t rgba[4] = {0, 0, 0, 0};
                    cpu_cube_sample_ns(cube_idx, uv.u, uv.v,
                                       sc.filter == VK_FILTER_LINEAR,
                                       sc.wrap, sc.border, rgba);
                    std::memcpy(want.data() +
                                    (static_cast<size_t>(py) * kSize + px) * 4,
                                rgba, 4);
                }
            }
            uint32_t mm = 0;
            if (g) {
                g = compare_images(got, want, 1, sc.name, &mm) && mm == 0;
                EXPECT(g && mm == 0, sc.name);
                if (g && mm == 0) {
                    std::printf("ok   %s: %u/%u pixels match the exact CPU "
                                "reference\n", sc.name, kSize * kSize,
                                kSize * kSize);
                    out_all.insert(out_all.end(), got.begin(), got.end());
                }
            }
            // The flag must actually change edge filtering relative to the
            // default seamless behavior for clamp-to-edge linear sampling.
            if (std::string(sc.name) ==
                    "cube non-seamless linear clamp edges" && g &&
                sampler) {
                VkSampler seamless = VK_NULL_HANDLE;
                bool sok = create_sampler(
                    ctx, sc.filter, sc.wrap, &seamless, sc.border, false,
                    VK_COMPARE_OP_NEVER, false, 1.0f, 0);
                std::vector<uint8_t> sgot;
                if (sok)
                    sok = draw_textured(ctx, sc.pipe, rp, fb, target,
                                        *sc.src, seamless, vb, rb, rb_mem,
                                        &sgot, nullptr, kSize);
                size_t diffs = 0;
                if (sok && sgot.size() == got.size())
                    for (size_t i = 0; i < got.size(); ++i)
                        if (sgot[i] != got[i]) ++diffs;
                EXPECT(sok && diffs > 0,
                       "non-seamless linear clamp differs from seamless");
                if (sok && diffs > 0)
                    std::printf("ok   cube non-seamless linear clamp differs "
                                "from seamless (%zu byte differences)\n",
                                diffs);
                ok = ok && sok && diffs > 0;
                if (seamless)
                    vkDestroySampler(ctx.device, seamless, nullptr);
            }
            ok = ok && g && mm == 0;
            if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        }
    }

    // ---- cube/cube-array shadow explicit Lod (constant/dynamic/Lod 0) -----
    {
        const VkImageUsageFlags sh_usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        auto sh_depth = [](uint32_t layer, uint32_t mip, uint32_t x,
                           uint32_t y) -> uint8_t {
            return static_cast<uint8_t>(
                (29u + layer * 43u + mip * 67u + x * 17u + y * 31u) & 0xFFu);
        };
        auto sh_dim = [](uint32_t mip) {
            return std::max(1u, kTexDim >> mip);
        };
        auto upload_sh = [&](Image& img, uint32_t layers) -> bool {
            std::vector<uint8_t> staging;
            std::vector<uint32_t> offs(kMips, 0);
            for (uint32_t m = 0; m < kMips; ++m) {
                offs[m] = static_cast<uint32_t>(staging.size());
                const uint32_t w = sh_dim(m);
                for (uint32_t l = 0; l < layers; ++l)
                    for (uint32_t y = 0; y < w; ++y)
                        for (uint32_t x = 0; x < w; ++x)
                            staging.push_back(sh_depth(l, m, x, y));
            }
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, staging.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            if (!sb) return false;
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
            std::memcpy(map, staging.data(), staging.size());
            vkUnmapMemory(ctx.device, sm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            for (uint32_t m = 0; m < kMips; ++m) {
                const uint32_t w = sh_dim(m);
                VkBufferImageCopy r{};
                r.bufferOffset = offs[m];
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
                r.imageExtent = {w, w, 1};
                vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
            }
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = img.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0,
                                    layers};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            const bool sub = submit_cb("cube shadow Lod upload submit");
            destroy_buffer(ctx, sb, sm);
            return sub;
        };
        Image shcube{}, shcarray{};
        bool sok =
            create_image_array(ctx, &shcube, kTexDim, kTexDim, kMips,
                               kCubeLayers, VK_FORMAT_R8_UNORM, sh_usage,
                               VK_IMAGE_VIEW_TYPE_CUBE, 0, kCubeLayers,
                               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
            create_image_array(ctx, &shcarray, kTexDim, kTexDim, kMips,
                               kArrayLayers, VK_FORMAT_R8_UNORM, sh_usage,
                               VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0,
                               kArrayLayers,
                               VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        sok = sok && upload_sh(shcube, kCubeLayers) &&
              upload_sh(shcarray, kArrayLayers);
        EXPECT(sok, "cube shadow multi-mip upload");
        if (sok) {
            auto sh_compare = [](VkCompareOp op, uint32_t ref,
                                 uint32_t raw) -> bool {
                switch (op) {
                    case VK_COMPARE_OP_NEVER: return false;
                    case VK_COMPARE_OP_LESS: return ref < raw;
                    case VK_COMPARE_OP_EQUAL: return ref == raw;
                    case VK_COMPARE_OP_LESS_OR_EQUAL: return ref <= raw;
                    case VK_COMPARE_OP_GREATER: return ref > raw;
                    case VK_COMPARE_OP_NOT_EQUAL: return ref != raw;
                    case VK_COMPARE_OP_GREATER_OR_EQUAL: return ref >= raw;
                    case VK_COMPARE_OP_ALWAYS: return true;
                    default: return false;
                }
            };
            auto sh_cpu = [&](uint32_t cube_idx, float u, float v, int mip,
                              bool linear, VkCompareOp op) -> uint8_t {
                const float dx = u * 8.0f - 4.0f;
                const float dy = v * 8.0f - 4.0f;
                const float dz = (9.0f - u * 8.0f) - v * 8.0f;
                uint32_t xb = 0, yb = 0, zb = 0;
                std::memcpy(&xb, &dx, 4);
                std::memcpy(&yb, &dy, 4);
                std::memcpy(&zb, &dz, 4);
                aurora::abi::TextureCubeCoord cc{};
                if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc))
                    return 0;
                const uint32_t m = static_cast<uint32_t>(
                    std::min<int>(std::max<int>(mip, 0), kMips - 1));
                const uint32_t mw = sh_dim(m);
                const uint32_t layer =
                    cc.face + cube_idx * aurora::abi::TEXTURE_CUBE_FACES;
                const uint32_t refi = 128u;  // 0.5 quantized to R8 UNORM
                auto bit = [&](uint32_t l, uint32_t x, uint32_t y) -> uint8_t {
                    return sh_compare(op, refi, sh_depth(l, m, x, y)) ? 255u
                                                                      : 0u;
                };
                const int64_t sx = static_cast<int64_t>(cc.s_q16) * mw;
                const int64_t sy = static_cast<int64_t>(cc.t_q16) * mw;
                if (!linear) {
                    auto clamp_i = [](int64_t i, uint32_t n) -> uint32_t {
                        if (i < 0) i = 0;
                        if (static_cast<uint64_t>(i) >= n)
                            i = static_cast<int64_t>(n) - 1;
                        return static_cast<uint32_t>(i);
                    };
                    return bit(layer, clamp_i(sx >> 16, mw),
                               clamp_i(sy >> 16, mw));
                }
                const int64_t fxs = sx - 32768, fys = sy - 32768;
                const int64_t x0 = fxs >> 16, y0 = fys >> 16;
                const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
                const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
                const uint32_t cube_base = layer - cc.face;
                auto tap = [&](int64_t qx, int64_t qy) -> uint8_t {
                    const auto ct = aurora::abi::texture_cube_seamless_tap(
                        cc.face, qx, qy, mw);
                    return bit(cube_base + ct.face, ct.x, ct.y);
                };
                const uint32_t invx = 65536u - tx, invy = 65536u - ty;
                const auto c00 = tap(x0, y0), c10 = tap(x0 + 1, y0);
                const auto c01 = tap(x0, y0 + 1), c11 = tap(x0 + 1, y0 + 1);
                const uint64_t h0 = static_cast<uint64_t>(c00) * invx +
                                    static_cast<uint64_t>(c10) * tx;
                const uint64_t h1 = static_cast<uint64_t>(c01) * invx +
                                    static_cast<uint64_t>(c11) * tx;
                const uint64_t val = h0 * invy + h1 * ty;
                return static_cast<uint8_t>((val + (1ull << 31)) >> 32);
            };
            auto make_sh_sampler = [&](VkFilter filter,
                                       VkSamplerMipmapMode mipmode,
                                       VkCompareOp op,
                                       VkSampler* out) -> bool {
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = filter;
                si.minFilter = filter;
                si.mipmapMode = mipmode;
                si.addressModeU = si.addressModeV = si.addressModeW =
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.minLod = 0.0f;
                si.maxLod = 2.0f;
                si.compareEnable = VK_TRUE;
                si.compareOp = op;
                return vkCreateSampler(ctx.device, &si, nullptr, out) ==
                       VK_SUCCESS;
            };
            struct ShCase {
                const char* name;
                Pipeline* pipe;
                const Image* img;
                bool array;
                bool dynamic_lod;
                bool dynamic_cube;
                int fixed_lod;
                uint32_t fixed_cube;
                VkFilter filter;
                VkSamplerMipmapMode mipmode;
                VkCompareOp op;
            };
            const ShCase cases[] = {
                {"cube shadow explicit Lod1 nearest", &p_shadow_lod,
                 &shcube, false, false, false, 1, 0, VK_FILTER_NEAREST,
                 VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_COMPARE_OP_LESS_OR_EQUAL},
                {"cube shadow explicit Lod1 linear PCF", &p_shadow_lod,
                 &shcube, false, false, false, 1, 0, VK_FILTER_LINEAR,
                 VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_COMPARE_OP_GREATER},
                {"cube shadow explicit Lod1 linear mipmap", &p_shadow_lod,
                 &shcube, false, false, false, 1, 0, VK_FILTER_LINEAR,
                 VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_COMPARE_OP_LESS_OR_EQUAL},
                {"cube shadow dynamic Lod nearest", &p_shadow_dynlod,
                 &shcube, false, true, false, 0, 0, VK_FILTER_NEAREST,
                 VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_COMPARE_OP_LESS_OR_EQUAL},
                {"cube shadow dynamic Lod linear PCF", &p_shadow_dynlod,
                 &shcube, false, true, false, 0, 0, VK_FILTER_LINEAR,
                 VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_COMPARE_OP_GREATER},
                {"cube shadow explicit Lod0 nearest", &p_shadow, &shcube,
                 false, false, false, 0, 0, VK_FILTER_NEAREST,
                 VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_COMPARE_OP_LESS_OR_EQUAL},
                {"cube array shadow explicit Lod1 cube1",
                 &p_shadow_array_lod, &shcarray, true, false, false, 1, 1,
                 VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
                 VK_COMPARE_OP_LESS_OR_EQUAL},
                {"cube array shadow dynamic Lod linear",
                 &p_shadow_array_dynlod, &shcarray, true, true, true, 0, 0,
                 VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
                 VK_COMPARE_OP_GREATER},
            };
            for (const ShCase& sc : cases) {
                VkSampler sampler = VK_NULL_HANDLE;
                bool gok = make_sh_sampler(sc.filter, sc.mipmode, sc.op,
                                           &sampler);
                std::vector<uint8_t> got;
                if (gok)
                    gok = draw_textured(ctx, sc.pipe, rp, fb, target, *sc.img,
                                        sampler, vb, rb, rb_mem, &got,
                                        nullptr, kSize);
                std::vector<uint8_t> want(kSize * kSize * 4, 0);
                for (uint32_t py = 0; py < kSize; ++py) {
                    for (uint32_t px = 0; px < kSize; ++px) {
                        const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                        const int mip = sc.dynamic_lod
                                            ? static_cast<int>(
                                                  std::floor(uv.u * 3.0f))
                                            : sc.fixed_lod;
                        const uint32_t cube_idx =
                            sc.dynamic_cube
                                ? static_cast<uint32_t>(
                                      std::floor(uv.v * 2.0f))
                                : sc.fixed_cube;
                        const uint8_t v = sh_cpu(
                            cube_idx, uv.u, uv.v, mip,
                            sc.filter == VK_FILTER_LINEAR, sc.op);
                        const size_t off =
                            (static_cast<size_t>(py) * kSize + px) * 4;
                        want[off] = want[off + 1] = want[off + 2] =
                            want[off + 3] = v;
                    }
                }
                uint32_t mm = 0;
                if (gok)
                    gok = compare_images(got, want, 0, sc.name, &mm) &&
                          mm == 0;
                EXPECT(gok && mm == 0, sc.name);
                if (gok && mm == 0) {
                    std::printf("ok   %s: %u/%u pixels match the exact CPU "
                                "reference\n", sc.name, kSize * kSize,
                                kSize * kSize);
                    out_all.insert(out_all.end(), got.begin(), got.end());
                }
                ok = ok && gok && mm == 0;
                if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
            }
        }
        destroy_image(ctx, &shcube);
        destroy_image(ctx, &shcarray);
    }

    // ---- sampled cube/cube-array views with baseMipLevel > 0 ------------
    {
        VkImageView cube_b2 = VK_NULL_HANDLE, cube_b1 = VK_NULL_HANDLE;
        VkImageView carray_b2 = VK_NULL_HANDLE, carray_b1 = VK_NULL_HANDLE;
        const VkResult r1 = make_view(cube, VK_IMAGE_VIEW_TYPE_CUBE, 0,
                                      kCubeLayers, 2, &cube_b2, 1);
        const VkResult r2 = make_view(cube, VK_IMAGE_VIEW_TYPE_CUBE, 0,
                                      kCubeLayers, 1, &cube_b1, 1);
        const VkResult r3 = make_view(carray, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                                      0, kArrayLayers, 2, &carray_b2, 1);
        const VkResult r4 = make_view(carray, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                                      6, kCubeLayers, 1, &carray_b1, 1);
        EXPECT(r1 == VK_SUCCESS && r2 == VK_SUCCESS &&
                   r3 == VK_SUCCESS && r4 == VK_SUCCESS,
               "cube/cube-array baseMip=1 levelCount subsets accepted");
        if (r1 == VK_SUCCESS && r2 == VK_SUCCESS && r3 == VK_SUCCESS &&
            r4 == VK_SUCCESS)
            std::printf("ok   cube views: CUBE/CUBE_ARRAY baseMip=1 "
                        "levelCount=1/2 and baseArrayLayer=6 accepted\n");
        ok = ok && r1 == VK_SUCCESS && r2 == VK_SUCCESS &&
             r3 == VK_SUCCESS && r4 == VK_SUCCESS;

        auto run_base = [&](const char* name, Pipeline* pipe, Image& img,
                            VkImageView view, VkFilter filter, bool array,
                            bool lod_shader, uint32_t mip,
                            uint32_t layer_base, uint32_t cube_count) {
            VkSampler sampler = VK_NULL_HANDLE;
            bool g = view != VK_NULL_HANDLE &&
                     create_sampler(ctx, filter,
                                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                    &sampler);
            Image wrapped = img;
            wrapped.view = view;
            std::vector<uint8_t> got;
            if (g)
                g = draw_textured(ctx, pipe, rp, fb, target, wrapped, sampler,
                                  vb, rb, rb_mem, &got, nullptr, kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            const uint32_t mw = mip_dim(mip);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    uint8_t rgba[4] = {0, 0, 0, 0};
                    if (lod_shader) {
                        const float dx = 1.0f;
                        const float dy = uv.v * 2.0f - 1.0f;
                        const float dz = 1.0f - uv.u * 2.0f;
                        uint32_t xb = 0, yb = 0, zb = 0;
                        std::memcpy(&xb, &dx, 4);
                        std::memcpy(&yb, &dy, 4);
                        std::memcpy(&zb, &dz, 4);
                        aurora::abi::TextureCubeCoord cc{};
                        if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                            const uint32_t x = std::min<uint32_t>(
                                static_cast<uint32_t>(
                                    (static_cast<int64_t>(cc.s_q16) * mw) >>
                                    16),
                                mw - 1);
                            const uint32_t y = std::min<uint32_t>(
                                static_cast<uint32_t>(
                                    (static_cast<int64_t>(cc.t_q16) * mw) >>
                                    16),
                                mw - 1);
                            for (uint32_t c = 0; c < 4; ++c)
                                rgba[c] = cube_pixel(layer_base + cc.face,
                                                     mip, x, y, c);
                        }
                    } else {
                        const float dx = uv.u * 8.0f - 4.0f;
                        const float dy = uv.v * 8.0f - 4.0f;
                        const float dz = (9.0f - uv.u * 8.0f) - uv.v * 8.0f;
                        uint32_t xb = 0, yb = 0, zb = 0;
                        std::memcpy(&xb, &dx, 4);
                        std::memcpy(&yb, &dy, 4);
                        std::memcpy(&zb, &dz, 4);
                        aurora::abi::TextureCubeCoord cc{};
                        if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                            uint32_t cube_idx = array
                                ? (py >= ((kSize + 1) / 2) ? 1u : 0u)
                                : 0u;
                            if (cube_idx >= cube_count) cube_idx = cube_count - 1;
                            const uint32_t layer =
                                layer_base + cc.face +
                                cube_idx * aurora::abi::TEXTURE_CUBE_FACES;
                            auto clamp_i = [](int64_t i, uint32_t n) {
                                if (i < 0) i = 0;
                                if (static_cast<uint64_t>(i) >= n)
                                    i = static_cast<int64_t>(n) - 1;
                                return static_cast<uint32_t>(i);
                            };
                            const int64_t sx =
                                static_cast<int64_t>(cc.s_q16) * mw;
                            const int64_t sy =
                                static_cast<int64_t>(cc.t_q16) * mw;
                            if (filter != VK_FILTER_LINEAR) {
                                const uint32_t x = clamp_i(sx >> 16, mw);
                                const uint32_t y = clamp_i(sy >> 16, mw);
                                for (uint32_t c = 0; c < 4; ++c)
                                    rgba[c] = cube_pixel(layer, mip, x, y, c);
                            } else {
                                const int64_t fx = sx - 32768;
                                const int64_t fy = sy - 32768;
                                const int64_t x0 = fx >> 16, y0 = fy >> 16;
                                const uint32_t tx =
                                    static_cast<uint32_t>(fx) & 0xffffu;
                                const uint32_t ty =
                                    static_cast<uint32_t>(fy) & 0xffffu;
                                const uint32_t cube_base =
                                    layer - cc.face;
                                auto tap_pixel = [&](int64_t x, int64_t y,
                                                     uint32_t c) {
                                    const auto ct =
                                        aurora::abi::texture_cube_seamless_tap(
                                            cc.face, x, y, mw);
                                    return cube_pixel(cube_base + ct.face, mip,
                                                      ct.x, ct.y, c);
                                };
                                const uint32_t invx = 65536u - tx;
                                const uint32_t invy = 65536u - ty;
                                for (uint32_t c = 0; c < 4; ++c) {
                                    const uint64_t h0 =
                                        static_cast<uint64_t>(
                                            tap_pixel(x0, y0, c)) * invx +
                                        static_cast<uint64_t>(
                                            tap_pixel(x0 + 1, y0, c)) * tx;
                                    const uint64_t h1 =
                                        static_cast<uint64_t>(
                                            tap_pixel(x0, y0 + 1, c)) * invx +
                                        static_cast<uint64_t>(
                                            tap_pixel(x0 + 1, y0 + 1, c)) * tx;
                                    const uint64_t val = h0 * invy + h1 * ty;
                                    rgba[c] = static_cast<uint8_t>(
                                        (val + (1ull << 31)) >> 32);
                                }
                            }
                        }
                    }
                    std::memcpy(want.data() +
                                    (static_cast<size_t>(py) * kSize + px) * 4,
                                rgba, 4);
                }
            }
            uint32_t mm = 0;
            if (g)
                g = compare_images(got, want, 1, name, &mm) && mm == 0;
            EXPECT(g && mm == 0, name);
            if (g && mm == 0) {
                std::printf("ok   %s: %u/%u pixels match underlying mip %u\n",
                            name, kSize * kSize, kSize * kSize, mip);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && g && mm == 0;
            if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        };
        run_base("cube baseMip=1 levelCount=1 implicit", &p_cube, cube,
                 cube_b1, VK_FILTER_NEAREST, false, false, 1, 0, 1);
        run_base("cube baseMip=1 levelCount=2 explicit Lod0", &p_lod, cube,
                 cube_b2, VK_FILTER_NEAREST, false, true, 1, 0, 1);
        run_base("cube array baseMip=1 levelCount=2 nearest", &p_array,
                 carray, carray_b2, VK_FILTER_NEAREST, true, false, 1, 0, 2);
        run_base("cube array baseMip=1 levelCount=2 linear", &p_array,
                 carray, carray_b2, VK_FILTER_LINEAR, true, false, 1, 0, 2);
        run_base("cube array baseArray=6 baseMip=1 levelCount=1 nearest",
                 &p_array, carray, carray_b1, VK_FILTER_NEAREST, true, false,
                 1, 6, 1);
        if (cube_b2) vkDestroyImageView(ctx.device, cube_b2, nullptr);
        if (cube_b1) vkDestroyImageView(ctx.device, cube_b1, nullptr);
        if (carray_b2) vkDestroyImageView(ctx.device, carray_b2, nullptr);
        if (carray_b1) vkDestroyImageView(ctx.device, carray_b1, nullptr);
    }
    bool all_faces = true;
    for (uint32_t f = 0; f < 6; ++f)
        if (face_counts[f] == 0) all_faces = false;
    EXPECT(all_faces, "cube direction field hits all six faces");
    if (all_faces)
        std::printf("ok   cube six face coverage: +X=%u -X=%u +Y=%u -Y=%u "
                    "+Z=%u -Z=%u pixels\n", face_counts[0], face_counts[1],
                    face_counts[2], face_counts[3], face_counts[4],
                    face_counts[5]);

    // ---- cube explicit Grad: face-projected derivative selects mip 1 -----
    {
        VkSampler grad_s = VK_NULL_HANDLE;
        VkSamplerCreateInfo gsi{};
        gsi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        gsi.magFilter = gsi.minFilter = VK_FILTER_NEAREST;
        gsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        gsi.addressModeU = gsi.addressModeV = gsi.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        gsi.minLod = 0.0f;
        gsi.maxLod = 3.0f;
        bool gok = vkCreateSampler(ctx.device, &gsi, nullptr, &grad_s) ==
                   VK_SUCCESS;
        std::vector<uint8_t> grad_got;
        if (gok)
            gok = draw_textured(ctx, &p_cube_grad, rp, fb, target, cube,
                                grad_s, vb, rb, rb_mem, &grad_got, nullptr,
                                kSize);
        std::vector<uint8_t> grad_want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                const float dx = uv.u * 2.0f - 1.0f;
                const float dy = uv.v * 2.0f - 1.0f;
                uint32_t xb = 0, yb = 0, zb = 0;
                std::memcpy(&xb, &dx, 4);
                std::memcpy(&yb, &dy, 4);
                const float dz = 1.01f;
                std::memcpy(&zb, &dz, 4);
                aurora::abi::TextureCubeCoord cc{};
                uint8_t rgba[4] = {0, 0, 0, 0};
                if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                    const uint32_t mw = mip_dim(1);
                    const uint32_t x = std::min<uint32_t>(
                        static_cast<uint32_t>(
                            (static_cast<int64_t>(cc.s_q16) * mw) >> 16),
                        mw - 1);
                    const uint32_t y = std::min<uint32_t>(
                        static_cast<uint32_t>(
                            (static_cast<int64_t>(cc.t_q16) * mw) >> 16),
                        mw - 1);
                    for (uint32_t c = 0; c < 4; ++c)
                        rgba[c] = cube_pixel(cc.face, 1, x, y, c);
                }
                std::memcpy(grad_want.data() +
                                (static_cast<size_t>(py) * kSize + px) * 4,
                            rgba, 4);
            }
        }
        uint32_t gmm = 0;
        if (gok)
            gok = compare_images(grad_got, grad_want, 0,
                                 "cube projected Grad mip", &gmm) &&
                  gmm == 0;
        EXPECT(gok && gmm == 0,
               "cube explicit Grad face projection selects mip 1");
        if (gok && gmm == 0)
            std::printf("ok   cube explicit Grad face projection selects "
                        "mip 1: %u/%u pixels\n", kSize * kSize,
                        kSize * kSize);
        ok = ok && gok && gmm == 0;
        if (grad_s) vkDestroySampler(ctx.device, grad_s, nullptr);
    }

    // ---- cube shadow (explicit Lod 0, samplerCubeShadow + R8 faces) ------
    {
        Image shadow{};
        bool sok = create_image_array(ctx, &shadow, kTexDim, kTexDim, 1,
                                      kCubeLayers, VK_FORMAT_R8_UNORM,
                                      cube_usage, VK_IMAGE_VIEW_TYPE_CUBE, 0,
                                      kCubeLayers,
                                      VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        ok = ok && sok;
        if (sok) {
            auto depth_pixel = [](uint32_t layer, uint32_t x,
                                  uint32_t y) -> uint8_t {
                return static_cast<uint8_t>((17u + layer * 29u + x * 7u +
                                             y * 5u) & 0xFFu);
            };
            std::vector<uint8_t> staging(kCubeLayers * kTexDim * kTexDim, 0);
            for (uint32_t l = 0; l < kCubeLayers; ++l)
                for (uint32_t y = 0; y < kTexDim; ++y)
                    for (uint32_t x = 0; x < kTexDim; ++x)
                        staging[(l * kTexDim + y) * kTexDim + x] =
                            depth_pixel(l, x, y);
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, staging.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            sok = sb != VK_NULL_HANDLE;
            if (sok) {
                void* map = nullptr;
                vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map);
                std::memcpy(map, staging.data(), staging.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkBeginCommandBuffer(ctx.cb, &bi);
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                                      kCubeLayers};
                r.imageExtent = {kTexDim, kTexDim, 1};
                vkCmdCopyBufferToImage(ctx.cb, sb, shadow.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                       &r);
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                bar.image = shadow.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        kCubeLayers};
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &bar);
                sok = submit_cb("cube shadow upload submit");
            }
            destroy_buffer(ctx, sb, sm);
            VkSampler ssamp = VK_NULL_HANDLE;
            sok = sok &&
                  create_sampler(ctx, VK_FILTER_NEAREST,
                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 &ssamp, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                                 true, VK_COMPARE_OP_LESS_OR_EQUAL);
            std::vector<uint8_t> got;
            if (sok)
                sok = draw_textured(ctx, &p_shadow, rp, fb, target, shadow,
                                    ssamp, vb, rb, rb_mem, &got, nullptr,
                                    kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    const float dx = uv.u * 8.0f - 4.0f;
                    const float dy = uv.v * 8.0f - 4.0f;
                    const float dz = (9.0f - uv.u * 8.0f) - uv.v * 8.0f;
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    uint8_t pass = 0;
                    if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                        const uint32_t x = std::min<uint32_t>(
                            static_cast<uint32_t>(
                                (static_cast<int64_t>(cc.s_q16) * kTexDim) >>
                                16), kTexDim - 1);
                        const uint32_t y = std::min<uint32_t>(
                            static_cast<uint32_t>(
                                (static_cast<int64_t>(cc.t_q16) * kTexDim) >>
                                16), kTexDim - 1);
                        // reference 0.5 quantises to 128 in R8; LEQUAL.
                        pass = 128u <= depth_pixel(cc.face, x, y) ? 1u : 0u;
                    }
                    const uint8_t v = pass ? 255u : 0u;
                    const size_t off = (static_cast<size_t>(py) * kSize + px) * 4;
                    for (uint32_t c = 0; c < 4; ++c) want[off + c] = v;
                }
            }
            uint32_t mm = 0;
            if (sok)
                sok = compare_images(got, want, 0, "cube shadow compare",
                                     &mm) && mm == 0;
            EXPECT(sok && mm == 0, "cube shadow compare nearest");
            if (sok && mm == 0) {
                std::printf("ok   cube shadow compare nearest: %u/%u pixels "
                            "match the exact CPU reference\n", kSize * kSize,
                            kSize * kSize);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && sok && mm == 0;
            // G6.6o implicit-LOD cube shadow must match the same CPU
            // reference through the TEX.CUBE lowering.
            std::vector<uint8_t> imp_got;
            bool iok = draw_textured(ctx, &p_shadow_imp, rp, fb, target,
                                     shadow, ssamp, vb, rb, rb_mem,
                                     &imp_got, nullptr, kSize);
            uint32_t imm = 0;
            iok = iok && compare_images(imp_got, want, 0,
                                        "cube implicit shadow", &imm) &&
                  imm == 0;
            EXPECT(iok && imm == 0,
                   "cube implicit-LOD shadow compare nearest");
            if (iok && imm == 0) {
                std::printf("ok   cube implicit-LOD shadow compare nearest: "
                            "%u/%u pixels match the CPU reference\n",
                            kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), imp_got.begin(), imp_got.end());
            }
            ok = ok && iok && imm == 0;
            // Linear implicit cube shadow exercises seamless cross-face compare
            // taps through the TEX.CUBE lowering and RefBackend/RTL TMU.
            VkSampler ssamp_lin = VK_NULL_HANDLE;
            bool lok = sok && create_sampler(
                ctx, VK_FILTER_LINEAR,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &ssamp_lin,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true,
                VK_COMPARE_OP_LESS_OR_EQUAL);
            std::vector<uint8_t> lin_got;
            if (lok)
                lok = draw_textured(ctx, &p_shadow_imp, rp, fb, target,
                                    shadow, ssamp_lin, vb, rb, rb_mem,
                                    &lin_got, nullptr, kSize);
            std::vector<uint8_t> lin_want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    const float dx = uv.u * 8.0f - 4.0f;
                    const float dy = uv.v * 8.0f - 4.0f;
                    const float dz = (9.0f - uv.u * 8.0f) - uv.v * 8.0f;
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    uint8_t v = 0;
                    if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                        const int64_t sx =
                            static_cast<int64_t>(cc.s_q16) * kTexDim;
                        const int64_t sy =
                            static_cast<int64_t>(cc.t_q16) * kTexDim;
                        const int64_t fxs = sx - 32768, fys = sy - 32768;
                        const int64_t x0 = fxs >> 16, y0 = fys >> 16;
                        const uint32_t tx =
                            static_cast<uint32_t>(fxs) & 0xffffu;
                        const uint32_t ty =
                            static_cast<uint32_t>(fys) & 0xffffu;
                        const uint32_t layer0 = cc.face;
                        const uint32_t cube_base = layer0 - cc.face;
                        auto tapb = [&](int64_t qx, int64_t qy) -> uint8_t {
                            const auto ct = aurora::abi::texture_cube_seamless_tap(
                                cc.face, qx, qy, kTexDim);
                            return 128u <= depth_pixel(cube_base + ct.face,
                                                       ct.x, ct.y)
                                       ? 255u
                                       : 0u;
                        };
                        const int64_t invx = 65536 - tx, invy = 65536 - ty;
                        const auto b00 = tapb(x0, y0), b10 = tapb(x0 + 1, y0);
                        const auto b01 = tapb(x0, y0 + 1),
                                   b11 = tapb(x0 + 1, y0 + 1);
                        const uint64_t h0 = static_cast<uint64_t>(b00) * invx +
                                            static_cast<uint64_t>(b10) * tx;
                        const uint64_t h1 = static_cast<uint64_t>(b01) * invx +
                                            static_cast<uint64_t>(b11) * tx;
                        const uint64_t val = h0 * invy + h1 * ty;
                        v = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
                    }
                    const size_t off =
                        (static_cast<size_t>(py) * kSize + px) * 4;
                    for (uint32_t c = 0; c < 4; ++c) lin_want[off + c] = v;
                }
            }
            uint32_t lmm = 0;
            lok = lok && compare_images(lin_got, lin_want, 0,
                                        "cube implicit shadow linear",
                                        &lmm) && lmm == 0;
            EXPECT(lok && lmm == 0,
                   "cube implicit-LOD shadow compare linear seamless");
            if (lok && lmm == 0) {
                std::printf("ok   cube implicit-LOD shadow compare linear: "
                            "%u/%u pixels match the CPU reference\n",
                            kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), lin_got.begin(), lin_got.end());
            }
            ok = ok && lok && lmm == 0;
            // VK_EXT_non_seamless_cube_map cube shadow compare: face-local
            // clamp taps stay on the selected face through TEX.CUBE.
            VkSampler ssamp_ns_lin = VK_NULL_HANDLE;
            bool nslok = sok && create_sampler(
                ctx, VK_FILTER_LINEAR,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &ssamp_ns_lin,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true,
                VK_COMPARE_OP_LESS_OR_EQUAL, false, 1.0f,
                VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
            std::vector<uint8_t> ns_lin_got;
            if (nslok)
                nslok = draw_textured(ctx, &p_shadow_imp, rp, fb, target,
                                      shadow, ssamp_ns_lin, vb, rb, rb_mem,
                                      &ns_lin_got, nullptr, kSize);
            std::vector<uint8_t> ns_lin_want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    const float dx = uv.u * 8.0f - 4.0f;
                    const float dy = uv.v * 8.0f - 4.0f;
                    const float dz = (9.0f - uv.u * 8.0f) - uv.v * 8.0f;
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    uint8_t v = 0;
                    if (aurora::abi::texture_cube_map(xb, yb, zb, &cc)) {
                        const int64_t sx =
                            static_cast<int64_t>(cc.s_q16) * kTexDim;
                        const int64_t sy =
                            static_cast<int64_t>(cc.t_q16) * kTexDim;
                        const int64_t fxs = sx - 32768, fys = sy - 32768;
                        const int64_t x0 = fxs >> 16, y0 = fys >> 16;
                        const uint32_t tx =
                            static_cast<uint32_t>(fxs) & 0xffffu;
                        const uint32_t ty =
                            static_cast<uint32_t>(fys) & 0xffffu;
                        auto tapb = [&](int64_t qx, int64_t qy) -> uint8_t {
                            const auto ct = aurora::abi::texture_cube_face_tap(
                                cc.face, qx, qy, kTexDim,
                                aurora::abi::TEXTURE_ADDRESS_CLAMP,
                                aurora::abi::TEXTURE_ADDRESS_CLAMP, nullptr);
                            return 128u <= depth_pixel(ct.face, ct.x, ct.y)
                                       ? 255u
                                       : 0u;
                        };
                        const int64_t invx = 65536 - tx, invy = 65536 - ty;
                        const auto b00 = tapb(x0, y0), b10 = tapb(x0 + 1, y0);
                        const auto b01 = tapb(x0, y0 + 1),
                                   b11 = tapb(x0 + 1, y0 + 1);
                        const uint64_t h0 = static_cast<uint64_t>(b00) * invx +
                                            static_cast<uint64_t>(b10) * tx;
                        const uint64_t h1 = static_cast<uint64_t>(b01) * invx +
                                            static_cast<uint64_t>(b11) * tx;
                        const uint64_t val = h0 * invy + h1 * ty;
                        v = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
                    }
                    const size_t off =
                        (static_cast<size_t>(py) * kSize + px) * 4;
                    for (uint32_t c = 0; c < 4; ++c) ns_lin_want[off + c] = v;
                }
            }
            uint32_t nsmm = 0;
            nslok = nslok &&
                    compare_images(ns_lin_got, ns_lin_want, 0,
                                   "cube non-seamless shadow linear",
                                   &nsmm) &&
                    nsmm == 0;
            EXPECT(nslok && nsmm == 0,
                   "cube non-seamless shadow compare linear");
            if (nslok && nsmm == 0) {
                std::printf("ok   cube non-seamless shadow compare linear: "
                            "%u/%u pixels match the CPU reference\n",
                            kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), ns_lin_got.begin(),
                               ns_lin_got.end());
            }
            // The flag must change the shadow edge result relative to the
            // seamless compare image above.
            size_t ns_diffs = 0;
            if (nslok && ns_lin_got.size() == lin_got.size())
                for (size_t i = 0; i < ns_lin_got.size(); ++i)
                    if (ns_lin_got[i] != lin_got[i]) ++ns_diffs;
            EXPECT(nslok && ns_diffs > 0,
                   "non-seamless shadow linear differs from seamless");
            if (nslok && ns_diffs > 0)
                std::printf("ok   cube non-seamless shadow differs from "
                            "seamless (%zu byte differences)\n", ns_diffs);
            ok = ok && nslok && nsmm == 0 && ns_diffs > 0;
            if (ssamp_ns_lin)
                vkDestroySampler(ctx.device, ssamp_ns_lin, nullptr);
            // G6.6p: cube compare anisotropy is accepted; an isotropic
            // face-local direction selects one ellipse tap and matches the
            // non-anisotropic linear compare image (seamless coverage stays
            // exercised by the old shader's linear render above).
            VkSampler ssamp_iso_lin = VK_NULL_HANDLE;
            VkSampler ssamp_aniso = VK_NULL_HANDLE;
            bool aok = sok &&
                       create_sampler(
                           ctx, VK_FILTER_LINEAR,
                           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                           &ssamp_iso_lin,
                           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true,
                           VK_COMPARE_OP_LESS_OR_EQUAL) &&
                       create_sampler(
                           ctx, VK_FILTER_LINEAR,
                           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                           &ssamp_aniso,
                           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true,
                           VK_COMPARE_OP_LESS_OR_EQUAL, true, 4.0f);
            std::vector<uint8_t> iso_lin_got, aniso_got;
            if (aok)
                aok = draw_textured(ctx, &p_shadow_iso, rp, fb, target,
                                    shadow, ssamp_iso_lin, vb, rb, rb_mem,
                                    &iso_lin_got, nullptr, kSize) &&
                      draw_textured(ctx, &p_shadow_iso, rp, fb, target,
                                    shadow, ssamp_aniso, vb, rb, rb_mem,
                                    &aniso_got, nullptr, kSize);
            uint32_t amm = 0;
            if (aok)
                aok = compare_images(aniso_got, iso_lin_got, 0,
                                     "cube implicit shadow compare aniso",
                                     &amm) && amm == 0;
            EXPECT(aok && amm == 0,
                   "cube implicit-LOD shadow compare aniso linear");
            if (aok && amm == 0) {
                std::printf("ok   cube implicit-LOD shadow compare aniso "
                            "linear: %u/%u pixels match one-tap linear\n",
                            kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), aniso_got.begin(),
                               aniso_got.end());
            }
            ok = ok && aok && amm == 0;
            if (ssamp_iso_lin)
                vkDestroySampler(ctx.device, ssamp_iso_lin, nullptr);
            if (ssamp_aniso)
                vkDestroySampler(ctx.device, ssamp_aniso, nullptr);
            if (ssamp_lin) vkDestroySampler(ctx.device, ssamp_lin, nullptr);
            if (ssamp) vkDestroySampler(ctx.device, ssamp, nullptr);
        }
        destroy_image(ctx, &shadow);
    }

    // ---- negative matrix: create flags/layers/usage, views, dispatch ------
    {
        auto expect_image_fail = [&](const char* what, VkImageType type,
                                     uint32_t layers,
                                     VkSampleCountFlagBits samples,
                                     VkImageCreateFlags flags,
                                     VkImageUsageFlags usage,
                                     VkFormat fmt) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = type;
            ii.format = fmt;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = layers;
            ii.samples = samples;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = usage;
            ii.flags = flags;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        const VkImageType k2D = VK_IMAGE_TYPE_2D;
        const VkImageUsageFlags base_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ok = ok && expect_image_fail(
            "cube flag with 5 layers", k2D, 5, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        {
            // Cube-compatible images require at least 6 layers; trailing
            // layers beyond complete cube faces are legal and addressable by
            // 2D_ARRAY views.
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 15;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = base_usage;
            ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r == VK_SUCCESS,
                   "cube flag with 15 layers accepted");
            ok = ok && r == VK_SUCCESS;
        }
        ok = ok && expect_image_fail(
            "cube flag with 64 layers", k2D, 64, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "cube flag with 66 layers", k2D, 66, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "cube flag with 4x MSAA", k2D, 6, VK_SAMPLE_COUNT_4_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 6;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT;
            ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r == VK_SUCCESS,
                   "cube colour attachment image accepted");
            if (r == VK_SUCCESS)
                std::printf("ok   cube colour attachment image accepted\n");
            ok = ok && r == VK_SUCCESS;
        }
        ok = ok && expect_image_fail(
            "cube storage usage", k2D, 6, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "cube combined create flags", k2D, 6, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT,
            base_usage, VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "cube 3D image type", VK_IMAGE_TYPE_3D, 6, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "cube non-image format", k2D, 6, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, base_usage,
            VK_FORMAT_R32G32B32_SFLOAT);
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 4, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 6;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = base_usage;
            ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r != VK_SUCCESS, "cube non-square extent rejected loudly");
            if (r != VK_SUCCESS)
                std::printf("ok   cube non-square extent rejected loudly "
                            "(VkResult %d)\n", static_cast<int>(r));
            ok = ok && r != VK_SUCCESS;
        }

        auto expect_view_fail = [&](const char* what, Image& img,
                                    VkImageViewType vt, uint32_t base,
                                    uint32_t count, uint32_t levels,
                                    uint32_t mip_base = 0) -> bool {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r =
                make_view(img, vt, base, count, levels, &v, mip_base);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        ok = ok && expect_view_fail(
            "CUBE view base layer not multiple of 6", cube,
            VK_IMAGE_VIEW_TYPE_CUBE, 1, 6, kMips);
        ok = ok && expect_view_fail(
            "CUBE view layerCount 12", cube, VK_IMAGE_VIEW_TYPE_CUBE, 0, 12,
            kMips);
        ok = ok && expect_view_fail(
            "CUBE view layerCount 1", cube, VK_IMAGE_VIEW_TYPE_CUBE, 0, 1,
            kMips);
        ok = ok && expect_view_fail(
            "CUBE view base mip out of range", cube, VK_IMAGE_VIEW_TYPE_CUBE,
            0, 6, 1, kMips);
        ok = ok && expect_view_fail(
            "CUBE view mip range overrun", cube, VK_IMAGE_VIEW_TYPE_CUBE, 0,
            6, kMips, 1);
        ok = ok && expect_view_fail(
            "CUBE view zero levelCount at base mip", cube,
            VK_IMAGE_VIEW_TYPE_CUBE, 0, 6, 0, 1);
        ok = ok && expect_view_fail(
            "CUBE_ARRAY view layerCount 8", cube,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 8, kMips);
        ok = ok && expect_view_fail(
            "CUBE_ARRAY view base layer not multiple of 6", carray,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 3, 6, kMips);
        ok = ok && expect_view_fail(
            "CUBE_ARRAY view base mip out of range", carray,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 6, 1, kMips);
        ok = ok && expect_view_fail(
            "CUBE_ARRAY view mip range overrun", carray,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 6, kMips, 1);
        ok = ok && expect_view_fail(
            "CUBE_ARRAY view layerCount 0", carray,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 0, kMips);
        ok = ok && expect_view_fail(
            "3D view unsupported", cube, VK_IMAGE_VIEW_TYPE_3D, 0, 1, 1);
        // Core imageCubeArray feature gating: a device created without the
        // feature rejects CUBE_ARRAY views loudly.
        {
            float nprio = 1.0f;
            VkDeviceQueueCreateInfo nqci{};
            nqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            nqci.queueFamilyIndex = 0;
            nqci.queueCount = 1;
            nqci.pQueuePriorities = &nprio;
            VkDeviceCreateInfo ndci{};
            ndci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            ndci.queueCreateInfoCount = 1;
            ndci.pQueueCreateInfos = &nqci;
            VkDevice nofeat = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(ctx.phys, &ndci, nullptr, &nofeat) ==
                       VK_SUCCESS,
                   "device without imageCubeArray created");
            if (nofeat) {
                Ctx nf;
                nf.instance = ctx.instance;
                nf.phys = ctx.phys;
                nf.device = nofeat;
                Image nimg{};
                const bool nmade = create_image_array(
                    nf, &nimg, kTexDim, kTexDim, kMips, kCubeLayers,
                    VK_FORMAT_R8G8B8A8_UNORM, cube_usage,
                    VK_IMAGE_VIEW_TYPE_2D, 0, 1,
                    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
                ok = ok && nmade;
                if (nmade) {
                    VkImageViewCreateInfo nvi{};
                    nvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    nvi.image = nimg.image;
                    nvi.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                    nvi.format = VK_FORMAT_R8G8B8A8_UNORM;
                    nvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                            kMips, 0, kCubeLayers};
                    VkImageView nview = VK_NULL_HANDLE;
                    const VkResult nr = vkCreateImageView(
                        nofeat, &nvi, nullptr, &nview);
                    if (nview) vkDestroyImageView(nofeat, nview, nullptr);
                    EXPECT(nr == VK_ERROR_FEATURE_NOT_PRESENT,
                           "CUBE_ARRAY view rejected without "
                           "imageCubeArray");
                    if (nr == VK_ERROR_FEATURE_NOT_PRESENT)
                        std::printf("ok   CUBE_ARRAY view rejected without "
                                    "imageCubeArray (VkResult %d)\n",
                                    static_cast<int>(nr));
                    destroy_image(nf, &nimg);
                }
                vkDestroyDevice(nofeat, nullptr);
            }
        }
        // Missing CUBE_COMPATIBLE image flag rejects cube views.
        Image noncube{};
        bool made = create_image_array(ctx, &noncube, kTexDim, kTexDim, 1,
                                       kCubeLayers, VK_FORMAT_R8G8B8A8_UNORM,
                                       cube_usage, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                       0, kCubeLayers);
        ok = ok && made;
        if (made) {
            ok = ok && expect_view_fail(
                "CUBE view without cube-compatible flag", noncube,
                VK_IMAGE_VIEW_TYPE_CUBE, 0, 6, 1);
            ok = ok && expect_view_fail(
                "CUBE_ARRAY view without cube-compatible flag", noncube,
                VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 6, 1);
            destroy_image(ctx, &noncube);
        }

        auto expect_draw_reject = [&](const char* what, Pipeline* pipe,
                                      Image* img_wrap) -> bool {
            VkSampler samp = VK_NULL_HANDLE;
            bool good = create_sampler(
                ctx, VK_FILTER_NEAREST,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &samp);
            VkResult sr = VK_SUCCESS;
            std::vector<uint8_t> tmp;
            good = good && draw_textured(ctx, pipe, rp, fb, target, *img_wrap,
                                         samp, vb, rb, rb_mem, &tmp, &sr,
                                         kSize);
            if (samp) vkDestroySampler(ctx.device, samp, nullptr);
            EXPECT(sr != VK_SUCCESS, what);
            if (sr != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(sr));
            return good && sr != VK_SUCCESS;
        };
        // samplerCube with a CUBE_ARRAY view and samplerCubeArray with CUBE.
        ok = ok && expect_draw_reject(
            "samplerCube with CUBE_ARRAY view rejected", &p_cube, &carray);
        ok = ok && expect_draw_reject(
            "samplerCubeArray with CUBE view rejected", &p_array, &cube);
        // sampler2D with a CUBE view rejected.
        {
            Image tmp = cube;
            VkImageView face_view = VK_NULL_HANDLE;
            if (make_view(cube, VK_IMAGE_VIEW_TYPE_CUBE, 0, 6, kMips,
                          &face_view) == VK_SUCCESS) {
                tmp.view = face_view;
                ok = ok && expect_draw_reject(
                    "sampler2D with CUBE view rejected", &p_2d, &tmp);
                vkDestroyImageView(ctx.device, face_view, nullptr);
            } else {
                EXPECT(false, "temporary CUBE view for mismatch test");
                ok = false;
            }
        }
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(out_all.data()),
                  static_cast<std::streamsize>(out_all.size()));
        ok = static_cast<bool>(out);
    }

    destroy_pipeline(ctx, &p_cube);
    destroy_pipeline(ctx, &p_array);
    destroy_pipeline(ctx, &p_lod);
    destroy_pipeline(ctx, &p_shadow);
    destroy_pipeline(ctx, &p_shadow_imp);
    destroy_pipeline(ctx, &p_shadow_iso);
    destroy_pipeline(ctx, &p_cube_grad);
    destroy_pipeline(ctx, &p_shadow_lod);
    destroy_pipeline(ctx, &p_shadow_dynlod);
    destroy_pipeline(ctx, &p_shadow_array_lod);
    destroy_pipeline(ctx, &p_shadow_array_dynlod);
    destroy_pipeline(ctx, &p_2d);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &target);
    destroy_image(ctx, &cube);
    destroy_image(ctx, &carray);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

// ---------------------------------------------------------------------------
// G6.6l: bounded 3D (volume) texture Vulkan test (host RefBackend + RTL).
// ---------------------------------------------------------------------------
bool test_volume(Ctx& ctx, const char* out_path) {
    constexpr uint32_t kSize = 16;
    constexpr uint32_t kTexDim = 8;
    constexpr uint32_t kMips = 3;
    constexpr uint32_t kBaseDepth = 4;
    const VkImageUsageFlags vol_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxImageDimension3D == 256,
           "maxImageDimension3D advertises the bounded 256-slice limit");
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, vol_usage, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 && ifp.maxExtent.height == 4096 &&
               ifp.maxExtent.depth == 256 && ifp.maxArrayLayers == 1,
           "3D format properties advertise 4096x4096x256 and one layer");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
               0, &ifp) != VK_SUCCESS,
           "3D colour-attachment format properties rejected");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, vol_usage, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.depth == 256,
           "3D BC compressed format properties accepted (Batch 14 X1)");

    auto create_volume = [&](Image* out, uint32_t w, uint32_t h, uint32_t d,
                             uint32_t mips, VkFormat format,
                             VkImageUsageFlags usage) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_3D;
        ii.format = format;
        ii.extent = {w, h, d};
        ii.mipLevels = mips;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
            VK_SUCCESS) {
            EXPECT(false, "volume image create");
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                VK_SUCCESS) {
            EXPECT(false, "volume image bind");
            return false;
        }
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
        vi.format = format;
        const VkImageAspectFlags aspect =
            format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_COLOR_BIT;
        vi.subresourceRange = {aspect, 0, mips, 0, 1};
        if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) !=
            VK_SUCCESS) {
            EXPECT(false, "volume image view create");
            return false;
        }
        return true;
    };

    auto submit_cb = [&](const char* what) -> bool {
        VkResult er = vkEndCommandBuffer(ctx.cb);
        if (er != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            EXPECT(false, what);
            return false;
        }
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        return true;
    };

    auto vol_pixel = [](uint32_t z, uint32_t mip, uint32_t x, uint32_t y,
                        uint32_t c) -> uint8_t {
        const uint32_t v = 11u + z * 61u + mip * 23u + x * 13u + y * 7u +
                           c * 37u + (((x + y + z) & 1u) ? 17u : 0u);
        return static_cast<uint8_t>(v & 0xFFu);
    };
    auto mip_dim = [](uint32_t m) {
        return std::max(1u, kTexDim >> m);
    };
    auto mip_depth = [](uint32_t m) {
        return std::max(1u, kBaseDepth >> m);
    };
    uint64_t mip_size[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t mip_off[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t m = 0; m < kMips; ++m) {
        const uint32_t w = mip_dim(m);
        mip_size[m] = static_cast<uint64_t>(w) * w * mip_depth(m) * 4;
        if (m) mip_off[m] = mip_off[m - 1] + mip_size[m - 1];
    }
    const uint64_t image_bytes = mip_off[kMips - 1] + mip_size[kMips - 1];

    Image tex{};
    bool ok = create_volume(&tex, kTexDim, kTexDim, kBaseDepth, kMips,
                            VK_FORMAT_R8G8B8A8_UNORM, vol_usage);
    if (!ok) return false;

    // Volume layout: mip levels pack depth_i z-slices; each slice is
    // rowPitch * rows bytes; depthPitch is the slice stride and arrayPitch=0.
    bool layout_ok = true;
    for (uint32_t m = 0; m < kMips; ++m) {
        VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, 0};
        VkSubresourceLayout lay{};
        vkGetImageSubresourceLayout(ctx.device, tex.image, &sub, &lay);
        const uint32_t w = mip_dim(m);
        const uint64_t slice = static_cast<uint64_t>(w) * w * 4;
        const uint32_t d = mip_depth(m);
        if (lay.offset != mip_off[m] || lay.rowPitch != w * 4ull ||
            lay.size != slice * d || lay.depthPitch != slice ||
            lay.arrayPitch != 0)
            layout_ok = false;
    }
    EXPECT(layout_ok,
           "3D subresource layout is tightly packed z-slices per mip");
    if (layout_ok)
        std::printf("ok   volume image layout: %u mips, depths 4/2/1, "
                    "%llu bytes total\n", kMips,
                    static_cast<unsigned long long>(image_bytes));

    auto upload_volume = [&](Image& img) -> bool {
        std::vector<uint8_t> staging(image_bytes);
        for (uint32_t m = 0; m < kMips; ++m) {
            const uint32_t w = mip_dim(m), d = mip_depth(m);
            size_t off = mip_off[m];
            for (uint32_t z = 0; z < d; ++z)
                for (uint32_t y = 0; y < w; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        for (uint32_t c = 0; c < 4; ++c)
                            staging[off++] = vol_pixel(z, m, x, y, c);
        }
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = make_buffer(ctx, staging.size(),
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
        if (!sb) return false;
        void* mapped = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, staging.data(), staging.size());
        vkUnmapMemory(ctx.device, sm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        for (uint32_t m = 0; m < kMips; ++m) {
            const uint32_t w = mip_dim(m), d = mip_depth(m);
            VkBufferImageCopy r{};
            r.bufferOffset = mip_off[m];
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            r.imageExtent = {w, w, d};
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
        }
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
        bar.image = img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kMips, 0, 1};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);
        const bool submitted = submit_cb("volume upload submit");
        destroy_buffer(ctx, sb, sm);
        return submitted;
    };
    ok = ok && upload_volume(tex);

    auto readback_volume = [&](Image& img, uint32_t mip, int32_t zoff,
                               uint32_t depth, uint32_t rllen, uint32_t rih,
                               const char* what) -> bool {
        const uint32_t w = mip_dim(mip);
        const uint32_t row_elems = rllen ? rllen : w;
        const uint32_t slice_rows = (rih ? rih : w) * depth;
        const uint64_t bytes =
            static_cast<uint64_t>(row_elems) * 4 * slice_rows;
        VkDeviceMemory rm = VK_NULL_HANDLE;
        VkBuffer rb = make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  &rm);
        if (!rb) return false;
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map));
        std::memset(map, 0xA5, bytes);
        vkUnmapMemory(ctx.device, rm);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
        r.imageOffset = {0, 0, zoff};
        r.imageExtent = {w, w, depth};
        r.bufferRowLength = rllen;
        r.bufferImageHeight = rih;
        vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL, rb,
                               1, &r);
        const bool sub = submit_cb(what);
        bool exact = sub;
        if (sub) {
            VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map));
            const uint8_t* got = static_cast<const uint8_t*>(map);
            for (uint32_t z = 0; z < depth && exact; ++z) {
                const uint64_t buf_slice =
                    static_cast<uint64_t>(z) * (rih ? rih : w) * row_elems *
                    4;
                for (uint32_t y = 0; y < w && exact; ++y) {
                    for (uint32_t x = 0; x < w; ++x)
                        for (uint32_t c = 0; c < 4; ++c) {
                            const uint64_t bo =
                                buf_slice +
                                (static_cast<uint64_t>(y) * row_elems + x) *
                                    4 + c;
                            if (got[bo] != vol_pixel(
                                              static_cast<uint32_t>(zoff) + z,
                                              mip, x, y, c)) {
                                exact = false;
                                break;
                            }
                        }
                }
            }
            vkUnmapMemory(ctx.device, rm);
        }
        destroy_buffer(ctx, rb, rm);
        return exact;
    };
    bool transfer_ok = true;
    for (uint32_t m = 0; m < kMips; ++m)
        transfer_ok = transfer_ok &&
                      readback_volume(tex, m, 0, mip_depth(m), 0, 0,
                                      "volume full mip readback");
    EXPECT(transfer_ok, "volume transfer/readback matches upload (all mips)");
    if (transfer_ok)
        std::printf("ok   volume transfer readback: 3 mips x z-slices, %llu "
                    "bytes exact\n",
                    static_cast<unsigned long long>(image_bytes));
    bool subset_ok = readback_volume(tex, 0, 1, 2, 0, 0,
                                     "volume z-offset readback");
    EXPECT(subset_ok,
           "volume z-offset=1 depth=2 readback matches slices 1..2");
    if (subset_ok)
        std::printf("ok   volume z-slice copy: imageOffset.z=1 depth=2 dense "
                    "slices exact\n");
    bool padded_ok = readback_volume(tex, 0, 1, 1, kTexDim + 2, kTexDim + 1,
                                     "volume padded rowLength readback");
    EXPECT(padded_ok,
           "volume bufferRowLength/bufferImageHeight slice stride exact");
    if (padded_ok)
        std::printf("ok   volume padded slice copy: rowLength=%u "
                    "imageHeight=%u exact\n", kTexDim + 2, kTexDim + 1);
    ok = ok && transfer_ok && subset_ok && padded_ok;

    // 3D shadow-format volumes: create + dense transfer/readback for
    // R8/R16/D16/D32.  Compare sampling itself is exercised by the raw TMU
    // differential and TMU testbench (GLSL has no sampler3DShadow spelling).
    for (VkFormat fmt : {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_UNORM,
                         VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT}) {
        const uint32_t bpp = (fmt == VK_FORMAT_R8_UNORM)
                                 ? 1u
                                 : ((fmt == VK_FORMAT_R16_UNORM ||
                                     fmt == VK_FORMAT_D16_UNORM)
                                        ? 2u
                                        : 4u);
        const VkImageAspectFlags aspect =
            fmt == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                        : VK_IMAGE_ASPECT_COLOR_BIT;
        Image sfmt{};
        bool dok = create_volume(&sfmt, 4, 4, 2, 1, fmt,
                                 VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        ok = ok && dok;
        if (dok) {
            std::vector<uint8_t> src(static_cast<size_t>(2) * 4 * 4 * bpp);
            for (size_t i = 0; i < src.size(); ++i)
                src[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            bool cok = sb && rb;
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, src.data(), src.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkBufferImageCopy r{};
                r.imageSubresource = {aspect, 0, 0, 1};
                r.imageExtent = {4, 4, 2};
                vkCmdCopyBufferToImage(ctx.cb, sb, sfmt.image,
                                       VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                VkBufferImageCopy wback{};
                wback.imageSubresource = {aspect, 0, 0, 1};
                wback.imageExtent = {4, 4, 2};
                vkCmdCopyImageToBuffer(ctx.cb, sfmt.image,
                                       VK_IMAGE_LAYOUT_GENERAL, rb, 1,
                                       &wback);
                cok = submit_cb("volume shadow format transfer submit");
                if (cok) {
                    VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    cok = std::memcmp(map, src.data(), src.size()) == 0;
                    vkUnmapMemory(ctx.device, rm);
                }
            }
            EXPECT(cok, "3D shadow-format volume transfer/readback exact");
            if (cok)
                std::printf("ok   volume shadow format %d layout/transfer: "
                            "2 slices %zu bytes exact\n",
                            static_cast<int>(fmt), src.size());
            ok = ok && cok;
            destroy_buffer(ctx, sb, sm);
            destroy_buffer(ctx, rb, rm);
        }
        destroy_image(ctx, &sfmt);
    }

    // ---- graphics sampling: per-slice nearest/linear/trilinear + explicit ---
    VkRenderPass rp = VK_NULL_HANDLE;
    Image target{};
    ok = ok && create_render_pass(ctx, &rp);
    ok = ok && create_image_format(ctx, &target, kSize, kSize,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kSize);
    Pipeline p_sample{}, p_lod{}, p_2d{}, p_aniso{}, p_grad{}, p_lodnz{};
    Pipeline p_volshadow{}, p_volshadow_lod{}, p_volgradw{};
    ok = ok && create_texture_pipeline(ctx, rp, "volume_sample", &p_sample,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "volume_lod", &p_lod, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample", &p_2d,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "volume_aniso", &p_aniso,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "volume_grad", &p_grad,
                                       kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "volume_grad_w",
                                       &p_volgradw, kSize);
    ok = ok && create_texture_pipeline(ctx, rp, "volume_lod_nz", &p_lodnz,
                                       kSize);
    const std::vector<uint8_t> vol_shadow_src_blob = patch_shadow_2d_to_3d(
        read_file(std::string(AURORA_SPV_DIR) +
                  "/volume_shadow_src.frag.spv"));
    const std::vector<uint8_t> vol_shadow_lod_blob = patch_shadow_2d_to_3d(
        read_file(std::string(AURORA_SPV_DIR) +
                  "/volume_shadow_lod_src.frag.spv"));
    EXPECT(!vol_shadow_src_blob.empty() && !vol_shadow_lod_blob.empty(),
           "patched 3D shadow SPIR-V fixtures");
    ok = ok && !vol_shadow_src_blob.empty() && !vol_shadow_lod_blob.empty() &&
         create_texture_pipeline(ctx, rp, "volume_shadow_src", &p_volshadow,
                                 kSize, 1, nullptr, &vol_shadow_src_blob);
    ok = ok && create_texture_pipeline(
                   ctx, rp, "volume_shadow_lod_src", &p_volshadow_lod, kSize,
                   1, nullptr, &vol_shadow_lod_blob);
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof kQuad,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vb_mem);
    ok = ok && vb != VK_NULL_HANDLE;
    if (ok) {
        void* map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &map));
        std::memcpy(map, kQuad, sizeof kQuad);
        vkUnmapMemory(ctx.device, vb_mem);
    }
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, kSize * kSize * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    ok = ok && rb != VK_NULL_HANDLE;
    if (!ok) return false;

    auto cpu_vol_sample = [&](uint32_t mip, float u, float v, float w,
                              bool linear, uint8_t out[4]) {
        u = wrap_coord_mode(u, 0);
        v = wrap_coord_mode(v, 0);
        w = wrap_coord_mode(w, 0);
        const uint32_t wd = mip_dim(mip), hd = mip_dim(mip),
                       dd = mip_depth(mip);
        auto at = [&](uint32_t z, uint32_t x, uint32_t y, uint32_t c) {
            x = std::min(x, wd - 1);
            y = std::min(y, hd - 1);
            z = std::min(z, dd - 1);
            return static_cast<float>(vol_pixel(z, mip, x, y, c));
        };
        if (!linear) {
            const uint32_t x = std::min<uint32_t>(
                static_cast<uint32_t>(std::floor(u * static_cast<float>(wd))),
                wd - 1);
            const uint32_t y = std::min<uint32_t>(
                static_cast<uint32_t>(std::floor(v * static_cast<float>(hd))),
                hd - 1);
            const uint32_t z = std::min<uint32_t>(
                static_cast<uint32_t>(std::floor(w * static_cast<float>(dd))),
                dd - 1);
            for (uint32_t c = 0; c < 4; ++c)
                out[c] = vol_pixel(z, mip, x, y, c);
            return;
        }
        const float fx = u * static_cast<float>(wd) - 0.5f;
        const float fy = v * static_cast<float>(hd) - 0.5f;
        const float fz = w * static_cast<float>(dd) - 0.5f;
        const int32_t x0 = static_cast<int32_t>(std::floor(fx));
        const int32_t y0 = static_cast<int32_t>(std::floor(fy));
        const int32_t z0 = static_cast<int32_t>(std::floor(fz));
        const float tx = fx - static_cast<float>(x0);
        const float ty = fy - static_cast<float>(y0);
        const float tz = fz - static_cast<float>(z0);
        auto clamp_i = [](int32_t i, uint32_t n) -> uint32_t {
            if (i < 0) return 0;
            if (static_cast<uint32_t>(i) >= n) return n - 1;
            return static_cast<uint32_t>(i);
        };
        auto bilin = [&](int32_t zi, float col[4]) {
            const uint32_t z = clamp_i(zi, dd);
            for (uint32_t c = 0; c < 4; ++c) {
                const float top =
                    lerp(at(z, clamp_i(x0, wd), clamp_i(y0, hd), c),
                         at(z, clamp_i(x0 + 1, wd), clamp_i(y0, hd), c), tx);
                const float bot =
                    lerp(at(z, clamp_i(x0, wd), clamp_i(y0 + 1, hd), c),
                         at(z, clamp_i(x0 + 1, wd), clamp_i(y0 + 1, hd), c),
                         tx);
                col[c] = lerp(top, bot, ty);
            }
        };
        float b0[4], b1[4];
        bilin(z0, b0);
        bilin(z0 + 1, b1);
        for (uint32_t c = 0; c < 4; ++c) {
            const float val = lerp(b0[c], b1[c], tz);
            out[c] = static_cast<uint8_t>(std::min(
                255.0f, std::max(0.0f, std::floor(val + 0.5f))));
        }
    };

    struct VolCase {
        const char* name;
        Pipeline* pipe;
        float span;
        VkFilter filter;
        VkSamplerMipmapMode mipmode;
        float bias;
        int tolerance;
        bool trilinear_mips;
        uint32_t mip;
        int wrap_w;
        float w_shift;
    } vol_cases[] = {
        {"volume nearest slices", &p_sample, 1.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0, false, 0, 0, 0.0f},
        {"volume trilinear linear", &p_sample, 1.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 1, false, 0, 0, 0.0f},
        {"volume trilinear mip blend", &p_sample, 4.0f, VK_FILTER_LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, -0.5f, 2, true, 0, 0, 0.0f},
        {"volume explicit Lod0", &p_lod, 1.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0, false, 0, 0, 0.0f},
        {"volume explicit Grad", &p_grad, 1.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0, false, 0, 0, 0.0f},
        {"volume explicit Lod1 repeatW", &p_lodnz, 1.0f, VK_FILTER_NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 0, false, 1, 1, -1.0f},
    };
    std::vector<uint8_t> out_all;
    std::vector<uint8_t> nearest_img;
    for (const VolCase& sc : vol_cases) {
        Vertex verts[6];
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
            verts[i].uv[0] *= sc.span;
            verts[i].uv[1] *= sc.span;
        }
        VkDeviceMemory vb2_mem = VK_NULL_HANDLE;
        VkBuffer vb2 = make_buffer(ctx, sizeof verts,
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                   &vb2_mem);
        if (!vb2) return false;
        void* vb_map = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb2_mem, 0, VK_WHOLE_SIZE, 0,
                             &vb_map));
        std::memcpy(vb_map, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb2_mem);
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = sc.filter;
        si.minFilter = sc.filter;
        si.mipmapMode = sc.mipmode;
        const VkSamplerAddressMode wmode =
            sc.wrap_w == 1   ? VK_SAMPLER_ADDRESS_MODE_REPEAT
            : sc.wrap_w == 2 ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
            : sc.wrap_w == 3 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                             : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeU = si.addressModeV =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = wmode;
        si.mipLodBias = sc.bias;
        si.minLod = 0.0f;
        si.maxLod = 3.0f;
        VkSampler sampler = VK_NULL_HANDLE;
        ok = ok && vkCreateSampler(ctx.device, &si, nullptr, &sampler) ==
                       VK_SUCCESS;
        std::vector<uint8_t> got;
        if (ok)
            ok = draw_textured(ctx, sc.pipe, rp, fb, target, tex, sampler,
                               vb2, rb, rb_mem, &got, nullptr, kSize);
        std::vector<uint8_t> want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            const uint32_t band = static_cast<uint32_t>(
                std::floor((static_cast<float>(py) + 0.5f) * 0.25f));
            const float wcoord = wrap_coord_mode(
                (static_cast<float>(band) + 0.5f) * 0.25f + sc.w_shift,
                sc.wrap_w);
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, sc.span, sc.span);
                uint8_t rgba[4] = {0, 0, 0, 0};
                if (sc.trilinear_mips) {
                    uint8_t a[4], b[4];
                    cpu_vol_sample(0, uv.u, uv.v, wcoord, true, a);
                    cpu_vol_sample(1, uv.u, uv.v, wcoord, true, b);
                    for (int c = 0; c < 4; ++c)
                        rgba[c] = static_cast<uint8_t>(std::floor(
                            0.5f * (static_cast<float>(a[c]) +
                                    static_cast<float>(b[c])) +
                            0.5f));
                } else {
                    cpu_vol_sample(sc.mip, uv.u, uv.v, wcoord,
                                   sc.filter == VK_FILTER_LINEAR, rgba);
                }
                std::memcpy(want.data() +
                                (static_cast<size_t>(py) * kSize + px) * 4,
                            rgba, 4);
            }
        }
        uint32_t mm = 0;
        if (ok) {
            ok = compare_images(got, want, sc.tolerance, sc.name, &mm) &&
                 mm == 0 && ok;
            EXPECT(mm == 0, sc.name);
            if (ok && mm == 0)
                std::printf("ok   %s: %u/%u pixels match the CPU reference\n",
                            sc.name, kSize * kSize, kSize * kSize);
            out_all.insert(out_all.end(), got.begin(), got.end());
        }
        if (std::string(sc.name) == "volume nearest slices")
            nearest_img = got;
        if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
        destroy_buffer(ctx, vb2, vb2_mem);
    }

    // ---- sampled 3D view with baseMipLevel > 0 / levelCount subset -------
    {
        auto make_vol_view = [&](uint32_t mip_base, uint32_t mip_levels,
                                 VkImageView* out) -> VkResult {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip_base,
                                   mip_levels, 0, 1};
            return vkCreateImageView(ctx.device, &vi, nullptr, out);
        };
        VkImageView base_view = VK_NULL_HANDLE;
        const VkResult br = make_vol_view(1, 2, &base_view);
        EXPECT(br == VK_SUCCESS,
               "sampled 3D baseMip=1 levelCount=2 view accepted");
        VkImageView bad_view = VK_NULL_HANDLE;
        const VkResult bad_base = make_vol_view(kMips, 1, &bad_view);
        if (bad_view) vkDestroyImageView(ctx.device, bad_view, nullptr);
        bad_view = VK_NULL_HANDLE;
        const VkResult bad_over = make_vol_view(1, kMips, &bad_view);
        if (bad_view) vkDestroyImageView(ctx.device, bad_view, nullptr);
        EXPECT(bad_base != VK_SUCCESS && bad_over != VK_SUCCESS,
               "3D view base mip/mip range overrun rejected loudly");
        ok = ok && br == VK_SUCCESS && bad_base != VK_SUCCESS &&
             bad_over != VK_SUCCESS;
        if (br == VK_SUCCESS)
            std::printf("ok   sampled 3D views: baseMip=1 levelCount=2 "
                        "accepted, out-of-range/overrun rejected\n");
        auto run_vol_base = [&](const char* name, Pipeline* pipe,
                                uint32_t mip, int wrap_w,
                                float w_shift) -> bool {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            const VkSamplerAddressMode wmode =
                wrap_w == 1 ? VK_SAMPLER_ADDRESS_MODE_REPEAT
                            : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.addressModeU = si.addressModeV =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.addressModeW = wmode;
            si.minLod = 0.0f;
            si.maxLod = 3.0f;
            VkSampler smp = VK_NULL_HANDLE;
            bool g = base_view != VK_NULL_HANDLE &&
                     vkCreateSampler(ctx.device, &si, nullptr, &smp) ==
                         VK_SUCCESS;
            Image wrapped = tex;
            wrapped.view = base_view;
            VkDeviceMemory vb3_mem = VK_NULL_HANDLE;
            VkBuffer vb3 = make_buffer(ctx, sizeof kQuad,
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                       &vb3_mem);
            g = g && vb3 != VK_NULL_HANDLE;
            if (g) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, vb3_mem, 0, VK_WHOLE_SIZE,
                                     0, &map));
                std::memcpy(map, kQuad, sizeof kQuad);
                vkUnmapMemory(ctx.device, vb3_mem);
            }
            std::vector<uint8_t> got;
            if (g)
                g = draw_textured(ctx, pipe, rp, fb, target, wrapped, smp,
                                  vb3, rb, rb_mem, &got, nullptr, kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                const uint32_t band = static_cast<uint32_t>(
                    std::floor((static_cast<float>(py) + 0.5f) * 0.25f));
                const float wcoord = wrap_coord_mode(
                    (static_cast<float>(band) + 0.5f) * 0.25f + w_shift,
                    wrap_w);
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    uint8_t rgba[4] = {0, 0, 0, 0};
                    cpu_vol_sample(mip, uv.u, uv.v, wcoord, false, rgba);
                    std::memcpy(want.data() +
                                    (static_cast<size_t>(py) * kSize + px) * 4,
                                rgba, 4);
                }
            }
            uint32_t mm = 0;
            if (g)
                g = compare_images(got, want, 0, name, &mm) && mm == 0;
            EXPECT(g && mm == 0, name);
            if (g && mm == 0) {
                std::printf("ok   %s: %u/%u pixels match underlying mip %u\n",
                            name, kSize * kSize, kSize * kSize, mip);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && g && mm == 0;
            if (smp) vkDestroySampler(ctx.device, smp, nullptr);
            destroy_buffer(ctx, vb3, vb3_mem);
            return g && mm == 0;
        };
        run_vol_base("3D baseMip=1 explicit Lod0", &p_lod, 1, 0, 0.0f);
        run_vol_base("3D baseMip=1 explicit Lod1 repeatW", &p_lodnz, 2, 1,
                     -1.0f);
        if (base_view) vkDestroyImageView(ctx.device, base_view, nullptr);
    }
    if (nearest_img.size() == kSize * kSize * 4) {
        auto sample_at = [&](uint32_t x, uint32_t y) {
            return std::array<uint8_t, 4>{
                nearest_img[(y * kSize + x) * 4 + 0],
                nearest_img[(y * kSize + x) * 4 + 1],
                nearest_img[(y * kSize + x) * 4 + 2],
                nearest_img[(y * kSize + x) * 4 + 3]};
        };
        const auto a = sample_at(4, 2), b = sample_at(4, 6),
                   c = sample_at(4, 10), d = sample_at(4, 14);
        const bool distinct = a != b && b != c && c != d && a != d;
        EXPECT(distinct, "volume per-slice bands sample distinct content");
        if (distinct)
            std::printf("ok   volume slice bands distinct: "
                        "z0=(%u,%u,%u,%u) z1=(%u,%u,%u,%u) "
                        "z2=(%u,%u,%u,%u) z3=(%u,%u,%u,%u)\n",
                        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
                        c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]);
        ok = ok && distinct;
    }

    // ---- W-only explicit Grad selects mip 1 through the depth footprint ---
    {
        VkSampler wg_s = VK_NULL_HANDLE;
        VkSamplerCreateInfo wsi{};
        wsi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        wsi.magFilter = wsi.minFilter = VK_FILTER_NEAREST;
        wsi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        wsi.addressModeU = wsi.addressModeV = wsi.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        wsi.minLod = 0.0f;
        wsi.maxLod = 3.0f;
        bool wgok = vkCreateSampler(ctx.device, &wsi, nullptr, &wg_s) ==
                    VK_SUCCESS;
        std::vector<uint8_t> wg_got;
        if (wgok)
            wgok = draw_textured(ctx, &p_volgradw, rp, fb, target, tex,
                                 wg_s, vb, rb, rb_mem, &wg_got, nullptr,
                                 kSize);
        std::vector<uint8_t> wg_want(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                uint8_t rgba[4] = {0, 0, 0, 0};
                cpu_vol_sample(1, uv.u, uv.v, 0.5f, false, rgba);
                std::memcpy(wg_want.data() +
                                (static_cast<size_t>(py) * kSize + px) * 4,
                            rgba, 4);
            }
        }
        uint32_t wgmm = 0;
        if (wgok)
            wgok = compare_images(wg_got, wg_want, 0, "volume W-grad mip",
                                  &wgmm) && wgmm == 0;
        EXPECT(wgok && wgmm == 0,
               "volume explicit Grad W footprint selects mip 1");
        if (wgok && wgmm == 0)
            std::printf("ok   volume explicit Grad W footprint selects "
                        "mip 1: %u/%u pixels\n", kSize * kSize,
                        kSize * kSize);
        ok = ok && wgok && wgmm == 0;
        if (wg_s) vkDestroySampler(ctx.device, wg_s, nullptr);
    }

    // ---- G6.6r: 3D shadow compare through patched SPIR-V (implicit/explicit) -
    {
        constexpr uint32_t kSw = 4, kSh = 4, kSd = 2;
        auto shval = [](uint32_t z, uint32_t x, uint32_t y) -> uint8_t {
            return static_cast<uint8_t>((z * 96u + y * 31u + x * 17u + 9u) &
                                        0xFFu);
        };
        Image shtex{};
        bool sok = create_volume(
            &shtex, kSw, kSh, kSd, 1, VK_FORMAT_R8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        if (sok) {
            std::vector<uint8_t> src(kSw * kSh * kSd);
            for (uint32_t z = 0; z < kSd; ++z)
                for (uint32_t y = 0; y < kSh; ++y)
                    for (uint32_t x = 0; x < kSw; ++x)
                        src[(z * kSh + y) * kSw + x] = shval(z, x, y);
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, src.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            sok = sb != VK_NULL_HANDLE;
            if (sok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, src.data(), src.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkBufferImageCopy r{};
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {kSw, kSh, kSd};
                vkCmdCopyBufferToImage(ctx.cb, sb, shtex.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                       &r);
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                bar.image = shtex.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &bar);
                sok = submit_cb("volume shadow upload submit");
            }
            destroy_buffer(ctx, sb, sm);
        }
        ok = ok && sok;
        VkSampler shsamp = VK_NULL_HANDLE;
        if (sok)
            sok = create_sampler(ctx, VK_FILTER_NEAREST,
                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 &shsamp, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                 true, VK_COMPARE_OP_LESS_OR_EQUAL);
        ok = ok && sok;
        std::vector<uint8_t> want_sh(kSize * kSize * 4, 0);
        for (uint32_t py = 0; py < kSize; ++py) {
            const uint32_t band = static_cast<uint32_t>(
                std::floor((static_cast<float>(py) + 0.5f) * 0.25f));
            const float wcoord =
                wrap_coord_mode((static_cast<float>(band) + 0.5f) * 0.25f, 0);
            for (uint32_t px = 0; px < kSize; ++px) {
                const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                const uint32_t qu = q16c(uv.u), qv = q16c(uv.v),
                               qw = q16c(wcoord);
                const uint32_t x =
                    std::min<uint32_t>((qu * kSw) >> 16, kSw - 1);
                const uint32_t y =
                    std::min<uint32_t>((qv * kSh) >> 16, kSh - 1);
                const uint32_t z =
                    std::min<uint32_t>((qw * kSd) >> 16, kSd - 1);
                const uint8_t raw = shval(z, x, y);
                const uint8_t pass = raw >= 128u ? 255u : 0u;
                const size_t off =
                    (static_cast<size_t>(py) * kSize + px) * 4;
                want_sh[off + 0] = want_sh[off + 1] = want_sh[off + 2] =
                    want_sh[off + 3] = pass;
            }
        }
        struct ShCase {
            const char* name;
            Pipeline* pipe;
        } shcases[] = {
            {"volume shadow compare implicit nearest", &p_volshadow},
            {"volume shadow compare explicit Lod0 nearest", &p_volshadow_lod},
        };
        for (const ShCase& sc : shcases) {
            std::vector<uint8_t> got;
            bool g = sok && draw_textured(ctx, sc.pipe, rp, fb, target, shtex,
                                          shsamp, vb, rb, rb_mem, &got, nullptr,
                                          kSize);
            uint32_t mm = 0;
            if (g) g = compare_images(got, want_sh, 0, sc.name, &mm) &&
                        mm == 0;
            EXPECT(g && mm == 0, sc.name);
            if (g && mm == 0) {
                std::printf("ok   %s: %u/%u pixels match the CPU reference\n",
                            sc.name, kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && g && mm == 0;
        }
        if (shsamp)
            vkDestroySampler(ctx.device, shsamp, nullptr);
        destroy_image(ctx, &shtex);
    }

    // ---- G6.6p volume anisotropy: smooth W gives nonzero W gradients ------
    {
        struct VolAnisoCase {
            const char* name;
            float span_u, span_v;
            VkFilter filter;
            float max_aniso;
        } acases[] = {
            {"volume aniso 4x U-major nearest", 1.5f, 6.0f,
             VK_FILTER_NEAREST, 4.0f},
            {"volume aniso 4x U-major linear", 1.5f, 6.0f,
             VK_FILTER_LINEAR, 4.0f},
            {"volume aniso 8x V/W-major linear", 1.5f, 24.0f,
             VK_FILTER_LINEAR, 8.0f},
        };
        auto fbits = [](float f) -> uint32_t {
            uint32_t b = 0;
            std::memcpy(&b, &f, 4);
            return b;
        };
        for (const VolAnisoCase& c : acases) {
            Vertex verts[6];
            for (int i = 0; i < 6; ++i) {
                std::memcpy(&verts[i], &kQuad[i], sizeof(Vertex));
                verts[i].uv[0] *= c.span_u;
                verts[i].uv[1] *= c.span_v;
            }
            VkDeviceMemory avb_mem = VK_NULL_HANDLE;
            VkBuffer avb = make_buffer(ctx, sizeof verts,
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                       &avb_mem);
            bool aok = avb != VK_NULL_HANDLE;
            if (aok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, avb_mem, 0, VK_WHOLE_SIZE,
                                     0, &map));
                std::memcpy(map, verts, sizeof verts);
                vkUnmapMemory(ctx.device, avb_mem);
            }
            VkSampler samp = VK_NULL_HANDLE;
            aok = aok && create_sampler(
                            ctx, c.filter,
                            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &samp,
                            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                            VK_COMPARE_OP_NEVER, true, c.max_aniso);
            std::vector<uint8_t> got;
            if (aok)
                aok = draw_textured(ctx, &p_aniso, rp, fb, target, tex, samp,
                                    avb, rb, rb_mem, &got, nullptr, kSize);
            const float du_dx = c.span_u / static_cast<float>(kSize);
            const float dv_dy = c.span_v / static_cast<float>(kSize);
            const int32_t da = aurora::abi::texture_scaled_deriv_signed(
                fbits(du_dx), kTexDim);
            const int32_t db = aurora::abi::texture_scaled_deriv_signed(
                fbits(0.0f), kTexDim);
            const int32_t dc = aurora::abi::texture_scaled_deriv_signed(
                fbits(0.0f), kTexDim);
            const int32_t dd = aurora::abi::texture_scaled_deriv_signed(
                fbits(dv_dy), kTexDim);
            const int32_t de = aurora::abi::texture_scaled_deriv_signed(
                fbits(8.0f * du_dx), kBaseDepth);
            const int32_t df = aurora::abi::texture_scaled_deriv_signed(
                fbits(0.0f), kBaseDepth);
            const uint32_t aniso =
                c.max_aniso >= 8.0f ? 8u
                                    : (c.max_aniso >= 4.0f ? 4u
                                                          : (c.max_aniso >= 2.0f
                                                                 ? 2u
                                                                 : 1u));
            const bool linear = c.filter == VK_FILTER_LINEAR;
            const auto vol = aurora::abi::texture_aniso_volume(
                da, db, dc, dd, de, df, aniso,
                aurora::abi::texture_aniso_budget(linear ? 1u : 0u));
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, c.span_u,
                                            c.span_v);
                    const float w0 = 0.25f + 8.0f * uv.u;
                    auto clamp01f = [](float x) {
                        return std::min(1.0f, std::max(0.0f, x));
                    };
                    const float bu = clamp01f(uv.u);
                    const float bv = clamp01f(uv.v);
                    const float bw = clamp01f(w0);
                    uint32_t sum[4] = {0, 0, 0, 0};
                    for (uint32_t sw = 0; sw < vol.w_taps; ++sw) {
                        const int32_t dw =
                            vol.w_taps > 1
                                ? aurora::abi::texture_aniso_ellipse_offset(
                                      vol.w_taps, sw)
                                : 0;
                        for (uint32_t s = 0; s < vol.uv_taps; ++s) {
                            int32_t du = 0, dv = 0;
                            const int32_t off =
                                aurora::abi::texture_aniso_ellipse_offset(
                                    vol.uv_taps, s);
                            aurora::abi::texture_aniso_rotate(
                                vol.cos_q16, vol.sin_q16, off, &du, &dv);
                            auto shift = [](int32_t q, uint32_t dim) {
                                return static_cast<float>(q) /
                                       (65536.0f * static_cast<float>(dim));
                            };
                            uint8_t t[4] = {0, 0, 0, 0};
                            cpu_vol_sample(
                                0, bu + shift(du, kTexDim),
                                bv + shift(dv, kTexDim),
                                bw + shift(dw, kBaseDepth), linear, t);
                            for (uint32_t ch = 0; ch < 4; ++ch)
                                sum[ch] += t[ch];
                        }
                    }
                    const uint32_t n = vol.subsamples;
                    const size_t off =
                        (static_cast<size_t>(py) * kSize + px) * 4;
                    for (uint32_t ch = 0; ch < 4; ++ch)
                        want[off + ch] = static_cast<uint8_t>(
                            (sum[ch] + n / 2) / n);
                }
            }
            uint32_t mm = 0;
            if (aok)
                aok = compare_images(got, want, 2, c.name, &mm) && mm == 0;
            EXPECT(aok && mm == 0, c.name);
            if (aok && mm == 0) {
                std::printf("ok   %s: %u/%u pixels match the CPU reference\n",
                            c.name, kSize * kSize, kSize * kSize);
                out_all.insert(out_all.end(), got.begin(), got.end());
            }
            ok = ok && aok && mm == 0;
            if (samp) vkDestroySampler(ctx.device, samp, nullptr);
            destroy_buffer(ctx, avb, avb_mem);
        }
    }

    // ---- integer 3D volumes through the compute path (TLD + TEX Lod0) ----
    {
        constexpr uint32_t kIW = 4, kIH = 4, kID = 2;
        constexpr size_t kOutBytes = 32 * 16;
        std::vector<uint8_t> texels(kIW * kIH * kID * 4);
        for (uint32_t z = 0; z < kID; ++z)
            for (uint32_t y = 0; y < kIH; ++y)
                for (uint32_t x = 0; x < kIW; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        texels[((z * kIH + y) * kIW + x) * 4 + c] =
                            static_cast<uint8_t>(
                                (x * 37u + y * 53u + z * 71u + c * 97u +
                                 13u) & 0xFFu);
        auto widen = [&](bool is_signed) {
            std::vector<uint8_t> out(kOutBytes);
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t x = i & 3u, y = (i >> 2) & 3u, z = i >> 4;
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint8_t b =
                        texels[((z * kIH + y) * kIW + x) * 4 + c];
                    const uint32_t wv =
                        is_signed
                            ? static_cast<uint32_t>(static_cast<int32_t>(
                                  static_cast<int8_t>(b)))
                            : static_cast<uint32_t>(b);
                    std::memcpy(out.data() + (i * 4 + c) * 4, &wv, 4);
                }
            }
            return out;
        };
        const std::vector<uint8_t> want_u = widen(false);
        const std::vector<uint8_t> want_i = widen(true);
        Image ivu{}, ivi{};
        const VkImageUsageFlags iusage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        bool iok = create_volume(&ivu, kIW, kIH, kID, 1,
                                 VK_FORMAT_R8G8B8A8_UINT, iusage);
        iok = iok && create_volume(&ivi, kIW, kIH, kID, 1,
                                   VK_FORMAT_R8G8B8A8_SINT, iusage);
        auto upload_i = [&](Image& img) -> bool {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, texels.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            if (!sb) return false;
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
            std::memcpy(map, texels.data(), texels.size());
            vkUnmapMemory(ctx.device, sm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {kIW, kIH, kID};
            vkCmdCopyBufferToImage(ctx.cb, sb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = img.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            const bool sub = submit_cb("volume integer upload submit");
            destroy_buffer(ctx, sb, sm);
            return sub;
        };
        iok = iok && upload_i(ivu) && upload_i(ivi);
        VkSampler ismp = VK_NULL_HANDLE;
        iok = iok &&
               create_int_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                  VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                                  &ismp);
        VkDeviceMemory om = VK_NULL_HANDLE;
        VkBuffer ob = make_buffer(ctx, kOutBytes,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &om);
        iok = iok && ob != VK_NULL_HANDLE;
        struct IntCase {
            const char* spv;
            Image* img;
            const std::vector<uint8_t>* want;
            const char* label;
        } icases[] = {
            {"volume_fetch_u.spv", &ivu, &want_u,
             "volume RGBA8_UINT texelFetch"},
            {"volume_fetch_i.spv", &ivi, &want_i,
             "volume RGBA8_SINT texelFetch"},
            {"volume_sample_u.spv", &ivu, &want_u,
             "volume RGBA8_UINT nearest Lod-0 sample"},
            {"volume_sample_i.spv", &ivi, &want_i,
             "volume RGBA8_SINT nearest Lod-0 sample"},
        };
        for (const IntCase& c : icases) {
            IntPipeline ip{};
            bool made = iok && create_int_pipeline(ctx, c.spv, &ip);
            EXPECT(made, (std::string("volume integer pipeline: ") + c.spv).c_str());
            if (!made) {
                destroy_int_pipeline(ctx, &ip);
                iok = false;
                continue;
            }
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, om, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                VK_SUCCESS) {
                std::memset(mapped, 0, kOutBytes);
                vkUnmapMemory(ctx.device, om);
            }
            update_int_desc(ctx, ip, c.img->view, ismp, ob, kOutBytes);
            VkResult sr = VK_SUCCESS;
            bool good = dispatch_int(ctx, ip, &sr) && sr == VK_SUCCESS;
            uint32_t mismatches = 0;
            if (good &&
                vkMapMemory(ctx.device, om, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                    VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(mapped);
                if (std::memcmp(got, c.want->data(), kOutBytes) != 0) {
                    for (size_t i = 0; i < 32 * 4; ++i) {
                        uint32_t g = 0, wv = 0;
                        std::memcpy(&g, got + i * 4, 4);
                        std::memcpy(&wv, c.want->data() + i * 4, 4);
                        if (g != wv) {
                            if (mismatches < 4)
                                std::fprintf(stderr,
                                             "  %s mismatch %zu: got %08x "
                                             "want %08x\n",
                                             c.label, i, g, wv);
                            ++mismatches;
                        }
                    }
                }
                out_all.insert(out_all.end(), got, got + kOutBytes);
                vkUnmapMemory(ctx.device, om);
            } else {
                good = false;
            }
            EXPECT(good && mismatches == 0, c.label);
            if (good && mismatches == 0)
                std::printf("ok   %s: 128/128 words exact (zero/sign "
                            "extended)\n", c.label);
            iok = iok && good && mismatches == 0;
            destroy_int_pipeline(ctx, &ip);
        }
        destroy_buffer(ctx, ob, om);
        if (ismp) vkDestroySampler(ctx.device, ismp, nullptr);
        destroy_image(ctx, &ivu);
        destroy_image(ctx, &ivi);
        ok = ok && iok;
    }

    // ---- Batch 14 X1: bounded 2D-slice BC1..BC5 volumes (4x4 blocks,
    // per-slice block grid, depth-halving mips, exact shared BC decode).
    {
        const uint32_t bc_w = 8, bc_h = 8, bc_d = 2, bc_mips = 2;
        const VkFormat bc_fmt = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        const uint32_t dfmt = 4u;
        const uint32_t bb = aurora::tex::bc_block_bytes(dfmt);
        uint32_t mw[8] = {}, mh[8] = {}, md[8] = {}, mp[8] = {},
                 mr[8] = {}, ms[8] = {};
        uint64_t mo[8] = {};
        for (uint32_t m = 0; m < bc_mips; ++m) {
            mw[m] = std::max(1u, bc_w >> m);
            mh[m] = std::max(1u, bc_h >> m);
            md[m] = std::max(1u, bc_d >> m);
            const uint32_t nx = (mw[m] + 3u) / 4u;
            const uint32_t ny = (mh[m] + 3u) / 4u;
            mp[m] = nx * bb;
            mr[m] = ny;
            ms[m] = mp[m] * ny;
            if (m) mo[m] = mo[m - 1] + static_cast<uint64_t>(ms[m - 1]) *
                                           md[m - 1];
        }
        const uint64_t bc_total = mo[bc_mips - 1] +
                                  static_cast<uint64_t>(ms[bc_mips - 1]) *
                                      md[bc_mips - 1];
        std::vector<uint8_t> bc_data(static_cast<size_t>(bc_total), 0);
        std::vector<std::vector<uint8_t>> bc_texels(bc_mips);
        for (uint32_t m = 0; m < bc_mips; ++m) {
            const uint32_t nx = (mw[m] + 3u) / 4u;
            const uint32_t ny = (mh[m] + 3u) / 4u;
            bc_texels[m].assign(static_cast<size_t>(mw[m]) * mh[m] * md[m] *
                                    4,
                                0);
            for (uint32_t z = 0; z < md[m]; ++z) {
                std::vector<uint8_t> slice_blocks(static_cast<size_t>(nx) *
                                                  ny * bb);
                for (uint32_t by = 0; by < ny; ++by)
                    for (uint32_t bx = 0; bx < nx; ++bx) {
                        const size_t bo =
                            (static_cast<size_t>(by) * nx + bx) * bb;
                        for (uint32_t i = 0; i < bb; ++i)
                            slice_blocks[bo + i] = static_cast<uint8_t>(
                                (m * 37u + z * 71u + bx * 19u + by * 29u +
                                 i * 53u + 7u) &
                                0xFFu);
                        const uint64_t off =
                            mo[m] + static_cast<uint64_t>(z) * ms[m] +
                            static_cast<uint64_t>(by) * mp[m] +
                            static_cast<uint64_t>(bx) * bb;
                        std::memcpy(bc_data.data() + off,
                                    slice_blocks.data() + bo, bb);
                    }
                std::vector<uint8_t> slice_tex =
                    decode_bc_image(slice_blocks, dfmt, mw[m], mh[m]);
                std::memcpy(bc_texels[m].data() +
                                static_cast<size_t>(z) * mw[m] * mh[m] * 4,
                            slice_tex.data(), slice_tex.size());
            }
        }
        Image btex{};
        bool bok = create_volume(&btex, bc_w, bc_h, bc_d, bc_mips, bc_fmt,
                                 vol_usage);
        // format properties / query matrix for BC volumes.
        {
            VkImageFormatProperties ifp{};
            EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                       ctx.phys, bc_fmt, VK_IMAGE_TYPE_3D,
                       VK_IMAGE_TILING_LINEAR, vol_usage, 0, &ifp) ==
                       VK_SUCCESS &&
                       ifp.maxExtent.depth == 256,
                   "3D BC1 format properties accepted");
        }
        if (bok) {
            bool lay_ok = true;
            for (uint32_t m = 0; m < bc_mips; ++m) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, 0};
                VkSubresourceLayout lay{};
                vkGetImageSubresourceLayout(ctx.device, btex.image, &sub,
                                            &lay);
                if (lay.offset != mo[m] || lay.rowPitch != mp[m] ||
                    lay.depthPitch != ms[m] ||
                    lay.size != static_cast<uint64_t>(ms[m]) * md[m] ||
                    lay.arrayPitch != 0)
                    lay_ok = false;
            }
            EXPECT(lay_ok, "3D BC1 layout uses 4x4 block rows/slices");
            if (lay_ok)
                std::printf("ok   BC1 3D layout: 2 mips (8x8x2, 4x4x1), "
                            "rowPitches 16/8, slice strides 32/8\n");
            bok = bok && lay_ok;
        }
        if (bok) {
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, bc_data.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rbuf = make_buffer(ctx, bc_data.size(),
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            bool cok = sb && rbuf;
            if (cok) {
                void* map = nullptr;
                vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map);
                std::memcpy(map, bc_data.data(), bc_data.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
                if (cok) {
                    for (uint32_t m = 0; m < bc_mips; ++m) {
                        VkBufferImageCopy r{};
                        r.bufferOffset = mo[m];
                        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0,
                                              1};
                        r.imageExtent = {mw[m], mh[m], md[m]};
                        vkCmdCopyBufferToImage(
                            ctx.cb, sb, btex.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                    }
                    {
                        VkImageMemoryBarrier bar{};
                        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                            VK_QUEUE_FAMILY_IGNORED;
                        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                            VK_ACCESS_SHADER_READ_BIT;
                        bar.image = btex.image;
                        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                                bc_mips, 0, 1};
                        vkCmdPipelineBarrier(
                            ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT |
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &bar);
                    }
                    for (uint32_t m = 0; m < bc_mips; ++m) {
                        VkBufferImageCopy r{};
                        r.bufferOffset = mo[m];
                        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0,
                                              1};
                        r.imageExtent = {mw[m], mh[m], md[m]};
                        vkCmdCopyImageToBuffer(ctx.cb, btex.image,
                                               VK_IMAGE_LAYOUT_GENERAL, rbuf,
                                               1, &r);
                    }
                    cok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
                }
                if (cok) {
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &ctx.cb;
                    cok = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                              VK_SUCCESS &&
                          vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
                }
                if (cok) {
                    void* map = nullptr;
                    vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0, &map);
                    cok = std::memcmp(map, bc_data.data(), bc_data.size()) ==
                          0;
                    vkUnmapMemory(ctx.device, rm);
                }
            }
            EXPECT(cok, "BC1 volume transfer/readback exact");
            if (cok)
                std::printf("ok   BC1 volume transfer/readback: %llu bytes "
                            "exact\n",
                            static_cast<unsigned long long>(bc_total));
            bok = bok && cok;
            if (sb) destroy_buffer(ctx, sb, sm);
            if (rbuf) destroy_buffer(ctx, rbuf, rm);
        }
        auto cpu_bc_vol = [&](const std::vector<uint8_t>& tex, uint32_t tw,
                              uint32_t th, uint32_t td, float u, float v,
                              float ww, bool linear, uint8_t out[4]) {
            u = wrap_coord_mode(u, 0);
            v = wrap_coord_mode(v, 0);
            ww = wrap_coord_mode(ww, 0);
            auto at = [&](int32_t zi, int32_t xi, int32_t yi, uint32_t c) {
                const uint32_t z = zi < 0 ? 0
                                    : static_cast<uint32_t>(zi) >= td
                                        ? td - 1
                                        : static_cast<uint32_t>(zi);
                const uint32_t x = xi < 0 ? 0
                                    : static_cast<uint32_t>(xi) >= tw
                                        ? tw - 1
                                        : static_cast<uint32_t>(xi);
                const uint32_t y = yi < 0 ? 0
                                    : static_cast<uint32_t>(yi) >= th
                                        ? th - 1
                                        : static_cast<uint32_t>(yi);
                return static_cast<float>(
                    tex[((static_cast<size_t>(z) * th + y) * tw + x) * 4 +
                        c]);
            };
            if (!linear) {
                const uint32_t x = std::min<uint32_t>(
                    static_cast<uint32_t>(
                        std::floor(u * static_cast<float>(tw))),
                    tw - 1);
                const uint32_t y = std::min<uint32_t>(
                    static_cast<uint32_t>(
                        std::floor(v * static_cast<float>(th))),
                    th - 1);
                const uint32_t z = std::min<uint32_t>(
                    static_cast<uint32_t>(
                        std::floor(ww * static_cast<float>(td))),
                    td - 1);
                const size_t ti =
                    ((static_cast<size_t>(z) * th + y) * tw + x) * 4;
                for (uint32_t c = 0; c < 4; ++c) out[c] = tex[ti + c];
                return;
            }
            const float fx = u * static_cast<float>(tw) - 0.5f;
            const float fy = v * static_cast<float>(th) - 0.5f;
            const float fz = ww * static_cast<float>(td) - 0.5f;
            const int32_t x0 = static_cast<int32_t>(std::floor(fx));
            const int32_t y0 = static_cast<int32_t>(std::floor(fy));
            const int32_t z0 = static_cast<int32_t>(std::floor(fz));
            const float tx = fx - static_cast<float>(x0);
            const float ty = fy - static_cast<float>(y0);
            const float tz = fz - static_cast<float>(z0);
            auto bilin = [&](int32_t zi, float col[4]) {
                for (uint32_t c = 0; c < 4; ++c) {
                    const float top =
                        lerp(at(zi, x0, y0, c), at(zi, x0 + 1, y0, c), tx);
                    const float bot =
                        lerp(at(zi, x0, y0 + 1, c),
                             at(zi, x0 + 1, y0 + 1, c), tx);
                    col[c] = lerp(top, bot, ty);
                }
            };
            float b0[4], b1[4];
            bilin(z0, b0);
            bilin(z0 + 1, b1);
            for (uint32_t c = 0; c < 4; ++c) {
                const float val = lerp(b0[c], b1[c], tz);
                out[c] = static_cast<uint8_t>(std::min(
                    255.0f, std::max(0.0f, std::floor(val + 0.5f))));
            }
        };
        auto make_bc_sampler = [&](VkFilter filter,
                                   VkSamplerMipmapMode mipmode, float minLod,
                                   float maxLod, VkSampler* out_s) {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = filter;
            si.mipmapMode = mipmode;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.minLod = minLod;
            si.maxLod = maxLod;
            return vkCreateSampler(ctx.device, &si, nullptr, out_s) ==
                   VK_SUCCESS;
        };
        VkSampler bnear = VK_NULL_HANDLE, blin = VK_NULL_HANDLE,
                  bmip = VK_NULL_HANDLE;
        bok = bok &&
              make_bc_sampler(VK_FILTER_NEAREST,
                              VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 3.0f,
                              &bnear) &&
              make_bc_sampler(VK_FILTER_LINEAR,
                              VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 3.0f,
                              &blin) &&
              make_bc_sampler(VK_FILTER_NEAREST,
                              VK_SAMPLER_MIPMAP_MODE_NEAREST, 1.0f, 1.0f,
                              &bmip);
        auto draw_bc = [&](const char* name, VkSampler smp, bool linear,
                           uint32_t mip, int tol) -> bool {
            std::vector<uint8_t> got;
            bool g = draw_textured(ctx, &p_sample, rp, fb, target, btex, smp,
                                   vb, rb, rb_mem, &got, nullptr, kSize);
            std::vector<uint8_t> want(kSize * kSize * 4, 0);
            for (uint32_t py = 0; py < kSize; ++py) {
                const uint32_t band = static_cast<uint32_t>(
                    std::floor((static_cast<float>(py) + 0.5f) * 0.25f));
                const float wcoord =
                    (static_cast<float>(band) + 0.5f) * 0.25f;
                for (uint32_t px = 0; px < kSize; ++px) {
                    const UV uv = interp_uv(px, py, kSize, 1.0f, 1.0f);
                    cpu_bc_vol(bc_texels[mip], mw[mip], mh[mip], md[mip],
                               uv.u, uv.v, wcoord, linear,
                               want.data() +
                                   (static_cast<size_t>(py) * kSize + px) *
                                       4);
                }
            }
            uint32_t mm = 0;
            if (g)
                g = compare_images(got, want, tol, name, &mm) && mm == 0;
            EXPECT(g, name);
            if (g)
                std::printf("ok   %s: %u/%u pixels match CPU BC volume "
                            "decode\n",
                            name, kSize * kSize, kSize * kSize);
            if (g) out_all.insert(out_all.end(), got.begin(), got.end());
            return g;
        };
        if (bok) {
            bok = draw_bc("BC1 volume nearest z slices", bnear, false, 0, 0) &&
                  draw_bc("BC1 volume linear U/V/W blend", blin, true, 0,
                          1) &&
                  draw_bc("BC1 volume mip level1 selection", bmip, false, 1,
                          0) &&
                  bok;
        }
        EXPECT(bok, "BC1 3D volume sampling/transfer/mip matrix");
        if (bnear) vkDestroySampler(ctx.device, bnear, nullptr);
        if (blin) vkDestroySampler(ctx.device, blin, nullptr);
        if (bmip) vkDestroySampler(ctx.device, bmip, nullptr);
        destroy_image(ctx, &btex);
        ok = ok && bok;
    }

    // ---- G6.6r.4 bounded 2D-slice ASTC volume sampling (padded edge blocks,
    // mips, depth 2 W nearest/linear, transfer/readback).
    {
        auto astc_void_block = [](uint8_t r, uint8_t g, uint8_t b,
                                  uint8_t a) {
            std::array<uint8_t, 16> blk{};
            const uint64_t lo = 0xFFFFFFFFFFFFFDFCull;
            std::memcpy(blk.data(), &lo, 8);
            blk[9] = r;
            blk[11] = g;
            blk[13] = b;
            blk[15] = a;
            return blk;
        };
        const uint32_t av_w = 10, av_h = 7, av_d = 2, av_mips = 2;
        uint32_t mw[8] = {}, mh[8] = {}, md[8] = {}, mp[8] = {},
                 mr[8] = {}, ms[8] = {};
        uint64_t mo[8] = {};
        for (uint32_t m = 0; m < av_mips; ++m) {
            mw[m] = std::max(1u, av_w >> m);
            mh[m] = std::max(1u, av_h >> m);
            md[m] = std::max(1u, av_d >> m);
            const uint32_t nx = (mw[m] + 3u) / 4u;
            mr[m] = (mh[m] + 3u) / 4u;
            mp[m] = nx * 16u;
            ms[m] = mp[m] * mr[m];
            if (m) mo[m] = mo[m - 1] + static_cast<uint64_t>(ms[m - 1]) *
                                           md[m - 1];
        }
        const uint64_t av_total = mo[av_mips - 1] +
                                  static_cast<uint64_t>(ms[av_mips - 1]) *
                                      md[av_mips - 1];
        std::vector<uint8_t> av_data(static_cast<size_t>(av_total), 0);
        std::vector<std::vector<uint8_t>> av_texels(av_mips);
        bool avok = true;
        for (uint32_t m = 0; m < av_mips; ++m) {
            const uint32_t nx = (mw[m] + 3u) / 4u;
            av_texels[m].assign(static_cast<size_t>(mw[m]) * mh[m] * md[m] *
                                    4,
                                0);
            for (uint32_t z = 0; z < md[m]; ++z)
                for (uint32_t by = 0; by < mr[m]; ++by)
                    for (uint32_t bx = 0; bx < nx; ++bx) {
                        const uint8_t r = static_cast<uint8_t>(
                            (23 + m * 47 + z * 71 + bx * 19 + by * 29) & 0xff);
                        const uint8_t g = static_cast<uint8_t>(
                            (211 - m * 37 - z * 53 - bx * 13 - by * 17) &
                            0xff);
                        const uint8_t b = static_cast<uint8_t>(
                            (37 + m * 29 + z * 43 + bx * 31 + by * 11) & 0xff);
                        const auto blk = astc_void_block(r, g, b, 255);
                        const uint64_t off = mo[m] +
                                             static_cast<uint64_t>(z) * ms[m] +
                                             static_cast<uint64_t>(by) * mp[m] +
                                             static_cast<uint64_t>(bx) * 16u;
                        std::memcpy(av_data.data() + off, blk.data(), 16);
                        for (uint32_t ly = 0; ly < 4; ++ly)
                            for (uint32_t lx = 0; lx < 4; ++lx) {
                                const uint32_t tx = bx * 4u + lx;
                                const uint32_t ty = by * 4u + ly;
                                if (tx >= mw[m] || ty >= mh[m]) continue;
                                aurora::tex::Rgba8 c{};
                                if (!aurora::tex::decode_astc(
                                        16, blk.data(), lx, ly, &c, false,
                                        true))
                                    avok = false;
                                const size_t ti =
                                    ((static_cast<size_t>(z) * mh[m] + ty) *
                                         mw[m] +
                                     tx) *
                                    4;
                                av_texels[m][ti + 0] = c.r;
                                av_texels[m][ti + 1] = c.g;
                                av_texels[m][ti + 2] = c.b;
                                av_texels[m][ti + 3] = c.a;
                            }
                    }
        }
        Image atex{};
        avok = avok && create_volume(&atex, av_w, av_h, av_d, av_mips,
                                     VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                                     vol_usage);
        if (avok) {
            bool lay_ok = true;
            for (uint32_t m = 0; m < av_mips; ++m) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, m, 0};
                VkSubresourceLayout lay{};
                vkGetImageSubresourceLayout(ctx.device, atex.image, &sub,
                                            &lay);
                if (lay.offset != mo[m] || lay.rowPitch != mp[m] ||
                    lay.depthPitch != ms[m] ||
                    lay.size != static_cast<uint64_t>(ms[m]) * md[m] ||
                    lay.arrayPitch != 0)
                    lay_ok = false;
            }
            EXPECT(lay_ok, "3D ASTC subresource layout uses block rows/slices");
            if (lay_ok)
                std::printf("ok   ASTC 3D layout: 2 mips (10x7x2, 5x3x1), "
                            "rowPitches 48/32, slice strides 96/32\n");
            avok = avok && lay_ok;
            VkDeviceMemory sm = VK_NULL_HANDLE;
            VkBuffer sb = make_buffer(ctx, av_data.size(),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &sm);
            avok = avok && sb != VK_NULL_HANDLE;
            if (sb) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memcpy(map, av_data.data(), av_data.size());
                vkUnmapMemory(ctx.device, sm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                for (uint32_t m = 0; m < av_mips; ++m) {
                    VkBufferImageCopy r{};
                    r.bufferOffset = mo[m];
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    r.imageExtent = {mw[m], mh[m], md[m]};
                    vkCmdCopyBufferToImage(
                        ctx.cb, sb, atex.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                }
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                    VK_ACCESS_SHADER_READ_BIT;
                bar.image = atex.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                        av_mips, 0, 1};
                vkCmdPipelineBarrier(
                    ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &bar);
                avok = avok && submit_cb("ASTC volume upload submit");
                destroy_buffer(ctx, sb, sm);
            }
            // Round-trip compressed bytes through image->buffer.
            VkDeviceMemory rm = VK_NULL_HANDLE;
            VkBuffer rb2 = make_buffer(ctx, av_data.size(),
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rm);
            bool rb_ok = rb2 != VK_NULL_HANDLE;
            if (rb2) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                for (uint32_t m = 0; m < av_mips; ++m) {
                    VkBufferImageCopy r{};
                    r.bufferOffset = mo[m];
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    r.imageExtent = {mw[m], mh[m], md[m]};
                    vkCmdCopyImageToBuffer(ctx.cb, atex.image,
                                           VK_IMAGE_LAYOUT_GENERAL, rb2, 1,
                                           &r);
                }
                rb_ok = rb_ok && submit_cb("ASTC volume readback submit");
                if (rb_ok) {
                    void* map = nullptr;
                    VK_CHECK(vkMapMemory(ctx.device, rm, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    rb_ok = std::memcmp(map, av_data.data(),
                                        av_data.size()) == 0;
                    vkUnmapMemory(ctx.device, rm);
                }
            }
            EXPECT(rb_ok, "ASTC volume compressed transfer/readback exact");
            if (rb_ok)
                std::printf("ok   ASTC volume transfer/readback: %llu bytes "
                            "padded blocks exact\n",
                            static_cast<unsigned long long>(av_total));
            avok = avok && rb_ok;
            destroy_buffer(ctx, rb2, rm);

            // Partial z-slice readback of the ASTC volume (imageOffset.z=1).
            {
                VkDeviceMemory zm = VK_NULL_HANDLE;
                VkBuffer zb = make_buffer(
                    ctx, static_cast<size_t>(ms[0]),
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &zm);
                bool zok = zb != VK_NULL_HANDLE;
                if (zok) {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                    VkBufferImageCopy r{};
                    r.bufferOffset = 0;
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    r.imageOffset = {0, 0, 1};
                    r.imageExtent = {mw[0], mh[0], 1};
                    vkCmdCopyImageToBuffer(ctx.cb, atex.image,
                                           VK_IMAGE_LAYOUT_GENERAL, zb, 1,
                                           &r);
                    zok = zok &&
                          submit_cb("ASTC volume z-slice readback submit");
                    if (zok) {
                        void* map = nullptr;
                        VK_CHECK(vkMapMemory(ctx.device, zm, 0, VK_WHOLE_SIZE,
                                             0, &map));
                        zok = std::memcmp(
                                  map,
                                  av_data.data() + mo[0] + ms[0],
                                  static_cast<size_t>(ms[0])) == 0;
                        vkUnmapMemory(ctx.device, zm);
                    }
                }
                EXPECT(zok, "ASTC volume z-offset partial slice readback");
                if (zok)
                    std::printf("ok   ASTC volume z-slice copy: "
                                "imageOffset.z=1 depth=1 %u bytes exact\n",
                                ms[0]);
                avok = avok && zok;
                destroy_buffer(ctx, zb, zm);
            }

            auto cpu_astc_vol = [&](const std::vector<uint8_t>& tex,
                                    uint32_t tw, uint32_t th, uint32_t td,
                                    float u, float v, float ww, bool linear,
                                    uint8_t out[4]) {
                u = wrap_coord_mode(u, 0);
                v = wrap_coord_mode(v, 0);
                ww = wrap_coord_mode(ww, 0);
                auto at = [&](int32_t zi, int32_t xi, int32_t yi,
                              uint32_t c) -> float {
                    const uint32_t z = zi < 0 ? 0
                                        : static_cast<uint32_t>(zi) >= td
                                            ? td - 1
                                            : static_cast<uint32_t>(zi);
                    const uint32_t x = xi < 0 ? 0
                                        : static_cast<uint32_t>(xi) >= tw
                                            ? tw - 1
                                            : static_cast<uint32_t>(xi);
                    const uint32_t y = yi < 0 ? 0
                                        : static_cast<uint32_t>(yi) >= th
                                            ? th - 1
                                            : static_cast<uint32_t>(yi);
                    return static_cast<float>(
                        tex[((static_cast<size_t>(z) * th + y) * tw + x) *
                                4 +
                            c]);
                };
                if (!linear) {
                    const uint32_t x = std::min<uint32_t>(
                        static_cast<uint32_t>(std::floor(
                            u * static_cast<float>(tw))),
                        tw - 1);
                    const uint32_t y = std::min<uint32_t>(
                        static_cast<uint32_t>(std::floor(
                            v * static_cast<float>(th))),
                        th - 1);
                    const uint32_t z = std::min<uint32_t>(
                        static_cast<uint32_t>(std::floor(
                            ww * static_cast<float>(td))),
                        td - 1);
                    const size_t ti =
                        ((static_cast<size_t>(z) * th + y) * tw + x) * 4;
                    for (uint32_t c = 0; c < 4; ++c) out[c] = tex[ti + c];
                    return;
                }
                const float fx = u * static_cast<float>(tw) - 0.5f;
                const float fy = v * static_cast<float>(th) - 0.5f;
                const float fz = ww * static_cast<float>(td) - 0.5f;
                const int32_t x0 = static_cast<int32_t>(std::floor(fx));
                const int32_t y0 = static_cast<int32_t>(std::floor(fy));
                const int32_t z0 = static_cast<int32_t>(std::floor(fz));
                const float tx = fx - static_cast<float>(x0);
                const float ty = fy - static_cast<float>(y0);
                const float tz = fz - static_cast<float>(z0);
                auto bilin = [&](int32_t zi, float col[4]) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        const float top =
                            lerp(at(zi, x0, y0, c), at(zi, x0 + 1, y0, c), tx);
                        const float bot =
                            lerp(at(zi, x0, y0 + 1, c),
                                 at(zi, x0 + 1, y0 + 1, c), tx);
                        col[c] = lerp(top, bot, ty);
                    }
                };
                float b0[4], b1[4];
                bilin(z0, b0);
                bilin(z0 + 1, b1);
                for (uint32_t c = 0; c < 4; ++c) {
                    const float val = lerp(b0[c], b1[c], tz);
                    out[c] = static_cast<uint8_t>(std::min(
                        255.0f, std::max(0.0f, std::floor(val + 0.5f))));
                }
            };
            auto make_av_sampler = [&](VkFilter filter,
                                       VkSamplerMipmapMode mipmode,
                                       float minLod, float maxLod,
                                       VkSampler* out_s) {
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = si.minFilter = filter;
                si.mipmapMode = mipmode;
                si.addressModeU = si.addressModeV = si.addressModeW =
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.minLod = minLod;
                si.maxLod = maxLod;
                return vkCreateSampler(ctx.device, &si, nullptr, out_s) ==
                       VK_SUCCESS;
            };
            VkSampler av_near = VK_NULL_HANDLE, av_lin = VK_NULL_HANDLE,
                      av_mip = VK_NULL_HANDLE;
            avok = avok &&
                   make_av_sampler(VK_FILTER_NEAREST,
                                   VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 3.0f,
                                   &av_near) &&
                   make_av_sampler(VK_FILTER_LINEAR,
                                   VK_SAMPLER_MIPMAP_MODE_NEAREST, 0.0f, 3.0f,
                                   &av_lin) &&
                   make_av_sampler(VK_FILTER_NEAREST,
                                   VK_SAMPLER_MIPMAP_MODE_NEAREST, 1.0f, 1.0f,
                                   &av_mip);
            auto draw_av = [&](const char* name, VkSampler smp, bool linear,
                               uint32_t mip, int tol) -> bool {
                std::vector<uint8_t> got;
                bool g = draw_textured(ctx, &p_sample, rp, fb, target, atex,
                                       smp, vb, rb, rb_mem, &got, nullptr,
                                       kSize);
                std::vector<uint8_t> want(kSize * kSize * 4, 0);
                for (uint32_t py = 0; py < kSize; ++py) {
                    const uint32_t band = static_cast<uint32_t>(
                        std::floor((static_cast<float>(py) + 0.5f) * 0.25f));
                    const float wcoord =
                        (static_cast<float>(band) + 0.5f) * 0.25f;
                    for (uint32_t px = 0; px < kSize; ++px) {
                        const UV uv =
                            interp_uv(px, py, kSize, 1.0f, 1.0f);
                        cpu_astc_vol(av_texels[mip], mw[mip], mh[mip],
                                     md[mip], uv.u, uv.v, wcoord, linear,
                                     want.data() +
                                         (static_cast<size_t>(py) * kSize +
                                          px) *
                                             4);
                    }
                }
                uint32_t mm = 0;
                if (g)
                    g = compare_images(got, want, tol, name, &mm) && mm == 0;
                EXPECT(g, name);
                if (g)
                    std::printf("ok   %s: %u/%u pixels match CPU ASTC volume "
                                "decode\n",
                                name, kSize * kSize, kSize * kSize);
                if (g) out_all.insert(out_all.end(), got.begin(), got.end());
                return g;
            };
            if (avok) {
                avok = draw_av("ASTC 4x4 volume nearest z slices", av_near,
                               false, 0, 0) &&
                       draw_av("ASTC 4x4 volume linear padded edge/W blend",
                               av_lin, true, 0, 1) &&
                       draw_av("ASTC 4x4 volume mip level1 selection", av_mip,
                               false, 1, 0) &&
                       avok;
            }
            if (av_near) vkDestroySampler(ctx.device, av_near, nullptr);
            if (av_lin) vkDestroySampler(ctx.device, av_lin, nullptr);
            if (av_mip) vkDestroySampler(ctx.device, av_mip, nullptr);
        }
        EXPECT(avok, "ASTC 3D volume sampling/transfer/padded edge matrix");
        ok = ok && avok;
        destroy_image(ctx, &atex);
    }

    // ---- negative matrix: formats, usage, views, sampler mismatches, copies
    {
        auto expect_image_fail = [&](const char* what, VkImageType type,
                                     uint32_t depth, uint32_t layers,
                                     VkSampleCountFlagBits samples,
                                     VkImageCreateFlags flags,
                                     VkImageUsageFlags usage, VkFormat fmt,
                                     uint32_t mips = 1) -> bool {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = type;
            ii.format = fmt;
            ii.extent = {8, 8, depth};
            ii.mipLevels = mips;
            ii.arrayLayers = layers;
            ii.samples = samples;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = usage;
            ii.flags = flags;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        const VkImageType k3D = VK_IMAGE_TYPE_3D;
        ok = ok && expect_image_fail(
            "3D arrayLayers 2", k3D, 4, 2,
            VK_SAMPLE_COUNT_1_BIT, 0, vol_usage, VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "3D 4x MSAA", k3D, 4, 1, VK_SAMPLE_COUNT_4_BIT, 0,
            vol_usage, VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "3D colour attachment usage", k3D, 4, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_FORMAT_R8G8B8A8_UNORM);
        // Uncompressed 3D storage images are supported (bounded 3D storage
        // slice); compressed 3D formats have no STORAGE role and reject.
        ok = ok && expect_image_fail(
            "3D storage usage", k3D, 4, 1, VK_SAMPLE_COUNT_1_BIT, 0,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
        ok = ok && expect_image_fail(
            "3D BC6H unsupported compressed", k3D, 4, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, vol_usage,
            VK_FORMAT_BC6H_UFLOAT_BLOCK);
        ok = ok && expect_image_fail(
            "3D ASTC HDR SFLOAT format", k3D, 4, 1, VK_SAMPLE_COUNT_1_BIT,
            0, vol_usage, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK);
        ok = ok && expect_image_fail(
            "3D D24S8 depth format", k3D, 4, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, vol_usage, VK_FORMAT_D24_UNORM_S8_UINT);
        ok = ok && expect_image_fail(
            "3D non-image format", k3D, 4, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, vol_usage,
            VK_FORMAT_R32G32B32_SFLOAT);
        ok = ok && expect_image_fail(
            "3D cube-compatible flag", k3D, 4, 1,
            VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            vol_usage, VK_FORMAT_R8G8B8A8_UNORM);
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
            ii.imageType = k3D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 4};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = vol_usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(r == VK_SUCCESS,
                   "3D 2D_ARRAY compatible flag accepted (maintenance2)");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            ok = ok && r == VK_SUCCESS;
        }
        ok = ok && expect_image_fail(
            "3D extent depth 0", k3D, 0, 1, VK_SAMPLE_COUNT_1_BIT,
            0, vol_usage, VK_FORMAT_R8G8B8A8_UNORM);
        ok = ok && expect_image_fail(
            "3D extent depth 257", k3D, 257, 1,
            VK_SAMPLE_COUNT_1_BIT, 0, vol_usage,
            VK_FORMAT_R8G8B8A8_UNORM);
        {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = k3D;
            ii.format = VK_FORMAT_R8G8B8A8_UINT;
            ii.extent = {4, 4, 4};
            ii.mipLevels = 2;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = vol_usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(r == VK_SUCCESS,
                   "3D integer mipLevels 2 accepted");
            if (r == VK_SUCCESS)
                std::printf("ok   3D integer mipLevels 2 accepted\n");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            ok = ok && r == VK_SUCCESS;
        }

        auto make_view_fail = [&](const char* what, Image& img,
                                  VkImageViewType vt, uint32_t levels,
                                  uint32_t base, uint32_t count) -> bool {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = img.image;
            vi.viewType = vt;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, base,
                                   count};
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r =
                vkCreateImageView(ctx.device, &vi, nullptr, &v);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            EXPECT(r != VK_SUCCESS, what);
            if (r != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(r));
            return r != VK_SUCCESS;
        };
        Image img2d{};
        bool made2d = create_image_format(ctx, &img2d, 8, 8, vol_usage);
        if (made2d) {
            ok = ok && make_view_fail("3D view on 2D image", img2d,
                                      VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1);
            make_view_fail("2D view with layerCount 2 on 2D image", img2d,
                           VK_IMAGE_VIEW_TYPE_2D, 1, 0, 2);
        }
        ok = ok && make_view_fail("2D view on 3D image", tex,
                                  VK_IMAGE_VIEW_TYPE_2D, kMips, 0, 1);
        ok = ok && make_view_fail("2D_ARRAY view on 3D image", tex,
                                  VK_IMAGE_VIEW_TYPE_2D_ARRAY, kMips, 0, 1);
        ok = ok && make_view_fail("CUBE view on 3D image", tex,
                                  VK_IMAGE_VIEW_TYPE_CUBE, kMips, 0, 1);
        ok = ok && make_view_fail("3D view layerCount 2", tex,
                                  VK_IMAGE_VIEW_TYPE_3D, kMips, 0, 2);
        ok = ok && make_view_fail("3D view over mip count", tex,
                                  VK_IMAGE_VIEW_TYPE_3D, kMips + 1, 0, 1);

        // Descriptor/view mismatches and 3D anisotropy are rejected loudly;
        // each runs on a fresh context so a failed submit cannot poison the
        // shared device for later checks.
        auto fresh_draw_reject = [&](const char* what, const char* frag,
                                     VkImageType itype, uint32_t idepth,
                                     VkImageViewType ivt, bool aniso) -> bool {
            Ctx n;
            if (!n.init(false)) return false;
            VkRenderPass nrp = VK_NULL_HANDLE;
            Image ntarget{}, nsrc{};
            VkFramebuffer nfb = VK_NULL_HANDLE;
            Pipeline np{};
            bool good =
                create_render_pass(n, &nrp) &&
                create_image_format(
                    n, &ntarget, kSize, kSize,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                create_framebuffer(n, nrp, ntarget, &nfb, kSize) &&
                create_texture_pipeline(n, nrp, frag, &np, kSize);
            if (good) {
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = itype;
                ii.format = VK_FORMAT_R8G8B8A8_UNORM;
                ii.extent = {8, 8, idepth};
                ii.mipLevels = 1;
                ii.arrayLayers = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_LINEAR;
                ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
                good = vkCreateImage(n.device, &ii, nullptr, &nsrc.image) ==
                       VK_SUCCESS;
                if (good) {
                    VkMemoryRequirements req{};
                    vkGetImageMemoryRequirements(n.device, nsrc.image, &req);
                    VkMemoryAllocateInfo mai{};
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.allocationSize = req.size;
                    mai.memoryTypeIndex = 0;
                    good = vkAllocateMemory(n.device, &mai, nullptr,
                                            &nsrc.memory) == VK_SUCCESS &&
                           vkBindImageMemory(n.device, nsrc.image,
                                             nsrc.memory, 0) == VK_SUCCESS;
                }
                if (good) {
                    VkImageViewCreateInfo vi{};
                    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vi.image = nsrc.image;
                    vi.viewType = ivt;
                    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                           1};
                    good = vkCreateImageView(n.device, &vi, nullptr,
                                             &nsrc.view) == VK_SUCCESS;
                }
            }
            VkSampler smp = VK_NULL_HANDLE;
            if (good) {
                good = aniso
                    ? create_sampler(
                          n, VK_FILTER_LINEAR,
                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &smp,
                          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                          VK_COMPARE_OP_NEVER, true, 4.0f)
                    : create_sampler(n, VK_FILTER_NEAREST,
                                     VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                     &smp);
            }
            VkDeviceMemory vbm = VK_NULL_HANDLE, rbm = VK_NULL_HANDLE;
            VkBuffer nvb = VK_NULL_HANDLE, nrb = VK_NULL_HANDLE;
            if (good) {
                nvb = make_buffer(n, sizeof kQuad,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vbm);
                nrb = make_buffer(n, kSize * kSize * 4ull,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rbm);
                good = nvb && nrb;
                if (good) {
                    void* map = nullptr;
                    if (vkMapMemory(n.device, vbm, 0, VK_WHOLE_SIZE, 0,
                                    &map) == VK_SUCCESS) {
                        std::memcpy(map, kQuad, sizeof kQuad);
                        vkUnmapMemory(n.device, vbm);
                    } else {
                        good = false;
                    }
                }
            }
            VkResult sr = VK_SUCCESS;
            std::vector<uint8_t> tmp;
            if (good)
                good = draw_textured(n, &np, nrp, nfb, ntarget, nsrc, smp,
                                     nvb, nrb, rbm, &tmp, &sr, kSize);
            EXPECT(good && sr != VK_SUCCESS, what);
            if (good && sr != VK_SUCCESS)
                std::printf("ok   %s rejected loudly (VkResult %d)\n", what,
                            static_cast<int>(sr));
            destroy_buffer(n, nvb, vbm);
            destroy_buffer(n, nrb, rbm);
            if (smp) vkDestroySampler(n.device, smp, nullptr);
            destroy_pipeline(n, &np);
            if (nfb) vkDestroyFramebuffer(n.device, nfb, nullptr);
            destroy_image(n, &ntarget);
            destroy_image(n, &nsrc);
            if (nrp) vkDestroyRenderPass(n.device, nrp, nullptr);
            n.destroy();
            return good && sr != VK_SUCCESS;
        };
        ok = ok && fresh_draw_reject(
            "sampler3D with 2D view", "volume_sample",
            VK_IMAGE_TYPE_2D, 1, VK_IMAGE_VIEW_TYPE_2D, false);
        ok = ok && fresh_draw_reject(
            "sampler2D with 3D view", "texture_sample",
            VK_IMAGE_TYPE_3D, 4, VK_IMAGE_VIEW_TYPE_3D, false);
        // G6.6p: sampler3D anisotropy is supported by the volume TMU
        // contract (see tests/tmu and run_tex_sim.py for exact values).
        destroy_image(ctx, &img2d);

        // Bad 3D copy matrix (record-time rejection; destination untouched).
        {
            VkDeviceMemory bm = VK_NULL_HANDLE;
            VkBuffer bb = make_buffer(ctx, 256,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, &bm);
            bool cok = bb != VK_NULL_HANDLE;
            if (cok) {
                void* map = nullptr;
                VK_CHECK(vkMapMemory(ctx.device, bm, 0, VK_WHOLE_SIZE, 0,
                                     &map));
                std::memset(map, 0xA5, 256);
                vkUnmapMemory(ctx.device, bm);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                auto add_bad = [&](int32_t zoff, uint32_t zdepth,
                                   uint32_t base, uint32_t count) {
                    VkBufferImageCopy r{};
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, base,
                                          count};
                    r.imageOffset = {0, 0, zoff};
                    r.imageExtent = {4, 4, zdepth};
                    vkCmdCopyImageToBuffer(ctx.cb, tex.image,
                                           VK_IMAGE_LAYOUT_GENERAL, bb, 1,
                                           &r);
                };
                add_bad(0, 0, 0, 1);
                add_bad(3, 2, 0, 1);
                add_bad(-1, 1, 0, 1);
                add_bad(0, 1, 1, 1);
                add_bad(0, 1, 0, 2);
                VkBufferImageCopy bad_sz{};
                bad_sz.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bad_sz.imageExtent = {kTexDim, kTexDim, kBaseDepth};
                vkCmdCopyImageToBuffer(ctx.cb, tex.image,
                                       VK_IMAGE_LAYOUT_GENERAL, bb, 1,
                                       &bad_sz);
                cok = submit_cb("volume bad copy submit");
                if (cok) {
                    VK_CHECK(vkMapMemory(ctx.device, bm, 0, VK_WHOLE_SIZE, 0,
                                         &map));
                    const uint8_t* p = static_cast<const uint8_t*>(map);
                    bool untouched = true;
                    for (size_t i = 0; i < 256; ++i)
                        if (p[i] != 0xA5) untouched = false;
                    vkUnmapMemory(ctx.device, bm);
                    EXPECT(untouched, "bad 3D copy regions rejected loudly");
                    if (untouched)
                        std::printf("ok   volume bad copy matrix: z/layer/"
                                    "overrun regions rejected, buffer "
                                    "untouched\n");
                    cok = cok && untouched;
                }
            }
            ok = ok && cok;
            destroy_buffer(ctx, bb, bm);
        }
    }

    if (ok && out_path && *out_path) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(out_all.data()),
                  static_cast<std::streamsize>(out_all.size()));
        ok = static_cast<bool>(out);
    }

    // G6.6r.4: a dual-plane ASTC block in a volume faults loudly at submit.
    {
        Image badvol{};
        bool neg_ok = create_volume(
            &badvol, 4, 4, 1, 1, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, vol_usage);
        const AstcTestBlock* dblk = find_astc_block("cem12_dualplane_4x4");
        std::vector<uint8_t> badblk =
            dblk ? astc_hex(dblk->hex) : std::vector<uint8_t>(16, 0);
        VkDeviceMemory sm = VK_NULL_HANDLE;
        VkBuffer sb = neg_ok ? make_buffer(ctx, badblk.size(),
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           &sm)
                             : VK_NULL_HANDLE;
        neg_ok = neg_ok && sb != VK_NULL_HANDLE;
        if (neg_ok) {
            void* map = nullptr;
            VK_CHECK(vkMapMemory(ctx.device, sm, 0, VK_WHOLE_SIZE, 0, &map));
            std::memcpy(map, badblk.data(), badblk.size());
            vkUnmapMemory(ctx.device, sm);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {4, 4, 1};
            vkCmdCopyBufferToImage(ctx.cb, sb, badvol.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = badvol.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
            neg_ok = neg_ok && submit_cb("ASTC volume bad upload submit");
        }
        VkSampler smp = VK_NULL_HANDLE;
        if (neg_ok)
            neg_ok = create_sampler(
                ctx, VK_FILTER_NEAREST,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &smp);
        VkResult sr = VK_SUCCESS;
        std::vector<uint8_t> got;
        neg_ok = neg_ok &&
                 draw_textured(ctx, &p_sample, rp, fb, target, badvol, smp,
                               vb, rb, rb_mem, &got, &sr, kSize) &&
                 sr != VK_SUCCESS;
        EXPECT(neg_ok, "ASTC volume dual-plane block faults at submit loudly");
        if (neg_ok)
            std::printf("ok   ASTC volume dual-plane block faults at submit "
                        "loudly\n");
        ok = ok && neg_ok;
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_buffer(ctx, sb, sm);
        destroy_image(ctx, &badvol);
    }

    destroy_pipeline(ctx, &p_sample);
    destroy_pipeline(ctx, &p_lod);
    destroy_pipeline(ctx, &p_2d);
    destroy_pipeline(ctx, &p_aniso);
    destroy_pipeline(ctx, &p_grad);
    destroy_pipeline(ctx, &p_lodnz);
    destroy_pipeline(ctx, &p_volshadow);
    destroy_pipeline(ctx, &p_volshadow_lod);
    destroy_pipeline(ctx, &p_volgradw);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &target);
    destroy_image(ctx, &tex);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

// ---------------------------------------------------------------------------
// Bounded separate image + sampler objects (SAMPLED_IMAGE + SAMPLER pair
// through OpSampledImage).  Covers positive RefBackend/RTL draws (nearest /
// linear, two samplers on one texture, immutable sampler binding and shadow
// depth-compare differential against the combined-image-sampler shader),
// descriptor/layout validation, and loud rejection of mismatched layout types
// / views and separate-sampler arrays.
// ---------------------------------------------------------------------------
bool test_separate_sampler(Ctx& ctx) {
    constexpr uint32_t kS = 16;
    const char* be = std::getenv("AURORA_VK_BACKEND");
    const bool sim_backend = be && std::string(be) == "sim";
    bool ok = true;
    VkRenderPass rp = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    Image target{}, tex{};
    ok = ok && create_image_format(ctx, &target, kS, kS,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ok = ok && create_image_format(ctx, &tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ok = ok && upload_texture(ctx, tex);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb, kS);
    VkDeviceMemory vb_mem = VK_NULL_HANDLE, rb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof kQuad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vb_mem);
    VkBuffer rb = make_buffer(ctx, kS * kS * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    ok = ok && vb && rb;
    if (vb && vb_mem) {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS) {
            std::memcpy(mapped, kQuad, sizeof kQuad);
            vkUnmapMemory(ctx.device, vb_mem);
        }
    }
    VkSampler s_nearest = VK_NULL_HANDLE;
    VkSampler s_lin_repeat = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &s_nearest);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_REPEAT,
                              &s_lin_repeat);
    if (!ok) {
        if (s_nearest) vkDestroySampler(ctx.device, s_nearest, nullptr);
        if (s_lin_repeat) vkDestroySampler(ctx.device, s_lin_repeat, nullptr);
        if (vb) destroy_buffer(ctx, vb, vb_mem);
        if (rb) destroy_buffer(ctx, rb, rb_mem);
        if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        destroy_image(ctx, &tex);
        destroy_image(ctx, &target);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        return false;
    }
    auto make_bindings = [](bool multi, bool immutable,
                            const VkSampler* imm) {
        std::vector<VkDescriptorSetLayoutBinding> b;
        VkDescriptorSetLayoutBinding img{};
        img.binding = 0;
        img.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        img.descriptorCount = 1;
        img.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        b.push_back(img);
        VkDescriptorSetLayoutBinding s0{};
        s0.binding = 1;
        s0.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        s0.descriptorCount = 1;
        s0.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        if (immutable) s0.pImmutableSamplers = imm;
        b.push_back(s0);
        if (multi) {
            VkDescriptorSetLayoutBinding s1{};
            s1.binding = 2;
            s1.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            s1.descriptorCount = 1;
            s1.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            b.push_back(s1);
        }
        return b;
    };
    auto update_pair = [&](Pipeline& p, VkImageView view, VkSampler a,
                           VkSampler b, bool write_sampler_a) {
        VkDescriptorImageInfo img_info{};
        img_info.sampler = VK_NULL_HANDLE;
        img_info.imageView = view;
        img_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorImageInfo sa_info{};
        sa_info.sampler = a;
        sa_info.imageView = VK_NULL_HANDLE;
        sa_info.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkDescriptorImageInfo sb_info{};
        sb_info.sampler = b;
        sb_info.imageView = VK_NULL_HANDLE;
        sb_info.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        std::vector<VkWriteDescriptorSet> ws;
        VkWriteDescriptorSet w0{};
        w0.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w0.dstSet = p.set;
        w0.dstBinding = 0;
        w0.descriptorCount = 1;
        w0.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w0.pImageInfo = &img_info;
        ws.push_back(w0);
        if (write_sampler_a) {
            VkWriteDescriptorSet w1 = w0;
            w1.dstBinding = 1;
            w1.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w1.pImageInfo = &sa_info;
            ws.push_back(w1);
        }
        if (b != VK_NULL_HANDLE) {
            VkWriteDescriptorSet w2 = w0;
            w2.dstBinding = 2;
            w2.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w2.pImageInfo = &sb_info;
            ws.push_back(w2);
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(ws.size()),
                               ws.data(), 0, nullptr);
    };
    auto scale_ref = [&](bool linearA, int wrapA, bool linearB, int wrapB,
                         bool multi) {
        std::vector<uint8_t> out(static_cast<size_t>(kS) * kS * 4, 0);
        for (uint32_t y = 0; y < kS; ++y) {
            for (uint32_t x = 0; x < kS; ++x) {
                const UV uv = interp_uv(x, y, kS);
                uint8_t a[4] = {0, 0, 0, 0};
                uint8_t b[4] = {0, 0, 0, 0};
                cpu_sample(uv.u, uv.v, linearA, wrapA, a);
                if (!multi) {
                    std::memcpy(out.data() + (static_cast<size_t>(y) * kS + x) * 4,
                                a, 4);
                    continue;
                }
                cpu_sample(uv.u, uv.v, linearB, wrapB, b);
                const size_t off =
                    (static_cast<size_t>(y) * kS + x) * 4;
                out[off + 0] = a[0];
                out[off + 1] = b[1];
                out[off + 2] = a[2];
                out[off + 3] = 255;
            }
        }
        return out;
    };
    auto fetch_ref = [&]() {
        std::vector<uint8_t> out(static_cast<size_t>(kS) * kS * 4, 0);
        for (uint32_t y = 0; y < kS; ++y) {
            for (uint32_t x = 0; x < kS; ++x) {
                const UV uv = interp_uv(x, y, kS);
                uint8_t px[4] = {0, 0, 0, 0};
                cpu_fetch(uv.u, uv.v, px);
                std::memcpy(out.data() + (static_cast<size_t>(y) * kS + x) * 4,
                            px, 4);
            }
        }
        return out;
    };
    auto run_positive = [&](const char* name, Pipeline& p, bool linearA,
                            int wrapA, bool linearB, int wrapB,
                            bool multi) {
        std::vector<uint8_t> got;
        VkResult submit = VK_SUCCESS;
        const bool drew =
            draw_separate(ctx, &p, rp, fb, target, vb, rb, rb_mem, kS, &got,
                          &submit);
        const std::vector<uint8_t> want =
            scale_ref(linearA, wrapA, linearB, wrapB, multi);
        uint32_t mm = 0;
        bool g = drew && submit == VK_SUCCESS &&
                 compare_images(got, want, 0, name, &mm) && mm == 0;
        EXPECT(g, name);
        if (g)
            std::printf("ok   %s: %u/%u pixels exact\n", name, kS * kS,
                        kS * kS);
        ok = ok && g;
    };

    // 1. Separate texture + sampler nearest and linear draws.
    Pipeline p_sep{};
    ok = ok && create_separate_pipeline(ctx, rp, "sep_sampler", &p_sep,
                                        make_bindings(false, false,
                                                      nullptr),
                                        kS);
    if (ok) {
        update_pair(p_sep, tex.view, s_nearest, VK_NULL_HANDLE, true);
        run_positive("separate sampler nearest/clamp", p_sep, false, 0, false,
                     0, false);
        update_pair(p_sep, tex.view, s_lin_repeat, VK_NULL_HANDLE, true);
        run_positive("separate sampler linear/repeat", p_sep, true, 1, false,
                     0, false);
    }

    // 1b. OpImageFetch through OpSampledImage/OpImage extraction: the fetch
    //     uses the separate image binding's own descriptor.
    Pipeline p_fetch{};
    ok = ok && create_separate_pipeline(ctx, rp, "sep_fetch", &p_fetch,
                                        make_bindings(false, false, nullptr),
                                        kS);
    if (ok) {
        update_pair(p_fetch, tex.view, s_nearest, VK_NULL_HANDLE, true);
        std::vector<uint8_t> got;
        VkResult submit = VK_SUCCESS;
        const bool drew =
            draw_separate(ctx, &p_fetch, rp, fb, target, vb, rb, rb_mem, kS,
                          &got, &submit);
        const std::vector<uint8_t> want = fetch_ref();
        uint32_t mm = 0;
        const bool g = drew && submit == VK_SUCCESS &&
                       compare_images(got, want, 0,
                                      "separate texelFetch", &mm) &&
                       mm == 0;
        EXPECT(g, "separate texelFetch via OpImage extraction");
        if (g)
            std::printf("ok   separate texelFetch: %u/%u pixels exact\n",
                        kS * kS, kS * kS);
        ok = ok && g;
    }

    // 2. Same texture bound with two distinct sampler objects in one shader.
    Pipeline p_multi{};
    ok = ok && create_separate_pipeline(
                   ctx, rp, "sep_multi", &p_multi,
                   make_bindings(true, false, nullptr), kS);
    if (ok) {
        update_pair(p_multi, tex.view, s_nearest, s_lin_repeat, true);
        run_positive("separate two-sampler pairing", p_multi, false, 0, true,
                     1, true);
        if (!sim_backend) {
            update_pair(p_multi, tex.view, s_lin_repeat, s_nearest, true);
            run_positive("separate two-sampler swapped", p_multi, true, 1,
                         false, 0, true);
        }
    }

    // 3. Immutable sampler binding: only the image descriptor is updated.
    Pipeline p_imm{};
    VkSampler imm = s_nearest;
    ok = ok && create_separate_pipeline(
                   ctx, rp, "sep_sampler", &p_imm,
                   make_bindings(false, true, &imm), kS);
    if (ok) {
        update_pair(p_imm, tex.view, s_nearest, VK_NULL_HANDLE, false);
        run_positive("separate immutable sampler", p_imm, false, 0, false, 0,
                     false);
    }

    // 4. Separate shadow texture + compare sampler differential against the
    //    existing combined-image-sampler shadow pipeline.
    Image shadow{};
    ok = ok && create_image_format(ctx, &shadow, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_FORMAT_R8_UNORM);
    std::vector<uint8_t> raw8(kTex * kTex);
    for (uint32_t y = 0; y < kTex; ++y)
        for (uint32_t x = 0; x < kTex; ++x)
            raw8[y * kTex + x] =
                static_cast<uint8_t>(20 + 20 * x + 5 * y);
    ok = ok && shadow.image && upload_scalar(ctx, shadow, VK_FORMAT_R8_UNORM,
                                             raw8, kTex, kTex);
    Pipeline p_shadow_comb{}, p_shadow_sep{};
    VkSampler s_less = VK_NULL_HANDLE, s_greater = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &s_less,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true,
                              VK_COMPARE_OP_LESS);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &s_greater,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true,
                              VK_COMPARE_OP_GREATER);
    ok = ok && create_texture_pipeline(ctx, rp, "shadow", &p_shadow_comb, kS);
    ok = ok && create_separate_pipeline(
                   ctx, rp, "sep_shadow", &p_shadow_sep,
                   make_bindings(false, false, nullptr), kS);
    if (ok) {
        auto run_shadow_diff = [&](const char* name, VkSampler smp) {
            std::vector<uint8_t> got_comb, got_sep;
            VkResult sr = VK_SUCCESS;
            const bool drew_c =
                draw_textured(ctx, &p_shadow_comb, rp, fb, target, shadow, smp,
                              vb, rb, rb_mem, &got_comb, &sr, kS) &&
                sr == VK_SUCCESS;
            update_pair(p_shadow_sep, shadow.view, smp, VK_NULL_HANDLE, true);
            VkResult sr2 = VK_SUCCESS;
            const bool drew_s =
                draw_separate(ctx, &p_shadow_sep, rp, fb, target, vb, rb,
                              rb_mem, kS, &got_sep, &sr2) &&
                sr2 == VK_SUCCESS;
            uint32_t mm = 0;
            bool g = drew_c && drew_s &&
                     compare_images(got_comb, got_sep, 0, name, &mm) &&
                     mm == 0;
            EXPECT(g, name);
            if (g)
                std::printf("ok   %s: byte-exact vs combined sampler\n",
                            name);
            ok = ok && g;
        };
        run_shadow_diff("separate shadow compare LESS", s_less);
        if (!sim_backend)
            run_shadow_diff("separate shadow compare GREATER", s_greater);
    }

    // 5. Negative pipeline layout/type cases: loud rejection.
    auto expect_pipeline_reject = [&](const char* name,
                                      const std::string& frag, bool multi,
                                      bool bad_image_combined,
                                      bool bad_sampler_type,
                                      bool omit_sampler) {
        std::vector<VkDescriptorSetLayoutBinding> b =
            make_bindings(multi, false, nullptr);
        if (bad_image_combined)
            b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if (bad_sampler_type)
            b[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (omit_sampler) b.resize(1);
        Pipeline p{};
        VkResult r = VK_SUCCESS;
        create_separate_pipeline(ctx, rp, frag, &p, b, kS, &r);
        EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
               (std::string(name) + " rejected").c_str());
        destroy_pipeline(ctx, &p);
    };
    expect_pipeline_reject("separate image on COMBINED layout", "sep_sampler",
                           false, true, false, false);
    expect_pipeline_reject("separate sampler on SAMPLED_IMAGE layout",
                           "sep_sampler", false, false, true, false);
    expect_pipeline_reject("separate sampler binding missing", "sep_sampler",
                           false, false, false, true);
    expect_pipeline_reject("separate sampler array shader", "sep_sampler_array",
                           false, false, false, false);

    // 6. Mismatched view dimension (3D view bound to a 2D separate image):
    //    descriptor update succeeds (format/usage match) and dispatch rejects
    //    loudly.  Run last because a failed submit may poison the synchronous
    //    device.
    if (kS != 0 && ok) {
        Image vol{};
        bool vol_ok = true;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_3D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {kTex, kTex, 2};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &vol.image) != VK_SUCCESS)
            vol_ok = false;
        if (vol_ok) {
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, vol.image, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(ctx.device, &mai, nullptr, &vol.memory) !=
                    VK_SUCCESS ||
                vkBindImageMemory(ctx.device, vol.image, vol.memory, 0) !=
                    VK_SUCCESS)
                vol_ok = false;
        }
        if (vol_ok) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = vol.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(ctx.device, &vi, nullptr, &vol.view) !=
                VK_SUCCESS)
                vol_ok = false;
        }
        if (vol_ok) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            vkBeginCommandBuffer(ctx.cb, &bi);
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = 0;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = vol.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            vkEndCommandBuffer(ctx.cb);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) !=
                VK_SUCCESS)
                vol_ok = false;
            vkQueueWaitIdle(ctx.queue);
        }
        EXPECT(vol_ok, "3D mismatch image created and transitioned");
        if (vol_ok && ok) {
            update_pair(p_sep, vol.view, s_nearest, VK_NULL_HANDLE, true);
            std::vector<uint8_t> got;
            VkResult submit = VK_SUCCESS;
            draw_separate(ctx, &p_sep, rp, fb, target, vb, rb, rb_mem, kS,
                          &got, &submit);
            EXPECT(submit != VK_SUCCESS,
                   "separate 2D image sampling a 3D view rejected loudly");
        }
        if (vol.view) vkDestroyImageView(ctx.device, vol.view, nullptr);
        destroy_image(ctx, &vol);
    }

    if (s_less) vkDestroySampler(ctx.device, s_less, nullptr);
    if (s_greater) vkDestroySampler(ctx.device, s_greater, nullptr);
    destroy_pipeline(ctx, &p_sep);
    destroy_pipeline(ctx, &p_fetch);
    destroy_pipeline(ctx, &p_multi);
    destroy_pipeline(ctx, &p_imm);
    destroy_pipeline(ctx, &p_shadow_comb);
    destroy_pipeline(ctx, &p_shadow_sep);
    destroy_image(ctx, &shadow);
    if (s_nearest) vkDestroySampler(ctx.device, s_nearest, nullptr);
    if (s_lin_repeat) vkDestroySampler(ctx.device, s_lin_repeat, nullptr);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    return ok;
}

// RefBackend generic array/cube execution parity for packed generic formats
// (IDs 164/165/166): 2D-array and cube nearest TEX sampling through the
// existing mirror_clamp_array/cube compute probes against CPU-decoded raw
// texels, plus loud descriptor-gate rejects for unsupported array forms.
bool run_generic_array_cube_exec(Ctx& ctx, VkFormat fmt, uint32_t bpp) {
    bool ok = true;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    auto f2b = [](float f) -> uint32_t {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    auto fill_raw = [&](uint32_t layer, uint32_t x, uint32_t y,
                        uint8_t* out) {
        const uint32_t id = static_cast<uint32_t>(fmt);
        for (uint32_t i = 0; i < bpp; ++i)
            out[i] = static_cast<uint8_t>(
                (id * 37u + layer * 71u + y * 19u + x * 7u + i * 23u + 5u) &
                0xffu);
    };
    auto decode = [&](const uint8_t* raw, uint32_t out[4]) {
        out[0] = out[1] = out[2] = out[3] = 0;
        if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
            fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
            uint32_t w = 0;
            std::memcpy(&w, raw, 4);
            packed_ufloat_ref_decode(fmt, w, out);
            return;
        }
        if (fmt == VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16) {
            for (uint32_t c = 0; c < 4; ++c) {
                uint16_t h = 0;
                std::memcpy(&h, raw + c * 2, 2);
                const uint32_t v = (h >> 6) & 0x3ffu;
                out[c] = f2b(static_cast<float>(
                    static_cast<double>(v) / 1023.0));
            }
        }
    };
    auto upload = [&](const Image& img, uint32_t w, uint32_t h,
                      uint32_t layers, const std::vector<uint8_t>& raw) {
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkBuffer sbuf = make_buffer(ctx, raw.size(),
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &smem);
        if (!sbuf) return false;
        void* map = nullptr;
        if (vkMapMemory(ctx.device, smem, 0, VK_WHOLE_SIZE, 0, &map) !=
            VK_SUCCESS)
            return false;
        std::memcpy(map, raw.data(), raw.size());
        vkUnmapMemory(ctx.device, smem);
        bool good = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        good = good && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
        if (good) {
            VkImageMemoryBarrier b0{};
            b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b0.srcQueueFamilyIndex = b0.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.srcAccessMask = 0;
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.image = img.image;
            b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                   layers};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b0);
            for (uint32_t l = 0; l < layers; ++l) {
                VkBufferImageCopy r{};
                r.bufferOffset = static_cast<VkDeviceSize>(l) * w * h * bpp;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
                r.imageExtent = {w, h, 1};
                vkCmdCopyBufferToImage(ctx.cb, sbuf, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
            }
            VkImageMemoryBarrier b1{};
            b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b1.srcQueueFamilyIndex = b1.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b1.image = img.image;
            b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                   layers};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &b1);
            good = good && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
        }
        if (good) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            good = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                       VK_SUCCESS &&
                   vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
        }
        destroy_buffer(ctx, sbuf, smem);
        return good;
    };
    constexpr uint32_t kDim = 8;
    // 2D-array view: 2 layers of 8x8.
    {
        Image arr{};
        bool good = create_image_array(
            ctx, &arr, kDim, kDim, 1, 2, fmt, usage,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 2);
        std::vector<uint8_t> raw(2 * kDim * kDim * bpp);
        for (uint32_t l = 0; l < 2; ++l)
            for (uint32_t y = 0; y < kDim; ++y)
                for (uint32_t x = 0; x < kDim; ++x)
                    fill_raw(l, x, y,
                             raw.data() +
                                 ((l * kDim + y) * kDim + x) * bpp);
        good = good && upload(arr, kDim, kDim, 2, raw);
        VkSampler smp = VK_NULL_HANDLE;
        good = good && create_int_sampler(
                           ctx, VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        IntPipeline pipe{};
        good = good && create_int_pipeline(ctx, "mirror_clamp_array.spv",
                                           &pipe);
        VkDeviceMemory omem = VK_NULL_HANDLE;
        VkBuffer obuf = VK_NULL_HANDLE;
        if (good) {
            obuf = make_buffer(ctx, 64 * 16,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &omem);
            good = obuf != VK_NULL_HANDLE;
        }
        VkResult sr = VK_SUCCESS;
        if (good) {
            update_int_desc(ctx, pipe, arr.view, smp, obuf, 64 * 16);
            good = dispatch_int(ctx, pipe, &sr) && sr == VK_SUCCESS;
        }
        uint32_t mismatches = 0;
        if (good) {
            void* map = nullptr;
            if (vkMapMemory(ctx.device, omem, 0, VK_WHOLE_SIZE, 0, &map) ==
                VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(map);
                for (uint32_t lane = 0; lane < 64; ++lane) {
                    const uint32_t x = lane & 7u;
                    const uint32_t y = (lane >> 3) & 7u;
                    const float u = (static_cast<float>(x) - 4.0f) * 0.375f;
                    const float v =
                        (static_cast<float>(y) - 3.5f) * 0.3125f;
                    const uint32_t qx = q16c(u), qy = q16c(v);
                    uint32_t rx = static_cast<uint32_t>(
                        (static_cast<uint64_t>(qx) * kDim) >> 16);
                    uint32_t ry = static_cast<uint32_t>(
                        (static_cast<uint64_t>(qy) * kDim) >> 16);
                    if (rx >= kDim) rx = kDim - 1;
                    if (ry >= kDim) ry = kDim - 1;
                    const uint32_t layer = (x + y) & 1u;
                    uint32_t want[4] = {0, 0, 0, 0};
                    decode(raw.data() +
                               ((layer * kDim + ry) * kDim + rx) * bpp,
                           want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + lane * 16 + c * 4, 4);
                        if (g != want[c]) ++mismatches;
                    }
                }
                vkUnmapMemory(ctx.device, omem);
            } else {
                good = false;
            }
        }
        EXPECT(good && mismatches == 0,
               "generic array nearest TEX parity with CPU decode");
        ok = ok && good && mismatches == 0;
        destroy_buffer(ctx, obuf, omem);
        destroy_int_pipeline(ctx, &pipe);
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &arr);
    }
    // Cube view: 6 faces of 8x8.
    {
        Image cube{};
        bool good = create_image_array(
            ctx, &cube, kDim, kDim, 1, 6, fmt, usage,
            VK_IMAGE_VIEW_TYPE_CUBE, 0, 6,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        std::vector<uint8_t> raw(6 * kDim * kDim * bpp);
        for (uint32_t l = 0; l < 6; ++l)
            for (uint32_t y = 0; y < kDim; ++y)
                for (uint32_t x = 0; x < kDim; ++x)
                    fill_raw(l, x, y,
                             raw.data() +
                                 ((l * kDim + y) * kDim + x) * bpp);
        good = good && upload(cube, kDim, kDim, 6, raw);
        VkSampler smp = VK_NULL_HANDLE;
        good = good && create_int_sampler(
                           ctx, VK_FILTER_NEAREST,
                           VK_SAMPLER_MIPMAP_MODE_NEAREST,
                           VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &smp);
        IntPipeline pipe{};
        good = good && create_int_pipeline(ctx, "mirror_clamp_cube.spv",
                                           &pipe);
        VkDeviceMemory omem = VK_NULL_HANDLE;
        VkBuffer obuf = VK_NULL_HANDLE;
        if (good) {
            obuf = make_buffer(ctx, 64 * 16,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &omem);
            good = obuf != VK_NULL_HANDLE;
        }
        VkResult sr = VK_SUCCESS;
        if (good) {
            update_int_desc(ctx, pipe, cube.view, smp, obuf, 64 * 16);
            good = dispatch_int(ctx, pipe, &sr) && sr == VK_SUCCESS;
        }
        uint32_t mismatches = 0;
        if (good) {
            void* map = nullptr;
            if (vkMapMemory(ctx.device, omem, 0, VK_WHOLE_SIZE, 0, &map) ==
                VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(map);
                for (uint32_t lane = 0; lane < 64; ++lane) {
                    const uint32_t x = lane & 7u;
                    const uint32_t y = (lane >> 3) & 7u;
                    const float dx = static_cast<float>(x) - 3.5f;
                    const float dy = static_cast<float>(y) - 3.5f;
                    const float dz = 2.0f;
                    uint32_t xb = 0, yb = 0, zb = 0;
                    std::memcpy(&xb, &dx, 4);
                    std::memcpy(&yb, &dy, 4);
                    std::memcpy(&zb, &dz, 4);
                    aurora::abi::TextureCubeCoord cc{};
                    if (!aurora::abi::texture_cube_map(xb, yb, zb, &cc))
                        continue;
                    const int64_t sx =
                        static_cast<int64_t>(cc.s_q16) * kDim;
                    const int64_t sy =
                        static_cast<int64_t>(cc.t_q16) * kDim;
                    const auto ct = aurora::abi::texture_cube_seamless_tap(
                        cc.face, sx >> 16, sy >> 16, kDim);
                    uint32_t want[4] = {0, 0, 0, 0};
                    decode(raw.data() +
                               ((ct.face * kDim + ct.y) * kDim + ct.x) *
                                   bpp,
                           want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + lane * 16 + c * 4, 4);
                        if (g != want[c]) ++mismatches;
                    }
                }
                vkUnmapMemory(ctx.device, omem);
            } else {
                good = false;
            }
        }
        EXPECT(good && mismatches == 0,
               "generic cube nearest TEX parity with CPU decode");
        ok = ok && good && mismatches == 0;
        destroy_buffer(ctx, obuf, omem);
        destroy_int_pipeline(ctx, &pipe);
        if (smp) vkDestroySampler(ctx.device, smp, nullptr);
        destroy_image(ctx, &cube);
    }
    return ok;
}

// Loud ICD descriptor-gate rejects for generic array/cube forms (fresh Ctx
// per failing submit because a rejected submit marks the synchronous device
// lost).  Covers linear array filtering, anisotropic cube filtering and
// multi-mip array views.
bool run_generic_array_cube_rejects(VkFormat fmt, uint32_t bpp) {
    (void)bpp;
    auto run_case = [&](int mode, const char* label) -> bool {
        Ctx n;
        if (!n.init(false)) return false;
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        Image img{};
        const bool cube = mode == 1;
        const uint32_t mips = mode == 2 ? 2 : 1;
        const uint32_t layers = cube ? 6 : 2;
        const VkImageViewType vt =
            cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        const VkImageCreateFlags flags =
            cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        bool good = create_image_array(n, &img, 8, 8, mips, layers, fmt,
                                       usage, vt, 0, layers, flags);
        if (good) {
            vkResetCommandBuffer(n.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = 0;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = img.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0,
                                    layers};
            good = vkBeginCommandBuffer(n.cb, &bi) == VK_SUCCESS;
            if (good) {
                vkCmdPipelineBarrier(
                    n.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                    nullptr, 1, &bar);
                good = vkEndCommandBuffer(n.cb) == VK_SUCCESS;
            }
            if (good) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &n.cb;
                good = vkQueueSubmit(n.queue, 1, &si, VK_NULL_HANDLE) ==
                           VK_SUCCESS &&
                       vkQueueWaitIdle(n.queue) == VK_SUCCESS;
            }
        }
        VkSampler smp = VK_NULL_HANDLE;
        if (good) {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter =
                mode == 0 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.maxLod = VK_LOD_CLAMP_NONE;
            if (mode == 1) {
                si.anisotropyEnable = VK_TRUE;
                si.maxAnisotropy = 2.0f;
            }
            good = vkCreateSampler(n.device, &si, nullptr, &smp) ==
                   VK_SUCCESS;
        }
        IntPipeline p{};
        good = good &&
               create_int_pipeline(n, cube ? "mirror_clamp_cube.spv"
                                           : "mirror_clamp_array.spv",
                                   &p);
        VkDeviceMemory om = VK_NULL_HANDLE;
        VkBuffer ob = VK_NULL_HANDLE;
        if (good) {
            ob = make_buffer(n, 64 * 16,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &om);
            good = ob != VK_NULL_HANDLE;
        }
        VkResult sr = VK_SUCCESS;
        if (good) {
            update_int_desc(n, p, img.view, smp, ob, 64 * 16);
            const bool submitted = dispatch_int(n, p, &sr);
            good = !submitted && sr == VK_ERROR_FEATURE_NOT_PRESENT;
        }
        EXPECT(good, label);
        destroy_buffer(n, ob, om);
        destroy_int_pipeline(n, &p);
        if (smp) vkDestroySampler(n.device, smp, nullptr);
        destroy_image(n, &img);
        n.destroy();
        return good;
    };
    bool ok = true;
    ok = ok && run_case(0, "generic array linear sampler rejected loudly");
    ok = ok && run_case(1, "generic cube anisotropic sampler rejected loudly");
    ok = ok && run_case(2, "generic array multi-mip view rejected loudly");
    return ok;
}

// ---------------------------------------------------------------------------
// Packed unsigned-float generic descriptor coverage for
// VK_FORMAT_B10G11R11_UFLOAT_PACK32 (ID 164) and
// VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 (ID 165).  Runs on the host RefBackend and
// on the RTL SimBackend (AURORA_VK_BACKEND=sim): nearest 2D TEX/TLD exact bit
// patterns including zero/subnormal/inf/NaN edge words, format property and
// MSAA image-eligibility checks, host linear filtering, and the RTL bounded
// generic descriptor rejection gate (linear/anisotropic sampler forms).
// ---------------------------------------------------------------------------
bool test_packed_ufloat(Ctx& ctx, const char* out_path) {
    bool ok = true;
    char label[160];
    auto f2b = [](float f) -> uint32_t {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    auto pack_b10 = [](uint32_t r, uint32_t g, uint32_t b) -> uint32_t {
        return (b << 22) | (g << 11) | r;
    };
    auto u11 = [](uint32_t e, uint32_t m) -> uint32_t {
        return (e << 6) | m;
    };
    auto u10 = [](uint32_t e, uint32_t m) -> uint32_t {
        return (e << 5) | m;
    };
    auto pack_e5 = [](uint32_t e, uint32_t r, uint32_t g,
                      uint32_t b) -> uint32_t {
        return (e << 27) | (b << 18) | (g << 9) | r;
    };

    // Additive descriptor ID table/kind/layout metadata checks.
    EXPECT(aurora::texfmt::GENERIC_ID_MAX == 166,
           "generic TEX descriptor max ID bumped to 166");
    EXPECT(aurora::texfmt::generic_id(
               VK_FORMAT_B10G11R11_UFLOAT_PACK32) == 164 &&
               aurora::texfmt::generic_id(
                   VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) == 165,
           "packed UFLOAT formats map to additive IDs 164/165");
    EXPECT(aurora::texfmt::generic_vkformat(164) ==
               VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
               aurora::texfmt::generic_vkformat(165) ==
                   VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
           "additive IDs 164/165 decode back to packed UFLOAT VkFormats");
    EXPECT(aurora::texfmt::generic_bpp(164) == 4 &&
               aurora::texfmt::generic_bpp(165) == 4,
           "packed UFLOAT generic descriptor IDs are 4 bytes/texel");
    EXPECT(aurora::texfmt::is_generic_id(164) &&
               aurora::texfmt::is_generic_id(165) &&
               aurora::texfmt::is_generic_id(166) &&
               !aurora::texfmt::is_generic_id(167),
           "generic ID range covers 164..166 and rejects 167");

    const VkFormat fmts[2] = {VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                              VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
    const char* fnames[2] = {"B10G11R11", "E5B9G9R9"};

    // Format properties, view/image creation and MSAA descriptor eligibility.
    for (int fi = 0; fi < 2; ++fi) {
        const VkFormat fmt = fmts[fi];
        const char* fn = fnames[fi];
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                   (fp.optimalTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
               "packed UFLOAT format advertises sampled image support");
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                   (fp.optimalTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
               "packed UFLOAT format advertises linear filtering");
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0,
               "packed UFLOAT format advertises blit-source support");
        if (fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            EXPECT((fp.bufferFeatures &
                    VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) != 0,
                   "B10G11R11 advertises uniform texel buffer support");
        } else {
            EXPECT(fp.bufferFeatures == 0,
                   "E5B9G9R9 has no texel-buffer feature bits");
        }
        VkImageFormatProperties ifp{};
        const VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT, 0, &ifp);
        EXPECT(qr == VK_SUCCESS &&
                   (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
                   (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
               "packed UFLOAT generic sampled format advertises 4x/8x MSAA");
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {4, 4, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage msimg = VK_NULL_HANDLE;
        const VkResult mr = vkCreateImage(ctx.device, &ii, nullptr, &msimg);
        EXPECT(mr == VK_SUCCESS,
               "packed UFLOAT 4x MSAA sampled image accepted");
        if (msimg) vkDestroyImage(ctx.device, msimg, nullptr);
        (void)fn;
    }

    const uint32_t edge164[16] = {
        pack_b10(0, 0, 0),
        pack_b10(u11(0, 1), u11(0, 63), u10(0, 1)),
        pack_b10(u11(0, 63), u11(0, 1), u10(0, 31)),
        pack_b10(u11(1, 0), u11(1, 0), u10(1, 0)),
        pack_b10(u11(30, 63), u11(30, 63), u10(30, 31)),
        pack_b10(u11(31, 0), u11(31, 0), u10(31, 0)),
        pack_b10(u11(31, 1), u11(31, 63), u10(31, 1)),
        pack_b10(u11(15, 0), u11(15, 32), u10(15, 0)),
        pack_b10(u11(14, 0), u11(16, 0), u10(14, 0)),
        pack_b10(u11(15, 0), u11(16, 32), u10(17, 15)),
        pack_b10(u11(20, 1), u11(10, 63), u10(5, 17)),
        pack_b10(u11(3, 40), u11(25, 12), u10(29, 19)),
        pack_b10(u11(8, 7), u11(9, 8), u10(10, 11)),
        pack_b10(u11(31, 0), u11(15, 0), u10(31, 1)),
        pack_b10(u11(15, 0), u11(31, 5), u10(15, 0)),
        pack_b10(u11(0, 33), u11(0, 63), u10(2, 3)),
    };
    const uint32_t edge165[16] = {
        pack_e5(0, 0, 0, 0),
        pack_e5(0, 1, 511, 1),
        pack_e5(1, 511, 1, 256),
        pack_e5(2, 1, 2, 4),
        pack_e5(7, 300, 128, 511),
        pack_e5(12, 256, 64, 32),
        pack_e5(15, 0, 511, 1),
        pack_e5(16, 256, 128, 511),
        pack_e5(20, 511, 255, 1),
        pack_e5(24, 1, 0, 511),
        pack_e5(24, 511, 511, 511),
        pack_e5(30, 333, 111, 444),
        pack_e5(31, 511, 511, 511),
        pack_e5(31, 1, 0, 511),
        pack_e5(8, 17, 34, 68),
        pack_e5(23, 100, 200, 300),
    };
    const uint32_t* edges[2] = {edge164, edge165};

    // Explicit edge-decode spot checks against the format_info.cpp contract:
    // B10 zero/subnormal/inf/NaN and E5B9 zero/max/one; alpha is always 1.0.
    {
        uint32_t out[4];
        packed_ufloat_ref_decode(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0u, out);
        EXPECT(out[0] == 0 && out[1] == 0 && out[2] == 0 &&
                   out[3] == 0x3f800000u,
               "B10G11R11 reference zero decode");
        packed_ufloat_ref_decode(
            VK_FORMAT_B10G11R11_UFLOAT_PACK32,
            pack_b10(u11(0, 1), u11(31, 0), u10(31, 1)), out);
        EXPECT(out[0] == f2b(std::ldexp(1.0f, -20)) &&
                   out[1] == 0x7f800000u && out[2] == 0x7fc00000u &&
                   out[3] == 0x3f800000u,
               "B10G11R11 reference subnormal/inf/NaN bit patterns");
        packed_ufloat_ref_decode(
            VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, pack_e5(24, 1, 2, 3), out);
        EXPECT(out[0] == 0x3f800000u && out[1] == 0x40000000u &&
                   out[2] == 0x40400000u && out[3] == 0x3f800000u,
               "E5B9G9R9 reference one/two/three bit patterns");
        packed_ufloat_ref_decode(
            VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, pack_e5(0, 1, 0, 511), out);
        EXPECT(out[0] == f2b(std::ldexp(1.0f, -24)) && out[1] == 0 &&
                   out[2] == f2b(511.0f * std::ldexp(1.0f, -24)) &&
                   out[3] == 0x3f800000u,
               "E5B9G9R9 reference zero/subnormal/max-shared-exp bits");
    }

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const char* backend_env = std::getenv("AURORA_VK_BACKEND");
    const bool rtl_sim = backend_env && std::string(backend_env) == "sim";
    FILE* dump = out_path && *out_path ? std::fopen(out_path, "wb") : nullptr;

    // Linear 2x2 values 1,2,3,4 (all channels, alpha 1) -> bilinear 2.5.
    const uint32_t lin164[4] = {
        pack_b10(u11(15, 0), u11(15, 0), u10(15, 0)),
        pack_b10(u11(16, 0), u11(16, 0), u10(16, 0)),
        pack_b10(u11(16, 32), u11(16, 32), u10(16, 16)),
        pack_b10(u11(17, 0), u11(17, 0), u10(17, 0)),
    };
    const uint32_t lin165[4] = {
        pack_e5(24, 1, 1, 1),
        pack_e5(24, 2, 2, 2),
        pack_e5(24, 3, 3, 3),
        pack_e5(24, 4, 4, 4),
    };
    const uint32_t* lin_words[2] = {lin164, lin165};

    for (int fi = 0; fi < 2; ++fi) {
        const VkFormat fmt = fmts[fi];
        const char* fn = fnames[fi];
        const uint32_t* edge = edges[fi];

        Image img{};
        bool made = create_image_format(ctx, &img, 8, 8, usage, fmt);
        std::snprintf(label, sizeof(label), "%s sampled image/view created",
                      fn);
        EXPECT(made, label);
        if (!made) {
            ok = false;
            continue;
        }
        std::vector<uint8_t> raw(64 * 4);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t w = edge[i & 15u];
            std::memcpy(raw.data() + i * 4, &w, 4);
        }
        const bool up = upload_scalar(ctx, img, fmt, raw, 8, 8);
        std::snprintf(label, sizeof(label), "%s raw texel upload", fn);
        EXPECT(up, label);
        ok = ok && up;

        VkSampler nearest = VK_NULL_HANDLE;
        const bool smp_ok = create_int_sampler(
            ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &nearest);
        std::snprintf(label, sizeof(label), "%s nearest sampler created", fn);
        EXPECT(smp_ok, label);
        ok = ok && smp_ok;

        // Nearest 2D TEX (textureLod 0) over all 64 texels.
        IntPipeline p{};
        VkDeviceMemory out_mem = VK_NULL_HANDLE;
        VkBuffer out = VK_NULL_HANDLE;
        bool tex_ok = smp_ok && create_int_pipeline(
                                    ctx, "format_list_sample.spv", &p);
        if (tex_ok) {
            out = make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              &out_mem);
            tex_ok = out != VK_NULL_HANDLE;
        }
        VkResult submit = VK_SUCCESS;
        if (tex_ok) {
            update_int_desc(ctx, p, img.view, nearest, out, 64 * 16);
            tex_ok = dispatch_int(ctx, p, &submit) && submit == VK_SUCCESS;
        }
        uint32_t mismatches = 0;
        if (tex_ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(mapped);
                if (dump) std::fwrite(got, 1, 64 * 16, dump);
                for (uint32_t i = 0; i < 64; ++i) {
                    uint32_t want[4];
                    packed_ufloat_ref_decode(fmt, edge[i & 15u], want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + (i * 4 + c) * 4, 4);
                        if (g != want[c]) {
                            if (mismatches < 4)
                                std::fprintf(
                                    stderr,
                                    "  %s TEX lane %u ch %d got %08x want "
                                    "%08x\n",
                                    fn, i, c, g, want[c]);
                            ++mismatches;
                        }
                    }
                }
                vkUnmapMemory(ctx.device, out_mem);
            } else {
                tex_ok = false;
            }
        }
        std::snprintf(label, sizeof(label),
                      "%s nearest 2D TEX exact bit patterns", fn);
        EXPECT(tex_ok && mismatches == 0, label);
        if (tex_ok && mismatches == 0) {
            std::printf("ok   %s nearest 2D TEX: 64/64 texels exact\n", fn);
            ok = ok && true;
        } else {
            ok = false;
        }
        destroy_buffer(ctx, out, out_mem);
        destroy_int_pipeline(ctx, &p);

        // TLD exact fetch of each of the 16 edge words with a custom SPIR-V
        // OpImageFetch fixture (constant ivec2 + Lod 0).
        bool tld_ok = smp_ok;
        for (uint32_t t = 0; t < 16 && tld_ok; ++t) {
            const int32_t tx = static_cast<int32_t>(t & 7u);
            const int32_t ty = static_cast<int32_t>(t >> 3);
            const std::vector<uint8_t> blob = make_tex2d_fetch_module(tx, ty);
            IntPipeline tp{};
            VkDeviceMemory tm = VK_NULL_HANDLE;
            bool good = create_int_pipeline_blob(ctx, blob, &tp);
            VkBuffer tb = VK_NULL_HANDLE;
            if (good) {
                tb = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 &tm);
                good = tb != VK_NULL_HANDLE;
            }
            VkResult ts = VK_SUCCESS;
            if (good) {
                update_int_desc(ctx, tp, img.view, nearest, tb, 16);
                good = dispatch_int(ctx, tp, &ts) && ts == VK_SUCCESS;
            }
            if (good) {
                void* mapped = nullptr;
                if (vkMapMemory(ctx.device, tm, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
                    const uint8_t* got = static_cast<const uint8_t*>(mapped);
                    uint32_t want[4];
                    packed_ufloat_ref_decode(fmt, edge[t], want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + c * 4, 4);
                        if (g != want[c]) {
                            std::fprintf(stderr,
                                         "  %s TLD edge %u ch %d got %08x "
                                         "want %08x\n",
                                         fn, t, c, g, want[c]);
                            good = false;
                        }
                    }
                    vkUnmapMemory(ctx.device, tm);
                } else {
                    good = false;
                }
            } else {
                good = false;
            }
            destroy_buffer(ctx, tb, tm);
            destroy_int_pipeline(ctx, &tp);
            tld_ok = tld_ok && good;
        }
        std::snprintf(label, sizeof(label),
                      "%s 2D TLD exact edge/subnormal/inf/NaN bits", fn);
        EXPECT(tld_ok, label);
        if (tld_ok) {
            std::printf("ok   %s 2D TLD: 16/16 edge texels exact\n", fn);
            ok = ok && true;
        } else {
            ok = false;
        }

        if (nearest) vkDestroySampler(ctx.device, nearest, nullptr);

        // Linear filtering on the host, RTL negative gate on SimBackend.
        if (!rtl_sim) {
            Image limg{};
            bool lin_ok = create_image_format(ctx, &limg, 2, 2, usage, fmt);
            std::vector<uint8_t> lraw(4 * 4);
            const uint32_t order[4] = {0, 2, 1, 3};
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t w = lin_words[fi][order[i]];
                std::memcpy(lraw.data() + i * 4, &w, 4);
            }
            lin_ok = lin_ok && upload_scalar(ctx, limg, fmt, lraw, 2, 2);
            VkSampler ls = VK_NULL_HANDLE;
            lin_ok = lin_ok &&
                     create_int_sampler(ctx, VK_FILTER_LINEAR,
                                        VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                        &ls);
            IntPipeline lp{};
            VkDeviceMemory lm = VK_NULL_HANDLE;
            VkBuffer lb = VK_NULL_HANDLE;
            lin_ok = lin_ok &&
                     create_int_pipeline(ctx, "vk11_fmt_linear_sample.spv",
                                         &lp);
            if (lin_ok) {
                lb = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 &lm);
                lin_ok = lb != VK_NULL_HANDLE;
            }
            VkResult lsub = VK_SUCCESS;
            if (lin_ok) {
                update_int_desc(ctx, lp, limg.view, ls, lb, 16);
                lin_ok = dispatch_int(ctx, lp, &lsub) && lsub == VK_SUCCESS;
            }
            uint32_t lgot[4] = {0, 0, 0, 0};
            if (lin_ok) {
                void* mapped = nullptr;
                if (vkMapMemory(ctx.device, lm, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
                    std::memcpy(lgot, mapped, 16);
                    vkUnmapMemory(ctx.device, lm);
                } else {
                    lin_ok = false;
                }
            }
            const uint32_t lwant[4] = {f2b(2.5f), f2b(2.5f), f2b(2.5f),
                                       f2b(1.0f)};
            bool lexact = lin_ok && lgot[0] == lwant[0] &&
                          lgot[1] == lwant[1] && lgot[2] == lwant[2] &&
                          lgot[3] == lwant[3];
            std::snprintf(label, sizeof(label),
                          "%s host linear 2x2 average 2.5 exact", fn);
            EXPECT(lexact, label);
            if (lexact)
                std::printf("ok   %s host linear sample: 2.5/2.5/2.5/1.0 "
                            "exact\n",
                            fn);
            else
                std::fprintf(stderr,
                             "  %s linear got %08x %08x %08x %08x\n", fn,
                             lgot[0], lgot[1], lgot[2], lgot[3]);
            ok = ok && lexact;
            destroy_buffer(ctx, lb, lm);
            destroy_int_pipeline(ctx, &lp);
            if (ls) vkDestroySampler(ctx.device, ls, nullptr);
            destroy_image(ctx, &limg);
        } else {
            // RTL SimBackend: linear/anisotropic generic descriptors must
            // reject loudly with VK_ERROR_FEATURE_NOT_PRESENT instead of
            // silently falling back to the host.
            for (int neg = 0; neg < 2; ++neg) {
                Ctx n;
                if (!n.init(false)) {
                    EXPECT(false, "RTL packed UFLOAT negative context");
                    ok = false;
                    continue;
                }
                Image nimg{};
                bool good =
                    create_image_format(n, &nimg, 2, 2, usage, fmt);
                std::vector<uint8_t> nraw(4 * 4);
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t w = lin_words[fi][i];
                    std::memcpy(nraw.data() + i * 4, &w, 4);
                }
                good = good &&
                       upload_scalar(n, nimg, fmt, nraw, 2, 2);
                VkSampler ns = VK_NULL_HANDLE;
                if (good) {
                    VkSamplerCreateInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                    si.magFilter = neg == 0 ? VK_FILTER_LINEAR
                                            : VK_FILTER_NEAREST;
                    si.minFilter = si.magFilter;
                    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    si.addressModeU = si.addressModeV = si.addressModeW =
                        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                    si.borderColor =
                        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                    si.anisotropyEnable = neg == 1 ? VK_TRUE : VK_FALSE;
                    si.maxAnisotropy = neg == 1 ? 2.0f : 1.0f;
                    si.maxLod = 0.0f;
                    good = vkCreateSampler(n.device, &si, nullptr, &ns) ==
                           VK_SUCCESS;
                }
                IntPipeline np{};
                VkDeviceMemory nm = VK_NULL_HANDLE;
                VkBuffer nb = VK_NULL_HANDLE;
                good = good &&
                       create_int_pipeline(n, "format_list_sample.spv", &np);
                if (good) {
                    nb = make_buffer(n, 64 * 16,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     &nm);
                    good = nb != VK_NULL_HANDLE;
                }
                VkResult sr = VK_SUCCESS;
                if (good) {
                    update_int_desc(n, np, nimg.view, ns, nb, 64 * 16);
                    const bool submitted = dispatch_int(n, np, &sr);
                    good = !submitted &&
                           sr == VK_ERROR_FEATURE_NOT_PRESENT;
                } else {
                    good = false;
                }
                std::snprintf(
                    label, sizeof(label),
                    "%s RTL bounded generic %s sampler rejected loudly", fn,
                    neg == 0 ? "linear" : "anisotropic");
                EXPECT(good, label);
                if (good)
                    std::printf("ok   %s RTL %s sampler rejected "
                                "VK_ERROR_FEATURE_NOT_PRESENT\n",
                                fn, neg == 0 ? "linear" : "anisotropic");
                ok = ok && good;
                destroy_buffer(n, nb, nm);
                destroy_int_pipeline(n, &np);
                if (ns) vkDestroySampler(n.device, ns, nullptr);
                destroy_image(n, &nimg);
                n.destroy();
            }
        }
        if (!rtl_sim) {
            const bool arr_ok = run_generic_array_cube_exec(ctx, fmt, 4);
            std::snprintf(label, sizeof(label),
                          "%s host generic array/cube parity", fn);
            EXPECT(arr_ok, label);
            ok = ok && arr_ok;
        }
        destroy_image(ctx, &img);
    }
    if (!rtl_sim) {
        const bool rej_ok = run_generic_array_cube_rejects(
            VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4);
        EXPECT(rej_ok, "packed UFLOAT generic array/cube loud rejects");
        ok = ok && rej_ok;
    }
    if (dump) std::fclose(dump);
    return ok;
}

// ---------------------------------------------------------------------------
// VK_EXT_rgba10x6_formats packed 10-bit RGBA coverage
// (VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16, additive generic TEX
// descriptor ID 166): host nearest/linear exact decode, RTL SimBackend
// nearest TEX/TLD and 4x/8x sampler2DMS TLD fetch exact decode, plus loud RTL
// generic-form rejection gates (linear/aniso/trilinear/min-max reduction).
// ---------------------------------------------------------------------------
bool test_rgba10x6(Ctx& ctx, const char* out_path) {
    bool ok = true;
    char label[192];
    const VkFormat kFmt = VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16;
    auto f2b = [](float f) -> uint32_t {
        uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b;
    };
    EXPECT(aurora::texfmt::GENERIC_ID_MAX == 166,
           "generic TEX descriptor max ID includes 166");
    EXPECT(aurora::texfmt::generic_id(kFmt) == 166 &&
               aurora::texfmt::generic_vkformat(166) == kFmt &&
               aurora::texfmt::generic_bpp(166) == 8 &&
               aurora::texfmt::is_generic_id(166) &&
               !aurora::texfmt::is_generic_id(167),
           "packed RGBA10X6 maps to additive generic descriptor ID 166");

    auto pack = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a,
                   uint32_t pad) -> uint64_t {
        const uint32_t c[4] = {r, g, b, a};
        uint64_t w = 0;
        for (uint32_t i = 0; i < 4; ++i)
            w |= static_cast<uint64_t>(((c[i] & 0x3FFu) << 6) |
                                       (pad & 0x3Fu))
                 << (16u * i);
        return w;
    };
    auto ref_decode = [](uint64_t w, uint32_t out[4]) {
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t raw =
                static_cast<uint32_t>((w >> (16u * c + 6u)) & 0x3FFu);
            const float f =
                static_cast<float>(static_cast<double>(raw) / 1023.0);
            std::memcpy(&out[c], &f, 4);
        }
    };

    // Format properties and bounded query shape.
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, kFmt, &fp);
    EXPECT(fp.linearTilingFeatures == need &&
               fp.optimalTilingFeatures == need &&
               fp.bufferFeatures == 0,
           "packed RGBA10X6 advertises exact sampled/blit-src/linear/transfer "
           "features only");
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 &&
               ifp.maxExtent.height == 4096 &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "packed RGBA10X6 bounded 2D/array query with 4x/8x MSAA");
    {
        VkImageFormatProperties cube_ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, kFmt, VK_IMAGE_TYPE_2D,
                   VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                   &cube_ifp) == VK_SUCCESS &&
                   cube_ifp.maxMipLevels == 1 &&
                   cube_ifp.maxArrayLayers == 60 &&
                   cube_ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "packed RGBA10X6 cube query bounded 1 mip/60 faces 1x");
        VkImageFormatProperties bad_ifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, kFmt, VK_IMAGE_TYPE_1D,
                   VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                   &bad_ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED &&
                   vkGetPhysicalDeviceImageFormatProperties(
                       ctx.phys, kFmt, VK_IMAGE_TYPE_3D,
                       VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                       &bad_ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "packed RGBA10X6 1D/3D queries still rejected");
    }

    const uint32_t raws[8] = {0, 1, 2, 255, 511, 512, 1022, 1023};
    uint64_t edges[16];
    for (uint32_t i = 0; i < 16; ++i)
        edges[i] = pack(raws[i & 7u], raws[(i * 3u + 1u) & 7u],
                        raws[(i * 5u + 2u) & 7u],
                        raws[(i * 7u + 3u) & 7u], (i * 13u + 5u) & 0x3Fu);

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image img{};
    bool made = create_image_format(ctx, &img, 8, 8, usage, kFmt);
    std::snprintf(label, sizeof(label), "packed RGBA10X6 sampled image/view");
    EXPECT(made, label);
    if (!made) return false;
    std::vector<uint8_t> raw(64 * 8);
    for (uint32_t i = 0; i < 64; ++i) {
        const uint64_t w = edges[i & 15u];
        std::memcpy(raw.data() + i * 8, &w, 8);
    }
    const bool up = upload_scalar(ctx, img, kFmt, raw, 8, 8);
    EXPECT(up, "packed RGBA10X6 raw texel upload");
    ok = ok && up;

    VkSampler nearest = VK_NULL_HANDLE;
    const bool smp_ok = create_int_sampler(
        ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, &nearest);
    EXPECT(smp_ok, "packed RGBA10X6 nearest sampler created");
    ok = ok && smp_ok;

    // Nearest 2D TEX (textureLod 0) over all 64 texels.
    {
        IntPipeline p{};
        VkDeviceMemory out_mem = VK_NULL_HANDLE;
        VkBuffer out = VK_NULL_HANDLE;
        bool tex_ok = smp_ok &&
                      create_int_pipeline(ctx, "format_list_sample.spv", &p);
        if (tex_ok) {
            out = make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              &out_mem);
            tex_ok = out != VK_NULL_HANDLE;
        }
        VkResult submit = VK_SUCCESS;
        if (tex_ok) {
            update_int_desc(ctx, p, img.view, nearest, out, 64 * 16);
            tex_ok = dispatch_int(ctx, p, &submit) && submit == VK_SUCCESS;
        }
        uint32_t mismatches = 0;
        if (tex_ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, out_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(mapped);
                for (uint32_t i = 0; i < 64; ++i) {
                    uint32_t want[4];
                    ref_decode(edges[i & 15u], want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + (i * 4 + c) * 4, 4);
                        if (g != want[c]) {
                            if (mismatches < 4)
                                std::fprintf(stderr,
                                             "  RGBA10X6 TEX lane %u ch %d got "
                                             "%08x want %08x\n",
                                             i, c, g, want[c]);
                            ++mismatches;
                        }
                    }
                }
                vkUnmapMemory(ctx.device, out_mem);
            } else {
                tex_ok = false;
            }
        }
        EXPECT(tex_ok && mismatches == 0,
               "packed RGBA10X6 nearest 2D TEX exact 10-bit UNORM decode");
        if (tex_ok && mismatches == 0) {
            std::printf("ok   packed RGBA10X6 nearest 2D TEX: 64/64 texels "
                        "exact\n");
        } else {
            ok = false;
        }
        destroy_buffer(ctx, out, out_mem);
        destroy_int_pipeline(ctx, &p);
    }

    // 2D TLD exact fetch spot checks (corners/edges) via the custom fetch
    // SPIR-V fixture.
    {
        const uint32_t coords[4][2] = {{0, 0}, {7, 1}, {3, 5}, {6, 7}};
        bool tld_ok = smp_ok;
        for (uint32_t t = 0; t < 4 && tld_ok; ++t) {
            const int32_t tx = static_cast<int32_t>(coords[t][0]);
            const int32_t ty = static_cast<int32_t>(coords[t][1]);
            const std::vector<uint8_t> blob = make_tex2d_fetch_module(tx, ty);
            IntPipeline tp{};
            VkDeviceMemory tm = VK_NULL_HANDLE;
            bool good = create_int_pipeline_blob(ctx, blob, &tp);
            VkBuffer tb = VK_NULL_HANDLE;
            if (good) {
                tb = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 &tm);
                good = tb != VK_NULL_HANDLE;
            }
            VkResult ts = VK_SUCCESS;
            if (good) {
                update_int_desc(ctx, tp, img.view, nearest, tb, 16);
                good = dispatch_int(ctx, tp, &ts) && ts == VK_SUCCESS;
            }
            if (good) {
                void* mapped = nullptr;
                if (vkMapMemory(ctx.device, tm, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
                    const uint8_t* got = static_cast<const uint8_t*>(mapped);
                    uint32_t want[4];
                    ref_decode(edges[(static_cast<uint32_t>(ty) * 8u +
                                      static_cast<uint32_t>(tx)) &
                                     15u],
                               want);
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + c * 4, 4);
                        if (g != want[c]) {
                            std::fprintf(stderr,
                                         "  RGBA10X6 TLD (%d,%d) ch %d got "
                                         "%08x want %08x\n",
                                         tx, ty, c, g, want[c]);
                            good = false;
                        }
                    }
                    vkUnmapMemory(ctx.device, tm);
                } else {
                    good = false;
                }
            } else {
                good = false;
            }
            destroy_buffer(ctx, tb, tm);
            destroy_int_pipeline(ctx, &tp);
            tld_ok = tld_ok && good;
        }
        EXPECT(tld_ok, "packed RGBA10X6 2D TLD fetch exact decode");
        if (tld_ok)
            std::printf("ok   packed RGBA10X6 2D TLD: 4/4 spot texels exact\n");
        else
            ok = false;
    }

    const char* backend_env = std::getenv("AURORA_VK_BACKEND");
    const bool rtl_sim = backend_env && std::string(backend_env) == "sim";

    if (!rtl_sim) {
        // Host RefBackend bilinear 2x2 average of 0/1/1/0 across all channels
        // decodes to 0.5 exactly.
        Image limg{};
        bool lin_ok = create_image_format(ctx, &limg, 2, 2, usage, kFmt);
        const uint32_t vals[4] = {0, 1023, 1023, 0};
        std::vector<uint8_t> lraw(4 * 8);
        for (uint32_t i = 0; i < 4; ++i) {
            const uint64_t w = pack(vals[i], vals[i], vals[i], vals[i],
                                    0x2A);
            std::memcpy(lraw.data() + i * 8, &w, 8);
        }
        lin_ok = lin_ok && upload_scalar(ctx, limg, kFmt, lraw, 2, 2);
        VkSampler ls = VK_NULL_HANDLE;
        lin_ok = lin_ok &&
                 create_int_sampler(ctx, VK_FILTER_LINEAR,
                                    VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                    VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                    &ls);
        IntPipeline lp{};
        VkDeviceMemory lm = VK_NULL_HANDLE;
        VkBuffer lb = VK_NULL_HANDLE;
        lin_ok = lin_ok &&
                 create_int_pipeline(ctx, "vk11_fmt_linear_sample.spv", &lp);
        if (lin_ok) {
            lb = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &lm);
            lin_ok = lb != VK_NULL_HANDLE;
        }
        VkResult lsub = VK_SUCCESS;
        if (lin_ok) {
            update_int_desc(ctx, lp, limg.view, ls, lb, 16);
            lin_ok = dispatch_int(ctx, lp, &lsub) && lsub == VK_SUCCESS;
        }
        uint32_t lgot[4] = {0, 0, 0, 0};
        if (lin_ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, lm, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                VK_SUCCESS) {
                std::memcpy(lgot, mapped, 16);
                vkUnmapMemory(ctx.device, lm);
            } else {
                lin_ok = false;
            }
        }
        const uint32_t half = f2b(0.5f);
        const bool lexact = lin_ok && lgot[0] == half && lgot[1] == half &&
                            lgot[2] == half && lgot[3] == half;
        EXPECT(lexact,
               "packed RGBA10X6 host linear 2x2 average 0.5 exact");
        if (lexact)
            std::printf("ok   packed RGBA10X6 host linear sample: "
                        "0.5/0.5/0.5/0.5 exact\n");
        else
            std::fprintf(stderr,
                         "  RGBA10X6 linear got %08x %08x %08x %08x\n",
                         lgot[0], lgot[1], lgot[2], lgot[3]);
        ok = ok && lexact;
        destroy_buffer(ctx, lb, lm);
        destroy_int_pipeline(ctx, &lp);
        if (ls) vkDestroySampler(ctx.device, ls, nullptr);
        destroy_image(ctx, &limg);
    } else {
        // RTL SimBackend: bounded generic descriptors reject linear,
        // anisotropic, trilinear and min/max reduction samplers loudly.
        auto rtl_reject = [&](const char* what, int mode) {
            Ctx n;
            const bool minmax = mode == 3;
            if (!n.init(false, minmax)) {
                EXPECT(false, "packed RGBA10X6 RTL negative context");
                return;
            }
            Image nimg{};
            bool good = create_image_format(n, &nimg, 2, 2, usage, kFmt);
            std::vector<uint8_t> nraw(4 * 8);
            for (uint32_t i = 0; i < 4; ++i) {
                const uint64_t w = edges[i];
                std::memcpy(nraw.data() + i * 8, &w, 8);
            }
            good = good && upload_scalar(n, nimg, kFmt, nraw, 2, 2);
            VkSampler ns = VK_NULL_HANDLE;
            if (good) {
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = VK_FILTER_NEAREST;
                si.minFilter = VK_FILTER_NEAREST;
                si.mipmapMode = mode == 2
                                    ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                    : VK_SAMPLER_MIPMAP_MODE_NEAREST;
                if (mode == 0) {
                    si.magFilter = VK_FILTER_LINEAR;
                    si.minFilter = VK_FILTER_LINEAR;
                }
                si.addressModeU = si.addressModeV = si.addressModeW =
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                if (mode == 1) {
                    si.anisotropyEnable = VK_TRUE;
                    si.maxAnisotropy = 2.0f;
                }
                VkSamplerReductionModeCreateInfo ri{};
                if (mode == 3) {
                    ri.sType =
                        VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
                    ri.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
                    si.pNext = &ri;
                }
                good = vkCreateSampler(n.device, &si, nullptr, &ns) ==
                       VK_SUCCESS;
            }
            IntPipeline np{};
            VkDeviceMemory nm = VK_NULL_HANDLE;
            VkBuffer nb = VK_NULL_HANDLE;
            good = good &&
                   create_int_pipeline(n, "format_list_sample.spv", &np);
            if (good) {
                nb = make_buffer(n, 64 * 16,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &nm);
                good = nb != VK_NULL_HANDLE;
            }
            VkResult sr = VK_SUCCESS;
            if (good) {
                update_int_desc(n, np, nimg.view, ns, nb, 64 * 16);
                const bool submitted = dispatch_int(n, np, &sr);
                good = !submitted && sr == VK_ERROR_FEATURE_NOT_PRESENT;
            } else {
                good = false;
            }
            EXPECT(good, what);
            if (good)
                std::printf("ok   %s\n", what);
            else
                std::fprintf(stderr, "  %s failed (sr=%d)\n", what,
                             static_cast<int>(sr));
            ok = ok && good;
            destroy_buffer(n, nb, nm);
            destroy_int_pipeline(n, &np);
            if (ns) vkDestroySampler(n.device, ns, nullptr);
            destroy_image(n, &nimg);
            n.destroy();
        };
        rtl_reject("packed RGBA10X6 RTL linear sampler rejected "
                   "VK_ERROR_FEATURE_NOT_PRESENT",
                   0);
        rtl_reject("packed RGBA10X6 RTL anisotropic sampler rejected "
                   "VK_ERROR_FEATURE_NOT_PRESENT",
                   1);
        rtl_reject("packed RGBA10X6 RTL trilinear sampler rejected "
                   "VK_ERROR_FEATURE_NOT_PRESENT",
                   2);
        rtl_reject("packed RGBA10X6 RTL min-reduction sampler rejected "
                   "VK_ERROR_FEATURE_NOT_PRESENT",
                   3);
    }

    if (nearest) vkDestroySampler(ctx.device, nearest, nullptr);

    // 4x/8x sampler2DMS TLD fetch on both RefBackend and RTL SimBackend.
    for (uint32_t samples : {4u, 8u}) {
        Image msimg{};
        bool ms_ok = create_image_format(ctx, &msimg, 2, 2, usage, kFmt,
                                         1, samples);
        const uint32_t ms_width = 2;
        const uint32_t ms_row_pitch = ms_width * samples * 8;
        const size_t ms_bytes = static_cast<size_t>(ms_row_pitch) * 2;
        std::vector<uint8_t> msraw(ms_bytes, 0);
        uint32_t mswant[2][2][8][4];
        for (uint32_t y = 0; y < 2; ++y)
            for (uint32_t x = 0; x < 2; ++x)
                for (uint32_t sm = 0; sm < samples; ++sm) {
                    const uint32_t base =
                        (x * 3u + y * 5u + sm * 7u) & 7u;
                    const uint64_t w =
                        pack(raws[(base + 0) & 7u],
                             raws[(base + 1) & 7u],
                             raws[(base + 2) & 7u],
                             raws[(base + 3) & 7u],
                             (sm * 9u + x * 3u + y + 1u) & 0x3Fu);
                    ref_decode(w, mswant[y][x][sm]);
                    const size_t off = y * ms_row_pitch +
                                       (x * samples + sm) * 8;
                    std::memcpy(msraw.data() + off, &w, 8);
                }
        if (ms_ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, msimg.memory, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                std::memcpy(mapped, msraw.data(), msraw.size());
                vkUnmapMemory(ctx.device, msimg.memory);
            } else {
                ms_ok = false;
            }
        }
        if (ms_ok) {
            vkResetCommandBuffer(ctx.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = 0;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = msimg.image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ms_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
            if (ms_ok) {
                vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     0, nullptr, 0, nullptr, 1, &bar);
                ms_ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            }
            if (ms_ok) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                ms_ok = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                            VK_SUCCESS &&
                        vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
            }
        }
        IntPipeline mp{};
        VkDeviceMemory mm = VK_NULL_HANDLE;
        VkBuffer mb = VK_NULL_HANDLE;
        VkSampler ms_sampler = VK_NULL_HANDLE;
        ms_ok = ms_ok && create_int_sampler(
                            ctx, VK_FILTER_NEAREST,
                            VK_SAMPLER_MIPMAP_MODE_NEAREST,
                            VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                            &ms_sampler) &&
                create_int_pipeline(ctx, "msaa_fetch.spv", &mp);
        if (ms_ok) {
            mb = make_buffer(ctx, 17 * 9 * 16,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &mm);
            ms_ok = mb != VK_NULL_HANDLE;
        }
        VkResult msub = VK_SUCCESS;
        if (ms_ok) {
            update_int_desc(ctx, mp, msimg.view, ms_sampler, mb, 17 * 9 * 16);
            ms_ok = dispatch_int(ctx, mp, &msub) && msub == VK_SUCCESS;
        }
        if (ms_ok) {
            void* mapped = nullptr;
            if (vkMapMemory(ctx.device, mm, 0, VK_WHOLE_SIZE, 0, &mapped) ==
                VK_SUCCESS) {
                const uint8_t* got = static_cast<const uint8_t*>(mapped);
                for (uint32_t sm = 0; sm < samples && ms_ok; ++sm) {
                    for (int c = 0; c < 4; ++c) {
                        uint32_t g = 0;
                        std::memcpy(&g, got + (sm * 4 + c) * 4, 4);
                        if (g != mswant[0][0][sm][c]) {
                            std::fprintf(stderr,
                                         "  RGBA10X6 %ux MSAA sample %u ch "
                                         "%d got %08x want %08x\n",
                                         samples, sm, c, g,
                                         mswant[0][0][sm][c]);
                            ms_ok = false;
                        }
                    }
                }
                if (ms_ok) {
                    uint32_t count_bits = 0;
                    std::memcpy(&count_bits, got + 8 * 16, 4);
                    float count_f = 0.0f;
                    std::memcpy(&count_f, &count_bits, 4);
                    if (count_f != static_cast<float>(samples)) ms_ok = false;
                }
                vkUnmapMemory(ctx.device, mm);
            } else {
                ms_ok = false;
            }
        }
        std::snprintf(label, sizeof(label),
                      "packed RGBA10X6 %ux sampler2DMS TLD exact decode",
                      samples);
        EXPECT(ms_ok, label);
        if (ms_ok)
            std::printf("ok   packed RGBA10X6 %ux sampler2DMS TLD exact\n",
                        samples);
        else
            ok = false;
        destroy_buffer(ctx, mb, mm);
        destroy_int_pipeline(ctx, &mp);
        if (ms_sampler) vkDestroySampler(ctx.device, ms_sampler, nullptr);
        destroy_image(ctx, &msimg);
    }
    if (!rtl_sim) {
        const bool arr_ok = run_generic_array_cube_exec(ctx, kFmt, 8);
        EXPECT(arr_ok, "packed RGBA10X6 generic array/cube parity");
        ok = ok && arr_ok;
    }
    // 2D-array and cube/cube-array views are accepted for RGBA10X6 while
    // 1D/3D view types and attachment/storage usage remain loud rejects.
    {
        const VkImageUsageFlags a_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Image arr{};
        const bool arr_made = create_image_array(
            ctx, &arr, 4, 4, 1, 3, kFmt, a_usage,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 3);
        EXPECT(arr_made, "packed RGBA10X6 2D-array image/view accepted");
        ok = ok && arr_made;
        if (arr.image) {
            // 1D/3D view types on the 2D image reject loudly.
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = arr.image;
            vi.format = kFmt;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 3};
            vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
            VkImageView bad = VK_NULL_HANDLE;
            EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &bad) !=
                       VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "packed RGBA10X6 3D view rejected loudly");
            vi.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &bad) !=
                       VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "packed RGBA10X6 1D-array view rejected loudly");
        }
        destroy_image(ctx, &arr);
        Image cube{};
        const bool cube_made = create_image_array(
            ctx, &cube, 4, 4, 1, 6, kFmt, a_usage,
            VK_IMAGE_VIEW_TYPE_CUBE, 0, 6,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        EXPECT(cube_made, "packed RGBA10X6 cube image/view accepted");
        ok = ok && cube_made;
        destroy_image(ctx, &cube);
        Image carr{};
        const bool carr_made = create_image_array(
            ctx, &carr, 4, 4, 1, 12, kFmt, a_usage,
            VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 0, 12,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        EXPECT(carr_made, "packed RGBA10X6 cube-array image/view accepted");
        ok = ok && carr_made;
        destroy_image(ctx, &carr);
        // Attachment/storage usage still rejects at image creation.
        for (VkImageUsageFlags bu :
             {VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
              VK_IMAGE_USAGE_STORAGE_BIT}) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = kFmt;
            ii.extent = {4, 4, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = bu;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage badimg = VK_NULL_HANDLE;
            const VkResult br =
                vkCreateImage(ctx.device, &ii, nullptr, &badimg);
            if (badimg) vkDestroyImage(ctx.device, badimg, nullptr);
            EXPECT(br == VK_ERROR_FEATURE_NOT_PRESENT,
                   bu == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                       ? "packed RGBA10X6 colour attachment image rejected"
                       : "packed RGBA10X6 storage image rejected");
        }
    }
    destroy_image(ctx, &img);
    (void)out_path;
    return ok;
}

// ---------------------------------------------------------------------------
// VK_EXT_image_2d_view_of_3d: flag/feature gating, image/view validation and
// sampler2DViewOf3D descriptor gating.
// ---------------------------------------------------------------------------
bool test_image_2d_view_of_3d(Ctx& ctx, const char* out_path) {
    (void)out_path;
    bool ok = true;
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.image2DViewOf3D == VK_TRUE && q.sampler2DViewOf3D == VK_TRUE,
           "image2DViewOf3D and sampler2DViewOf3D advertised true");
    ok = ok && q.image2DViewOf3D == VK_TRUE &&
         q.sampler2DViewOf3D == VK_TRUE;

    const VkImageUsageFlags vol_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, vol_usage,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) == VK_SUCCESS,
           "3D 2D-view-compatible query accepted");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
               VK_IMAGE_TILING_LINEAR, vol_usage,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
           "2D image with 2D-view-compatible flag query rejected");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
           "2D-view-compatible attachment query rejected without "
           "2D_ARRAY_COMPATIBLE");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                   VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT,
               &ifp) == VK_SUCCESS,
           "both slice flags attachment query accepted");
    {
        VkPhysicalDeviceImageFormatInfo2 fi2{};
        fi2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        fi2.format = VK_FORMAT_R8G8B8A8_UNORM;
        fi2.type = VK_IMAGE_TYPE_3D;
        fi2.tiling = VK_IMAGE_TILING_LINEAR;
        fi2.usage = vol_usage;
        fi2.flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
        VkImageFormatProperties2 ifp2{};
        ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(
                   ctx.phys, &fi2, &ifp2) == VK_SUCCESS &&
                   ifp2.imageFormatProperties.maxExtent.depth == 256,
               "ImageFormatProperties2 2D-view-compatible 3D query agrees");
        fi2.type = VK_IMAGE_TYPE_2D;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(
                   ctx.phys, &fi2, &ifp2) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "ImageFormatProperties2 2D-view flag rejects 2D image type");
        fi2.type = VK_IMAGE_TYPE_3D;
        fi2.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(
                   ctx.phys, &fi2, &ifp2) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "ImageFormatProperties2 2D-view flag rejects unsupported "
               "attachment usage");
    }

    struct RawImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    auto raw_3d = [&](Ctx& dc, VkFormat fmt, uint32_t w, uint32_t h,
                      uint32_t d, uint32_t mips, VkImageUsageFlags usage,
                      VkImageCreateFlags flags, VkResult* result_out,
                      RawImage* out) -> bool {
        *out = RawImage{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = flags;
        ii.imageType = VK_IMAGE_TYPE_3D;
        ii.format = fmt;
        ii.extent = {w, h, d};
        ii.mipLevels = mips;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkResult r = vkCreateImage(dc.device, &ii, nullptr, &out->image);
        if (result_out) *result_out = r;
        if (r != VK_SUCCESS) {
            out->image = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dc.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(dc.device, &mai, nullptr, &out->memory));
        VK_CHECK(vkBindImageMemory(dc.device, out->image, out->memory, 0));
        return true;
    };
    auto destroy_raw = [](Ctx& dc, RawImage* r) {
        if (r->image) vkDestroyImage(dc.device, r->image, nullptr);
        if (r->memory) vkFreeMemory(dc.device, r->memory, nullptr);
        *r = RawImage{};
    };

    auto make_view_raw = [&](Ctx& dc, VkImage image, VkImageViewType vt,
                             VkFormat fmt, VkImageAspectFlags aspect,
                             uint32_t base_mip, uint32_t levels,
                             uint32_t base_layer, uint32_t layers,
                             const VkImageViewUsageCreateInfo* usage,
                             bool bad_swizzle, VkResult* res) -> VkImageView {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = usage;
        vi.image = image;
        vi.viewType = vt;
        vi.format = fmt;
        if (bad_swizzle) vi.components.r = static_cast<VkComponentSwizzle>(99);
        vi.subresourceRange = {aspect, base_mip, levels, base_layer, layers};
        VkImageView v = VK_NULL_HANDLE;
        VkResult r = vkCreateImageView(dc.device, &vi, nullptr, &v);
        if (res) *res = r;
        if (r != VK_SUCCESS) v = VK_NULL_HANDLE;
        return v;
    };
    // Feature/extension gating for image creation.
    {
        Ctx noext;
        if (noext.init(false, false, false, false, false, true, false,
                        false, false)) {
            VkResult r = VK_SUCCESS;
            RawImage bad;
            raw_3d(noext, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2, 1, vol_usage,
                   VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &r, &bad);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
                   "2D-view flag rejected without extension");
            destroy_raw(noext, &bad);
            // Existing maintenance1 2D_ARRAY_COMPATIBLE 3D views remain
            // unchanged when the new extension is disabled.
            RawImage m1;
            raw_3d(noext, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2, 1, vol_usage,
                   VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, &r, &m1);
            EXPECT(r == VK_SUCCESS && m1.image != VK_NULL_HANDLE,
                   "maintenance1 3D flag still accepted without extension");
            if (m1.image) {
                VkImageView v = make_view_raw(
                    noext, m1.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                    VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                    0, 2, nullptr, false, &r);
                EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                       "maintenance1 2D_ARRAY view preserved without "
                       "extension");
                if (v) vkDestroyImageView(noext.device, v, nullptr);
                v = make_view_raw(noext, m1.image, VK_IMAGE_VIEW_TYPE_2D,
                                  VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
                                  nullptr, false, &r);
                EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                       "maintenance1 2D view preserved without extension");
                if (v) vkDestroyImageView(noext.device, v, nullptr);
            }
            destroy_raw(noext, &m1);
            noext.destroy();
        } else {
            EXPECT(false, "extension-disabled probe device created");
        }
        Ctx nofeat;
        if (nofeat.init(false, false, false, false, false, true, true,
                        false, false)) {
            VkResult r = VK_SUCCESS;
            RawImage bad;
            raw_3d(nofeat, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2, 1, vol_usage,
                   VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &r, &bad);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
                   "2D-view flag rejected when image2DViewOf3D is off");
            destroy_raw(nofeat, &bad);
            nofeat.destroy();
        } else {
            EXPECT(false, "feature-disabled probe device created");
        }
    }

    // Invalid image type / usage combinations on the feature-enabled device.
    {
        VkResult r = VK_SUCCESS;
        RawImage bad;
        raw_3d(ctx, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2, 1,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &r, &bad);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad.image == VK_NULL_HANDLE,
               "view-only flag rejects attachment usage");
        destroy_raw(ctx, &bad);
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {4, 4, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = vol_usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   img == VK_NULL_HANDLE,
               "2D-view flag rejects VK_IMAGE_TYPE_2D");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.extent = {4, 1, 1};
        img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   img == VK_NULL_HANDLE,
               "2D-view flag rejects VK_IMAGE_TYPE_1D");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
    }

    // Positive flag image with multiple mips; view geometry semantics.
    RawImage img;
    {
        VkResult r = VK_SUCCESS;
        const bool made = raw_3d(ctx, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 4, 2,
                                 vol_usage,
                                 VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT,
                                 &r, &img);
        EXPECT(made && r == VK_SUCCESS,
               "3D 2D-view-compatible multi-mip image created");
        ok = ok && made && r == VK_SUCCESS;
    }
    if (img.image) {
        VkResult r = VK_SUCCESS;
        VkImageView v = make_view_raw(
            ctx, img.image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 1, nullptr, false, &r);
        EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
               "valid 2D view of flagged 3D image accepted at mip 0 slice 1");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
               "valid 2D view accepted at mip 1 slice 1 (mip depth 2)");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 2, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects base layer beyond mip depth");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects levelCount > 1");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0,
                          VK_REMAINING_MIP_LEVELS, 0, 1, nullptr, false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects REMAINING_MIP_LEVELS resolving to > 1");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects baseMipLevel out of range");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 4, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects baseArrayLayer equal to depth");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects layerCount > 1 (VUID imageViewType-04973)");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1,
                          VK_REMAINING_ARRAY_LAYERS, nullptr, false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects REMAINING_ARRAY_LAYERS resolving to > 1");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D_ARRAY view rejected without 2D_ARRAY_COMPATIBLE");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_3D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
               "3D view of flagged 3D image accepted");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        // Format/aspect/swizzle/usage negatives.
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
                          0, 1, 0, 1, nullptr, false, &r);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED && v == VK_NULL_HANDLE,
               "2D view rejects mismatched view format");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects depth aspect on colour 3D image");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM, 0, 0, 1, 0, 1, nullptr,
                          false, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
               "2D view rejects empty aspect mask");
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, nullptr,
                          true, &r);
        EXPECT(r == VK_ERROR_INITIALIZATION_FAILED && v == VK_NULL_HANDLE,
               "2D view rejects invalid component swizzle");
        VkImageViewUsageCreateInfo use{};
        use.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        use.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, &use,
                          false, &r);
        EXPECT(r != VK_SUCCESS && v == VK_NULL_HANDLE,
               "2D view rejects usage not present on image");
        use.usage = 0;
        v = make_view_raw(ctx, img.image, VK_IMAGE_VIEW_TYPE_2D,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, &use,
                          false, &r);
        EXPECT(r != VK_SUCCESS && v == VK_NULL_HANDLE,
               "2D view rejects zero VkImageViewUsageCreateInfo usage");
        // Both flags: 2D and 2D_ARRAY views plus attachment usage.
        RawImage both;
        raw_3d(ctx, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 4, 2,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                   VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT,
               &r, &both);
        EXPECT(both.image != VK_NULL_HANDLE,
               "both slice flags 3D attachment image created");
        if (both.image) {
            v = make_view_raw(ctx, both.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1, 2,
                              nullptr, false, &r);
            EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                   "both slice flags accept 2D_ARRAY view slice range");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = make_view_raw(ctx, both.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 3, 2,
                              nullptr, false, &r);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
                   "both slice flags 2D_ARRAY view rejects layers beyond "
                   "depth");
            v = make_view_raw(ctx, both.image, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                              VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1,
                              nullptr, false, &r);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
                   "both slice flags 2D_ARRAY view rejects multi-mip");
            v = make_view_raw(ctx, both.image, VK_IMAGE_VIEW_TYPE_2D,
                              VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2, 1,
                              nullptr, false, &r);
            EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                   "both slice flags accept 2D view");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        destroy_raw(ctx, &both);
    }
    destroy_raw(ctx, &img);

    // sampler2DViewOf3D gating: image2DViewOf3D enabled but
    // sampler2DViewOf3D disabled allows image/view creation yet rejects
    // sampled/combined descriptor use loudly at dispatch time.
    {
        Ctx nosamp;
        if (nosamp.init(false, false, false, false, false, true, true, true,
                        false)) {
            RawImage vimg;
            VkResult r = VK_SUCCESS;
            raw_3d(nosamp, VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 4, 1,
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &r, &vimg);
            EXPECT(r == VK_SUCCESS && vimg.image != VK_NULL_HANDLE,
                   "sampler-feature-off device creates flagged 3D image");
            VkImageView view = make_view_raw(
                nosamp, vimg.image, VK_IMAGE_VIEW_TYPE_2D,
                VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                1, 1, nullptr, false, &r);
            EXPECT(r == VK_SUCCESS && view != VK_NULL_HANDLE,
                   "sampler-feature-off device creates 2D view");
            // Transition the image to SHADER_READ_ONLY for sampling.
            if (view) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(nosamp.cb, &bi));
                VkImageMemoryBarrier bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
                    VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                bar.srcAccessMask = 0;
                bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                bar.image = vimg.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                vkCmdPipelineBarrier(
                    nosamp.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                    nullptr, 1, &bar);
                VK_CHECK(vkEndCommandBuffer(nosamp.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &nosamp.cb;
                VK_CHECK(vkQueueSubmit(nosamp.queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkQueueWaitIdle(nosamp.queue));
            }
            IntPipeline pipe{};
            bool made = create_int_pipeline(
                nosamp, "format_list_sample.spv", &pipe);
            EXPECT(made, "sampler-feature-off compute pipeline created");
            VkSampler smp = VK_NULL_HANDLE;
            made = made && create_int_sampler(nosamp, VK_FILTER_NEAREST,
                                              VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                              VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                                              &smp);
            VkDeviceMemory om = VK_NULL_HANDLE;
            VkBuffer ob = made
                              ? make_buffer(nosamp, 64 * 16,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            &om)
                              : VK_NULL_HANDLE;
            VkResult sr = VK_SUCCESS;
            bool submitted = false;
            if (made && ob) {
                update_int_desc(nosamp, pipe, view, smp, ob, 64 * 16);
                submitted = dispatch_int(nosamp, pipe, &sr);
            }
            EXPECT(!submitted && sr != VK_SUCCESS,
                   "COMBINED_IMAGE_SAMPLER 2D view of 3D image rejected "
                   "without sampler2DViewOf3D feature");
            ok = ok && !submitted && sr != VK_SUCCESS;
            destroy_buffer(nosamp, ob, om);
            if (smp) vkDestroySampler(nosamp.device, smp, nullptr);
            destroy_int_pipeline(nosamp, &pipe);
            if (view) vkDestroyImageView(nosamp.device, view, nullptr);
            destroy_raw(nosamp, &vimg);
            nosamp.destroy();
        } else {
            EXPECT(false, "sampler-feature-off probe device created");
        }
    }
    return ok;
}

int main() {
    const bool minmax_mode =
        std::getenv("AURORA_VK_FILTER_MINMAX_ONLY") ||
        std::getenv("AURORA_VK_FILTER_MINMAX_OUT");
    const bool mirror_clamp_mode =
        std::getenv("AURORA_VK_MIRROR_CLAMP_ONLY") ||
        std::getenv("AURORA_VK_MIRROR_CLAMP_OUT");
    Ctx ctx;
    if (!ctx.init(true, minmax_mode, mirror_clamp_mode)) {
        std::fprintf(stderr, "test_textures: setup failed\n");
        return 1;
    }

    if (std::getenv("AURORA_VK_IMAGE2DVIEW_ONLY") ||
        std::getenv("AURORA_VK_IMAGE2DVIEW_OUT")) {
        const char* v2d_out = std::getenv("AURORA_VK_IMAGE2DVIEW_OUT");
        const bool v2d_ok = test_image_2d_view_of_3d(ctx, v2d_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "image_2d_view_of_3d test leaves no live ICD objects");
        if (!v2d_ok || g_failures) {
            std::fprintf(stderr,
                         "test_textures image_2d_view_of_3d: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures image_2d_view_of_3d: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_RGBA10X6_ONLY") ||
        std::getenv("AURORA_VK_RGBA10X6_OUT")) {
        const char* r10_out = std::getenv("AURORA_VK_RGBA10X6_OUT");
        const bool r10_ok = test_rgba10x6(ctx, r10_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "rgba10x6 test leaves no live ICD objects");
        if (!r10_ok || g_failures) {
            std::fprintf(stderr, "test_textures rgba10x6: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures rgba10x6: PASS\n");
        return 0;
    }

    if (std::getenv("AURORA_VK_PACKED_UFLOAT_ONLY") ||
        std::getenv("AURORA_VK_PACKED_UFLOAT_OUT")) {
        const char* pu_out = std::getenv("AURORA_VK_PACKED_UFLOAT_OUT");
        const bool pu_ok = test_packed_ufloat(ctx, pu_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "packed_ufloat test leaves no live ICD objects");
        if (!pu_ok || g_failures) {
            std::fprintf(stderr,
                         "test_textures packed_ufloat: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures packed_ufloat: PASS\n");
        return 0;
    }

    if (const char* mirror_out =
            std::getenv("AURORA_VK_MIRROR_CLAMP_OUT")) {
        const bool mirror_ok = test_mirror_clamp(ctx, mirror_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "mirror_clamp test leaves no live ICD objects");
        if (!mirror_ok || g_failures) {
            std::fprintf(stderr,
                         "test_textures mirror_clamp: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures mirror_clamp: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_MIRROR_CLAMP_ONLY")) {
        const bool mirror_ok = test_mirror_clamp(ctx, nullptr);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "mirror_clamp test leaves no live ICD objects");
        if (!mirror_ok || g_failures) {
            std::fprintf(stderr,
                         "test_textures mirror_clamp: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures mirror_clamp: PASS\n");
        return 0;
    }

    if (const char* minmax_out = std::getenv("AURORA_VK_FILTER_MINMAX_OUT")) {
        const bool minmax_ok = test_filter_minmax(ctx, minmax_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "filter_minmax test leaves no live ICD objects");
        if (!minmax_ok || g_failures) {
            std::fprintf(stderr, "test_textures filter_minmax: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures filter_minmax: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_FILTER_MINMAX_ONLY")) {
        const bool minmax_ok = test_filter_minmax(ctx, nullptr);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "filter_minmax test leaves no live ICD objects");
        if (!minmax_ok || g_failures) {
            std::fprintf(stderr, "test_textures filter_minmax: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures filter_minmax: PASS\n");
        return 0;
    }

    // G6.6i targeted row: bounded major-axis anisotropy pixel test, with
    // case images written for a RefBackend/RTL byte comparison.
    if (const char* aniso_out = std::getenv("AURORA_VK_ANISO_OUT")) {
        const bool aniso_ok = test_aniso(ctx, aniso_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "aniso test leaves no live ICD objects");
        if (!aniso_ok || g_failures) {
            std::fprintf(stderr, "test_textures aniso: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures aniso: PASS\n");
        return 0;
    }
    if (std::getenv("AURORA_VK_ANISO_ONLY")) {
        const bool aniso_ok = test_aniso(ctx, nullptr);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "aniso test leaves no live ICD objects");
        if (!aniso_ok || g_failures) {
            std::fprintf(stderr, "test_textures aniso: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures aniso: PASS\n");
        return 0;
    }

    // Targeted OpImageQueryLod row (no CTest row; used for RefBackend/RTL
    // differential checks without the unrelated implicit-LOD draw matrix).
    if (std::getenv("AURORA_VK_QUERYLOD_ONLY")) {
        const bool qlod_ok = test_query_lod(ctx);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "queryLod test leaves no live ICD objects");
        if (!qlod_ok || g_failures) {
            std::fprintf(stderr, "test_textures queryLod: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures queryLod: PASS\n");
        return 0;
    }

    // G6.6f targeted row: only the implicit-LOD pixel test, with the case
    // images written for a RefBackend/RTL byte comparison.
    if (const char* lod_out = std::getenv("AURORA_VK_LOD_OUT")) {
        const bool lod_ok = test_lod(ctx, lod_out);
        ctx.destroy();
        if (!lod_ok || g_failures) {
            std::fprintf(stderr, "test_textures lod: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures lod: PASS\n");
        return 0;
    }

    // G6.6g targeted row: integer sampled images (RGBA8_UINT/SINT) on the
    // compute path, without the 64x64 graphics draws.
    if (std::getenv("AURORA_VK_INTEGER_ONLY")) {
        const char* int_out = std::getenv("AURORA_VK_INTEGER_OUT");
        const bool int_ok = test_integer(ctx, int_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "integer test leaves no live ICD objects");
        if (!int_ok || g_failures) {
            std::fprintf(stderr, "test_textures integer: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures integer: PASS\n");
        return 0;
    }

    // G6.6l targeted row: bounded 3D/volume textures (host and RTL).
    if (std::getenv("AURORA_VK_VOLUME_ONLY") ||
        std::getenv("AURORA_VK_VOLUME_OUT")) {
        const char* volume_out = std::getenv("AURORA_VK_VOLUME_OUT");
        const bool volume_ok = test_volume(ctx, volume_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "volume test leaves no live ICD objects");
        if (!volume_ok || g_failures) {
            std::fprintf(stderr, "test_textures volume: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures volume: PASS\n");
        return 0;
    }

    // Bounded core 1D images/views (host and RTL).
    if (std::getenv("AURORA_VK_IMAGE1D_ONLY") ||
        std::getenv("AURORA_VK_IMAGE1D_OUT")) {
        const char* image1d_out = std::getenv("AURORA_VK_IMAGE1D_OUT");
        const bool image1d_ok = test_1d(ctx, image1d_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "1D test leaves no live ICD objects");
        if (!image1d_ok || g_failures) {
            std::fprintf(stderr, "test_textures 1d: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures 1d: PASS\n");
        return 0;
    }

    // G6.6k targeted row: bounded cube / cube-array textures (host and RTL).
    if (std::getenv("AURORA_VK_CUBE_ONLY") ||
        std::getenv("AURORA_VK_CUBE_OUT")) {
        const char* cube_out = std::getenv("AURORA_VK_CUBE_OUT");
        const bool cube_ok = test_cube(ctx, cube_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "cube test leaves no live ICD objects");
        if (!cube_ok || g_failures) {
            std::fprintf(stderr, "test_textures cube: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures cube: PASS\n");
        return 0;
    }

    // G6.6j targeted row: bounded 2D array textures (host and RTL).
    if (std::getenv("AURORA_VK_ARRAY_ONLY") ||
        std::getenv("AURORA_VK_ARRAY_OUT")) {
        const char* array_out = std::getenv("AURORA_VK_ARRAY_OUT");
        const bool array_ok = test_array(ctx, array_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "array test leaves no live ICD objects");
        if (!array_ok || g_failures) {
            std::fprintf(stderr, "test_textures array: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures array: PASS\n");
        return 0;
    }

    // G6.6r.5 targeted row: bounded BC1..BC5 partial copies (host/SimBackend).
    if (std::getenv("AURORA_VK_BCPARTIAL_ONLY") ||
        std::getenv("AURORA_VK_BCPARTIAL_OUT")) {
        const char* bc_out = std::getenv("AURORA_VK_BCPARTIAL_OUT");
        const bool bc_ok = test_bcpartial(ctx, bc_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "BC partial test leaves no live ICD objects");
        if (!bc_ok || g_failures) {
            std::fprintf(stderr, "test_textures bcpartial: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures bcpartial: PASS\n");
        return 0;
    }

    // Batch 14 X1 targeted row: bounded ASTC HDR SFLOAT Vulkan coverage.
    if (std::getenv("AURORA_VK_ASTC_HDR_ONLY") ||
        std::getenv("AURORA_VK_ASTC_HDR_OUT")) {
        const char* hdr_out = std::getenv("AURORA_VK_ASTC_HDR_OUT");
        const bool hdr_ok = test_astc_hdr(ctx, hdr_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "ASTC HDR test leaves no live ICD objects");
        if (!hdr_ok || g_failures) {
            std::fprintf(stderr, "test_textures astc_hdr: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures astc_hdr: PASS\n");
        return 0;
    }

    // G6.6h targeted row: bounded ASTC LDR Vulkan coverage (host and RTL).
    if (std::getenv("AURORA_VK_ASTC_ONLY") ||
        std::getenv("AURORA_VK_ASTC_OUT")) {
        const char* astc_out = std::getenv("AURORA_VK_ASTC_OUT");
        const bool astc_ok = test_astc(ctx, astc_out);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "ASTC test leaves no live ICD objects");
        if (!astc_ok || g_failures) {
            std::fprintf(stderr, "test_textures astc: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures astc: PASS\n");
        return 0;
    }

    // Bounded separate image/sampler targeted row (host and RTL).
    if (std::getenv("AURORA_VK_SEP_SAMPLER_ONLY")) {
        const bool sep_ok = test_separate_sampler(ctx);
        ctx.destroy();
        EXPECT(aurora_icd_live_objects() == 0,
               "separate sampler test leaves no live ICD objects");
        if (!sep_ok || g_failures) {
            std::fprintf(stderr, "test_textures sep_sampler: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        std::printf("test_textures sep_sampler: PASS\n");
        return 0;
    }

    // Format properties must advertise sampled + linear filtering.
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R8G8B8A8_UNORM,
                                        &fp);
    EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
           "RGBA8 linear tiling advertises sampled-image support");
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0,
           "RGBA8 linear tiling advertises linear filtering");

    bool ok = true;
    {
        const bool view2d_ok = test_image_2d_view_of_3d(ctx, nullptr);
        EXPECT(view2d_ok, "VK_EXT_image_2d_view_of_3d contract");
        ok = ok && view2d_ok;
    }
    VkRenderPass rp = VK_NULL_HANDLE;
    ok = ok && create_render_pass(ctx, &rp);
    Image target, tex, uninit_tex;
    ok = ok && create_image_format(ctx, &target, kW, kH,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    ok = ok && create_image_format(ctx, &tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ok = ok && create_image_format(ctx, &uninit_tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VkFramebuffer fb = VK_NULL_HANDLE;
    ok = ok && create_framebuffer(ctx, rp, target, &fb);
    ok = ok && upload_texture(ctx, tex);

    // G6.6d: BC1 and BC3 sampled images (8x8 = 2x2 blocks).
    Image bc1_tex{}, bc3_tex{};
    ok = ok && create_image_format(ctx, &bc1_tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
    ok = ok && create_image_format(ctx, &bc3_tex, kTex, kTex,
                                   VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_FORMAT_BC3_UNORM_BLOCK);
    std::vector<uint8_t> bc1_blocks, bc3_blocks;
    auto bc1_block = [](uint16_t c0, uint16_t c1, uint32_t indices) {
        std::vector<uint8_t> b(8);
        b[0] = c0 & 0xff; b[1] = c0 >> 8;
        b[2] = c1 & 0xff; b[3] = c1 >> 8;
        for (int i = 0; i < 4; ++i) b[4 + i] = (indices >> (8 * i)) & 0xff;
        return b;
    };
    if (ok) {
        bc1_blocks = bc1_block(0xF800, 0x001F, 0xE4E4E4E4u);
        auto add = [&](uint16_t c0, uint16_t c1, uint32_t idx) {
            auto b = bc1_block(c0, c1, idx);
            bc1_blocks.insert(bc1_blocks.end(), b.begin(), b.end());
        };
        add(0x07E0, 0xFFFF, 0xFFFFFFFFu);
        add(0x8410, 0x8410, 0x39393939u);
        add(0x0000, 0xFFFF, 0x1B1B1B1Bu);
        // BC3: alpha endpoints 200/50 in 8-value mode + a four-colour block.
        std::vector<uint8_t> a(8, 0);
        a[0] = 200;
        a[1] = 50;
        uint64_t aidx = 0;
        for (int t = 0; t < 16; ++t)
            aidx |= static_cast<uint64_t>(t & 7) << (3 * t);
        for (int i = 0; i < 6; ++i) a[2 + i] = (aidx >> (8 * i)) & 0xff;
        for (int blk = 0; blk < 4; ++blk) {
            bc3_blocks.insert(bc3_blocks.end(), a.begin(), a.end());
            auto c = bc1_block(blk & 1 ? 0x07E0 : 0xF800,
                               blk & 2 ? 0xFFFF : 0x001F,
                               0xE4E4E4E4u);
            bc3_blocks.insert(bc3_blocks.end(), c.begin(), c.end());
        }
        ok = ok && upload_compressed(ctx, bc1_tex, bc1_blocks, kTex, kTex);
        ok = ok && upload_compressed(ctx, bc3_tex, bc3_blocks, kTex, kTex);
    }
    std::vector<uint8_t> bc1_texels = decode_bc_image(
        bc1_blocks, 4, kTex, kTex);
    std::vector<uint8_t> bc3_texels = decode_bc_image(
        bc3_blocks, 8, kTex, kTex);
    // G6.6e: depth-compare (R8/R16/D16/D32) and bounded anisotropy.
    Image shadow_r8{}, shadow_r16{}, shadow_d16{}, shadow_d32{};
    const VkImageUsageFlags shadow_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ok = ok && create_image_format(ctx, &shadow_r8, kTex, kTex, shadow_usage,
                                   VK_FORMAT_R8_UNORM);
    ok = ok && create_image_format(ctx, &shadow_r16, kTex, kTex, shadow_usage,
                                   VK_FORMAT_R16_UNORM);
    ok = ok && create_image_format(ctx, &shadow_d16, kTex, kTex, shadow_usage,
                                   VK_FORMAT_D16_UNORM);
    ok = ok && create_image_format(ctx, &shadow_d32, kTex, kTex, shadow_usage,
                                   VK_FORMAT_D32_SFLOAT);
    std::vector<uint32_t> raw8(kTex * kTex), raw16(kTex * kTex),
        raw32(kTex * kTex);
    if (ok) {
        auto encode = [&](const std::vector<uint32_t>& raw, uint32_t bpp) {
            std::vector<uint8_t> bytes(raw.size() * bpp);
            for (size_t i = 0; i < raw.size(); ++i)
                for (uint32_t b = 0; b < bpp; ++b)
                    bytes[i * bpp + b] = (raw[i] >> (8 * b)) & 0xff;
            return bytes;
        };
        for (uint32_t y = 0; y < kTex; ++y) {
            for (uint32_t x = 0; x < kTex; ++x) {
                const size_t i = y * kTex + x;
                raw8[i] = 20 + 20 * x + 5 * y;
                raw16[i] = 4000 + 3000 * x + 1000 * y;
                const float d = 0.05f + 0.10f * static_cast<float>(x) +
                                0.05f * static_cast<float>(y);
                std::memcpy(&raw32[i], &d, 4);
            }
        }
        ok = ok && upload_scalar(ctx, shadow_r8, VK_FORMAT_R8_UNORM,
                                 encode(raw8, 1), kTex, kTex);
        ok = ok && upload_scalar(ctx, shadow_r16, VK_FORMAT_R16_UNORM,
                                 encode(raw16, 2), kTex, kTex);
        ok = ok && upload_scalar(ctx, shadow_d16, VK_FORMAT_D16_UNORM,
                                 encode(raw16, 2), kTex, kTex);
        ok = ok && upload_scalar(ctx, shadow_d32, VK_FORMAT_D32_SFLOAT,
                                 encode(raw32, 4), kTex, kTex);
    }

    if (!ok) {
        ctx.destroy();
        return 1;
    }

    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBuffer vb = make_buffer(ctx, sizeof kQuad, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              &vb_mem);
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VkBuffer rb = make_buffer(ctx, kW * kH * 4ull,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb_mem);
    EXPECT(vb != VK_NULL_HANDLE && rb != VK_NULL_HANDLE,
           "vertex/readback buffers created");
    if (vb && vb_mem) {
        void* mapped = nullptr;
        if (vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &mapped) ==
            VK_SUCCESS) {
            std::memcpy(mapped, kQuad, sizeof kQuad);
            vkUnmapMemory(ctx.device, vb_mem);
        }
    }

    Pipeline sample_pipe, wrap_pipe, fetch_pipe, shadow_pipe, shadow_aniso_pipe;
    ok = ok && create_texture_pipeline(ctx, rp, "texture_sample",
                                       &sample_pipe);
    ok = ok && create_texture_pipeline(ctx, rp, "shadow", &shadow_pipe);
    ok = ok && create_texture_pipeline(ctx, rp, "shadow_aniso",
                                       &shadow_aniso_pipe);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_wrap", &wrap_pipe);
    ok = ok && create_texture_pipeline(ctx, rp, "texture_fetch", &fetch_pipe);

    VkSampler nearest_clamp = VK_NULL_HANDLE;
    VkSampler nearest_repeat = VK_NULL_HANDLE;
    VkSampler linear_clamp = VK_NULL_HANDLE;
    VkSampler linear_repeat = VK_NULL_HANDLE;
    VkSampler nearest_mirror = VK_NULL_HANDLE;
    VkSampler linear_mirror = VK_NULL_HANDLE;
    VkSampler nearest_border = VK_NULL_HANDLE;
    VkSampler linear_border = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &nearest_clamp);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_REPEAT,
                              &nearest_repeat);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &linear_clamp);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_REPEAT,
                              &linear_repeat);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                              &nearest_mirror);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                              &linear_mirror);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              &nearest_border,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              &linear_border, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
    VkSampler shadow_op_sampler[8]{};
    for (uint32_t op = 0; op < 8; ++op) {
        char name[32];
        std::snprintf(name, sizeof name, "shadow op %u", op);
        ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                                  VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  &shadow_op_sampler[op],
                                  VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                  true, static_cast<VkCompareOp>(op));
        (void)name;
    }
    VkSampler shadow_linear = VK_NULL_HANDLE, shadow_border = VK_NULL_HANDLE;
    VkSampler aniso2 = VK_NULL_HANDLE, aniso4 = VK_NULL_HANDLE;
    VkSampler aniso2_lin = VK_NULL_HANDLE, aniso4_lin = VK_NULL_HANDLE;
    VkSampler aniso8 = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &shadow_linear,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true,
                              VK_COMPARE_OP_LESS_OR_EQUAL);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              &shadow_border,
                              VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, true,
                              VK_COMPARE_OP_LESS_OR_EQUAL);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &aniso2,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                              VK_COMPARE_OP_NEVER, true, 2.0f);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &aniso4,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                              VK_COMPARE_OP_NEVER, true, 4.0f);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &aniso2_lin,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                              VK_COMPARE_OP_NEVER, true, 2.0f);
    ok = ok && create_sampler(ctx, VK_FILTER_NEAREST,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &aniso4_lin,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                              VK_COMPARE_OP_NEVER, true, 4.0f);
    ok = ok && create_sampler(ctx, VK_FILTER_LINEAR,
                              VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              &aniso8,
                              VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, false,
                              VK_COMPARE_OP_NEVER, true, 8.0f);
    if (ok) {
        std::vector<uint8_t> got, want;
        uint32_t mismatches = 0;

        // 1. Nearest + clamp.
        if (case_on("nearest")) {
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, tex,
                               nearest_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(0, false, false);
            ok = compare_images(got, want, 0, "nearest/clamp", &mismatches) && ok;
            EXPECT(mismatches == 0, "nearest/clamp matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   nearest sample (8x8, CLAMP_TO_EDGE): %u/%u "
                            "pixels match\n", kW * kH, kW * kH);
            // Component mapping: BGR + alpha ONE view over the same image.
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = tex.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_R8G8B8A8_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vi.components.r = VK_COMPONENT_SWIZZLE_B;
            vi.components.g = VK_COMPONENT_SWIZZLE_G;
            vi.components.b = VK_COMPONENT_SWIZZLE_R;
            vi.components.a = VK_COMPONENT_SWIZZLE_ONE;
            VkImageView swz_view = VK_NULL_HANDLE;
            if (vkCreateImageView(ctx.device, &vi, nullptr, &swz_view) ==
                VK_SUCCESS) {
                Image swz_tex = tex;
                swz_tex.view = swz_view;
                std::vector<uint8_t> got_swz;
                const bool drew = draw_textured(ctx, &sample_pipe, rp, fb,
                                                target, swz_tex, nearest_clamp,
                                                vb, rb, rb_mem, &got_swz);
                const std::vector<uint8_t> base = cpu_reference(0, false, false);
                std::vector<uint8_t> want_swz = base;
                for (size_t i = 0; i + 3 < want_swz.size(); i += 4) {
                    const uint8_t r0 = base[i + 0];
                    const uint8_t b0 = base[i + 2];
                    want_swz[i + 0] = b0;
                    want_swz[i + 2] = r0;
                    want_swz[i + 3] = 255;
                }
                uint32_t swz_mm = 0;
                const bool swz_ok =
                    drew && compare_images(got_swz, want_swz, 0,
                                           "nearest/swizzle", &swz_mm) &&
                    swz_mm == 0;
                EXPECT(swz_ok,
                       "view component swizzle BGR+ONE matches the reference");
                if (swz_ok)
                    std::printf("ok   view component swizzle BGR+ONE: "
                                "%u/%u pixels match\n", kW * kH, kW * kH);
                ok = ok && swz_ok;
                vkDestroyImageView(ctx.device, swz_view, nullptr);
            } else {
                EXPECT(false, "component-swizzled view creation");
                ok = false;
            }
        }

        // 2. Linear + clamp.
        if (case_on("linear")) {
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, tex,
                               linear_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(0, true, false);
            ok = compare_images(got, want, 1, "linear/clamp", &mismatches) && ok;
            EXPECT(mismatches == 0, "linear/clamp matches the CPU reference");
            {
                const std::vector<uint8_t> nearest_ref = cpu_reference(
                    0, false, false);
                EXPECT(image_difference(want, nearest_ref) > 1000,
                       "linear filtering differs from nearest over the image");
            }
            if (mismatches == 0)
                std::printf("ok   linear sample (8x8, CLAMP_TO_EDGE): %u/%u "
                            "pixels match\n", kW * kH, kW * kH);
        }

        // 3/4. Out-of-range UV with REPEAT and CLAMP_TO_EDGE.
        if (case_on("repeat")) {
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               nearest_repeat, vb, rb, rb_mem, &got) &&
                 ok;
            std::vector<uint8_t> repeat_img = got;
            want = cpu_reference(1, false, true);
            ok = compare_images(got, want, 0, "nearest/repeat", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0, "nearest/repeat matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   REPEAT address mode (uv*3-1): %u/%u pixels "
                            "match\n", kW * kH, kW * kH);

            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               nearest_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, false, false);
            ok = compare_images(got, want, 0, "nearest/clamp-wrap",
                                &mismatches) && ok;
            EXPECT(mismatches == 0,
                   "nearest/clamp with out-of-range UV matches the reference");
            EXPECT(image_difference(repeat_img, got) > 1000,
                   "REPEAT and CLAMP_TO_EDGE produce different images");
            if (mismatches == 0)
                std::printf("ok   CLAMP_TO_EDGE address mode (uv*3-1): %u/%u "
                            "pixels match\n", kW * kH, kW * kH);
        }

        // 5. Linear filtering with REPEAT (the wrapped bilinear path).
        if (case_on("linear_repeat")) {
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               linear_repeat, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, true, true);
            ok = compare_images(got, want, 1, "linear/repeat", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0,
                   "linear/repeat matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   linear REPEAT (uv*3-1): %u/%u pixels match\n",
                            kW * kH, kW * kH);
        }

        // 6. Texel fetch (OpImageFetch -> TLD), no filtering.
        if (case_on("fetch")) {
            ok = draw_textured(ctx, &fetch_pipe, rp, fb, target, tex,
                               nearest_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(2, false, false);
            ok = compare_images(got, want, 0, "texelFetch", &mismatches) && ok;
            EXPECT(mismatches == 0, "texelFetch matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   texelFetch (OpImageFetch -> TLD): %u/%u "
                            "pixels match\n", kW * kH, kW * kH);
        }

        // 6c. G6.6d address modes: MIRRORED_REPEAT and CLAMP_TO_BORDER on the
        // wrap shader (uv*3-1), so out-of-range coordinates exercise both.
        if (case_on("mirror")) {
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               nearest_mirror, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, false, 2);
            ok = compare_images(got, want, 0, "nearest/mirror", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0,
                   "MIRRORED_REPEAT nearest matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   MIRRORED_REPEAT nearest: %u/%u pixels match\n",
                            kW * kH, kW * kH);
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               linear_mirror, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, true, 2);
            ok = compare_images(got, want, 1, "linear/mirror", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0,
                   "MIRRORED_REPEAT linear matches the CPU reference");
            if (mismatches == 0)
                std::printf("ok   MIRRORED_REPEAT linear: %u/%u pixels match\n",
                            kW * kH, kW * kH);
        }

        if (case_on("border")) {
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               nearest_border, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, false, 3, 0);
            ok = compare_images(got, want, 0, "nearest/border", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0,
                   "CLAMP_TO_BORDER (transparent) matches the reference");
            if (mismatches == 0)
                std::printf("ok   CLAMP_TO_BORDER transparent: %u/%u pixels "
                            "match\n", kW * kH, kW * kH);
            ok = draw_textured(ctx, &wrap_pipe, rp, fb, target, tex,
                               linear_border, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_reference(1, true, 3, 1);
            ok = compare_images(got, want, 0, "linear/border", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0,
                   "CLAMP_TO_BORDER (opaque black) matches the reference");
            if (mismatches == 0)
                std::printf("ok   CLAMP_TO_BORDER opaque black: %u/%u pixels "
                            "match\n", kW * kH, kW * kH);
        }

        // 6d. G6.6d block-compressed sampling: BC1 and BC3 decode to RGBA8
        // before the same nearest/bilinear filter path.
        if (case_on("bc")) {
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, bc1_tex,
                               nearest_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_bc_reference(bc1_texels, false, 0);
            ok = compare_images(got, want, 0, "bc1/nearest", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0, "BC1 nearest matches the CPU decode");
            if (mismatches == 0)
                std::printf("ok   BC1 nearest decode: %u/%u pixels match\n",
                            kW * kH, kW * kH);
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, bc1_tex,
                               linear_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_bc_reference(bc1_texels, true, 0);
            ok = compare_images(got, want, 1, "bc1/linear", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0, "BC1 bilinear matches the CPU decode");
            if (mismatches == 0)
                std::printf("ok   BC1 bilinear decode: %u/%u pixels match\n",
                            kW * kH, kW * kH);
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, bc3_tex,
                               nearest_clamp, vb, rb, rb_mem, &got) &&
                 ok;
            want = cpu_bc_reference(bc3_texels, false, 0);
            ok = compare_images(got, want, 0, "bc3/nearest", &mismatches) &&
                 ok;
            EXPECT(mismatches == 0, "BC3 nearest matches the CPU decode");
            if (mismatches == 0)
                std::printf("ok   BC3 nearest decode: %u/%u pixels match\n",
                            kW * kH, kW * kH);
        }

        // 6b. Mip selection, LOD bias and sRGB decode (G6.6c).  Every mip
        // level is a solid colour, so the rendered attachment identifies the
        // selected level exactly; the sRGB case additionally proves the linear
        // decode (an encoded-looking result would not match).
        if (case_on("mips")) {
            const std::array<std::array<uint8_t, 4>, 4> colors = {{
                {200, 10, 10, 255}, {100, 150, 200, 255},
                {30, 60, 90, 255}, {250, 240, 230, 255}}};
            auto run_mip = [&](VkFormat fmt, float bias, uint32_t level,
                               bool srgb, const char* what) {
                Image mip_tex{}, mip_target{};
                VkFramebuffer mip_fb = VK_NULL_HANDLE;
                VkSampler mip_s = VK_NULL_HANDLE;
                bool good = create_image_format(
                    ctx, &mip_tex, kTex, kTex,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT, fmt, 4);
                good = good && create_image_format(
                    ctx, &mip_target, kW, kH,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
                good = good && create_framebuffer(ctx, rp, mip_target,
                                                  &mip_fb);
                good = good && upload_mip_colors(
                    ctx, mip_tex,
                    std::vector<std::array<uint8_t, 4>>(colors.begin(),
                                                       colors.end()));
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = si.minFilter = VK_FILTER_NEAREST;
                si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                si.addressModeU = si.addressModeV = si.addressModeW =
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                si.minLod = 0.0f;
                si.maxLod = 3.0f;
                si.mipLodBias = bias;
                good = good &&
                       vkCreateSampler(ctx.device, &si, nullptr, &mip_s) ==
                           VK_SUCCESS;
                std::vector<uint8_t> got;
                VkResult mip_submit = VK_SUCCESS;
                good = good && draw_textured(ctx, &sample_pipe, rp, mip_fb,
                                             mip_target, mip_tex, mip_s, vb,
                                             rb, rb_mem, &got, &mip_submit);
                good = good && mip_submit == VK_SUCCESS;
                uint8_t want[4] = {0, 0, 0, 255};
                for (int c = 0; c < 3; ++c) {
                    float lin = srgb
                        ? aurora::tex::srgb8_to_linear(colors[level][c])
                        : static_cast<float>(colors[level][c]) / 255.0f;
                    lin = std::min(1.0f, std::max(0.0f, lin));
                    want[c] = static_cast<uint8_t>(std::lround(lin * 255.0f));
                }
                uint32_t mismatches = 0;
                for (size_t i = 0; good && i < got.size(); i += 4)
                    if (got[i] != want[0] || got[i + 1] != want[1] ||
                        got[i + 2] != want[2] || got[i + 3] != want[3])
                        ++mismatches;
                EXPECT(good && mismatches == 0, what);
                if (good && mismatches == 0)
                    std::printf("ok   %s: %u/%u pixels -> %u,%u,%u\n", what,
                                kW * kH, kW * kH, want[0], want[1], want[2]);
                if (mip_s) vkDestroySampler(ctx.device, mip_s, nullptr);
                if (mip_fb) vkDestroyFramebuffer(ctx.device, mip_fb, nullptr);
                destroy_image(ctx, &mip_tex);
                destroy_image(ctx, &mip_target);
            };
            // The 8x8 texture sampled over the 64x64 quad has implicit
            // lambda = -3, so bias 4/5 selects mip 1/2 after the bounded
            // signed-log2 + bias + minLod clamp contract.
            run_mip(VK_FORMAT_R8G8B8A8_UNORM, 4.0f, 1, false,
                    "mips: LOD bias 4 selects mip 1");
            run_mip(VK_FORMAT_R8G8B8A8_SRGB, 5.0f, 2, true,
                    "sRGB mip decode: bias 5 selects mip 2");

            // G6.8: sRGB is a valid ROP v2 render target (the ROP encodes on
            // write); invalid mip counts still fail loudly.
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.extent = {kTex, kTex, 1};
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            ii.format = VK_FORMAT_R8G8B8A8_SRGB;
            ii.mipLevels = 1;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            const VkResult srgb_rt =
                vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(srgb_rt == VK_SUCCESS,
                   "sRGB render target accepted by the ROP v2 path");
            if (srgb_rt == VK_SUCCESS) vkDestroyImage(ctx.device, img, nullptr);
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.mipLevels = 14;
            img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "mip count above the 8x8 ladder rejected");
        }

        // 7. Sampler validation.
        {
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            VkSampler s = VK_NULL_HANDLE;
            si.anisotropyEnable = VK_TRUE;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "anisotropic sampling rejected");
            si.anisotropyEnable = VK_FALSE;
            si.addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) == VK_SUCCESS,
                   "MIRRORED_REPEAT address mode accepted");
            if (s) vkDestroySampler(ctx.device, s, nullptr);
            s = VK_NULL_HANDLE;
            si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) == VK_SUCCESS,
                   "CLAMP_TO_BORDER opaque white accepted");
            if (s) vkDestroySampler(ctx.device, s, nullptr);
            s = VK_NULL_HANDLE;
            si.borderColor = static_cast<VkBorderColor>(99);
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "unsupported CLAMP_TO_BORDER colour rejected");
            si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.magFilter = VK_FILTER_NEAREST;
            si.minFilter = VK_FILTER_LINEAR;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) ==
                       VK_SUCCESS,
                   "independent mag/min filters accepted");
            if (s) vkDestroySampler(ctx.device, s, nullptr);
            s = VK_NULL_HANDLE;
            si.magFilter = si.minFilter = VK_FILTER_LINEAR;
            si.minLod = 0.25f;
            si.maxLod = 2.75f;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &s) ==
                       VK_SUCCESS,
                   "fractional minLod/maxLod clamp accepted");
            if (s) vkDestroySampler(ctx.device, s, nullptr);
            // Focused view component-mapping / VK_EXT_image_view_min_lod
            // validation on the live sampled texture.
            {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = tex.image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vi.components.r = VK_COMPONENT_SWIZZLE_B;
                vi.components.g = VK_COMPONENT_SWIZZLE_G;
                vi.components.b = VK_COMPONENT_SWIZZLE_R;
                vi.components.a = VK_COMPONENT_SWIZZLE_ONE;
                VkImageView v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) ==
                           VK_SUCCESS,
                       "component-swizzled image view accepted");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                vi.components.r = static_cast<VkComponentSwizzle>(99);
                v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) !=
                           VK_SUCCESS,
                       "invalid component swizzle enum rejected");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                vi.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
                VkImageViewMinLodCreateInfoEXT ml{};
                ml.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
                ml.minLod = 0.0f;
                vi.pNext = &ml;
                v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) ==
                           VK_SUCCESS,
                       "zero VkImageViewMinLodCreateInfoEXT accepted");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                ml.minLod = 1.0f;
                v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           v == VK_NULL_HANDLE,
                       "view minLod above single-mip view range rejected "
                       "(VUID 06456)");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                VkImageViewMinLodCreateInfoEXT ml_dup = ml;
                ml.minLod = 0.0f;
                ml.pNext = &ml_dup;
                v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) ==
                               VK_ERROR_INITIALIZATION_FAILED &&
                           v == VK_NULL_HANDLE,
                       "duplicate VkImageViewMinLodCreateInfoEXT rejected");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                ml.pNext = nullptr;
                vi.pNext = nullptr;
                vi.components.r = vi.components.g = vi.components.b =
                    vi.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                       VK_REMAINING_MIP_LEVELS, 0,
                                       VK_REMAINING_ARRAY_LAYERS};
                v = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) ==
                           VK_SUCCESS,
                       "VK_REMAINING_* view subresource range accepted");
                if (v) vkDestroyImageView(ctx.device, v, nullptr);
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            // Positive/negative VK_EXT_image_view_min_lod values on a
            // multi-mip image: finite/non-negative and last-mip range.
            {
                Image ml_tex{};
                const bool ml_img_ok = create_image_format(
                    ctx, &ml_tex, kTex, kTex,
                    VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_FORMAT_R8G8B8A8_UNORM, 4);
                EXPECT(ml_img_ok, "minLod validation mip image created");
                if (ml_img_ok) {
                    auto try_ml = [&](float value, uint32_t base,
                                      uint32_t levels,
                                      VkResult want) {
                        VkImageViewMinLodCreateInfoEXT ml{};
                        ml.sType =
                            VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
                        ml.minLod = value;
                        VkImageViewCreateInfo vi{};
                        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                        vi.pNext = &ml;
                        vi.image = ml_tex.image;
                        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,
                                               base, levels, 0, 1};
                        VkImageView v = VK_NULL_HANDLE;
                        const VkResult r =
                            vkCreateImageView(ctx.device, &vi, nullptr, &v);
                        EXPECT(r == want,
                               "image view minLod case matches expected "
                               "result");
                        if (v) vkDestroyImageView(ctx.device, v, nullptr);
                    };
                    try_ml(2.5f, 0, 4, VK_SUCCESS);
                    try_ml(3.0f, 0, 4, VK_SUCCESS);
                    try_ml(3.0001f, 0, 4, VK_ERROR_FEATURE_NOT_PRESENT);
                    try_ml(1.5f, 1, 2, VK_SUCCESS);
                    try_ml(2.0f, 1, 2, VK_SUCCESS);
                    try_ml(2.5f, 1, 2, VK_ERROR_FEATURE_NOT_PRESENT);
                    try_ml(-0.5f, 0, 4, VK_ERROR_FEATURE_NOT_PRESENT);
                    try_ml(std::numeric_limits<float>::quiet_NaN(), 0, 4,
                           VK_ERROR_FEATURE_NOT_PRESENT);
                    try_ml(std::numeric_limits<float>::infinity(), 0, 4,
                           VK_ERROR_FEATURE_NOT_PRESENT);
                }
                destroy_image(ctx, &ml_tex);
            }
        }

        // 7b. G6.6d format validation: BC1 advertises sampled + linear
        // filtering, but reject the attachment/storage and integer sampled
        // paths loudly.
        {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(
                ctx.phys, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, &fp);
            EXPECT((fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                       (fp.linearTilingFeatures &
                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) !=
                           0,
                   "BC1 advertises sampled + linear filtering");
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.extent = {kTex, kTex, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ii.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            VkImage img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "BC1 as a colour attachment rejected");
            // G6.6g: RGBA8 UINT/SINT are accepted as sampled/transfer
            // formats (nearest-only, no linear filtering); R8/RG8 integer
            // formats stay rejected loudly.
            VkFormatProperties fpu{};
            vkGetPhysicalDeviceFormatProperties(
                ctx.phys, VK_FORMAT_R8G8B8A8_UINT, &fpu);
            EXPECT((fpu.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
                       (fpu.linearTilingFeatures &
                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ==
                           0,
                   "RGBA8_UINT advertises sampled without linear filtering");
            ii.format = VK_FORMAT_R8G8B8A8_UINT;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_SUCCESS,
                   "RGBA8_UINT sampled format accepted");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            img = VK_NULL_HANDLE;
            ii.format = VK_FORMAT_R8G8B8A8_SINT;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_SUCCESS,
                   "RGBA8_SINT sampled format accepted");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
            img = VK_NULL_HANDLE;
            ii.format = VK_FORMAT_R8_UINT;
            EXPECT(vkCreateImage(ctx.device, &ii, nullptr, &img) ==
                       VK_SUCCESS,
                   "mandatory R8_UINT sampled format accepted");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }

        // 10. G6.6e depth compare and bounded anisotropy.  The RTL CTest
        // (texture_sampling_sim) keeps its existing pixel rows: the new
        // features are proven on the RTL by tests/tmu and run_tex_sim.py and
        // on the host here.
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        const bool rtl_sim = backend && std::string(backend) == "sim";
        if (!rtl_sim) {
            auto run_shadow = [&](const char* name, const Image& img,
                                  VkSampler smp,
                                  const std::vector<uint32_t>& raw,
                                  bool is_f32, uint32_t maxv, bool linear,
                                  uint32_t op, int wrap_mode,
                                  int border_mode) {
                std::vector<uint8_t> got_s;
                VkResult submit = VK_SUCCESS;
                bool g = draw_textured(ctx, &shadow_pipe, rp, fb, target, img,
                                       smp, vb, rb, rb_mem, &got_s, &submit);
                const std::vector<uint8_t> want_s = cpu_shadow_reference(
                    raw, is_f32, maxv, is_f32 ? 4 : 2, linear, op, wrap_mode,
                    border_mode);
                uint32_t mm = 0;
                g = g && submit == VK_SUCCESS &&
                    compare_images(got_s, want_s, 0, name, &mm) && mm == 0;
                EXPECT(g, name);
                if (g)
                    std::printf("ok   %s: %u/%u pixels exact\n", name,
                                kW * kH, kW * kH);
                ok = ok && g;
            };
            for (uint32_t op = 0; op < 8; op++) {
                char name[96];
                std::snprintf(name, sizeof name,
                              "shadow D16 compare op %u (nearest)", op);
                run_shadow(name, shadow_d16, shadow_op_sampler[op], raw16, false,
                           65535, false, op, 0, 0);
            }
            run_shadow("shadow D16 LEQUAL linear", shadow_d16, shadow_linear,
                       raw16, false, 65535, true, 3, 0, 0);
            run_shadow("shadow D32 LEQUAL linear", shadow_d32, shadow_linear,
                       raw32, true, 0, true, 3, 0, 0);
            run_shadow("shadow R16 LESS nearest", shadow_r16, shadow_op_sampler[1],
                       raw16, false, 65535, false, 1, 0, 0);
            run_shadow("shadow R8 GREATER nearest", shadow_r8, shadow_op_sampler[4],
                       raw8, false, 255, false, 4, 0, 0);
            run_shadow("shadow D16 border white LEQUAL", shadow_d16,
                       shadow_border, raw16, false, 65535, false, 3, 3, 2);
            run_shadow("shadow D16 border transparent LEQUAL", shadow_d16,
                       shadow_border, raw16, false, 65535, false, 3, 3, 0);

            // G6.6p: shadow-compare anisotropy (U/V derivative ratio 4 from
            // shadow_aniso.frag).  Each ellipse tap is a compare/PCF lookup
            // and taps are combined with the shared exact Q16.16 contract.
            auto run_shadow_aniso = [&](const char* name, VkFilter filter,
                                        float max_aniso) {
                VkSampler smp = VK_NULL_HANDLE;
                bool g = create_sampler(
                    ctx, filter, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &smp,
                    VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true,
                    VK_COMPARE_OP_LESS_OR_EQUAL, true, max_aniso);
                std::vector<uint8_t> got;
                VkResult submit = VK_SUCCESS;
                if (g)
                    g = draw_textured(ctx, &shadow_aniso_pipe, rp, fb, target,
                                      shadow_d16, smp, vb, rb, rb_mem, &got,
                                      &submit, kW);
                const float ddx_u = 1.0f / static_cast<float>(kW);
                const float ddy_v = 0.25f / static_cast<float>(kW);
                auto fbits = [](float f) -> uint32_t {
                    uint32_t b = 0;
                    std::memcpy(&b, &f, 4);
                    return b;
                };
                const int32_t da = aurora::abi::texture_scaled_deriv_signed(
                    fbits(ddx_u), kTex);
                const int32_t dd = aurora::abi::texture_scaled_deriv_signed(
                    fbits(ddy_v), kTex);
                const uint32_t aniso =
                    max_aniso >= 8.0f ? 8u
                                      : (max_aniso >= 4.0f ? 4u
                                                          : (max_aniso >= 2.0f
                                                                 ? 2u
                                                                 : 1u));
                const auto ep = aurora::abi::texture_aniso_ellipse(
                    da, 0, 0, dd, aniso);
                const bool linear = filter == VK_FILTER_LINEAR;
                uint32_t ref_bits = 0;
                {
                    const float half = 0.5f;
                    std::memcpy(&ref_bits, &half, 4);
                }
                auto at = [&](int64_t x, int64_t y) -> uint32_t {
                    if (x < 0) x = 0;
                    if (y < 0) y = 0;
                    if (x >= static_cast<int64_t>(kTex)) x = kTex - 1;
                    if (y >= static_cast<int64_t>(kTex)) y = kTex - 1;
                    return raw16[static_cast<size_t>(y) * kTex +
                                 static_cast<size_t>(x)];
                };
                std::vector<uint8_t> want(kW * kH * 4, 0);
                for (uint32_t py = 0; py < kH; ++py) {
                    for (uint32_t px = 0; px < kW; ++px) {
                        const UV uv = interp_uv(px, py);
                        const uint32_t qu = q16c(uv.u);
                        const uint32_t qv = q16c(uv.v * 0.25f);
                        uint32_t sum = 0;
                        for (uint32_t s = 0; s < ep.taps; ++s) {
                            int32_t du = 0, dv = 0;
                            const int32_t off =
                                aurora::abi::texture_aniso_ellipse_offset(
                                    ep.taps, s);
                            aurora::abi::texture_aniso_rotate(
                                ep.cos_q16, ep.sin_q16, off, &du, &dv);
                            const int64_t sx =
                                static_cast<int64_t>(qu) * kTex + du;
                            const int64_t sy =
                                static_cast<int64_t>(qv) * kTex + dv;
                            uint32_t pass = 0;
                            if (!linear) {
                                pass = shadow_cmp_u32(
                                    3, ref_bits,
                                    at(sx >> 16, sy >> 16), 65535);
                            } else {
                                const int64_t fxs = sx - 32768;
                                const int64_t fys = sy - 32768;
                                const int64_t x0 = fxs >> 16;
                                const int64_t y0 = fys >> 16;
                                const uint32_t tx =
                                    static_cast<uint32_t>(fxs) & 0xffffu;
                                const uint32_t ty =
                                    static_cast<uint32_t>(fys) & 0xffffu;
                                const uint32_t c00 = shadow_cmp_u32(
                                    3, ref_bits, at(x0, y0), 65535);
                                const uint32_t c10 = shadow_cmp_u32(
                                    3, ref_bits, at(x0 + 1, y0), 65535);
                                const uint32_t c01 = shadow_cmp_u32(
                                    3, ref_bits, at(x0, y0 + 1), 65535);
                                const uint32_t c11 = shadow_cmp_u32(
                                    3, ref_bits, at(x0 + 1, y0 + 1), 65535);
                                const uint64_t h0 =
                                    static_cast<uint64_t>(c00) * (65536 - tx) +
                                    static_cast<uint64_t>(c10) * tx;
                                const uint64_t h1 =
                                    static_cast<uint64_t>(c01) * (65536 - tx) +
                                    static_cast<uint64_t>(c11) * tx;
                                const uint64_t val = h0 * (65536 - ty) +
                                                     h1 * ty;
                                pass = static_cast<uint32_t>(
                                    (val + (1ull << 31)) >> 32);
                            }
                            sum += pass;
                        }
                        const uint8_t v = static_cast<uint8_t>(
                            (sum + ep.taps / 2) / ep.taps);
                        const size_t off =
                            (static_cast<size_t>(py) * kW + px) * 4;
                        for (uint32_t c = 0; c < 4; ++c) want[off + c] = v;
                    }
                }
                uint32_t mm = 0;
                if (g)
                    g = compare_images(got, want, 0, name, &mm) && mm == 0;
                EXPECT(g, name);
                if (g)
                    std::printf("ok   %s: %u/%u pixels exact\n", name,
                                kW * kH, kW * kH);
                ok = ok && g;
                if (smp) vkDestroySampler(ctx.device, smp, nullptr);
            };
            run_shadow_aniso("shadow D16 compare aniso 4x linear",
                             VK_FILTER_LINEAR, 4.0f);
            run_shadow_aniso("shadow D16 compare aniso 2x nearest",
                             VK_FILTER_NEAREST, 2.0f);

            auto run_aniso = [&](const char* name, VkSampler smp,
                                 uint32_t aniso, bool linear) {
                std::vector<uint8_t> got_a;
                VkResult submit = VK_SUCCESS;
                bool g = draw_textured(ctx, &sample_pipe, rp, fb, target, tex,
                                       smp, vb, rb, rb_mem, &got_a, &submit);
                const std::vector<uint8_t> want_a =
                    cpu_aniso_reference(aniso, linear);
                uint32_t mm = 0;
                g = g && submit == VK_SUCCESS &&
                    compare_images(got_a, want_a, 0, name, &mm) && mm == 0;
                EXPECT(g, name);
                if (g)
                    std::printf("ok   %s: %u/%u pixels exact\n", name,
                                kW * kH, kW * kH);
                ok = ok && g;
            };
            run_aniso("aniso 2x nearest", aniso2, 2, false);
            run_aniso("aniso 4x nearest", aniso4_lin, 4, false);
            run_aniso("aniso 2x linear", aniso2_lin, 2, true);
            run_aniso("aniso 4x linear", aniso4, 4, true);
            run_aniso("aniso 8x linear", aniso8, 8, true);

            // Limits and loud rejection of unsupported combinations.
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx.phys, &props);
            EXPECT(props.limits.maxSamplerAnisotropy == 8.0f,
                   "maxSamplerAnisotropy reports 8x");
            EXPECT(props.limits.maxSamplerLodBias == 8.0f,
                   "maxSamplerLodBias reports 8");
            VkSamplerCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            si.magFilter = si.minFilter = VK_FILTER_LINEAR;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            VkSampler bad = VK_NULL_HANDLE;
            si.anisotropyEnable = VK_TRUE;
            si.maxAnisotropy = 9.0f;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "maxAnisotropy above 8 rejected loudly");
            si.maxAnisotropy = 2.0f;
            si.compareEnable = VK_TRUE;
            si.compareOp = VK_COMPARE_OP_LESS;
            VkSampler both = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &both) ==
                       VK_SUCCESS,
                   "compare + anisotropy accepted loudly");
            if (both) vkDestroySampler(ctx.device, both, nullptr);
            VkSampler ok_cmp = VK_NULL_HANDLE;
            si.anisotropyEnable = VK_FALSE;
            EXPECT(vkCreateSampler(ctx.device, &si, nullptr, &ok_cmp) ==
                       VK_SUCCESS,
                   "compare-only sampler accepted");
            if (ok_cmp) vkDestroySampler(ctx.device, ok_cmp, nullptr);
        }
        // Bounded packed UFLOAT generic descriptor IDs 164/165: nearest
        // 2D TEX/TLD exact bit patterns plus host linear / RTL negative gate.
        {
            const bool packed_ok = test_packed_ufloat(ctx, nullptr);
            EXPECT(packed_ok, "packed UFLOAT generic descriptor coverage");
            ok = ok && packed_ok;
        }
        // VK_EXT_rgba10x6_formats packed 10-bit RGBA generic ID 166:
        // nearest/linear exact decode and bounded RTL/MSAA coverage.
        {
            const bool rgba10x6_ok = test_rgba10x6(ctx, nullptr);
            EXPECT(rgba10x6_ok, "VK_EXT_rgba10x6_formats generic coverage");
            ok = ok && rgba10x6_ok;
        }

        // G6.6g: integer sampled-image compute cases on the host backend.
        // Run before the negative submit cases below (a failed submit marks
        // the synchronous device lost).  The RTL row is covered by the
        // dedicated texture_integer_rtl CTest row so texture_sampling_sim
        // keeps its bounded graphics matrix.
        const char* int_backend = std::getenv("AURORA_VK_BACKEND");
        const bool int_rtl_sim =
            int_backend && std::string(int_backend) == "sim";
        if (!int_rtl_sim) {
            const bool int_ok = test_integer(ctx, nullptr);
            ok = ok && int_ok;
        }

        // Bounded separate image + sampler objects (positive draws and
        // loud layout/view negatives; negative submits stay after positives).
        // The tracked RTL texture_sampling_sim row keeps its historical
        // duration; RTL coverage runs through AURORA_VK_SEP_SAMPLER_ONLY.
        {
            const char* be = std::getenv("AURORA_VK_BACKEND");
            const bool sim_backend = be && std::string(be) == "sim";
            if (!sim_backend) {
                const bool sep_ok = test_separate_sampler(ctx);
                EXPECT(sep_ok, "separate image/sampler objects");
                ok = ok && sep_ok;
            }
        }

        // 8. An image that was never transitioned to SHADER_READ_ONLY must
        // fail at draw time instead of sampling stale memory.
        {
            VkResult submit = VK_SUCCESS;
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, uninit_tex,
                               nearest_clamp, vb, rb, rb_mem, &got, &submit) &&
                 ok;
            EXPECT(submit != VK_SUCCESS,
                   "sampling an un-transitioned texture fails loudly");
            if (submit != VK_SUCCESS)
                std::printf("ok   sampling a texture in UNDEFINED layout "
                            "rejected (VkResult %d)\n",
                            static_cast<int>(submit));
        }

        // 9. A combined-image-sampler write with no sampler must leave the
        // binding invalid, so the draw fails.
        {
            VkResult submit = VK_SUCCESS;
            ok = draw_textured(ctx, &sample_pipe, rp, fb, target, tex,
                               VK_NULL_HANDLE, vb, rb, rb_mem, &got,
                               &submit) &&
                 ok;
            EXPECT(submit != VK_SUCCESS,
                   "a combined image sampler without a sampler fails loudly");
            if (submit != VK_SUCCESS)
                std::printf("ok   missing sampler rejected (VkResult %d)\n",
                            static_cast<int>(submit));
        }
    }

    if (nearest_clamp) vkDestroySampler(ctx.device, nearest_clamp, nullptr);
    if (nearest_repeat) vkDestroySampler(ctx.device, nearest_repeat, nullptr);
    if (linear_clamp) vkDestroySampler(ctx.device, linear_clamp, nullptr);
    if (linear_repeat) vkDestroySampler(ctx.device, linear_repeat, nullptr);
    if (nearest_mirror) vkDestroySampler(ctx.device, nearest_mirror, nullptr);
    if (linear_mirror) vkDestroySampler(ctx.device, linear_mirror, nullptr);
    if (nearest_border) vkDestroySampler(ctx.device, nearest_border, nullptr);
    if (linear_border) vkDestroySampler(ctx.device, linear_border, nullptr);
    for (VkSampler s : shadow_op_sampler)
        if (s) vkDestroySampler(ctx.device, s, nullptr);
    if (shadow_linear)
        vkDestroySampler(ctx.device, shadow_linear, nullptr);
    if (shadow_border)
        vkDestroySampler(ctx.device, shadow_border, nullptr);
    if (aniso2) vkDestroySampler(ctx.device, aniso2, nullptr);
    if (aniso4) vkDestroySampler(ctx.device, aniso4, nullptr);
    if (aniso2_lin) vkDestroySampler(ctx.device, aniso2_lin, nullptr);
    if (aniso4_lin) vkDestroySampler(ctx.device, aniso4_lin, nullptr);
    if (aniso8) vkDestroySampler(ctx.device, aniso8, nullptr);
    destroy_pipeline(ctx, &shadow_pipe);
    destroy_pipeline(ctx, &shadow_aniso_pipe);
    destroy_pipeline(ctx, &sample_pipe);
    destroy_pipeline(ctx, &wrap_pipe);
    destroy_pipeline(ctx, &fetch_pipe);
    destroy_buffer(ctx, vb, vb_mem);
    destroy_buffer(ctx, rb, rb_mem);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_image(ctx, &uninit_tex);
    destroy_image(ctx, &bc1_tex);
    destroy_image(ctx, &bc3_tex);
    destroy_image(ctx, &shadow_r8);
    destroy_image(ctx, &shadow_r16);
    destroy_image(ctx, &shadow_d16);
    destroy_image(ctx, &shadow_d32);
    destroy_image(ctx, &tex);
    destroy_image(ctx, &target);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);

    ctx.destroy();

    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_textures: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_textures: PASS\n");
    return 0;
}
