// Additive TEX descriptor format IDs for the bounded generic-format slice.
//
// Legacy TEX descriptor format IDs 0..127 (RGBA8/BC/ASTC/depth/R8..D32/
// YCbCr 96..119/depth-stencil input 120..127) keep their exact meanings and
// encodings.  This header defines additive IDs 128..153 for the Vulkan 1.1
// mandatory colour formats shared by:
//   * generic-format multisampled TLD sample fetches (sampler2DMS /
//     OpImageFetch with sample index) beyond the legacy RGBA8 subset, and
//   * uncompressed block-texel image views of compressed images (R16G16B16A16*
//     / R32G32* / R32G32B32A32* view formats).
//
// The ID encodes the fixed texel layout and numeric class so the RTL TMU and
// the Python AISA emulator decode without carrying a 27-entry VkFormat switch:
//
//   ID  VkFormat                        bytes/kind
//   128 R5G6B5_UNORM_PACK16              2  UNORM 5/6/5
//   129 A1R5G5B5_UNORM_PACK16            2  UNORM 5/5/5/1
//   130 R8_UINT                          1  UINT 8
//   131 R8_SINT                          1  SINT 8
//   132 R8G8_UINT                        2  UINT 8/8
//   133 R8G8_SINT                        2  SINT 8/8
//   134 A2B10G10R10_UNORM_PACK32         4  UNORM 10/10/10/2
//   135 A2B10G10R10_UINT_PACK32          4  UINT 10/10/10/2
//   136 R16_UINT                         2  UINT 16
//   137 R16_SINT                         2  SINT 16
//   138 R16_SFLOAT                       2  SFLOAT 16
//   139 R16G16_UINT                      4  UINT 16/16
//   140 R16G16_SINT                      4  SINT 16/16
//   141 R16G16_SFLOAT                    4  SFLOAT 16/16
//   142 R16G16B16A16_UINT                8  UINT 16x4
//   143 R16G16B16A16_SINT                8  SINT 16x4
//   144 R16G16B16A16_SFLOAT              8  SFLOAT 16x4
//   145 R32_UINT                          4  UINT 32
//   146 R32_SINT                          4  SINT 32
//   147 R32_SFLOAT                        4  SFLOAT 32
//   148 R32G32_UINT                       8  UINT 32/32
//   149 R32G32_SINT                       8  SINT 32/32
//   150 R32G32_SFLOAT                     8  SFLOAT 32/32
//   151 R32G32B32A32_UINT               16  UINT 32x4
//   152 R32G32B32A32_SINT               16  SINT 32x4
//   153 R32G32B32A32_SFLOAT             16  SFLOAT 32x4
//
// IDs above 153 and the legacy Vulkan-magic encoding remain RefBackend-only
// (the RTL TMU and emulator reject them loudly with code 1).  The bounded RTL
// TMU path supports unfiltered 2D sampling/fetch and multisampled TLD fetches
// for these IDs; the ICD rejects unsupported descriptor forms (linear/aniso/
// trilinear/multi-mip/array/cube/volume/min-max reduction) on the RTL backend
// with VK_ERROR_FEATURE_NOT_PRESENT instead of falling back to the host.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace aurora {
namespace texfmt {

constexpr uint32_t GENERIC_ID_MIN = 128;
constexpr uint32_t GENERIC_ID_MAX = 153;

inline bool is_generic_id(uint32_t id) {
    return id >= GENERIC_ID_MIN && id <= GENERIC_ID_MAX;
}

inline uint32_t generic_id(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R5G6B5_UNORM_PACK16: return 128;
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: return 129;
        case VK_FORMAT_R8_UINT: return 130;
        case VK_FORMAT_R8_SINT: return 131;
        case VK_FORMAT_R8G8_UINT: return 132;
        case VK_FORMAT_R8G8_SINT: return 133;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 134;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 135;
        case VK_FORMAT_R16_UINT: return 136;
        case VK_FORMAT_R16_SINT: return 137;
        case VK_FORMAT_R16_SFLOAT: return 138;
        case VK_FORMAT_R16G16_UINT: return 139;
        case VK_FORMAT_R16G16_SINT: return 140;
        case VK_FORMAT_R16G16_SFLOAT: return 141;
        case VK_FORMAT_R16G16B16A16_UINT: return 142;
        case VK_FORMAT_R16G16B16A16_SINT: return 143;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return 144;
        case VK_FORMAT_R32_UINT: return 145;
        case VK_FORMAT_R32_SINT: return 146;
        case VK_FORMAT_R32_SFLOAT: return 147;
        case VK_FORMAT_R32G32_UINT: return 148;
        case VK_FORMAT_R32G32_SINT: return 149;
        case VK_FORMAT_R32G32_SFLOAT: return 150;
        case VK_FORMAT_R32G32B32A32_UINT: return 151;
        case VK_FORMAT_R32G32B32A32_SINT: return 152;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 153;
        default: return 0;
    }
}

inline VkFormat generic_vkformat(uint32_t id) {
    switch (id) {
        case 128: return VK_FORMAT_R5G6B5_UNORM_PACK16;
        case 129: return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
        case 130: return VK_FORMAT_R8_UINT;
        case 131: return VK_FORMAT_R8_SINT;
        case 132: return VK_FORMAT_R8G8_UINT;
        case 133: return VK_FORMAT_R8G8_SINT;
        case 134: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case 135: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        case 136: return VK_FORMAT_R16_UINT;
        case 137: return VK_FORMAT_R16_SINT;
        case 138: return VK_FORMAT_R16_SFLOAT;
        case 139: return VK_FORMAT_R16G16_UINT;
        case 140: return VK_FORMAT_R16G16_SINT;
        case 141: return VK_FORMAT_R16G16_SFLOAT;
        case 142: return VK_FORMAT_R16G16B16A16_UINT;
        case 143: return VK_FORMAT_R16G16B16A16_SINT;
        case 144: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case 145: return VK_FORMAT_R32_UINT;
        case 146: return VK_FORMAT_R32_SINT;
        case 147: return VK_FORMAT_R32_SFLOAT;
        case 148: return VK_FORMAT_R32G32_UINT;
        case 149: return VK_FORMAT_R32G32_SINT;
        case 150: return VK_FORMAT_R32G32_SFLOAT;
        case 151: return VK_FORMAT_R32G32B32A32_UINT;
        case 152: return VK_FORMAT_R32G32B32A32_SINT;
        case 153: return VK_FORMAT_R32G32B32A32_SFLOAT;
        default: return VK_FORMAT_UNDEFINED;
    }
}

inline uint32_t generic_bpp(uint32_t id) {
    if (id >= 128 && id <= 129) return 2;
    if (id == 130 || id == 131) return 1;
    if (id == 132 || id == 133 || id == 136 || id == 137 || id == 138) return 2;
    if ((id >= 134 && id <= 135) || (id >= 139 && id <= 141) ||
        (id >= 145 && id <= 147))
        return 4;
    if ((id >= 142 && id <= 144) || (id >= 148 && id <= 150)) return 8;
    if (id >= 151 && id <= 153) return 16;
    return 0;
}

}  // namespace texfmt
}  // namespace aurora
