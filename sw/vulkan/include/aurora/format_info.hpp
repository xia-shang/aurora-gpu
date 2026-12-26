// Vulkan 1.1 mandatory colour format table and generic texel codec.
//
// The table describes the mandatory (and previously supported extra) colour
// formats, their memory layout, numeric interpretation and required format
// feature bits.  All runtime format paths (ICD queries, copy/clear/blit,
// RefBackend texture unit, storage images, vertex fetch and host ROP) share
// this description so linear/optimal feature reporting and execution agree.
//
// Memory layout notes:
//   * B8G8R8A8_UNORM/SRGB images use the canonical internal R,G,B,A byte order
//     (the ICD swaps R/B at buffer<->image boundaries, matching the existing
//     BGRA8 alias contract).  decode/encode operate on that canonical layout.
//   * A8B8G8R8_*_PACK32 has R in bits 7:0 .. A in bits 31:24, i.e. the same
//     R,G,B,A byte order on little-endian targets.
//   * Packed component orders follow the Vulkan format name: the first
//     component occupies the most significant bits.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace aurora {
namespace fmt {

enum class NumericType : uint8_t {
    Invalid = 0,
    UNORM,
    SNORM,
    USCALED,
    SSCALED,
    UINT,
    SINT,
    SFLOAT,
    SRGB,
    UFLOAT,
};

enum class SpecialLayout : uint8_t {
    None = 0,
    PackedB10G11R11,
    PackedE5B9G9R9,
};

struct FormatDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;
    NumericType type = NumericType::Invalid;
    SpecialLayout special = SpecialLayout::None;
    // Components present in the Vulkan format (R,G,B,A order; absent = 0).
    uint8_t component_bits[4] = {0, 0, 0, 0};
    // Bit offset of each present component in the little-endian 32-bit (or
    // 64-bit) texel word.  For multi-byte >32-bit components the offset is in
    // bits within the texel too.
    uint8_t component_offset[4] = {0, 0, 0, 0};
    uint8_t bytes = 0;          // texel size in bytes
    bool host_swapped_bgra = false;  // B8G8R8A8 canonical-internal alias
    // Required/supported format feature bits.
    VkFormatFeatureFlags linear_features = 0;
    VkFormatFeatureFlags optimal_features = 0;
    VkFormatFeatureFlags buffer_features = 0;
    // True when the ICD implements the format for image operations.
    bool image_supported = false;
};

// Returns the descriptor for a supported colour/vertex format, or nullptr.
const FormatDesc* find_format(VkFormat format);

// True when format has an implemented image path (including extra legacy
// depth/shadow formats handled by the existing depth table).
bool is_implemented_color_format(VkFormat format);

// Number of bytes per texel for implemented colour/vertex formats; 0 if none.
uint32_t bytes_per_texel(VkFormat format);

// Format compatibility class id (Vulkan grouped by texel block size) for
// uncompressed formats; -1 when unsupported.  Compressed formats are handled
// by the caller's existing table.
int color_compatibility_class(VkFormat format);

// Required/supported feature flags for implemented colour formats.
VkFormatFeatureFlags color_linear_features(VkFormat format);
VkFormatFeatureFlags color_optimal_features(VkFormat format);
VkFormatFeatureFlags color_buffer_features(VkFormat format);

bool is_unorm_or_snorm(VkFormat format);
bool is_integer_format(VkFormat format);
bool is_float_or_normalized_format(VkFormat format);
bool is_srgb_format(VkFormat format);
bool is_uint_format(VkFormat format);
bool is_sint_format(VkFormat format);
bool is_sfloat_format(VkFormat format);
bool has_color_attachment_feature(VkFormat format);
bool has_sampled_feature(VkFormat format);
bool has_storage_image_feature(VkFormat format);
bool has_blit_src_feature(VkFormat format);
bool has_blit_dst_feature(VkFormat format);
bool has_linear_filter_feature(VkFormat format);
bool has_vertex_buffer_feature(VkFormat format);
bool has_uniform_texel_feature(VkFormat format);
bool has_storage_texel_feature(VkFormat format);
bool has_storage_texel_atomic_feature(VkFormat format);

// Fill missing components with Vulkan defaults (0,0,0,1) and decode a texel
// to float.  For integer formats this returns raw integer values converted to
// float without normalization (used by vertex fetch/clear where applicable);
// normal sampling of integer formats uses decode_u32/decode_s32.
void decode_f32(VkFormat format, const uint8_t* texel, float out[4]);
void decode_u32(VkFormat format, const uint8_t* texel, uint32_t out[4]);
void decode_s32(VkFormat format, const uint8_t* texel, int32_t out[4]);

// Encode a texel from float/unsigned/signed components.  Normalized types
// clamp/round per Vulkan conversion rules; integer types clamp to the
// component range; absent components are ignored.
void encode_f32(VkFormat format, const float in[4], uint8_t* texel);
void encode_u32(VkFormat format, const uint32_t in[4], uint8_t* texel);
void encode_s32(VkFormat format, const int32_t in[4], uint8_t* texel);

// Clear a texel using the union member matching the format's numeric type.
void encode_clear_color(VkFormat format, const VkClearColorValue& value,
                        uint8_t* texel);

// Storage-image/storage-texel descriptor FORMAT id (aurora::abi
// STORAGE_IMAGE_FORMAT_*) for a mandatory uniform/storage texel buffer format.
// Returns UINT32_MAX when the format has no texel-buffer descriptor id.
uint32_t storage_abi_format(VkFormat format);

// Compact per-format decode metadata stored in the texel-buffer descriptor
// FLAGS word: four 6-bit component widths (bits 0..23), a 4-bit numeric type
// (bits 24..27: 0 UNORM, 1 SNORM, 2 UINT, 3 SINT, 4 SFLOAT, 5 UFLOAT) and a
// B/R swap bit (bit 28) for native B8G8R8A8 buffer memory.
uint32_t texel_format_meta(VkFormat format);

// Buffer-side conversions (native Vulkan memory byte order).  B8G8R8A8 native
// bytes are B,G,R,A while canonical image storage is R,G,B,A.
void decode_buffer_f32(VkFormat format, const uint8_t* texel, float out[4]);
void decode_buffer_u32(VkFormat format, const uint8_t* texel,
                       uint32_t out[4]);
void decode_buffer_s32(VkFormat format, const uint8_t* texel,
                       int32_t out[4]);

// sRGB conversion helpers shared by clear/blit/sampling (8-bit exact decode
// table / nearest encode matching the ROP contract).
float srgb_decode_u8(uint8_t code);
uint8_t srgb_encode_linear(float linear);

}  // namespace fmt
}  // namespace aurora
