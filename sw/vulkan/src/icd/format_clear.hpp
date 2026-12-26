// Clear-value packing for the bounded Vulkan 1.1 image format matrix.
//
// vkCmdClearColorImage and color attachment clears must convert the
// VkClearColorValue according to the format's numeric type: floating-point and
// normalized formats consume float32, unsigned integer formats consume uint32
// and signed integer formats consume int32 (Vulkan "Clear Values").  This
// header keeps the format conversion table out of the ICD monolith and is
// shared by both the host RefBackend and the RTL SimBackend clear paths.
#ifndef AURORA_VULKAN_FORMAT_CLEAR_HPP
#define AURORA_VULKAN_FORMAT_CLEAR_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

// Requires: <vulkan/vulkan.h>, <aurora/rasterizer.hpp> (f16_from_double),
// and the ICD unorm/srgb helpers (unorm8, unorm16, unorm10, unorm2,
// srgb_encode_linear) to be visible in the including translation unit.

inline bool clear_color_format_supported(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return true;
        default:
            return false;
    }
}

// Packs the clear value into the format's linear-memory texel bytes (little
// endian, matching format_rows/upload layout).  Returns false for formats
// outside the unpacked color-format matrix.
inline bool pack_clear_color_value(VkFormat format,
                                   const VkClearColorValue& color,
                                   uint8_t out[16]) {
    std::memset(out, 0, 16);
    auto f = [&](int i) { return color.float32[i]; };
    auto u = [&](int i) { return color.uint32[i]; };
    auto s = [&](int i) { return color.int32[i]; };
    auto put_u8 = [&](int off, uint32_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
    };
    auto put_u16 = [&](int off, uint32_t v) {
        const uint16_t h = static_cast<uint16_t>(v & 0xFFFFu);
        std::memcpy(out + off, &h, 2);
    };
    auto put_u32 = [&](int off, uint32_t v) {
        std::memcpy(out + off, &v, 4);
    };
    auto put_f32 = [&](int off, float v) {
        std::memcpy(out + off, &v, 4);
    };
    auto put_f16 = [&](int off, float v) {
        const uint16_t h = aurora::f16_from_double(static_cast<double>(v));
        std::memcpy(out + off, &h, 2);
    };
    switch (format) {
        case VK_FORMAT_R8_UNORM:
            put_u8(0, unorm8(f(0)));
            return true;
        case VK_FORMAT_R8_UINT:
            put_u8(0, u(0));
            return true;
        case VK_FORMAT_R8_SINT:
            put_u8(0, static_cast<uint32_t>(static_cast<int8_t>(s(0))));
            return true;
        case VK_FORMAT_R8G8_UNORM:
            put_u8(0, unorm8(f(0)));
            put_u8(1, unorm8(f(1)));
            return true;
        case VK_FORMAT_R16_UNORM:
            put_u16(0, unorm16(f(0)));
            return true;
        case VK_FORMAT_R16_UINT:
            put_u16(0, u(0));
            return true;
        case VK_FORMAT_R16_SINT:
            put_u16(0, static_cast<uint32_t>(static_cast<int16_t>(s(0))));
            return true;
        case VK_FORMAT_R16_SFLOAT:
            put_f16(0, f(0));
            return true;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
            // Both formats use canonical R,G,B,A byte order internally.
            put_u8(0, unorm8(f(0)));
            put_u8(1, unorm8(f(1)));
            put_u8(2, unorm8(f(2)));
            put_u8(3, unorm8(f(3)));
            return true;
        case VK_FORMAT_R8G8B8A8_SRGB:
            put_u8(0, srgb_encode_linear(f(0)));
            put_u8(1, srgb_encode_linear(f(1)));
            put_u8(2, srgb_encode_linear(f(2)));
            put_u8(3, unorm8(f(3)));
            return true;
        case VK_FORMAT_R8G8B8A8_UINT:
            put_u8(0, u(0));
            put_u8(1, u(1));
            put_u8(2, u(2));
            put_u8(3, u(3));
            return true;
        case VK_FORMAT_R8G8B8A8_SINT:
            put_u8(0, static_cast<uint32_t>(static_cast<int8_t>(s(0))));
            put_u8(1, static_cast<uint32_t>(static_cast<int8_t>(s(1))));
            put_u8(2, static_cast<uint32_t>(static_cast<int8_t>(s(2))));
            put_u8(3, static_cast<uint32_t>(static_cast<int8_t>(s(3))));
            return true;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
            const uint32_t w = unorm10(f(0)) | (unorm10(f(1)) << 10) |
                               (unorm10(f(2)) << 20) | (unorm2(f(3)) << 30);
            put_u32(0, w);
            return true;
        }
        case VK_FORMAT_R16G16_UINT:
            put_u16(0, u(0));
            put_u16(2, u(1));
            return true;
        case VK_FORMAT_R16G16_SINT:
            put_u16(0, static_cast<uint32_t>(static_cast<int16_t>(s(0))));
            put_u16(2, static_cast<uint32_t>(static_cast<int16_t>(s(1))));
            return true;
        case VK_FORMAT_R16G16_SFLOAT:
            put_f16(0, f(0));
            put_f16(2, f(1));
            return true;
        case VK_FORMAT_R16G16B16A16_UNORM:
            put_u16(0, unorm16(f(0)));
            put_u16(2, unorm16(f(1)));
            put_u16(4, unorm16(f(2)));
            put_u16(6, unorm16(f(3)));
            return true;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            put_f16(0, f(0));
            put_f16(2, f(1));
            put_f16(4, f(2));
            put_f16(6, f(3));
            return true;
        case VK_FORMAT_R16G16B16A16_UINT:
            put_u16(0, u(0));
            put_u16(2, u(1));
            put_u16(4, u(2));
            put_u16(6, u(3));
            return true;
        case VK_FORMAT_R16G16B16A16_SINT:
            put_u16(0, static_cast<uint32_t>(static_cast<int16_t>(s(0))));
            put_u16(2, static_cast<uint32_t>(static_cast<int16_t>(s(1))));
            put_u16(4, static_cast<uint32_t>(static_cast<int16_t>(s(2))));
            put_u16(6, static_cast<uint32_t>(static_cast<int16_t>(s(3))));
            return true;
        case VK_FORMAT_R32_UINT:
            put_u32(0, u(0));
            return true;
        case VK_FORMAT_R32_SINT:
            put_u32(0, static_cast<uint32_t>(s(0)));
            return true;
        case VK_FORMAT_R32_SFLOAT:
            put_f32(0, f(0));
            return true;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            put_f32(0, f(0));
            put_f32(4, f(1));
            put_f32(8, f(2));
            put_f32(12, f(3));
            return true;
        default:
            return false;
    }
}

#endif  // AURORA_VULKAN_FORMAT_CLEAR_HPP
