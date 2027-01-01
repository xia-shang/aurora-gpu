// Vulkan 1.1 mandatory colour format table and generic texel codec.
#include "aurora/format_info.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include <vector>

#include "aurora/backend.hpp"
#include "backend/srgb_lut.h"

namespace aurora {
namespace fmt {
namespace {

constexpr VkFormatFeatureFlags SAIM = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
constexpr VkFormatFeatureFlags BLSR = VK_FORMAT_FEATURE_BLIT_SRC_BIT;
constexpr VkFormatFeatureFlags BLDS = VK_FORMAT_FEATURE_BLIT_DST_BIT;
constexpr VkFormatFeatureFlags SIFL =
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
constexpr VkFormatFeatureFlags COAT = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
constexpr VkFormatFeatureFlags CABL =
    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
constexpr VkFormatFeatureFlags STIM = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
constexpr VkFormatFeatureFlags STIA =
    VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
constexpr VkFormatFeatureFlags TSRC = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
constexpr VkFormatFeatureFlags TDST = VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
constexpr VkFormatFeatureFlags XFER = TSRC | TDST;
constexpr VkFormatFeatureFlags VERT = VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
constexpr VkFormatFeatureFlags UTEX =
    VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
constexpr VkFormatFeatureFlags STEX =
    VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
constexpr VkFormatFeatureFlags STEXA =
    VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
constexpr VkFormatFeatureFlags MINMAX =
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;

constexpr uint8_t kOffR = 0;
constexpr uint8_t kOffG = 1;
constexpr uint8_t kOffB = 2;
constexpr uint8_t kOffA = 3;

inline uint64_t read_le(const uint8_t* p, uint32_t bytes) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < bytes && i < 8; ++i)
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    return v;
}

inline void write_le(uint8_t* p, uint64_t v, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes && i < 8; ++i)
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
}

inline uint64_t read_bits(const uint8_t* p, uint32_t byte_size,
                          uint32_t bit_off, uint32_t bits) {
    if (bit_off == 0 && bits == 16 && byte_size >= 2)
        return static_cast<uint64_t>(p[0]) |
               (static_cast<uint64_t>(p[1]) << 8);
    if (bit_off == 0 && bits == 32 && byte_size >= 4)
        return read_le(p, 4);
    if (bit_off == 32 && bits == 32 && byte_size >= 8)
        return read_le(p + 4, 4);
    if (bit_off == 64 && bits == 32 && byte_size >= 12)
        return read_le(p + 8, 4);
    if (bit_off == 96 && bits == 32 && byte_size >= 16)
        return read_le(p + 12, 4);
    const uint32_t byte_off = bit_off / 8u;
    const uint32_t shift = bit_off % 8u;
    const uint32_t need = (shift + bits + 7u) / 8u;
    uint64_t v = 0;
    for (uint32_t i = 0; i < need && byte_off + i < byte_size; ++i)
        v |= static_cast<uint64_t>(p[byte_off + i]) << (8u * i);
    v >>= shift;
    if (bits >= 64) return v;
    return v & ((1ull << bits) - 1ull);
}

inline void write_bits(uint8_t* p, uint32_t byte_size, uint32_t bit_off,
                       uint32_t bits, uint64_t value) {
    const uint32_t byte_off = bit_off / 8u;
    const uint32_t shift = bit_off % 8u;
    const uint32_t need = (shift + bits + 7u) / 8u;
    uint64_t cur = 0;
    for (uint32_t i = 0; i < need && byte_off + i < byte_size; ++i)
        cur |= static_cast<uint64_t>(p[byte_off + i]) << (8u * i);
    const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
    cur &= ~(mask << shift);
    cur |= (value & mask) << shift;
    for (uint32_t i = 0; i < need && byte_off + i < byte_size; ++i)
        p[byte_off + i] = static_cast<uint8_t>((cur >> (8u * i)) & 0xffu);
}

inline int64_t sign_extend(uint64_t v, uint32_t bits) {
    if (bits == 0) return 0;
    const uint64_t sign = 1ull << (bits - 1u);
    if (v & sign) {
        const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
        return static_cast<int64_t>(~v & mask) * -1 - 1;
    }
    return static_cast<int64_t>(v);
}

inline uint16_t float_to_half(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u |
                                     (mant >> 13) | ((mant & 0x1fffu) != 0));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        if (e == 31 && (mant >> 13) == 0 && (mant & 0x1fffu) == 0)
            return static_cast<uint16_t>(sign | 0x7c00u);
        if (e == 31 && (mant & 0x1fffu) == 0) {
            // Mantissa rounds up into infinity at the boundary.
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) m += 1u;
        if (m & 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m += 1u;
        if (m == 0x400u) {
            m = 0;
            if (e + 1 >= 31)
                return static_cast<uint16_t>(sign | 0x7c00u);
            return static_cast<uint16_t>(sign | ((e + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (e << 10) | m);
}

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float ufloat11_decode(uint32_t v) {
    const uint32_t exp = (v >> 6) & 0x1fu;
    const uint32_t mant = v & 0x3fu;
    if (exp == 0) return static_cast<float>(mant) / 64.0f * std::ldexp(1.0f, -14);
    if (exp == 31)
        return mant == 0 ? INFINITY : NAN;
    return (1.0f + static_cast<float>(mant) / 64.0f) *
           std::ldexp(1.0f, static_cast<int>(exp) - 15);
}

float ufloat10_decode(uint32_t v) {
    const uint32_t exp = (v >> 5) & 0x1fu;
    const uint32_t mant = v & 0x1fu;
    if (exp == 0) return static_cast<float>(mant) / 32.0f * std::ldexp(1.0f, -14);
    if (exp == 31)
        return mant == 0 ? INFINITY : NAN;
    return (1.0f + static_cast<float>(mant) / 32.0f) *
           std::ldexp(1.0f, static_cast<int>(exp) - 15);
}

uint32_t ufloat_encode(float value, uint32_t mant_bits) {
    if (std::isnan(value)) {
        const uint32_t mant = 1u << (mant_bits - 1u);
        return (31u << mant_bits) | mant;
    }
    if (value <= 0.0f) return 0;
    if (std::isinf(value)) return 31u << mant_bits;
    const double denom = static_cast<double>(1u << mant_bits);
    const double max_val = (2.0 - 1.0 / denom) * std::ldexp(1.0, 15);
    if (static_cast<double>(value) > max_val) return 31u << mant_bits;
    int e = 0;
    std::frexp(static_cast<double>(value), &e);  // value = f * 2^e
    int biased = e - 1 + 15;                     // 1.x * 2^(e-1)
    if (biased <= 0) {
        const double scaled = static_cast<double>(value) *
                              std::ldexp(denom, 14);
        long m = std::lround(scaled);
        if (m <= 0) return 0;
        if (m >= static_cast<long>(denom)) {
            // Rounded to the smallest normal (exp=1, mantissa=0).
            return 1u << mant_bits;
        }
        return static_cast<uint32_t>(m);
    }
    if (biased >= 31) return 31u << mant_bits;
    // total = value / 2^(biased-15-mant_bits)
    double total_d = static_cast<double>(value) *
                     std::ldexp(denom, 15 - biased);
    long total = std::lround(total_d);
    if (total >= static_cast<long>(2.0 * denom)) {
        biased += 1;
        total >>= 1;
    }
    if (biased >= 31) return 31u << mant_bits;
    const uint32_t mant = static_cast<uint32_t>(total) & ((1u << mant_bits) - 1u);
    return (static_cast<uint32_t>(biased) << mant_bits) | mant;
}

float e5b9g9r9_component(uint32_t word, uint32_t shift) {
    const uint32_t exp = (word >> 27) & 0x1fu;
    const uint32_t mant = (word >> shift) & 0x1ffu;
    return static_cast<float>(mant) * std::ldexp(1.0f, -24 + static_cast<int>(exp));
}

uint32_t encode_e5b9g9r9(const float in[4], uint8_t* texel) {
    float c[3];
    for (int i = 0; i < 3; ++i) {
        float v = in[i];
        if (std::isnan(v)) v = 0.0f;
        const float max_shared = (511.0f / 512.0f) * std::ldexp(1.0f, 16);
        c[i] = std::max(0.0f, std::min(max_shared, v));
    }
    const float mx = std::max(c[0], std::max(c[1], c[2]));
    uint32_t exp = 0;
    if (mx > std::ldexp(1.0f, -16)) {
        int e = 0;
        std::frexp(mx, &e);
        exp = static_cast<uint32_t>(e - 1 + 16);
        if (exp > 31) exp = 31;
    }
    if (exp == 0) {
        write_le(texel, 0, 4);
        return 0;
    }
    const double scale = std::ldexp(1.0, 15 + 9 - static_cast<int>(exp));
    uint32_t m[3];
    for (int i = 0; i < 3; ++i) {
        long v = std::lround(static_cast<double>(c[i]) * scale);
        if (v < 0) v = 0;
        if (v > 511) v = 511;
        m[i] = static_cast<uint32_t>(v);
    }
    if (m[0] == 512 || m[1] == 512 || m[2] == 512) {
        exp += 1;
        if (exp >= 31) exp = 31;
        for (int i = 0; i < 3; ++i) {
            long v = std::lround(static_cast<double>(c[i]) *
                                 std::ldexp(1.0, 24 - static_cast<int>(exp)));
            if (v > 511) v = 511;
            m[i] = static_cast<uint32_t>(v);
        }
    }
    const uint32_t word = (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
    write_le(texel, word, 4);
    return word;
}

void encode_b10g11r11(const float in[4], uint8_t* texel) {
    const uint32_t r = ufloat_encode(in[0], 6);
    const uint32_t g = ufloat_encode(in[1], 6);
    const uint32_t b = ufloat_encode(in[2], 5);
    const uint32_t word = (b << 22) | (g << 11) | r;
    write_le(texel, word, 4);
}

// sRGB encode table matching the ICD/RTL ROP contract (nearest 16-bit code).
const uint16_t* srgb_linear16_table() {
    static const std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(256);
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            const double lin = c <= 0.04045
                                   ? c / 12.92
                                   : std::pow((c + 0.055) / 1.055, 2.4);
            t[static_cast<size_t>(i)] =
                static_cast<uint16_t>(std::lround(lin * 65535.0));
        }
        return t;
    }();
    return table.data();
}

inline uint8_t srgb_encode16(uint16_t linear) {
    const uint16_t* dec = srgb_linear16_table();
    uint32_t hi = 0;
    while (hi < 256 && dec[hi] < linear) ++hi;
    if (hi == 0) return 0;
    if (hi >= 256) return 255;
    const uint16_t upper = dec[hi];
    const uint16_t lower = dec[hi - 1];
    return static_cast<uint8_t>(
        (static_cast<uint32_t>(upper) - linear <=
         static_cast<uint32_t>(linear) - lower)
            ? hi
            : hi - 1);
}

inline uint16_t unorm16(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 65535;
    return static_cast<uint16_t>(std::lround(v * 65535.0f));
}

inline uint8_t unorm8(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

inline uint32_t unorm_bits(float v, uint32_t bits) {
    if (bits >= 32) {
        if (!(v > 0.0f)) return 0;
        if (v >= 1.0f) return 0xffffffffu;
        return static_cast<uint32_t>(std::llround(
            static_cast<double>(v) * 4294967295.0));
    }
    if (bits > 16) {
        const double maxv = static_cast<double>((1ull << bits) - 1ull);
        if (!(v > 0.0f)) return 0;
        if (v >= 1.0f) return static_cast<uint32_t>(maxv);
        return static_cast<uint32_t>(
            std::llround(static_cast<double>(v) * maxv));
    }
    const uint32_t maxv = (1u << bits) - 1u;
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return maxv;
    return static_cast<uint32_t>(std::lround(static_cast<double>(v) * maxv));
}

inline int32_t snorm_bits(float v, uint32_t bits) {
    if (std::isnan(v)) v = 0.0f;
    if (v < -1.0f) v = -1.0f;
    if (v > 1.0f) v = 1.0f;
    const int32_t maxv = bits >= 32 ? 0x7fffffff : ((1 << (bits - 1)) - 1);
    if (v <= -1.0f) return -maxv;
    if (v >= 1.0f) return maxv;
    return static_cast<int32_t>(
        std::lround(static_cast<double>(v) * static_cast<double>(maxv)));
}

}  // namespace

const FormatDesc* find_format(VkFormat format) {
    static const std::vector<FormatDesc> table = [] {
        std::vector<FormatDesc> t;
        auto add = [&](VkFormat f, NumericType ty, SpecialLayout sp,
                       std::initializer_list<uint8_t> bits,
                       std::initializer_list<uint8_t> offs, uint8_t bytes,
                       VkFormatFeatureFlags opt, VkFormatFeatureFlags buf,
                       bool bgra = false, bool image = true) {
            FormatDesc d;
            d.format = f;
            d.type = ty;
            d.special = sp;
            uint32_t i = 0;
            for (uint8_t b : bits) {
                if (i < 4) d.component_bits[i] = b;
                ++i;
            }
            i = 0;
            for (uint8_t o : offs) {
                if (i < 4) d.component_offset[i] = o;
                ++i;
            }
            d.bytes = bytes;
            d.host_swapped_bgra = bgra;
            d.linear_features = image ? (opt | XFER) : 0;
            d.optimal_features = image ? (opt | XFER) : 0;
            d.buffer_features = buf;
            d.image_supported = image;
            t.push_back(d);
        };
        auto opt = [](VkFormatFeatureFlags f) { return f; };

        // --- 16-bit packed UNORM ---
        add(VK_FORMAT_B4G4R4A4_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {4, 4, 4, 4}, {4, 8, 12, 0}, 2,
            SAIM | BLSR | SIFL, 0);
        add(VK_FORMAT_R5G6B5_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {5, 6, 5, 0}, {11, 5, 0, 0}, 2,
            SAIM | BLSR | COAT | BLDS | SIFL | CABL, 0);
        add(VK_FORMAT_A1R5G5B5_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {5, 5, 5, 1}, {10, 5, 0, 15}, 2,
            SAIM | BLSR | COAT | BLDS | SIFL | CABL, 0);
        // VK_EXT_4444_formats packed 4-bit channels (A in bits 15:12).
        add(VK_FORMAT_A4R4G4B4_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {4, 4, 4, 4}, {8, 4, 0, 12}, 2,
            SAIM | BLSR | SIFL, 0);
        add(VK_FORMAT_A4B4G4R4_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {4, 4, 4, 4}, {0, 4, 8, 12}, 2,
            SAIM | BLSR | SIFL, 0);
        // --- 8-bit R / RG ---
        add(VK_FORMAT_R8_UNORM, NumericType::UNORM, SpecialLayout::None,
            {8}, {0}, 1, SAIM | BLSR | COAT | BLDS | SIFL | CABL,
            VERT | UTEX, false, true);
        add(VK_FORMAT_R8_SNORM, NumericType::SNORM, SpecialLayout::None,
            {8}, {0}, 1, SAIM | BLSR | SIFL, VERT | UTEX);
        add(VK_FORMAT_R8_UINT, NumericType::UINT, SpecialLayout::None, {8},
            {0}, 1, SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX);
        add(VK_FORMAT_R8_SINT, NumericType::SINT, SpecialLayout::None, {8},
            {0}, 1, SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX);
        add(VK_FORMAT_R8G8_UNORM, NumericType::UNORM, SpecialLayout::None,
            {8, 8}, {0, 8}, 2, SAIM | BLSR | COAT | BLDS | SIFL | CABL,
            VERT | UTEX);
        add(VK_FORMAT_R8G8_SNORM, NumericType::SNORM, SpecialLayout::None,
            {8, 8}, {0, 8}, 2, SAIM | BLSR | SIFL, VERT | UTEX);
        add(VK_FORMAT_R8G8_UINT, NumericType::UINT, SpecialLayout::None,
            {8, 8}, {0, 8}, 2, SAIM | BLSR | COAT | BLDS, VERT | UTEX);
        add(VK_FORMAT_R8G8_SINT, NumericType::SINT, SpecialLayout::None,
            {8, 8}, {0, 8}, 2, SAIM | BLSR | COAT | BLDS, VERT | UTEX);
        // --- 8-bit RGBA / BGRA / A8B8G8R8 ---
        const VkFormatFeatureFlags rgba8_base =
            SAIM | BLSR | COAT | BLDS | SIFL | CABL;
        add(VK_FORMAT_R8G8B8A8_UNORM, NumericType::UNORM,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            rgba8_base | STIM | MINMAX, VERT | UTEX | STEX);
        add(VK_FORMAT_R8G8B8A8_SNORM, NumericType::SNORM,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | SIFL | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_R8G8B8A8_UINT, NumericType::UINT, SpecialLayout::None,
            {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | COAT | BLDS | STIM | MINMAX,
            VERT | UTEX | STEX);
        add(VK_FORMAT_R8G8B8A8_SINT, NumericType::SINT, SpecialLayout::None,
            {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | COAT | BLDS | STIM | MINMAX,
            VERT | UTEX | STEX);
        add(VK_FORMAT_R8G8B8A8_SRGB, NumericType::SRGB, SpecialLayout::None,
            {8, 8, 8, 8}, {0, 8, 16, 24}, 4, rgba8_base | MINMAX, 0);
        add(VK_FORMAT_B8G8R8A8_UNORM, NumericType::UNORM,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            rgba8_base | MINMAX | STIM, VERT | UTEX, true);
        add(VK_FORMAT_B8G8R8A8_SRGB, NumericType::SRGB,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            rgba8_base | MINMAX, 0, true);
        add(VK_FORMAT_A8B8G8R8_UNORM_PACK32, NumericType::UNORM,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            rgba8_base | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_A8B8G8R8_SNORM_PACK32, NumericType::SNORM,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | SIFL | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_A8B8G8R8_UINT_PACK32, NumericType::UINT,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_A8B8G8R8_SINT_PACK32, NumericType::SINT,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_A8B8G8R8_SRGB_PACK32, NumericType::SRGB,
            SpecialLayout::None, {8, 8, 8, 8}, {0, 8, 16, 24}, 4,
            rgba8_base, 0);
        // --- 32-bit packed 10/10/10/2 ---
        add(VK_FORMAT_A2B10G10R10_UNORM_PACK32, NumericType::UNORM,
            SpecialLayout::None, {10, 10, 10, 2}, {0, 10, 20, 30}, 4,
            SAIM | BLSR | COAT | BLDS | SIFL | CABL, VERT | UTEX);
        add(VK_FORMAT_A2B10G10R10_UINT_PACK32, NumericType::UINT,
            SpecialLayout::None, {10, 10, 10, 2}, {0, 10, 20, 30}, 4,
            SAIM | BLSR | COAT | BLDS, VERT | UTEX);
        // --- 16-bit scalar / packed ---
        add(VK_FORMAT_R16_UNORM, NumericType::UNORM, SpecialLayout::None,
            {16}, {0}, 2, SAIM | SIFL, VERT);
        add(VK_FORMAT_R16_SNORM, NumericType::SNORM, SpecialLayout::None,
            {16}, {0}, 2, SAIM | SIFL, VERT);
        add(VK_FORMAT_R16_UINT, NumericType::UINT, SpecialLayout::None,
            {16}, {0}, 2, SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX);
        add(VK_FORMAT_R16_SINT, NumericType::SINT, SpecialLayout::None,
            {16}, {0}, 2, SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX);
        add(VK_FORMAT_R16_SFLOAT, NumericType::SFLOAT, SpecialLayout::None,
            {16}, {0}, 2, SAIM | BLSR | COAT | BLDS | SIFL | CABL | STIM,
            VERT | UTEX);
        add(VK_FORMAT_R16G16_UNORM, NumericType::UNORM, SpecialLayout::None,
            {16, 16}, {0, 16}, 4, SAIM | BLSR | SIFL, VERT);
        add(VK_FORMAT_R10X6_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {10}, {6}, 2, SAIM | BLSR | SIFL, VERT);
        add(VK_FORMAT_R10X6G10X6_UNORM_2PACK16, NumericType::UNORM,
            SpecialLayout::None, {10, 10}, {6, 22}, 4, SAIM | BLSR | SIFL,
            VERT);
        // VK_EXT_rgba10x6_formats: four 10-bit UNORM components in the top
        // 10 bits of each little-endian 16-bit word (low 6 bits padding).
        // Transfer/sampled/blit-source roles only; no attachment/storage/
        // vertex/texel-buffer feature bits.
        add(VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16, NumericType::UNORM,
            SpecialLayout::None, {10, 10, 10, 10}, {6, 22, 38, 54}, 8,
            SAIM | BLSR | SIFL, 0);
        add(VK_FORMAT_R12X4_UNORM_PACK16, NumericType::UNORM,
            SpecialLayout::None, {12}, {4}, 2, SAIM | BLSR | SIFL, VERT);
        add(VK_FORMAT_R12X4G12X4_UNORM_2PACK16, NumericType::UNORM,
            SpecialLayout::None, {12, 12}, {4, 20}, 4, SAIM | BLSR | SIFL,
            VERT);
        add(VK_FORMAT_R16G16_SNORM, NumericType::SNORM, SpecialLayout::None,
            {16, 16}, {0, 16}, 4, SAIM | BLSR | SIFL, VERT);
        add(VK_FORMAT_R16G16_UINT, NumericType::UINT, SpecialLayout::None,
            {16, 16}, {0, 16}, 4, SAIM | BLSR | COAT | BLDS | STIM,
            VERT | UTEX);
        add(VK_FORMAT_R16G16_SINT, NumericType::SINT, SpecialLayout::None,
            {16, 16}, {0, 16}, 4, SAIM | BLSR | COAT | BLDS | STIM,
            VERT | UTEX);
        add(VK_FORMAT_R16G16_SFLOAT, NumericType::SFLOAT, SpecialLayout::None,
            {16, 16}, {0, 16}, 4, SAIM | BLSR | COAT | BLDS | SIFL | CABL | STIM,
            VERT | UTEX);
        add(VK_FORMAT_R16G16B16A16_UNORM, NumericType::UNORM,
            SpecialLayout::None, {16, 16, 16, 16}, {0, 16, 32, 48}, 8,
            COAT | SAIM | SIFL, VERT, false, true);
        add(VK_FORMAT_R16G16B16A16_SNORM, NumericType::SNORM,
            SpecialLayout::None, {16, 16, 16, 16}, {0, 16, 32, 48}, 8,
            SAIM | SIFL, VERT);
        add(VK_FORMAT_R16G16B16A16_UINT, NumericType::UINT,
            SpecialLayout::None, {16, 16, 16, 16}, {0, 16, 32, 48}, 8,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_R16G16B16A16_SINT, NumericType::SINT,
            SpecialLayout::None, {16, 16, 16, 16}, {0, 16, 32, 48}, 8,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_R16G16B16A16_SFLOAT, NumericType::SFLOAT,
            SpecialLayout::None, {16, 16, 16, 16}, {0, 16, 32, 48}, 8,
            SAIM | BLSR | COAT | BLDS | SIFL | STIM | CABL,
            VERT | UTEX | STEX);
        // --- 32-bit scalar / packed ---
        add(VK_FORMAT_R32_UINT, NumericType::UINT, SpecialLayout::None,
            {32}, {0}, 4, SAIM | BLSR | COAT | BLDS | STIM | STIA,
            VERT | UTEX | STEX | STEXA);
        add(VK_FORMAT_R32_SINT, NumericType::SINT, SpecialLayout::None,
            {32}, {0}, 4, SAIM | BLSR | COAT | BLDS | STIM | STIA,
            VERT | UTEX | STEX | STEXA);
        add(VK_FORMAT_R32_SFLOAT, NumericType::SFLOAT, SpecialLayout::None,
            {32}, {0}, 4, SAIM | BLSR | COAT | BLDS | STIM | STIA,
            VERT | UTEX | STEX | STEXA);
        add(VK_FORMAT_R32G32_UINT, NumericType::UINT, SpecialLayout::None,
            {32, 32}, {0, 32}, 8, SAIM | BLSR | COAT | BLDS | STIM,
            VERT | UTEX | STEX);
        add(VK_FORMAT_R32G32_SINT, NumericType::SINT, SpecialLayout::None,
            {32, 32}, {0, 32}, 8, SAIM | BLSR | COAT | BLDS | STIM,
            VERT | UTEX | STEX);
        add(VK_FORMAT_R32G32_SFLOAT, NumericType::SFLOAT, SpecialLayout::None,
            {32, 32}, {0, 32}, 8, SAIM | BLSR | COAT | BLDS | STIM,
            VERT | UTEX | STEX);
        add(VK_FORMAT_R32G32B32_UINT, NumericType::UINT, SpecialLayout::None,
            {32, 32, 32}, {0, 32, 64}, 12, 0, VERT, false, false);
        add(VK_FORMAT_R32G32B32_SINT, NumericType::SINT, SpecialLayout::None,
            {32, 32, 32}, {0, 32, 64}, 12, 0, VERT, false, false);
        add(VK_FORMAT_R32G32B32_SFLOAT, NumericType::SFLOAT,
            SpecialLayout::None, {32, 32, 32}, {0, 32, 64}, 12, 0, VERT,
            false, false);
        add(VK_FORMAT_R32G32B32A32_UINT, NumericType::UINT,
            SpecialLayout::None, {32, 32, 32, 32}, {0, 32, 64, 96}, 16,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_R32G32B32A32_SINT, NumericType::SINT,
            SpecialLayout::None, {32, 32, 32, 32}, {0, 32, 64, 96}, 16,
            SAIM | BLSR | COAT | BLDS | STIM, VERT | UTEX | STEX);
        add(VK_FORMAT_R32G32B32A32_SFLOAT, NumericType::SFLOAT,
            SpecialLayout::None, {32, 32, 32, 32}, {0, 32, 64, 96}, 16,
            SAIM | BLSR | COAT | BLDS | STIM | CABL, VERT | UTEX | STEX);
        // --- packed UFLOAT ---
        add(VK_FORMAT_B10G11R11_UFLOAT_PACK32, NumericType::UFLOAT,
            SpecialLayout::PackedB10G11R11, {11, 11, 10, 0}, {0, 0, 0, 0},
            4, SAIM | BLSR | SIFL, UTEX);
        add(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, NumericType::UFLOAT,
            SpecialLayout::PackedE5B9G9R9, {9, 9, 9, 0}, {0, 0, 0, 0}, 4,
            SAIM | BLSR | SIFL, 0);
        (void)opt;
        return t;
    }();
    for (const FormatDesc& d : table)
        if (d.format == format) return &d;
    return nullptr;
}

bool is_implemented_color_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && d->image_supported;
}

uint32_t bytes_per_texel(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d ? d->bytes : 0;
}

int color_compatibility_class(VkFormat format) {
    const FormatDesc* d = find_format(format);
    if (!d || !d->image_supported) return -1;
    return static_cast<int>(d->bytes);
}

VkFormatFeatureFlags color_linear_features(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d ? d->linear_features : 0;
}
VkFormatFeatureFlags color_optimal_features(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d ? d->optimal_features : 0;
}
VkFormatFeatureFlags color_buffer_features(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d ? d->buffer_features : 0;
}

bool is_unorm_or_snorm(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && (d->type == NumericType::UNORM || d->type == NumericType::SNORM);
}
bool is_integer_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && (d->type == NumericType::UINT || d->type == NumericType::SINT);
}
bool is_float_or_normalized_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    if (!d) return false;
    switch (d->type) {
        case NumericType::UNORM:
        case NumericType::SNORM:
        case NumericType::SFLOAT:
        case NumericType::SRGB:
        case NumericType::UFLOAT:
            return true;
        default:
            return false;
    }
}
bool is_srgb_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && d->type == NumericType::SRGB;
}
bool is_uint_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && d->type == NumericType::UINT;
}
bool is_sint_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && d->type == NumericType::SINT;
}
bool is_sfloat_format(VkFormat format) {
    const FormatDesc* d = find_format(format);
    return d && d->type == NumericType::SFLOAT;
}
bool has_color_attachment_feature(VkFormat format) {
    return (color_optimal_features(format) & COAT) != 0;
}
bool has_sampled_feature(VkFormat format) {
    return (color_optimal_features(format) & SAIM) != 0;
}
bool has_storage_image_feature(VkFormat format) {
    return (color_optimal_features(format) & STIM) != 0;
}
bool has_blit_src_feature(VkFormat format) {
    return (color_optimal_features(format) & BLSR) != 0;
}
bool has_blit_dst_feature(VkFormat format) {
    return (color_optimal_features(format) & BLDS) != 0;
}
bool has_linear_filter_feature(VkFormat format) {
    return (color_optimal_features(format) & SIFL) != 0;
}
bool has_vertex_buffer_feature(VkFormat format) {
    return (color_buffer_features(format) & VERT) != 0;
}
bool has_uniform_texel_feature(VkFormat format) {
    return (color_buffer_features(format) & UTEX) != 0;
}
bool has_storage_texel_feature(VkFormat format) {
    return (color_buffer_features(format) & STEX) != 0;
}
bool has_storage_texel_atomic_feature(VkFormat format) {
    return (color_buffer_features(format) & STEXA) != 0;
}

void decode_u32(VkFormat format, const uint8_t* texel, uint32_t out[4]) {
    out[0] = out[1] = out[2] = 0;
    out[3] = 1;
    const FormatDesc* d = find_format(format);
    if (!d) return;
    for (int c = 0; c < 4; ++c) {
        if (d->component_bits[c] == 0) continue;
        out[c] = static_cast<uint32_t>(read_bits(
            texel, d->bytes, d->component_offset[c], d->component_bits[c]));
    }
}

void decode_s32(VkFormat format, const uint8_t* texel, int32_t out[4]) {
    out[0] = out[1] = out[2] = 0;
    out[3] = 1;
    const FormatDesc* d = find_format(format);
    if (!d) return;
    for (int c = 0; c < 4; ++c) {
        if (d->component_bits[c] == 0) continue;
        const uint64_t raw = read_bits(texel, d->bytes, d->component_offset[c],
                                       d->component_bits[c]);
        if (d->type == NumericType::SINT)
            out[c] = static_cast<int32_t>(sign_extend(raw, d->component_bits[c]));
        else
            out[c] = static_cast<int32_t>(raw);
    }
}

static void decode_impl(const uint8_t* texel, const FormatDesc& d,
                        float out[4], bool swapped_bgra) {
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    uint8_t tmp[16];
    const uint8_t* p = texel;
    if (swapped_bgra && d.host_swapped_bgra) {
        std::memcpy(tmp, texel, d.bytes);
        std::swap(tmp[0], tmp[2]);
        p = tmp;
    }
    if (d.special == SpecialLayout::PackedB10G11R11) {
        const uint32_t w = static_cast<uint32_t>(read_le(p, 4));
        out[0] = ufloat11_decode(w & 0x7ffu);
        out[1] = ufloat11_decode((w >> 11) & 0x7ffu);
        out[2] = ufloat10_decode((w >> 22) & 0x3ffu);
        out[3] = 1.0f;
        return;
    }
    if (d.special == SpecialLayout::PackedE5B9G9R9) {
        const uint32_t w = static_cast<uint32_t>(read_le(p, 4));
        out[0] = e5b9g9r9_component(w, 0);
        out[1] = e5b9g9r9_component(w, 9);
        out[2] = e5b9g9r9_component(w, 18);
        out[3] = 1.0f;
        return;
    }
    for (int c = 0; c < 4; ++c) {
        const uint32_t bits = d.component_bits[c];
        if (bits == 0) continue;
        const uint32_t off = d.component_offset[c];
        if (d.type == NumericType::SFLOAT) {
            if (bits == 16) {
                out[c] = half_to_float(static_cast<uint16_t>(
                    read_bits(p, d.bytes, off, 16)));
            } else if (bits == 32) {
                const uint32_t raw =
                    static_cast<uint32_t>(read_bits(p, d.bytes, off, 32));
                std::memcpy(&out[c], &raw, 4);
            } else {
                out[c] = 0.0f;
            }
        } else if (d.type == NumericType::SRGB && c < 3) {
            const uint8_t code = static_cast<uint8_t>(
                read_bits(p, d.bytes, off, 8));
            out[c] = srgb_decode_u8(code);
        } else if (d.type == NumericType::SRGB) {
            // sRGB alpha is linear UNORM8.
            const uint64_t raw = read_bits(p, d.bytes, off, bits);
            const double maxv = static_cast<double>((1ull << bits) - 1ull);
            out[c] = static_cast<float>(static_cast<double>(raw) / maxv);
        } else if (d.type == NumericType::SNORM) {
            const uint64_t raw = read_bits(p, d.bytes, off, bits);
            const int64_t s = sign_extend(raw, bits);
            const double maxv = static_cast<double>((1ll << (bits - 1)) - 1ll);
            double v = static_cast<double>(s) / maxv;
            if (v < -1.0) v = -1.0;
            out[c] = static_cast<float>(v);
        } else if (d.type == NumericType::UINT) {
            out[c] = static_cast<float>(
                read_bits(p, d.bytes, off, bits));
        } else if (d.type == NumericType::SINT) {
            out[c] = static_cast<float>(static_cast<int32_t>(sign_extend(
                read_bits(p, d.bytes, off, bits), bits)));
        } else if (d.type == NumericType::UNORM) {
            const uint64_t raw = read_bits(p, d.bytes, off, bits);
            const double maxv = bits >= 32
                                    ? 4294967295.0
                                    : static_cast<double>((1ull << bits) - 1ull);
            out[c] = static_cast<float>(static_cast<double>(raw) / maxv);
        } else if (d.type == NumericType::USCALED) {
            out[c] = static_cast<float>(read_bits(p, d.bytes, off, bits));
        } else if (d.type == NumericType::SSCALED) {
            out[c] = static_cast<float>(static_cast<int32_t>(sign_extend(
                read_bits(p, d.bytes, off, bits), bits)));
        }
    }
    // B4G4R4A4 has all four components but present-bit marker is 4.
    if (d.format == VK_FORMAT_B4G4R4A4_UNORM_PACK16 ||
        d.format == VK_FORMAT_R5G6B5_UNORM_PACK16 ||
        d.format == VK_FORMAT_A1R5G5B5_UNORM_PACK16) {
        if (d.format == VK_FORMAT_R5G6B5_UNORM_PACK16) out[3] = 1.0f;
    }
}

void decode_f32(VkFormat format, const uint8_t* texel, float out[4]) {
    const FormatDesc* d = find_format(format);
    if (!d) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    decode_impl(texel, *d, out, false);
}

void decode_buffer_f32(VkFormat format, const uint8_t* texel, float out[4]) {
    const FormatDesc* d = find_format(format);
    if (!d) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    decode_impl(texel, *d, out, true);
}

void decode_buffer_u32(VkFormat format, const uint8_t* texel,
                       uint32_t out[4]) {
    const FormatDesc* d = find_format(format);
    if (!d) {
        decode_u32(format, texel, out);
        return;
    }
    if (d->host_swapped_bgra) {
        uint8_t tmp[16];
        std::memcpy(tmp, texel, d->bytes);
        std::swap(tmp[0], tmp[2]);
        decode_u32(format, tmp, out);
        return;
    }
    decode_u32(format, texel, out);
}

void decode_buffer_s32(VkFormat format, const uint8_t* texel,
                       int32_t out[4]) {
    const FormatDesc* d = find_format(format);
    if (!d) {
        decode_s32(format, texel, out);
        return;
    }
    if (d->host_swapped_bgra) {
        uint8_t tmp[16];
        std::memcpy(tmp, texel, d->bytes);
        std::swap(tmp[0], tmp[2]);
        decode_s32(format, tmp, out);
        return;
    }
    decode_s32(format, texel, out);
}

void encode_f32(VkFormat format, const float in[4], uint8_t* texel) {
    const FormatDesc* d = find_format(format);
    if (!d) return;
    if (d->special == SpecialLayout::PackedB10G11R11) {
        encode_b10g11r11(in, texel);
        return;
    }
    if (d->special == SpecialLayout::PackedE5B9G9R9) {
        encode_e5b9g9r9(in, texel);
        return;
    }
    std::memset(texel, 0, d->bytes);
    for (int c = 0; c < 4; ++c) {
        const uint32_t bits = d->component_bits[c];
        if (bits == 0) continue;
        const uint32_t off = d->component_offset[c];
        if (d->type == NumericType::SFLOAT) {
            if (bits == 16) {
                const uint16_t h = float_to_half(in[c]);
                write_bits(texel, d->bytes, off, 16, h);
            } else if (bits == 32) {
                uint32_t raw = 0;
                std::memcpy(&raw, &in[c], 4);
                write_bits(texel, d->bytes, off, 32, raw);
            }
        } else if (d->type == NumericType::SRGB && c < 3) {
            const uint8_t code = srgb_encode_linear(in[c]);
            write_bits(texel, d->bytes, off, 8, code);
        } else if (d->type == NumericType::SRGB) {
            // sRGB alpha is linear UNORM8 (no sRGB transfer function).
            const uint32_t v = unorm_bits(in[c], bits);
            write_bits(texel, d->bytes, off, bits, v);
        } else if (d->type == NumericType::SNORM) {
            const int32_t v = snorm_bits(in[c], bits);
            uint64_t raw = 0;
            const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
            raw = static_cast<uint64_t>(v) & mask;
            write_bits(texel, d->bytes, off, bits, raw);
        } else if (d->type == NumericType::UINT) {
            const uint32_t v = unorm_bits(std::max(0.0f, in[c]), bits);
            write_bits(texel, d->bytes, off, bits, v);
        } else if (d->type == NumericType::SINT) {
            const int64_t lim = bits >= 32 ? 0x7fffffffll
                                           : ((1ll << (bits - 1)) - 1ll);
            const int64_t lo = bits >= 32 ? -0x80000000ll
                                          : -(1ll << (bits - 1));
            double x = std::isnan(in[c]) ? 0.0 : std::llround(in[c]);
            if (x < lo) x = static_cast<double>(lo);
            if (x > lim) x = static_cast<double>(lim);
            const uint64_t raw = static_cast<uint64_t>(
                                     static_cast<int64_t>(x)) &
                                 (bits >= 64 ? ~0ull
                                             : ((1ull << bits) - 1ull));
            write_bits(texel, d->bytes, off, bits, raw);
        } else if (d->type == NumericType::UNORM) {
            const uint32_t v = unorm_bits(in[c], bits);
            write_bits(texel, d->bytes, off, bits, v);
        } else if (d->type == NumericType::USCALED ||
                   d->type == NumericType::SSCALED) {
            const double x = std::isnan(in[c]) ? 0.0 : std::llround(in[c]);
            const uint64_t raw = static_cast<uint64_t>(static_cast<int64_t>(x)) &
                                 (bits >= 64 ? ~0ull
                                             : ((1ull << bits) - 1ull));
            write_bits(texel, d->bytes, off, bits, raw);
        }
    }
}

void encode_u32(VkFormat format, const uint32_t in[4], uint8_t* texel) {
    const FormatDesc* d = find_format(format);
    if (!d) return;
    std::memset(texel, 0, d->bytes);
    if (d->special != SpecialLayout::None) {
        float f[4] = {static_cast<float>(in[0]), static_cast<float>(in[1]),
                      static_cast<float>(in[2]), static_cast<float>(in[3])};
        encode_f32(format, f, texel);
        return;
    }
    for (int c = 0; c < 4; ++c) {
        const uint32_t bits = d->component_bits[c];
        if (bits == 0) continue;
        uint64_t raw = in[c];
        if (bits < 32)
            raw &= (1ull << bits) - 1ull;
        else if (bits == 32)
            raw &= 0xffffffffull;
        write_bits(texel, d->bytes, d->component_offset[c], bits, raw);
    }
}

void encode_s32(VkFormat format, const int32_t in[4], uint8_t* texel) {
    const FormatDesc* d = find_format(format);
    if (!d) return;
    std::memset(texel, 0, d->bytes);
    if (d->special != SpecialLayout::None) {
        float f[4] = {static_cast<float>(in[0]), static_cast<float>(in[1]),
                      static_cast<float>(in[2]), static_cast<float>(in[3])};
        encode_f32(format, f, texel);
        return;
    }
    for (int c = 0; c < 4; ++c) {
        const uint32_t bits = d->component_bits[c];
        if (bits == 0) continue;
        uint64_t raw = static_cast<uint64_t>(static_cast<int64_t>(in[c]));
        if (bits < 64)
            raw &= (1ull << bits) - 1ull;
        write_bits(texel, d->bytes, d->component_offset[c], bits, raw);
    }
}

void encode_clear_color(VkFormat format, const VkClearColorValue& value,
                        uint8_t* texel) {
    const FormatDesc* d = find_format(format);
    if (!d) return;
    if (d->type == NumericType::UINT) {
        const uint32_t in[4] = {value.uint32[0], value.uint32[1],
                                value.uint32[2], value.uint32[3]};
        encode_u32(format, in, texel);
    } else if (d->type == NumericType::SINT) {
        const int32_t in[4] = {value.int32[0], value.int32[1],
                               value.int32[2], value.int32[3]};
        encode_s32(format, in, texel);
    } else {
        float in[4] = {value.float32[0], value.float32[1], value.float32[2],
                       value.float32[3]};
        if (d->type == NumericType::SRGB) {
            // Clear color is linear; encode handles sRGB conversion.
        }
        encode_f32(format, in, texel);
    }
}

float srgb_decode_u8(uint8_t code) {
    float f = 0.0f;
    const uint32_t bits = aurora::tex::kSrgb8ToLinearBits[code];
    std::memcpy(&f, &bits, 4);
    return f;
}

uint8_t srgb_encode_linear(float linear) {
    return srgb_encode16(unorm16(linear));
}


uint32_t storage_abi_format(VkFormat format) {
    using namespace aurora::abi;
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            return STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
        case VK_FORMAT_B8G8R8A8_UNORM:
            return STORAGE_IMAGE_FORMAT_BGRA8_UNORM;
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
            return STORAGE_IMAGE_FORMAT_RGBA8_SNORM;
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
            return STORAGE_IMAGE_FORMAT_RGBA8_UINT;
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
            return STORAGE_IMAGE_FORMAT_RGBA8_SINT;
        case VK_FORMAT_R8_UNORM:
            return STORAGE_IMAGE_FORMAT_R8_UNORM;
        case VK_FORMAT_R8_SNORM:
            return STORAGE_IMAGE_FORMAT_R8_SNORM;
        case VK_FORMAT_R8_UINT:
            return STORAGE_IMAGE_FORMAT_R8_UINT;
        case VK_FORMAT_R8_SINT:
            return STORAGE_IMAGE_FORMAT_R8_SINT;
        case VK_FORMAT_R8G8_UNORM:
            return STORAGE_IMAGE_FORMAT_RG8_UNORM;
        case VK_FORMAT_R8G8_SNORM:
            return STORAGE_IMAGE_FORMAT_RG8_SNORM;
        case VK_FORMAT_R8G8_UINT:
            return STORAGE_IMAGE_FORMAT_RG8_UINT;
        case VK_FORMAT_R8G8_SINT:
            return STORAGE_IMAGE_FORMAT_RG8_SINT;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            return STORAGE_IMAGE_FORMAT_A2B10G10R10_UNORM;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            return STORAGE_IMAGE_FORMAT_A2B10G10R10_UINT;
        case VK_FORMAT_R16_UINT:
            return STORAGE_IMAGE_FORMAT_R16_UINT;
        case VK_FORMAT_R16_SINT:
            return STORAGE_IMAGE_FORMAT_R16_SINT;
        case VK_FORMAT_R16_SFLOAT:
            return STORAGE_IMAGE_FORMAT_R16_SFLOAT;
        case VK_FORMAT_R16G16_UINT:
            return STORAGE_IMAGE_FORMAT_RG16_UINT;
        case VK_FORMAT_R16G16_SINT:
            return STORAGE_IMAGE_FORMAT_RG16_SINT;
        case VK_FORMAT_R16G16_SFLOAT:
            return STORAGE_IMAGE_FORMAT_RG16_SFLOAT;
        case VK_FORMAT_R16G16B16A16_UINT:
            return STORAGE_IMAGE_FORMAT_RGBA16_UINT;
        case VK_FORMAT_R16G16B16A16_SINT:
            return STORAGE_IMAGE_FORMAT_RGBA16_SINT;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            return STORAGE_IMAGE_FORMAT_RGBA16F;
        case VK_FORMAT_R32_UINT:
            return STORAGE_IMAGE_FORMAT_R32_UINT;
        case VK_FORMAT_R32_SINT:
            return STORAGE_IMAGE_FORMAT_R32_SINT;
        case VK_FORMAT_R32_SFLOAT:
            return STORAGE_IMAGE_FORMAT_R32_SFLOAT;
        case VK_FORMAT_R32G32_UINT:
            return STORAGE_IMAGE_FORMAT_RG32_UINT;
        case VK_FORMAT_R32G32_SINT:
            return STORAGE_IMAGE_FORMAT_RG32_SINT;
        case VK_FORMAT_R32G32_SFLOAT:
            return STORAGE_IMAGE_FORMAT_RG32_SFLOAT;
        case VK_FORMAT_R32G32B32A32_UINT:
            return STORAGE_IMAGE_FORMAT_RGBA32_UINT;
        case VK_FORMAT_R32G32B32A32_SINT:
            return STORAGE_IMAGE_FORMAT_RGBA32_SINT;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return STORAGE_IMAGE_FORMAT_RGBA32_SFLOAT;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            return STORAGE_IMAGE_FORMAT_B10G11R11_UFLOAT;
        default:
            return std::numeric_limits<uint32_t>::max();
    }
}


uint32_t texel_format_meta(VkFormat format) {
    struct Meta {
        uint32_t type;
        uint32_t widths[4];
        uint32_t swap;
    };
    Meta m{0, {0, 0, 0, 0}, 0};
    auto set = [&](uint32_t type, uint32_t r, uint32_t g, uint32_t b,
                   uint32_t a, uint32_t swap = 0) {
        m.type = type;
        m.widths[0] = r;
        m.widths[1] = g;
        m.widths[2] = b;
        m.widths[3] = a;
        m.swap = swap;
    };
    switch (format) {
        case VK_FORMAT_R8_UNORM: set(0, 8, 0, 0, 0); break;
        case VK_FORMAT_R8_SNORM: set(1, 8, 0, 0, 0); break;
        case VK_FORMAT_R8_UINT: set(2, 8, 0, 0, 0); break;
        case VK_FORMAT_R8_SINT: set(3, 8, 0, 0, 0); break;
        case VK_FORMAT_R8G8_UNORM: set(0, 8, 8, 0, 0); break;
        case VK_FORMAT_R8G8_SNORM: set(1, 8, 8, 0, 0); break;
        case VK_FORMAT_R8G8_UINT: set(2, 8, 8, 0, 0); break;
        case VK_FORMAT_R8G8_SINT: set(3, 8, 8, 0, 0); break;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            set(0, 8, 8, 8, 8); break;
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
            set(1, 8, 8, 8, 8); break;
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
            set(2, 8, 8, 8, 8); break;
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
            set(3, 8, 8, 8, 8); break;
        case VK_FORMAT_B8G8R8A8_UNORM:
            set(0, 8, 8, 8, 8, 1); break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            set(0, 10, 10, 10, 2); break;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            set(2, 10, 10, 10, 2); break;
        case VK_FORMAT_R16_UINT: set(2, 16, 0, 0, 0); break;
        case VK_FORMAT_R16_SINT: set(3, 16, 0, 0, 0); break;
        case VK_FORMAT_R16_SFLOAT: set(4, 16, 0, 0, 0); break;
        case VK_FORMAT_R16G16_UINT: set(2, 16, 16, 0, 0); break;
        case VK_FORMAT_R16G16_SINT: set(3, 16, 16, 0, 0); break;
        case VK_FORMAT_R16G16_SFLOAT: set(4, 16, 16, 0, 0); break;
        case VK_FORMAT_R16G16B16A16_UINT: set(2, 16, 16, 16, 16); break;
        case VK_FORMAT_R16G16B16A16_SINT: set(3, 16, 16, 16, 16); break;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            set(4, 16, 16, 16, 16); break;
        case VK_FORMAT_R32_UINT: set(2, 32, 0, 0, 0); break;
        case VK_FORMAT_R32_SINT: set(3, 32, 0, 0, 0); break;
        case VK_FORMAT_R32_SFLOAT: set(4, 32, 0, 0, 0); break;
        case VK_FORMAT_R32G32_UINT: set(2, 32, 32, 0, 0); break;
        case VK_FORMAT_R32G32_SINT: set(3, 32, 32, 0, 0); break;
        case VK_FORMAT_R32G32_SFLOAT: set(4, 32, 32, 0, 0); break;
        case VK_FORMAT_R32G32B32A32_UINT:
            set(2, 32, 32, 32, 32); break;
        case VK_FORMAT_R32G32B32A32_SINT:
            set(3, 32, 32, 32, 32); break;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            set(4, 32, 32, 32, 32); break;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            set(5, 11, 11, 10, 0); break;
        default: break;
    }
    uint32_t meta = m.widths[0] | (m.widths[1] << 6) |
                    (m.widths[2] << 12) | (m.widths[3] << 18) |
                    ((m.type & 0xFu) << 24) | ((m.swap & 1u) << 28);
    return meta;
}

}  // namespace fmt
}  // namespace aurora
