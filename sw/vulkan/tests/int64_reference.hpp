// Shared 64-bit integer reference formulas and raw SPIR-V helper modules for
// the LLVM compiler and RTL SimBackend differential tests.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

namespace aurora_i64_test {

inline uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

inline float bits_f32(uint32_t b) {
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline uint32_t u64_to_f32_bits(uint64_t x) {
    if (x == 0) return 0;
    uint32_t p = 63u - static_cast<uint32_t>(__builtin_clzll(x));
    if (p <= 23u) {
        const uint64_t mant = (x << (23u - p)) & 0x7FFFFFull;
        return ((127u + p) << 23) | static_cast<uint32_t>(mant);
    }
    const uint32_t sh = p - 23u;
    uint64_t keep = x >> sh;
    const uint64_t rem = x & ((uint64_t{1} << sh) - 1);
    const uint64_t half = uint64_t{1} << (sh - 1u);
    if (rem > half || (rem == half && (keep & 1u))) ++keep;
    if (keep >= (uint64_t{1} << 24)) {
        keep >>= 1;
        ++p;
    }
    return ((127u + p) << 23) |
           static_cast<uint32_t>(keep & 0x7FFFFFull);
}

inline uint32_t s64_to_f32_bits(int64_t x) {
    if (x >= 0) return u64_to_f32_bits(static_cast<uint64_t>(x));
    const uint64_t mag =
        uint64_t{0} - static_cast<uint64_t>(x);
    return u64_to_f32_bits(mag) | 0x80000000u;
}

inline uint64_t f32_to_u64_sat(uint32_t b) {
    const float f = bits_f32(b);
    if (std::isnan(f) || f <= 0.0f) return 0;
    if (std::isinf(f)) return std::numeric_limits<uint64_t>::max();
    const float limit = 18446744073709551616.0f;  // 2^64
    if (f >= limit) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(f);
}

inline int64_t f32_to_i64_sat(uint32_t b) {
    const float f = bits_f32(b);
    if (std::isnan(f)) return 0;
    const float pos_limit = 9223372036854775808.0f;  // 2^63
    const float neg_limit = -9223372036854775808.0f;
    if (std::isinf(f))
        return f > 0.0f ? std::numeric_limits<int64_t>::max()
                        : std::numeric_limits<int64_t>::min();
    if (f >= pos_limit) return std::numeric_limits<int64_t>::max();
    if (f <= neg_limit) return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(f);
}

inline int64_t find_lsb64(uint64_t x) {
    if (x == 0) return -1;
    return static_cast<int64_t>(__builtin_ctzll(x));
}

inline int64_t find_msb_u64(uint64_t x) {
    if (x == 0) return -1;
    return 63 - static_cast<int64_t>(__builtin_clzll(x));
}

inline int64_t find_msb_s64(int64_t x) {
    if (x == 0 || x == -1) return -1;
    const uint64_t y = x < 0 ? ~static_cast<uint64_t>(x)
                             : static_cast<uint64_t>(x);
    return find_msb_u64(y);
}

// Reference model for int64_ops.comp: each invocation reads a pair
// (v[2i]^seed, v[2i+1]) and writes 20 results starting at word 64+20i.
inline void compute_ops_expected(uint64_t raw_a, uint64_t b, uint64_t seed,
                                 uint64_t out[20]) {
    const uint64_t a = raw_a ^ seed;
    const int64_t sa = static_cast<int64_t>(a);
    const int64_t sb = static_cast<int64_t>(b);
    out[0] = a > b ? a : b;
    out[1] = a < b ? a : b;
    out[2] = static_cast<uint64_t>(sa > sb ? sa : sb);
    out[3] = static_cast<uint64_t>(sa < sb ? sa : sb);
    const uint64_t clamped = (a > b ? a : b) < 5u ? (a > b ? a : b) : 5u;
    out[4] = clamped;
    const int64_t smax = sa > sb ? sa : sb;
    const int64_t sclamped = smax < 5 ? smax : 5;
    out[5] = static_cast<uint64_t>(sclamped);
    const uint64_t abs_sa =
        sa < 0 ? uint64_t{0} - static_cast<uint64_t>(sa)
               : static_cast<uint64_t>(sa);
    out[6] = abs_sa;
    out[7] = static_cast<uint64_t>(__builtin_popcountll(a));
    out[8] = static_cast<uint64_t>(find_lsb64(a));
    out[9] = static_cast<uint64_t>(find_msb_u64(a));
    out[10] = static_cast<uint64_t>(find_msb_s64(sa));
    const uint32_t c = static_cast<uint32_t>(b) & 63u;
    const uint32_t inv = (64u - c) & 63u;
    out[11] = (a << c) | (a >> inv);
    out[12] = (a >> c) | (a << inv);
    out[13] = static_cast<uint64_t>(u64_to_f32_bits(a));
    out[14] = static_cast<uint64_t>(s64_to_f32_bits(sa));
    out[15] = f32_to_u64_sat(static_cast<uint32_t>(b));
    out[16] = static_cast<uint64_t>(
        f32_to_i64_sat(static_cast<uint32_t>(b)));
    out[17] = a + b;
    out[18] = b + a;
    out[19] = (a > b ? a : b) ^ static_cast<uint64_t>(sa < sb ? sa : sb);
}

inline uint64_t next_rand64(uint64_t* state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

// Fill v[0..63] with 32 directed input pairs covering signed/unsigned
// extremes, conversion rounding/saturation boundaries and every rotate count.
inline void fill_directed_inputs(uint64_t v[64]) {
    static const uint64_t a_vals[16] = {
        0ull,
        1ull,
        0x8000000000000000ull,
        0x7FFFFFFFFFFFFFFFull,
        0xFFFFFFFFFFFFFFFFull,
        0x5555555555555555ull,
        0xAAAAAAAAAAAAAAAAull,
        0x0000000100000000ull,
        0x0000000100000001ull,
        0x0000000001000000ull,
        0x0000000001000001ull,
        0x0000000001000002ull,
        0x0000000001000003ull,
        0x123456789ABCDEF0ull,
        0xFEDCBA9876543210ull,
        0x0000FFFF0000FFFFull,
    };
    static const uint32_t b_bits[16] = {
        0x00000000u,  // +0.0
        0x80000000u,  // -0.0
        0x3F800000u,  // 1.0
        0xBF800000u,  // -1.0
        0x3FC00000u,  // 1.5
        0xBFC00000u,  // -1.5
        0x5F000000u,  // 2^63
        0xDF000000u,  // -2^63
        0x5F7FFFFFu,  // max binary32 below 2^64
        0x5F800000u,  // 2^64 (unsigned saturation)
        0x7F800000u,  // +inf
        0xFF800000u,  // -inf
        0x7FC00000u,  // NaN
        0x00000001u,  // tiny subnormal
        0x4F000000u,  // 2^31
        0xCF000000u,  // -2^31
    };
    for (uint32_t i = 0; i < 32; ++i) {
        const uint64_t a = a_vals[i % 16] ^
                           (static_cast<uint64_t>(i) << (i & 1 ? 40 : 0));
        const uint64_t b =
            (static_cast<uint64_t>(i + 1u) << 32) | b_bits[i % 16];
        v[2u * i] = a;
        v[2u * i + 1u] = b;
    }
}

inline void fill_random_inputs(uint64_t seed, uint64_t v[64]) {
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < 32; ++i) {
        v[2u * i] = next_rand64(&state);
        v[2u * i + 1u] = next_rand64(&state);
    }
}

// Raw SPIR-V module exercising OpIAddCarry, OpISubBorrow, OpUMulExtended,
// OpSMulExtended, OpBitFieldInsert/UExtract/SExtract, OpBitReverse and
// OpBitCount for 64-bit integer values.  Inputs are v[0], v[1]; results are
// written to v[2]..v[14].
inline std::vector<uint8_t> extended_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010600u, 0u, 300u, 0u};
    ins(17, {1});   // OpCapability Shader
    ins(17, {11});  // OpCapability Int64
    ins(14, {0, 1});
    ins(15, {5, 12, 0x6e69616du, 0, 13});  // entry "main", interface %buf
    ins(16, {12, 17, 1, 1, 1});
    ins(71, {6, 6, 8});       // OpDecorate %arr ArrayStride 8
    ins(72, {5, 0, 35, 0});   // member 0 Offset 0
    ins(71, {13, 34, 0});     // DescriptorSet 0
    ins(71, {13, 33, 0});     // Binding 0
    ins(19, {1});             // void
    ins(33, {2, 1});          // function type
    ins(21, {3, 64, 0});      // u64
    ins(21, {4, 64, 1});      // long
    ins(21, {10, 32, 1});     // int
    ins(21, {11, 32, 0});     // uint
    ins(29, {6, 3});          // runtime array u64
    ins(30, {5, 6});          // block struct
    ins(30, {8, 3, 3});       // S {u64, u64}
    ins(30, {9, 4, 4});       // S2 {long, long}
    ins(32, {7, 12, 5});      // ptr StorageBuffer block
    ins(32, {14, 12, 3});     // ptr StorageBuffer u64
    ins(43, {11, 20, 0});     // constant 0
    for (uint32_t i = 1; i < 80; ++i) ins(43, {11, 20u + i, i});
    ins(59, {7, 13, 12});     // OpVariable %buf StorageBuffer
    ins(54, {1, 12, 0, 2});   // OpFunction main
    ins(248, {250});          // OpLabel
    uint32_t p = 100;
    auto nid = [&]() { return p++; };
    auto load = [&](uint32_t index, uint32_t* val) {
        const uint32_t ptr = nid();
        ins(65, {14, ptr, 13, 20, 20u + index});
        *val = nid();
        ins(61, {3, *val, ptr});
    };
    auto store = [&](uint32_t val, uint32_t index) {
        const uint32_t ptr = nid();
        ins(65, {14, ptr, 13, 20, 20u + index});
        ins(62, {ptr, val});
    };
    auto extract = [&](uint32_t res, uint32_t ty, uint32_t idx) {
        const uint32_t e = nid();
        ins(81, {ty, e, res, idx});
        return e;
    };
    uint32_t va = 0, vb = 0;
    load(0, &va);
    load(1, &vb);
    {
        const uint32_t r = nid();
        ins(149, {8, r, va, vb});
        store(extract(r, 3, 0), 2);
        store(extract(r, 3, 1), 3);
    }
    {
        const uint32_t r = nid();
        ins(150, {8, r, va, vb});
        store(extract(r, 3, 0), 4);
        store(extract(r, 3, 1), 5);
    }
    {
        const uint32_t r = nid();
        ins(151, {8, r, va, vb});
        store(extract(r, 3, 0), 6);
        store(extract(r, 3, 1), 7);
    }
    const uint32_t sa = nid();
    ins(124, {4, sa, va});
    const uint32_t sb = nid();
    ins(124, {4, sb, vb});
    {
        const uint32_t r = nid();
        ins(152, {9, r, sa, sb});
        const uint32_t lo = extract(r, 4, 0);
        const uint32_t lou = nid();
        ins(124, {3, lou, lo});
        store(lou, 8);
        const uint32_t hi = extract(r, 4, 1);
        const uint32_t hiu = nid();
        ins(124, {3, hiu, hi});
        store(hiu, 9);
    }
    {
        const uint32_t r = nid();
        ins(201, {3, r, va, vb, 20 + 5, 20 + 7});
        store(r, 10);
    }
    {
        const uint32_t r = nid();
        ins(203, {3, r, va, 20 + 7, 20 + 13});
        store(r, 11);
    }
    {
        const uint32_t r = nid();
        ins(202, {4, r, sa, 20 + 7, 20 + 13});
        const uint32_t ru = nid();
        ins(124, {3, ru, r});
        store(ru, 12);
    }
    {
        const uint32_t r = nid();
        ins(204, {3, r, va});
        store(r, 13);
    }
    {
        const uint32_t r = nid();
        ins(205, {3, r, va});
        store(r, 14);
    }
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

// Raw SPIR-V module with a 64-bit OpSwitch selector; the front-end must
// reject it loudly (uniform 32-bit switch lowering is the supported subset).
inline std::vector<uint8_t> switch64_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010600u, 0u, 64u, 0u};
    ins(17, {1});  // Shader
    ins(17, {11});  // Int64
    ins(14, {0, 1});
    ins(15, {5, 6, 0x6e69616du, 0});  // entry "main"
    ins(16, {6, 17, 1, 1, 1});
    ins(19, {1});       // void
    ins(33, {2, 1});    // function type
    ins(21, {3, 64, 0});  // u64
    ins(43, {3, 5, 1, 0});  // constant 1
    ins(54, {1, 6, 0, 2});  // OpFunction main
    ins(248, {10});     // entry label
    ins(251, {5, 14, 1, 15});  // OpSwitch selector, default, case
    ins(248, {14});
    ins(253, {});
    ins(248, {15});
    ins(253, {});
    ins(56, {});
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

inline void extended_expected(uint64_t a, uint64_t b, uint64_t out[13]) {
    const int64_t sa = static_cast<int64_t>(a);
    const int64_t sb = static_cast<int64_t>(b);
    out[0] = a + b;
    out[1] = a + b < a ? 1u : 0u;
    out[2] = a - b;
    out[3] = a < b ? 1u : 0u;
    out[4] = a * b;
    __extension__ typedef unsigned __int128 u128;
    __extension__ typedef __int128 i128;
    const u128 up = static_cast<u128>(a) * b;
    out[5] = static_cast<uint64_t>(up >> 64);
    const i128 sp = static_cast<i128>(sa) * sb;
    out[6] = static_cast<uint64_t>(sp);
    out[7] = static_cast<uint64_t>(static_cast<u128>(sp) >> 64);
    const uint64_t mask = ((uint64_t{1} << 7) - 1) << 5;
    out[8] = (a & ~mask) | ((b << 5) & mask);
    out[9] = (a >> 7) & ((uint64_t{1} << 13) - 1);
    uint64_t se = (a >> 7) & ((uint64_t{1} << 13) - 1);
    if (se & (uint64_t{1} << 12)) se |= ~((uint64_t{1} << 13) - 1);
    out[10] = se;
    uint64_t rev = 0;
    for (int bit = 0; bit < 64; ++bit)
        if ((a >> bit) & 1u) rev |= uint64_t{1} << (63 - bit);
    out[11] = rev;
    out[12] = static_cast<uint64_t>(__builtin_popcountll(a));
}

}  // namespace aurora_i64_test
