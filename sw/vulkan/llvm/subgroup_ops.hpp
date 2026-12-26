// Shared subgroup/group-operation encoding between the SPIR-V front-end and
// the AISA LLVM backend.
//
// `Opcode` mirrors the op selector carried by @aurora.subgroup_reduce and
// @aurora.subgroup_reduce64.  The identity values are the neutral element for
// each reduction at the subgroup's result width.
#pragma once

#include <cstdint>

namespace aurora {
namespace subgroup_ops {

enum Opcode : int {
    kAdd = 0,
    kSMin = 1,
    kSMax = 2,
    kBitwiseAnd = 3,
    kBitwiseOr = 4,
    kBitwiseXor = 5,
    kUMin = 6,
    kUMax = 7,
    kMul = 8,
    kFAdd = 9,
    kFMin = 10,
    kFMax = 11,
    kFMul = 12,
    // Signed narrow scan reductions whose identity must match the SPIR-V
    // result width (int8/int16 min/max identity) rather than a truncated
    // 32-bit sentinel.
    kSMin8 = 13,
    kSMax8 = 14,
    kSMin16 = 15,
    kSMax16 = 16,
    kOpcodeCount = 17,
};

inline constexpr bool is_integer_op(int op) {
    return op >= kAdd && op <= kMul;
}

inline constexpr uint32_t identity_bits32(int op) {
    switch (op) {
        case kAdd: return 0u;
        case kSMin: return 0x7FFFFFFFu;
        case kSMax: return 0x80000000u;
        case kBitwiseAnd: return 0xFFFFFFFFu;
        case kBitwiseOr: return 0u;
        case kBitwiseXor: return 0u;
        case kUMin: return 0xFFFFFFFFu;
        case kUMax: return 0u;
        case kMul: return 1u;
        case kFAdd: return 0u;
        case kFMin: return 0x7F800000u;   // +inf
        case kFMax: return 0xFF800000u;   // -inf
        case kFMul: return 0x3F800000u;   // 1.0f
        case kSMin8: return 0x0000007Fu;
        case kSMax8: return 0xFFFFFF80u;
        case kSMin16: return 0x00007FFFu;
        case kSMax16: return 0xFFFF8000u;
        default: return 0u;
    }
}

inline constexpr uint64_t identity_bits64(int op) {
    switch (op) {
        case kAdd: return 0ull;
        case kSMin: return 0x7FFFFFFFFFFFFFFFull;
        case kSMax: return 0x8000000000000000ull;
        case kBitwiseAnd: return ~0ull;
        case kBitwiseOr: return 0ull;
        case kBitwiseXor: return 0ull;
        case kUMin: return ~0ull;
        case kUMax: return 0ull;
        case kMul: return 1ull;
        default: return 0ull;
    }
}

}  // namespace subgroup_ops
}  // namespace aurora
