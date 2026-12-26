// Vulkan 1.1 16-bit storage capability tracking and exact binary16 IR helpers.
//
// SPIR-V 16-bit storage support spans four capabilities
// (StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess,
// StoragePushConstant16 and StorageInputOutput16) plus the full arithmetic
// capabilities Int16/Float16.  This module keeps the capability validation
// and the required device-feature metadata out of the main SPIR-V reader.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace aurora {
namespace llvm_backend {

struct Storage16State {
    // Declared SPIR-V capabilities.
    bool int16_cap = false;
    bool float16_cap = false;
    bool storage_buffer_cap = false;
    bool uniform_storage_cap = false;
    bool push_constant_cap = false;
    bool input_output_cap = false;

    // Device features the module requires (declared capability or actual
    // 16-bit use in the corresponding storage class).
    bool uses_storage_buffer = false;
    bool uses_uniform_storage = false;
    bool uses_push_constant = false;
    bool uses_input_output = false;

    // Returns true if the capability is one of the 16-bit storage set or
    // Int16/Float16; unknown capabilities are left to the caller.
    bool handle_capability(uint32_t cap);

    bool any_16bit_storage_cap() const;
    bool allows_16bit_type() const;

    bool allow_int16_type(std::string* error) const;
    bool allow_float16_type(std::string* error) const;

    // Validates a variable's storage class against the declared 16-bit
    // capabilities (VUID-{refpage}-storageBuffer16BitAccess-06331 etc. and
    // SPIR-V capability rules) and records the required device feature.
    bool validate_variable_storage(uint32_t storage_class, bool has_int16,
                                   bool has_float16, uint32_t line_var_id,
                                   std::string* error);
};

// Emits exact IEEE binary16 -> binary32 bit conversion through integer ALU
// operations (the RTL FPU has no F2F.F16/F2F.F32 unit).  `h` is an i32 with
// the half bits in bits 15..0; the result is an i32 binary32 bit pattern.
std::string f16_to_f32_bits_ir(
    const std::string& h,
    const std::function<std::string(const std::string&)>& tmp);

// Emits exact binary32 -> IEEE binary16 bit conversion (round-to-nearest-even
// when `round_to_zero` is false, round-towards-zero otherwise, overflow to
// infinity, underflow to signed zero, canonical quiet NaN preserving sign).
// `fbits` is an i32 binary32 bit pattern; the result is an i32 with the half
// bits in bits 15..0.
std::string f32_to_f16_bits_ir(
    const std::string& fbits, bool round_to_zero,
    const std::function<std::string(const std::string&)>& tmp);

// Expands the opaque @aurora.f16_to_f32 / @aurora.f32_to_f16 /
// @aurora.f32_to_f16_rtz calls left by the SPIR-V front-end into the exact
// integer-ALU bit manipulation above.  Expansion runs after LLVM opt so the
// optimizer never sees the combined bit-manipulation chains (which trigger an
// LLVM 18 InstCombine non-fixpoint loop) while the AISA backend still receives
// portable integer IR with no F2F dependency.
std::string expand_storage16_intrinsics(const std::string& ir,
                                         std::string* error);

}  // namespace llvm_backend
}  // namespace aurora
