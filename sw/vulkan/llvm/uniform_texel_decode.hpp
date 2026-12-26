// Runtime format dispatch for uniform texel buffer fetches.
//
// Vulkan's samplerBuffer/usamplerBuffer/isamplerBuffer shaders only declare
// the sampled component type, not the VkBufferView format.  The bound view
// format is therefore carried in the storage-image descriptor FORMAT word and
// this helper emits an inline LLVM switch over that word that decodes every
// mandatory Vulkan 1.1 uniform texel buffer format.  All emitted operations
// are existing AISA ALU/LDG operations, so the same code runs on RefBackend
// and the RTL SimBackend.
#pragma once

#include <array>
#include <functional>
#include <string>

namespace aurora {
namespace llvm_backend {

struct UniformTexelDecodeIO {
    // Emit a temporary LLVM instruction and return its SSA value name.
    std::function<std::string(const std::string&)> tmp;
    // Emit an instruction line (two-space indented).
    std::function<void(const std::string&)> emit;
    // Emit raw text (labels).
    std::function<void(const std::string&)> raw;
    // Convert raw i16 half bits to i32 float bits.
    std::function<std::string(const std::string&)> f16_to_f32_bits;
    // Emit a raw texel load intrinsic call expression; signed_flag is used by
    // the b8/b16 load intrinsics.  Returns the SSA value name.
    std::function<std::string(const char* fn, int signed_flag)> load;
};

// Emits the dispatch at the current LLVM insertion point and returns the four
// decoded component SSA names.  `format_id` is the descriptor FORMAT SSA
// value and `tag` must be unique within the function for branch labels.
std::array<std::string, 4> emit_uniform_texel_fetch(
    const UniformTexelDecodeIO& io, bool int_result, bool int_signed,
    const std::string& format_id, const std::string& tag);

}  // namespace llvm_backend
}  // namespace aurora
