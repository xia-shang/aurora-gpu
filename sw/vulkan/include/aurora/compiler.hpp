// SPIR-V 1.x compute subset -> AISA v1 compiler.
//
// The compiler lowers a defined subset of SPIR-V compute shaders to AISA
// assembly.  Unsupported constructs fail with an explicit diagnostic; the
// caller (spirv2aisa CLI or the ICD) must surface that as
// VK_ERROR_INITIALIZATION_FAILED.  See sw/vulkan/README.md for the matrix.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace aurora {

struct BindingSlot {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t const_bank_offset = 0;
};

struct CompileOptions {
    // Explicit (descriptor set, binding) -> constant-bank slot byte offset.
    // The ICD builds this from VkPipelineLayout so a layout with unused
    // bindings still maps used ones correctly.  Empty means auto-assign slots
    // in ascending (set, binding) order.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> binding_offsets;
    // Emitting a branch whose condition is provably per-thread divergent is an
    // error instead of a warning.  The backend still faults on a divergent
    // branch at run time.
    bool reject_non_uniform_branches = false;
};

struct CompileResult {
    bool ok = false;
    std::string error;
    std::vector<std::string> warnings;
    std::vector<uint64_t> code;   // AISA words, entry at byte 0
    std::vector<uint32_t> entry_pc{0};
    uint32_t smem_bytes = 0;
    uint32_t num_gprs = 0;        // highest register index used + 1
    uint32_t local_size[3] = {1, 1, 1};
    std::vector<BindingSlot> bindings;
    std::string listing;          // address / word / disassembly
};

CompileResult compile_spirv(const uint8_t* data, size_t size,
                            const CompileOptions& options = {});

}  // namespace aurora
