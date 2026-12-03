// Internal interfaces of the LLVM bring-up compiler.
//
// Split so the pipeline is testable in isolation:
//
//   spirv_to_llvm()   minimal SPIR-V -> LLVM IR text (sw/vulkan/llvm/)
//   run_opt()         invoke the external LLVM 18 `opt` binary
//   llvm_ir_to_aisa() minimal LLVM IR text -> AISA words
//
// Only the public `aurora::compile_spirv_llvm` entry point is installed in
// include/aurora/compiler_llvm.hpp; everything here is private to this
// directory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "aurora/compiler.hpp"

namespace aurora {
namespace llvm_backend {

struct FrontendResult {
    bool ok = false;
    std::string error;
    std::string ir;                 // textual LLVM IR
    std::vector<BindingSlot> bindings;
    uint32_t local_size[3] = {1, 1, 1};
    std::string entry_name;         // SPIR-V entry point name
};

// Minimal SPIR-V reader + LLVM IR emitter.  `options.binding_offsets` is
// honoured (the ICD passes VkPipelineLayout slots); otherwise descriptor slots
// are assigned in ascending (set, binding) order starting at 0x100.
FrontendResult spirv_to_llvm(const uint8_t* data, size_t size,
                             const CompileOptions& options);

struct OptResult {
    bool ok = false;
    std::string error;
    std::string output_ir;
    std::string tool;
    std::string passes;
};

// Locates `opt` (AURORA_LLVM_OPT, AURORA_LLVM_DIR/bin/opt, the CMake default,
// then PATH).
bool find_opt(std::string* path, std::string* error);

// Runs `opt -passes=<passes> -S` over `ir`.  Returns the optimized IR.
OptResult run_opt(const std::string& ir, const std::string& passes);

struct BackendResult {
    bool ok = false;
    std::string error;
    std::vector<uint64_t> code;
    std::string listing;
};

// Lowers the tiny LLVM IR subset emitted by the front-end to AISA v1.
BackendResult llvm_ir_to_aisa(const std::string& ir,
                              const CompileOptions& options);

}  // namespace llvm_backend
}  // namespace aurora
