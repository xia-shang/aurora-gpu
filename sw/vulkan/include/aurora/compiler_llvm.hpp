// LLVM-based Vulkan shader compiler.
//
// This is the only shader compiler in the stack.  The pipeline is:
//
//   SPIR-V --spirv_to_llvm--> LLVM IR --opt (LLVM 18)--> LLVM IR
//          --llvm_ir_to_aisa--> AISA words + metadata
//
// The SPIR-V front-end covers every shader category the driver ships
// (compute, graphics, fp16/int8/dot, cooperative matrix); see
// docs/12-llvm-compiler.md for the exact IR/ops matrix.
//
// The LLVM `opt` binary is located at run time (AURORA_LLVM_OPT,
// AURORA_LLVM_DIR, the configure-time default, then PATH).  No LLVM library
// is linked and nothing is downloaded at test time.  When `opt` is absent the
// compiler returns an actionable diagnostic; there is no fallback compiler.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "aurora/compiler.hpp"

namespace aurora {

struct LlvmCompileResult {
    // AISA result; `result.ok == false` carries the diagnostic in
    // `result.error`.
    CompileResult result;
    // Intermediate artifacts, retained for tests and diagnostics.
    std::string spirv_ir;      // LLVM IR emitted by the SPIR-V front-end
    std::string optimized_ir;  // LLVM IR after `opt`
    std::string opt_path;      // resolved `opt` binary ("" when not found)
    std::string opt_passes;    // pass pipeline passed to opt
};

// Compiles a SPIR-V shader through the LLVM pipeline.
// Never throws; all failures are reported through `result.error`.
LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options = {});

// Validates the SPIR-V binary header used by Vulkan's shader-module creation
// path: word alignment, magic, supported SPIR-V version (1.0..1.6 with the
// Vulkan 1.1 SPIR-V 1.3 environment covered), bound and schema.  Does not
// compile or validate instruction-level constructs.  Returns false and sets
// *error on malformed input.
bool validate_spirv_header(const uint8_t* data, size_t size,
                           std::string* error = nullptr);

// Resolves the LLVM `opt` binary without running it.  Returns true and sets
// *opt_path when found; otherwise returns false and sets *error to an
// actionable message.  `opt_path`/`error` may be null.
bool llvm_opt_available(std::string* opt_path, std::string* error);

}  // namespace aurora
