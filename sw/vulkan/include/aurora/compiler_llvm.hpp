// LLVM-based Vulkan shader compiler (G2 bring-up path).
//
// This is the opt-in `AURORA_VK_COMPILER=llvm` sibling of
// `aurora::compile_spirv` (the hand-written compiler in
// src/compiler/spirv2aisa.cpp).  The pipeline is:
//
//   SPIR-V --spirv_to_llvm--> LLVM IR --opt (LLVM 18)--> LLVM IR
//          --llvm_ir_to_aisa--> AISA words + metadata
//
// The SPIR-V front-end implements a deliberately small, documented subset
// (scalar 32-bit float/int compute kernels with storage buffers, push
// constants and a uniform guard branch).  It is not a replacement for
// SPIRV-LLVM-Translator; see docs/12-llvm-compiler.md for the exact status.
//
// The LLVM `opt` binary is located at run time (AURORA_LLVM_OPT,
// AURORA_LLVM_DIR, the configure-time default, then PATH).  No LLVM library
// is linked and nothing is downloaded at test time: when `opt` is absent the
// compiler returns a diagnostic and callers can fall back to legacy.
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

// Compiles a SPIR-V compute shader through the LLVM bring-up pipeline.
// Never throws; all failures are reported through `result.error`.
LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options = {});

// Selects the compiler through AURORA_VK_COMPILER.  The default (unset or
// "llvm") is the LLVM pipeline; "legacy" reaches the retired hand-written
// lowering only for differential/debug runs.  An unknown value is a loud
// compile error, never a silent fallback.
CompileResult compile_spirv_active(const uint8_t* data, size_t size,
                                   const CompileOptions& options = {});

// Resolves the LLVM `opt` binary without running it.  Returns true and sets
// *opt_path when found; otherwise returns false and sets *error to an
// actionable message.  `opt_path`/`error` may be null.
bool llvm_opt_available(std::string* opt_path, std::string* error);

}  // namespace aurora
