// Orchestration for the AURORA_VK_COMPILER=llvm pipeline.
#include <cstdlib>
#include <cstring>
#include <string>

#include "aurora/compiler_llvm.hpp"
#include "llvm_backend.hpp"

namespace aurora {
namespace {

// mem2reg promotes the Function-storage allocas emitted by the front-end and
// builds SSA/loop phis; instcombine and simplifycfg canonicalise the address
// arithmetic before the AISA emitter consumes it.  LOOP-VECTORIZE/SLP are not
// run because the AISA backend consumes scalarised IR on purpose.
constexpr const char* kOptPasses =
    "verify,mem2reg,instcombine,simplifycfg";

}  // namespace

LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options) {
    LlvmCompileResult out;
    llvm_backend::FrontendResult fe =
        llvm_backend::spirv_to_llvm(data, size, options);
    out.spirv_ir = fe.ir;
    if (!fe.ok) {
        out.result.error = "LLVM front-end: " + fe.error;
        return out;
    }

    std::string opt_error;
    std::string opt_path;
    if (!llvm_backend::find_opt(&opt_path, &opt_error)) {
        out.result.error = opt_error;
        return out;
    }
    out.opt_path = opt_path;
    out.opt_passes = kOptPasses;
    llvm_backend::OptResult opt = llvm_backend::run_opt(fe.ir, kOptPasses);
    if (!opt.ok) {
        out.result.error = "LLVM opt: " + opt.error;
        return out;
    }
    out.optimized_ir = opt.output_ir;

    llvm_backend::BackendResult be = llvm_backend::llvm_ir_to_aisa(
        opt.output_ir, options, fe.graphics, fe.smem_bytes);
    if (!be.ok) {
        out.result.error = "LLVM backend: " + be.error;
        return out;
    }

    CompileResult& r = out.result;
    r.ok = true;
    r.code = std::move(be.code);
    r.entry_pc = {0};
    r.smem_bytes = fe.smem_bytes;
    r.num_gprs = 32;
    r.local_size[0] = fe.local_size[0];
    r.local_size[1] = fe.local_size[1];
    r.local_size[2] = fe.local_size[2];
    r.bindings = fe.bindings;
    r.graphics = fe.graphics;
    r.listing = std::move(be.listing);
    r.warnings.push_back(
        "compiled through the LLVM pipeline (LLVM-18.1.8 opt: " +
        std::string(kOptPasses) + "; AISA backend)");
    return out;
}

CompileResult compile_spirv_active(const uint8_t* data, size_t size,
                                   const CompileOptions& options) {
    const char* env = std::getenv("AURORA_VK_COMPILER");
    if (env && std::strcmp(env, "legacy") == 0)
        return compile_spirv(data, size, options);
    if (env && env[0] && std::strcmp(env, "llvm") != 0) {
        CompileResult r;
        r.error = std::string("AURORA_VK_COMPILER='") + env +
                  "' is not llvm|legacy";
        return r;
    }
    return compile_spirv_llvm(data, size, options).result;
}

bool llvm_opt_available(std::string* opt_path, std::string* error) {
    return llvm_backend::find_opt(opt_path, error);
}

}  // namespace aurora
