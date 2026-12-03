// Orchestration for the opt-in AURORA_VK_COMPILER=llvm path.
#include <string>

#include "aurora/compiler_llvm.hpp"
#include "llvm_backend.hpp"

namespace aurora {
namespace {

// mem2reg promotes the Function-storage allocas emitted by the front-end and
// exercises LLVM's SSA construction; instcombine and simplifycfg clean up the
// resulting IR before the AISA emitter consumes it.  `verify` is first so an
// invalid front-end emission fails with a parser/verifier diagnostic instead
// of silently reaching the backend.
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

    llvm_backend::BackendResult be =
        llvm_backend::llvm_ir_to_aisa(opt.output_ir, options);
    if (!be.ok) {
        out.result.error = "LLVM backend: " + be.error;
        return out;
    }

    CompileResult& r = out.result;
    r.ok = true;
    r.code = std::move(be.code);
    r.entry_pc = {0};
    r.smem_bytes = 0;
    r.num_gprs = 32;
    r.local_size[0] = fe.local_size[0];
    r.local_size[1] = fe.local_size[1];
    r.local_size[2] = fe.local_size[2];
    r.bindings = fe.bindings;
    r.listing = std::move(be.listing);
    r.warnings.push_back(
        "compiled through the LLVM bring-up path (LLVM-18.1.8 opt: " +
        std::string(kOptPasses) +
        "); coverage is the documented vecadd/SAXPY scalar subset, not the "
        "full legacy shader set");
    return out;
}

bool llvm_opt_available(std::string* opt_path, std::string* error) {
    return llvm_backend::find_opt(opt_path, error);
}

}  // namespace aurora
