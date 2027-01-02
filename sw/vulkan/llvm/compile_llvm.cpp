// Orchestration for the LLVM shader compiler pipeline.
#include <cstdlib>
#include <fstream>
#include <string>

#include "aurora/compiler_llvm.hpp"
#include "llvm_backend.hpp"
#include "spirv_module.hpp"

namespace aurora {
namespace {

// mem2reg promotes the Function-storage allocas emitted by the front-end and
// builds SSA/loop phis; always-inline expands GLSL helper functions (SPIR-V
// OpFunctionCall) into @main because AISA has no call instruction; instcombine
// and simplifycfg canonicalise the address arithmetic before the AISA emitter
// consumes it.  LOOP-VECTORIZE/SLP are not run because the AISA backend
// consumes scalarised IR on purpose.  InstCombine's outer fixpoint loop is
// bounded to one iteration by default in LLVM 18, which aborts on the small
// set of generated shaders whose first round still exposes another combine
// opportunity; allow a few iterations so those reach a fixpoint.
constexpr const char* kOptPasses =
    "verify,always-inline,globaldce,sroa,mem2reg,instcombine<max-iterations=8>,simplifycfg,lowerswitch,sink";

}  // namespace

LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options) {
    LlvmCompileResult out;
    llvm_backend::FrontendResult fe =
        llvm_backend::spirv_to_llvm(data, size, options);
    out.spirv_ir = fe.ir;
    if (const char* dump = std::getenv("AURORA_LLVM_DUMP_DIR")) {
        if (dump[0] && !fe.ir.empty()) {
            std::ofstream f(std::string(dump) + "/frontend.ll",
                            std::ios::binary);
            f << fe.ir;
        }
    }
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
    // Pointer-value shaders often have loops guarded by a conditional
    // preheader or a selection merge that lands on a loop header.  Normalise
    // natural loops (dedicated preheaders/exits) so the structured divergence
    // lowering can open/close its mask-stack regions at unambiguous blocks.
    // Non-variable-pointer shaders keep the exact historical pass pipeline so
    // checked-in cycle contracts are unchanged.
    std::string passes = kOptPasses;
    if (fe.uses_variable_pointers_storage_buffer ||
        fe.uses_variable_pointers)
        passes += ",loop-simplify";
    out.opt_passes = passes;
    llvm_backend::OptResult opt = llvm_backend::run_opt(fe.ir, passes);
    if (!opt.ok) {
        out.result.error = "LLVM opt: " + opt.error;
        return out;
    }
    out.optimized_ir = opt.output_ir;
    if (const char* dump = std::getenv("AURORA_LLVM_DUMP_DIR")) {
        if (dump[0]) {
            std::ofstream f(std::string(dump) + "/optimized.ll",
                            std::ios::binary);
            f << opt.output_ir;
        }
    }

    // Leave @aurora.f16_to_f32, @aurora.f32_to_f16 and
    // @aurora.f32_to_f16_rtz as calls: the AISA backend lowers them to
    // integer ALU ops using scratch R24..R29 so the RTL needs no FP16 F2F
    // unit and no temporary-hold SSA chain is emitted around each call.  The
    // front-end declarations remain valid (the backend skips `declare`
    // lines); the direct inline bit-sequence helpers in storage16.cpp remain
    // in use by storage-image and subgroup consumers.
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
    r.num_lanes = options.wave64 ? 64 : 32;
    r.local_size[0] = fe.local_size[0];
    r.local_size[1] = fe.local_size[1];
    r.local_size[2] = fe.local_size[2];
    r.bindings = fe.bindings;
    r.sampled_image_pairs = fe.sampled_image_pairs;
    r.graphics = fe.graphics;
    r.uses_bda = fe.uses_bda;
    r.uses_variable_pointers_storage_buffer =
        fe.uses_variable_pointers_storage_buffer;
    r.uses_variable_pointers = fe.uses_variable_pointers;
    r.uses_storage_buffer_16bit_access =
        fe.uses_storage_buffer_16bit_access;
    r.uses_uniform_and_storage_buffer_16bit_access =
        fe.uses_uniform_and_storage_buffer_16bit_access;
    r.uses_storage_push_constant_16 = fe.uses_storage_push_constant_16;
    r.uses_storage_input_output_16 = fe.uses_storage_input_output_16;
    r.uses_int16_capability = fe.uses_int16_capability;
    r.uses_float16_capability = fe.uses_float16_capability;
    r.uses_int8_capability = fe.uses_int8_capability;
    r.uses_int64_buffer_atomics = fe.uses_int64_buffer_atomics;
    r.uses_int64_shared_atomics = fe.uses_int64_shared_atomics;
    r.uses_float32_buffer_atomics = fe.uses_float32_buffer_atomics;
    r.uses_float32_buffer_atomic_add = fe.uses_float32_buffer_atomic_add;
    r.uses_float32_buffer_atomic_minmax =
        fe.uses_float32_buffer_atomic_minmax;
    r.uses_float32_shared_atomics = fe.uses_float32_shared_atomics;
    r.uses_float32_shared_atomic_add = fe.uses_float32_shared_atomic_add;
    r.uses_float32_shared_atomic_minmax =
        fe.uses_float32_shared_atomic_minmax;
    r.uses_float32_image_atomics = fe.uses_float32_image_atomics;
    r.uses_float32_image_atomic_add = fe.uses_float32_image_atomic_add;
    r.uses_float32_image_atomic_minmax =
        fe.uses_float32_image_atomic_minmax;
    r.uses_vulkan_memory_model = fe.uses_vulkan_memory_model;

    r.requires_shader_draw_parameters = fe.requires_shader_draw_parameters;
    r.uses_subgroup_rotate = fe.uses_subgroup_rotate;
    r.uses_subgroup_rotate_clustered = fe.uses_subgroup_rotate_clustered;
    r.uses_subgroup_uniform_control_flow =
        fe.uses_subgroup_uniform_control_flow;
    r.uses_maximal_reconvergence = fe.uses_maximal_reconvergence;
    r.uses_shader_expect_assume = fe.uses_shader_expect_assume;
    r.uses_shader_expect_assume_extension =
        fe.uses_shader_expect_assume_extension;
    r.uses_shader_relaxed_extended_instruction =
        fe.uses_shader_relaxed_extended_instruction;
    r.uses_shader_relaxed_extended_instruction_extension =
        fe.uses_shader_relaxed_extended_instruction_extension;
    r.uses_non_semantic_info = fe.uses_non_semantic_info;
    r.uses_shader_replicated_composites =
        fe.uses_shader_replicated_composites;
    r.uses_shader_replicated_composites_extension =
        fe.uses_shader_replicated_composites_extension;
    r.uses_shader_float_controls2 = fe.uses_shader_float_controls2;
    r.uses_shader_float_controls2_extension =
        fe.uses_shader_float_controls2_extension;
    r.uses_shader_stencil_export = fe.uses_shader_stencil_export;
    r.uses_shader_stencil_export_extension =
        fe.uses_shader_stencil_export_extension;
    r.uses_workgroup_memory_explicit_layout =
        fe.uses_workgroup_memory_explicit_layout;
    r.uses_workgroup_memory_explicit_layout_extension =
        fe.uses_workgroup_memory_explicit_layout_extension;
    r.uses_workgroup_memory_explicit_layout_8bit_access =
        fe.uses_workgroup_memory_explicit_layout_8bit_access;
    r.uses_workgroup_memory_explicit_layout_16bit_access =
        fe.uses_workgroup_memory_explicit_layout_16bit_access;
    r.uses_workgroup_memory_explicit_layout_scalar_block_layout =
        fe.uses_workgroup_memory_explicit_layout_scalar_block_layout;
    r.uses_image_gather_extended = fe.uses_image_gather_extended;
    r.uses_shader_clip_distance = fe.uses_shader_clip_distance;
    r.uses_shader_cull_distance = fe.uses_shader_cull_distance;
    r.uses_min_lod = fe.uses_min_lod;
    r.uses_image_cube_array = fe.uses_image_cube_array;
    r.listing = std::move(be.listing);
    r.warnings.push_back(
        "compiled through the LLVM pipeline (LLVM-18.1.8 opt: " +
        std::string(kOptPasses) + "; AISA backend)");
    return out;
}

CompileResult compile_spirv(const uint8_t* data, size_t size,
                            const CompileOptions& options) {
    return compile_spirv_llvm(data, size, options).result;
}

bool validate_spirv_header(const uint8_t* data, size_t size,
                           std::string* error) {
    return llvm_backend::parse_spirv_header(data, size, nullptr, error);
}

bool llvm_opt_available(std::string* opt_path, std::string* error) {
    return llvm_backend::find_opt(opt_path, error);
}

}  // namespace aurora
