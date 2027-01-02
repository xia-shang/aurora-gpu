// Internal interfaces of the LLVM shader compiler.
//
// Split so the pipeline is testable in isolation:
//
//   spirv_to_llvm()   SPIR-V -> LLVM IR text (sw/vulkan/llvm/)
//   run_opt()         invoke the external LLVM `opt` binary
//   llvm_ir_to_aisa() LLVM IR text -> AISA words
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
    std::vector<SampledImagePair> sampled_image_pairs;
    uint32_t local_size[3] = {1, 1, 1};
    std::string entry_name;         // SPIR-V entry point name
    uint32_t smem_bytes = 0;        // workgroup + cooperative-matrix tiles
    GraphicsInfo graphics;          // stage/staging layout (graphics only)
    bool uses_bda = false;          // PhysicalStorageBuffer / BDA pointer use
    // SPV_KHR_variable_pointers capabilities used by the shader (feature
    // gating).  variable_pointers implies variable_pointers_storage_buffer.
    bool uses_variable_pointers_storage_buffer = false;
    bool uses_variable_pointers = false;
    // Vulkan 1.1 16-bit storage / scalar-type feature requirements.
    bool uses_storage_buffer_16bit_access = false;
    bool uses_uniform_and_storage_buffer_16bit_access = false;
    bool uses_storage_push_constant_16 = false;
    bool uses_storage_input_output_16 = false;
    bool uses_int16_capability = false;
    bool uses_float16_capability = false;
    bool uses_int8_capability = false;
    bool uses_int64_buffer_atomics = false;
    bool uses_int64_shared_atomics = false;
    bool uses_float32_buffer_atomics = false;
    bool uses_float32_buffer_atomic_add = false;
    bool uses_float32_buffer_atomic_minmax = false;
    bool uses_float32_shared_atomics = false;
    bool uses_float32_shared_atomic_add = false;
    bool uses_float32_shared_atomic_minmax = false;
    bool uses_float32_image_atomics = false;
    bool uses_float32_image_atomic_add = false;
    bool uses_float32_image_atomic_minmax = false;
    bool uses_vulkan_memory_model = false;

    // Shader declares DrawParameters capability or the
    // SPV_KHR_shader_draw_parameters SPIR-V extension.
    bool requires_shader_draw_parameters = false;
    // VK_KHR_shader_subgroup_rotate feature gating: the module declares
    // SPIR-V capability GroupNonUniformRotateKHR and/or uses the optional
    // ClusterSize operand of OpGroupNonUniformRotateKHR.
    bool uses_subgroup_rotate = false;
    bool uses_subgroup_rotate_clustered = false;
    // VK_KHR_shader_subgroup_uniform_control_flow feature gating: the
    // selected entry point declares the SubgroupUniformControlFlowKHR
    // execution mode (SPV_KHR_subgroup_uniform_control_flow).
    bool uses_subgroup_uniform_control_flow = false;
    // VK_KHR_shader_maximal_reconvergence feature gating: the selected entry
    // point declares the MaximallyReconvergesKHR execution mode
    // (SPV_KHR_maximal_reconvergence).
    bool uses_maximal_reconvergence = false;
    // Module declares the SPV_KHR_expect_assume ExpectAssumeKHR capability
    // (VK_KHR_shader_expect_assume feature shaderExpectAssume gating).
    bool uses_shader_expect_assume = false;
    // Module declares OpExtension "SPV_KHR_expect_assume" (pipeline creation
    // requires the VK_KHR_shader_expect_assume extension to be enabled).
    bool uses_shader_expect_assume_extension = false;
    // Module uses OpExtInstWithForwardRefsKHR (SPV_KHR_relaxed_extended_
    // instruction); pipeline creation requires the
    // shaderRelaxedExtendedInstruction feature.
    bool uses_shader_relaxed_extended_instruction = false;
    // Module declares OpExtension "SPV_KHR_relaxed_extended_instruction"
    // (pipeline creation requires the corresponding Vulkan extension).
    bool uses_shader_relaxed_extended_instruction_extension = false;
    // Module uses non-semantic instruction sets / SPV_KHR_non_semantic_info;
    // pipeline creation requires Vulkan 1.3 or VK_KHR_shader_non_semantic_info.
    bool uses_non_semantic_info = false;
    // VK_EXT_shader_replicated_composites feature gating: the module declares
    // the SPIR-V ReplicatedCompositesEXT capability (or uses its instructions).
    // Pipeline creation requires the shaderReplicatedComposites feature.
    bool uses_shader_replicated_composites = false;
    // Module declares OpExtension "SPV_EXT_replicated_composites"; pipeline
    // creation requires VK_EXT_shader_replicated_composites to be enabled.
    bool uses_shader_replicated_composites_extension = false;
    // Module declares the FloatControls2 capability (SPV_KHR_float_controls2);
    // pipeline creation requires the shaderFloatControls2 feature.
    bool uses_shader_float_controls2 = false;
    // Module declares OpExtension "SPV_KHR_float_controls2"; pipeline creation
    // requires the VK_KHR_shader_float_controls2 extension to be enabled.
    bool uses_shader_float_controls2_extension = false;
    // VK_EXT_shader_stencil_export gating metadata (featureless): capability,
    // builtin or execution-mode use vs the SPIR-V extension declaration.
    bool uses_shader_stencil_export = false;
    bool uses_shader_stencil_export_extension = false;
    // VK_KHR_workgroup_memory_explicit_layout metadata (base capability,
    // extension declaration, optional 8/16-bit capability declarations and
    // whether a Workgroup Block actually needs scalar alignment).
    bool uses_workgroup_memory_explicit_layout = false;
    bool uses_workgroup_memory_explicit_layout_extension = false;
    bool uses_workgroup_memory_explicit_layout_8bit_access = false;
    bool uses_workgroup_memory_explicit_layout_16bit_access = false;
    bool uses_workgroup_memory_explicit_layout_scalar_block_layout = false;
    // Module declares SPIR-V capability ImageGatherExtended and/or uses the
    // Offset/ConstOffsets gather image operands.  Pipeline creation requires
    // the core shaderImageGatherExtended feature to be enabled.
    bool uses_image_gather_extended = false;
    bool uses_shader_clip_distance = false;
    bool uses_shader_cull_distance = false;
    // Module uses the SPIR-V MinLod image operand (shaderResourceMinLod).
    bool uses_min_lod = false;
    bool uses_image_cube_array = false;
};

// SPIR-V reader + LLVM IR emitter for the documented Aurora shader subset.
// `options.binding_offsets` is honoured (the ICD passes VkPipelineLayout
// slots); otherwise descriptor slots are assigned in ascending (set, binding)
// order starting at 0x100.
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

// Lowers the LLVM IR emitted by the front-end (after `opt`) to AISA v1.
BackendResult llvm_ir_to_aisa(const std::string& ir,
                              const CompileOptions& options,
                              const GraphicsInfo& graphics,
                              uint32_t smem_bytes);

}  // namespace llvm_backend
}  // namespace aurora
