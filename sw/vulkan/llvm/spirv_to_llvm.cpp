// SPIR-V parsing, instruction decoding, type/layout validation and metadata helpers.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    // SPV_KHR_non_semantic_info extended instruction sets are debug/metadata
    // carriers only.  The spec reserves the "NonSemantic." prefix; accept the
    // legacy OpenCL.DebugInfo.100 set name as well.
    static bool is_non_semantic_ext_set(const std::string& name) {
        return name == "OpenCL.DebugInfo.100" ||
               name.rfind("NonSemantic.", 0) == 0;
    }

    // Result id produced by a SPIR-V instruction, or 0 when the instruction has
    // no result.  Used to resolve OpExtInstWithForwardRefsKHR forward operands
    // against the complete module instruction stream.
    static uint32_t instruction_result_id(uint16_t op,
                                          const std::vector<uint32_t>& a) {
        switch (op) {
            // Result-id-only instructions (no result type operand).
            case OpString:
            case OpExtInstImport:
            case OpLabel:
            case OpDecorationGroup:
                return a.empty() ? 0u : a[0];
            case OpTypeVoid:
            case OpTypeBool:
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case OpTypeMatrix:
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
            case OpTypeArray:
            case OpTypeRuntimeArray:
            case OpTypeStruct:
            case OpTypeOpaque:
            case OpTypePointer:
            case OpTypeFunction:
            case OpTypeCooperativeMatrixKHR:
                return a.empty() ? 0u : a[0];
            // Instructions with no result id.
            case OpNop:
            case OpSourceContinued:
            case OpSource:
            case OpSourceExtension:
            case OpName:
            case OpMemberName:
            case OpLine:
            case OpExtension:
            case OpMemoryModel:
            case OpEntryPoint:
            case OpExecutionMode:
            case OpExecutionModeId:
            case OpCapability:
            case OpTypeForwardPointer:
            case OpFunctionEnd:
            case OpStore:
            case OpCopyMemory:
            case OpCopyMemorySized:
            case OpDecorate:
            case OpMemberDecorate:
            case OpGroupDecorate:
            case OpGroupMemberDecorate:
            case OpImageWrite:
            case OpControlBarrier:
            case OpMemoryBarrier:
            case OpAtomicStore:
            case OpAtomicFlagClear:
            case OpLoopMerge:
            case OpSelectionMerge:
            case OpBranch:
            case OpBranchConditional:
            case OpSwitch:
            case OpKill:
            case OpReturn:
            case OpReturnValue:
            case OpUnreachable:
            case OpNoLine:
            case OpModuleProcessed:
            case OpDecorateId:
            case OpDecorateString:
            case OpMemberDecorateString:
            case OpTerminateInvocation:
            case OpDemoteToHelperInvocation:
            case OpAssumeTrueKHR:
                return 0u;
            default:
                break;
        }
        // Most instructions encode Result Type then Result <id>; this also
        // covers constants, variables, functions, OpExtInst and value ops.
        return a.size() >= 2 ? a[1] : 0u;
    }

    Frontend::Frontend(const uint8_t* data, size_t size, const CompileOptions& options)
        : bytes_(data),
          size_(size),
          words_(reinterpret_cast<const uint32_t*>(data)),
          nwords_(size / 4),
          opts_(options) {}

    FrontendResult Frontend::run() {
        FrontendResult r;
        if (!parse(&r.error)) return r;
        if (!prepare(&r.error)) return r;
        if (!emit(&r.error)) return r;
        r.ok = true;
        r.ir = os_.str();
        r.bindings = bindings_;
        r.sampled_image_pairs = sampled_image_pairs_;
        r.local_size[0] = local_size_[0];
        r.local_size[1] = local_size_[1];
        r.local_size[2] = local_size_[2];
        r.entry_name = entry_name_;
        r.smem_bytes = smem_bytes_;
        r.uses_bda = uses_bda_;
        r.uses_variable_pointers_storage_buffer = uses_vp_sb_;
        r.uses_variable_pointers = uses_vp_;
        r.uses_storage_buffer_16bit_access =
            storage16_.uses_storage_buffer;
        r.uses_uniform_and_storage_buffer_16bit_access =
            storage16_.uses_uniform_storage;
        r.uses_storage_push_constant_16 = storage16_.uses_push_constant;
        r.uses_storage_input_output_16 = storage16_.uses_input_output;
        r.uses_int16_capability = storage16_.int16_cap;
        r.uses_float16_capability = storage16_.float16_cap;
        r.uses_int8_capability = env_.has_capability(CapInt8);
        r.uses_int64_buffer_atomics = uses_int64_buffer_atomics_;
        r.uses_int64_shared_atomics = uses_int64_shared_atomics_;
        r.uses_float32_buffer_atomics = uses_float32_buffer_atomics_;
        r.uses_float32_buffer_atomic_add = uses_float32_buffer_atomic_add_;
        r.uses_float32_buffer_atomic_minmax =
            uses_float32_buffer_atomic_minmax_;
        r.uses_float32_shared_atomics = uses_float32_shared_atomics_;
        r.uses_float32_shared_atomic_add = uses_float32_shared_atomic_add_;
        r.uses_float32_shared_atomic_minmax =
            uses_float32_shared_atomic_minmax_;
        r.uses_float32_image_atomics = uses_float32_image_atomics_;
        r.uses_float32_image_atomic_add = uses_float32_image_atomic_add_;
        r.uses_float32_image_atomic_minmax =
            uses_float32_image_atomic_minmax_;
        r.uses_vulkan_memory_model = uses_vulkan_memory_model_;

        r.requires_shader_draw_parameters =
            requires_shader_draw_parameters_;
        r.uses_subgroup_rotate = uses_subgroup_rotate_;
        r.uses_subgroup_rotate_clustered = uses_subgroup_rotate_clustered_;
        r.uses_subgroup_uniform_control_flow =
            uses_subgroup_uniform_control_flow_;
        r.uses_maximal_reconvergence = uses_maximal_reconvergence_;
        r.uses_shader_expect_assume = uses_shader_expect_assume_;
        r.uses_shader_expect_assume_extension =
            uses_shader_expect_assume_extension_;
        r.uses_shader_relaxed_extended_instruction =
            uses_shader_relaxed_extended_instruction_;
        r.uses_shader_relaxed_extended_instruction_extension =
            uses_shader_relaxed_extended_instruction_extension_;
        r.uses_non_semantic_info = uses_non_semantic_info_;
        r.uses_shader_replicated_composites =
            uses_shader_replicated_composites_;
        r.uses_shader_replicated_composites_extension =
            uses_shader_replicated_composites_extension_;
        r.uses_shader_float_controls2 = uses_shader_float_controls2_;
        r.uses_shader_float_controls2_extension =
            uses_shader_float_controls2_extension_;
        r.uses_shader_stencil_export = uses_shader_stencil_export_;
        r.uses_shader_stencil_export_extension =
            uses_shader_stencil_export_extension_;
        r.uses_workgroup_memory_explicit_layout =
            uses_workgroup_memory_explicit_layout_;
        r.uses_workgroup_memory_explicit_layout_extension =
            uses_workgroup_memory_explicit_layout_extension_;
        r.uses_workgroup_memory_explicit_layout_8bit_access =
            uses_workgroup_memory_explicit_layout_8bit_access_;
        r.uses_workgroup_memory_explicit_layout_16bit_access =
            uses_workgroup_memory_explicit_layout_16bit_access_;
        r.uses_workgroup_memory_explicit_layout_scalar_block_layout =
            uses_workgroup_memory_explicit_layout_scalar_block_layout_;
        r.uses_image_gather_extended = uses_image_gather_extended_;
        r.uses_shader_clip_distance =
            uses_clip_distance_ || has_clip_distance_;
        r.uses_shader_cull_distance =
            uses_cull_distance_ || has_cull_distance_;
        r.uses_min_lod = uses_min_lod_;
        r.uses_image_cube_array = uses_image_cube_array_;
        if (graphics_) {
            r.graphics.stage = exec_model_ == ExecutionModelVertex
                                   ? GraphicsInfo::Vertex
                                   : GraphicsInfo::Fragment;
            r.graphics.input_stride = graphics_in_stride_;
            r.graphics.output_stride = graphics_out_stride_;
            r.graphics.input_locations.assign(input_locations_.begin(),
                                              input_locations_.end());
            r.graphics.output_locations.assign(output_locations_.begin(),
                                               output_locations_.end());
            r.graphics.vertex_outputs.reserve(vertex_outputs_.size());
            for (const auto& kv : vertex_outputs_)
                r.graphics.vertex_outputs.push_back(kv.second);
            r.graphics.vertex_inputs.reserve(vertex_inputs_.size());
            for (const auto& kv : vertex_inputs_)
                r.graphics.vertex_inputs.push_back(kv.second);
            r.graphics.fragment_inputs.reserve(fragment_inputs_.size());
            for (const auto& kv : fragment_inputs_)
                r.graphics.fragment_inputs.push_back(kv.second);
            r.graphics.fragment_outputs.reserve(fragment_outputs_.size());
            for (const StageVarying& sv : fragment_outputs_)
                r.graphics.fragment_outputs.push_back(sv);
            r.graphics.flat_input_locations.assign(
                flat_input_locations_.begin(), flat_input_locations_.end());
            r.graphics.noperspective_input_locations.assign(
                noperspective_input_locations_.begin(),
                noperspective_input_locations_.end());
            r.graphics.centroid_input_locations.assign(
                centroid_input_locations_.begin(),
                centroid_input_locations_.end());
            r.graphics.sample_input_locations.assign(
                sample_input_locations_.begin(),
                sample_input_locations_.end());
            r.graphics.has_derivatives = has_derivatives_;
            r.graphics.derivative_input_locations.assign(
                derivative_locations_.begin(), derivative_locations_.end());
            r.graphics.has_sample_builtins = has_sample_builtins_;
            r.graphics.sample_builtins_offset = sample_builtins_offset_;
            r.graphics.uses_sample_id = uses_sample_id_;
            r.graphics.uses_sample_position = uses_sample_position_;
            r.graphics.uses_sample_mask_in = uses_sample_mask_in_;
            r.graphics.has_primitive_id = uses_primitive_id_;
            r.graphics.primitive_id_offset =
                uses_primitive_id_ ? primitive_id_offset_ : 0u;
            r.graphics.has_point_coord = has_point_coord_;
            r.graphics.point_coord_offset =
                has_point_coord_ ? point_coord_offset_ : 0u;
            r.graphics.has_sample_mask = has_sample_mask_;
            r.graphics.sample_mask_offset = sample_mask_offset_;
            r.graphics.has_position = has_position_;
            r.graphics.has_point_size = vertex_point_size_output_;
            r.graphics.point_size_offset = vertex_point_size_output_ ? 16u : 0u;
            r.graphics.has_viewport_index = vertex_viewport_index_output_;
            r.graphics.viewport_index_offset =
                vertex_viewport_index_output_ ? viewport_index_offset_ : 0u;
            r.graphics.has_layer = vertex_layer_output_;
            r.graphics.layer_offset =
                vertex_layer_output_ ? layer_offset_ : 0u;
            r.graphics.has_layer_input = uses_layer_input_;
            r.graphics.layer_input_offset =
                uses_layer_input_ ? layer_input_offset_ : 0u;
            r.graphics.has_clip_distance = has_clip_distance_;
            r.graphics.clip_distance_count = has_clip_distance_
                                                 ? clip_distance_count_
                                                 : 0u;
            r.graphics.clip_distance_offset =
                has_clip_distance_ ? clip_distance_offset_ : 0u;
            r.graphics.has_cull_distance = has_cull_distance_;
            r.graphics.cull_distance_count = has_cull_distance_
                                                 ? cull_distance_count_
                                                 : 0u;
            r.graphics.cull_distance_offset =
                has_cull_distance_ ? cull_distance_offset_ : 0u;
            r.graphics.uses_shader_draw_parameters =
                uses_shader_draw_parameters_;
            r.graphics.has_dual_source = fragment_dual_source_output_;
            r.graphics.dual_source_offset = dual_source_offset_;
            r.graphics.push_constant_bytes = push_bytes_;
            r.graphics.uses_view_index = uses_view_index_;
            r.graphics.has_discard = has_discard_;
            r.graphics.discard_offset = discard_offset_;
            r.graphics.has_frag_depth = has_frag_depth_;
            r.graphics.frag_depth_offset = frag_depth_offset_;
            r.graphics.has_stencil_ref = has_stencil_ref_;
            r.graphics.stencil_ref_offset = stencil_ref_offset_;
            r.graphics.early_fragment_tests = early_fragment_tests_;
            r.graphics.has_storage_side_effects = has_storage_side_effects_;
        }
        if (push_access_end_ > 0) {
            r.graphics.push_constant_access_offset = push_access_min_;
            r.graphics.push_constant_access_end = push_access_end_;
        }
        return r;
    }

    bool Frontend::fail(std::string* error, const std::string& msg) {
        *error = msg;
        return false;
    }

    // ----- parsing ---------------------------------------------------------
    bool Frontend::parse(std::string* error) {
        if (!env_.init(bytes_, size_, error)) return false;
        spv_version_ = env_.version();
        size_t i = 5;
        while (i < nwords_) {
            const uint32_t w = words_[i];
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFF);
            const uint16_t wc = static_cast<uint16_t>(w >> 16);
            if (wc == 0 || i + wc > nwords_)
                return fail(error, "malformed SPIR-V instruction stream");
            std::vector<uint32_t> args(words_ + i + 1, words_ + i + wc);
            if (op == OpDPdx || op == OpDPdy || op == OpFwidth ||
                op == OpDPdxFine || op == OpDPdyFine || op == OpFwidthFine ||
                op == OpDPdxCoarse || op == OpDPdyCoarse ||
                op == OpFwidthCoarse ||
                // G6.6f: implicit texture LOD consumes the fragment
                // derivative area even when the shader never spells out
                // dFdx/dFdy, so reserve it for these ops too.
                op == OpImageSampleImplicitLod ||
                op == OpImageSampleProjImplicitLod ||
                op == OpImageSampleDrefImplicitLod ||
                op == OpImageSampleProjDrefImplicitLod ||
                op == OpImageQueryLod)
                has_derivatives_ = true;
            current_word_index_ = static_cast<uint32_t>(i);
            if (!handle_instruction(op, args, error)) return false;
            const uint32_t result_id = instruction_result_id(op, args);
            if (result_id != 0 &&
                !defined_at_.emplace(result_id,
                                     static_cast<uint32_t>(i))
                     .second)
                duplicate_defined_ids_.insert(result_id);
            i += wc;
        }
        if (!validate_non_semantic_ext_insts(error)) return false;
        if (in_function_) return fail(error, "SPIR-V function is not terminated");
        if (!select_entry_point(error)) return false;
        if (!apply_decorations(error)) return false;
        if (!validate_float_controls2(error)) return false;
        if (!env_.finalize(error)) return false;
        if (!validate_entry_point_interface(error)) return false;
        return true;
    }

    // Select the entry point matching CompileOptions (entry_point_name and,
    // when set, execution_model).  A module may declare several entry points
    // for different pipeline stages (for example the same SPIR-V module bound
    // to both vertex and fragment stages).
    bool Frontend::select_entry_point(std::string* error) {
        if (entry_points_.empty())
            return fail(error, "shader has no entry point");
        std::vector<size_t> matches;
        for (size_t i = 0; i < entry_points_.size(); ++i) {
            const EntryPointSpec& ep = entry_points_[i];
            if (!opts_.entry_point_name.empty() &&
                ep.name != opts_.entry_point_name)
                continue;
            if (opts_.execution_model >= 0 &&
                ep.model != static_cast<uint32_t>(opts_.execution_model))
                continue;
            matches.push_back(i);
        }
        if (matches.empty()) {
            if (!opts_.entry_point_name.empty())
                return fail(error,
                            "requested entry point '" +
                                opts_.entry_point_name +
                                "' not found in SPIR-V module (module "
                                "declares '" +
                                entry_points_[0].name + "')");
            return fail(error,
                        "no SPIR-V entry point matches the requested "
                        "execution model");
        }
        if (matches.size() > 1)
            return fail(error,
                        "multiple OpEntryPoint declarations match the "
                        "requested entry point");
        const EntryPointSpec& ep = entry_points_[matches[0]];
        saw_entry_ = true;
        exec_model_ = ep.model;
        entry_id_ = ep.function_id;
        entry_name_ = ep.name;
        entry_interface_ = ep.interface_ids;
        entry_interface_seen_.clear();
        entry_interface_seen_.insert(ep.interface_ids.begin(),
                                     ep.interface_ids.end());
        for (const ExecutionModeSpec& mode : execution_modes_) {
            if (mode.target != entry_id_) continue;
            if (!apply_execution_mode(mode, error)) return false;
        }
        if (uses_fp_fast_math_default_ &&
            uses_signed_zero_inf_nan_preserve_)
            return fail(error,
                        "FPFastMathDefault and SignedZeroInfNanPreserve "
                        "execution modes cannot be applied to the same entry "
                        "point");
        if (uses_maximal_reconvergence_ &&
            !validate_maximal_reconvergence(error))
            return false;
        return true;
    }

    // SPV_KHR_maximal_reconvergence modifies structured control flow in any
    // function reachable from an entry point carrying MaximallyReconvergesKHR:
    //   * OpBranchConditional True Label and False Label must differ.
    //   * The only basic blocks with multiple unique predecessors may be a
    //     loop header (block containing OpLoopMerge), a declared merge block
    //     (OpSelectionMerge/OpLoopMerge), a declared continue target, or an
    //     OpSwitch target/default.
    // These module-level constraints are independent of the runtime mask
    // stack; validate them before LLVM emission so malformed modules reject
    // loudly with an explicit diagnostic.
    bool Frontend::validate_maximal_reconvergence(std::string* error) {
        if (!uses_maximal_reconvergence_) return true;
        std::set<uint32_t> reachable;
        collect_reachable_functions(entry_id_, &reachable);
        for (const Function& f : functions_) {
            if (!reachable.count(f.id)) continue;
            std::set<uint32_t> allowed_multi_pred;
            std::map<uint32_t, std::set<uint32_t>> preds;
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op == OpLoopMerge) {
                        // Block containing OpLoopMerge is the loop header.
                        allowed_multi_pred.insert(b.id);
                        if (!ins.args.empty())
                            allowed_multi_pred.insert(ins.args[0]);
                        if (ins.args.size() >= 2)
                            allowed_multi_pred.insert(ins.args[1]);
                    } else if (ins.op == OpSelectionMerge) {
                        if (!ins.args.empty())
                            allowed_multi_pred.insert(ins.args[0]);
                    } else if (ins.op == OpBranchConditional) {
                        if (ins.args.size() < 3)
                            return fail(error,
                                        "malformed OpBranchConditional in "
                                        "MaximallyReconvergesKHR function");
                        if (ins.args[1] == ins.args[2])
                            return fail(error,
                                        "MaximallyReconvergesKHR requires "
                                        "OpBranchConditional True Label and "
                                        "False Label to be different");
                    } else if (ins.op == OpSwitch) {
                        if (ins.args.size() >= 2) {
                            allowed_multi_pred.insert(ins.args[1]);
                            for (size_t k = 3; k < ins.args.size(); k += 2)
                                allowed_multi_pred.insert(ins.args[k]);
                        }
                    }
                }
                for (const Insn& ins : b.insns) {
                    if (ins.op == OpBranch) {
                        if (!ins.args.empty())
                            preds[ins.args[0]].insert(b.id);
                    } else if (ins.op == OpBranchConditional) {
                        if (ins.args.size() >= 3) {
                            preds[ins.args[1]].insert(b.id);
                            preds[ins.args[2]].insert(b.id);
                        }
                    } else if (ins.op == OpSwitch) {
                        if (ins.args.size() >= 2) {
                            preds[ins.args[1]].insert(b.id);
                            for (size_t k = 3; k < ins.args.size(); k += 2)
                                preds[ins.args[k]].insert(b.id);
                        }
                    }
                }
            }
            for (const auto& kv : preds) {
                if (kv.second.size() <= 1) continue;
                if (allowed_multi_pred.count(kv.first)) continue;
                return fail(
                    error,
                    "MaximallyReconvergesKHR structured control-flow "
                    "violation: basic block %" +
                        std::to_string(kv.first) + " in function %" +
                        std::to_string(f.id) +
                        " has multiple unique predecessors but is not a loop "
                        "header, merge block, continue target, or switch "
                        "target");
            }
        }
        return true;
    }

    bool Frontend::apply_execution_mode(const ExecutionModeSpec& mode,
                                        std::string* error) {
        if (mode.is_id) {
            if (mode.mode == ExecutionModeFPFastMathDefault) {
                if (!env_.has_capability(CapFloatControls2))
                    return fail(error,
                                "FPFastMathDefault execution mode requires "
                                "the FloatControls2 capability");
                if (mode.operands.size() != 2)
                    return fail(error,
                                "malformed FPFastMathDefault execution mode");
                const uint32_t target_type = mode.operands[0];
                const Type* tt = type_of(target_type);
                if (!tt || tt->kind != Type::Float ||
                    (tt->width != 16u && tt->width != 32u))
                    return fail(error,
                                "FPFastMathDefault Target Type must be a "
                                "scalar 16- or 32-bit floating-point type "
                                "(Float64 is not supported)");
                if (!fp_fast_math_default_types_.insert(target_type).second)
                    return fail(error,
                                "FPFastMathDefault execution mode is applied "
                                "more than once for the same Target Type");
                const uint32_t mode_id = mode.operands[1];
                auto cit = constants_.find(mode_id);
                if (cit == constants_.end() || cit->second.composite ||
                    spec_constant_ids_.count(mode_id) != 0)
                    return fail(error,
                                "FPFastMathDefault Fast-Math Mode must be a "
                                "non-specialization 32-bit integer constant");
                const Type* mt = type_of(cit->second.type);
                if (!mt || mt->kind != Type::Int || mt->width != 32u ||
                    cit->second.words.size() != 1)
                    return fail(error,
                                "FPFastMathDefault Fast-Math Mode must be a "
                                "32-bit integer constant");
                const uint32_t mask = cit->second.words[0];
                if (!validate_fp_fast_math_mask(mask, true, error))
                    return false;
                if (!signed_zero_inf_nan_preserve_supported(tt->width) &&
                    (mask & (kFpFastMathNSZ | kFpFastMathNotInf |
                             kFpFastMathNotNaN)) !=
                        (kFpFastMathNSZ | kFpFastMathNotInf |
                         kFpFastMathNotNaN))
                    return fail(error,
                                "FPFastMathDefault for " +
                                    std::to_string(tt->width) +
                                    "-bit float must include NSZ, NotInf and "
                                    "NotNaN flags because "
                                    "shaderSignedZeroInfNanPreserveFloat" +
                                    std::to_string(tt->width) +
                                    " is not supported");
                uses_fp_fast_math_default_ = true;
                return true;
            }
            if (mode.mode != 38)
                return fail(error,
                            "OpExecutionModeId execution mode " +
                                std::to_string(mode.mode) +
                                " is not supported (LocalSizeId and "
                                "FPFastMathDefault only)");
            if (exec_model_ != ExecutionModelGLCompute)
                return fail(error,
                            "LocalSizeId execution mode is only valid in "
                            "GLCompute shaders");
            if (mode.operands.size() != 3)
                return fail(error, "malformed LocalSizeId execution mode");
            if (has_local_size_literal_ || has_local_size_id_)
                return fail(error,
                            "LocalSize/LocalSizeId execution mode is "
                            "declared more than once");
            local_size_id_[0] = mode.operands[0];
            local_size_id_[1] = mode.operands[1];
            local_size_id_[2] = mode.operands[2];
            has_local_size_id_ = true;
            return true;
        }
        switch (mode.mode) {
            case 17:
                if (exec_model_ != ExecutionModelGLCompute)
                    return fail(error,
                                "LocalSize execution mode is only valid in "
                                "GLCompute shaders");
                if (mode.operands.size() != 3)
                    return fail(error, "malformed LocalSize execution mode");
                if (has_local_size_literal_ || has_local_size_id_)
                    return fail(error,
                                "LocalSize/LocalSizeId execution mode is "
                                "declared more than once");
                local_size_[0] = mode.operands[0];
                local_size_[1] = mode.operands[1];
                local_size_[2] = mode.operands[2];
                has_local_size_literal_ = true;
                return true;
            case 7:
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "OriginUpperLeft execution mode is only "
                                "valid in fragment shaders");
                origin_upper_left_ = true;
                return true;
            case 8:
                return fail(error,
                            "OriginLowerLeft execution mode is not allowed "
                            "in the Vulkan SPIR-V environment");
            case 9:
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error, "EarlyFragmentTests execution mode "
                                       "is only valid in fragment shaders");
                early_fragment_tests_ = true;
                return true;
            case 12:
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "DepthReplacing execution mode is only valid "
                                "in fragment shaders");
                return true;
            case ExecutionModeStencilRefReplacingEXT:
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "StencilRefReplacingEXT execution mode is "
                                "only valid in fragment shaders");
                if (!env_.has_capability(CapStencilExportEXT))
                    return fail(error,
                                "StencilRefReplacingEXT execution mode "
                                "requires the StencilExportEXT capability");
                if (!env_.has_extension(
                        "SPV_EXT_shader_stencil_export"))
                    return fail(error,
                                "StencilRefReplacingEXT execution mode "
                                "requires OpExtension "
                                "\"SPV_EXT_shader_stencil_export\"");
                if (stencil_ref_replacing_)
                    return fail(error,
                                "StencilRefReplacingEXT execution mode is "
                                "declared more than once");
                stencil_ref_replacing_ = true;
                uses_shader_stencil_export_ = true;
                return true;
            case 14:
            case 15:
            case 16:
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "depth relation execution mode " +
                                    std::to_string(mode.mode) +
                                    " is only valid in fragment shaders");
                if (depth_relation_ != 0 && depth_relation_ != mode.mode)
                    return fail(error,
                                "conflicting fragment depth relation "
                                "execution modes");
                depth_relation_ = mode.mode;
                return true;
            case 4459:
                // DenormPreserve matches the default IEEE/FPU behavior and
                // requires no lowering.
                return true;
            case 4461:
                // SignedZeroInfNanPreserve matches strict IEEE execution; it
                // is mutually exclusive with FPFastMathDefault on the same
                // entry point (SPV_KHR_float_controls2).
                uses_signed_zero_inf_nan_preserve_ = true;
                return true;
            case 4462:
                // RoundingModeRTE matches the default FPU rounding and
                // requires no lowering.
                return true;
            case ExecutionModeSubgroupUniformControlFlowKHR:
                // SPV_KHR_subgroup_uniform_control_flow: the declaration
                // extends the uniform-control-flow contract to each
                // subgroup instance.  Aurora's wave32 compute lowering
                // already reconverges structured control flow at merge
                // blocks and the mode does not alter the AISA instruction
                // stream; record the feature requirement for pipeline
                // creation gating.
                if (uses_subgroup_uniform_control_flow_)
                    return fail(error,
                                "SubgroupUniformControlFlowKHR execution "
                                "mode is declared more than once");
                uses_subgroup_uniform_control_flow_ = true;
                return true;
            case ExecutionModeMaximallyReconvergesKHR:
                // SPV_KHR_maximal_reconvergence: Aurora's structured wave32
                // lowering already reconverges divergent selections/loops at
                // their SPIR-V merge/continue points through BSSY/BSYNC (and
                // rejects unsupported divergent CFG shapes loudly); validate
                // the extension's structured-CFG rules above and record the
                // feature requirement without changing AISA words.
                if (uses_maximal_reconvergence_)
                    return fail(error,
                                "MaximallyReconvergesKHR execution mode is "
                                "declared more than once");
                uses_maximal_reconvergence_ = true;
                return true;
            default:
                return fail(error, "unsupported execution mode " +
                                       std::to_string(mode.mode));
        }
    }

    void Frontend::collect_reachable_functions(
        uint32_t entry_id, std::set<uint32_t>* out) const {
        if (!out) return;
        std::vector<uint32_t> work{entry_id};
        while (!work.empty()) {
            const uint32_t fid = work.back();
            work.pop_back();
            if (!out->insert(fid).second) continue;
            const Function* f = nullptr;
            for (const Function& cf : functions_)
                if (cf.id == fid) {
                    f = &cf;
                    break;
                }
            if (!f) continue;
            for (const Block& b : f->blocks)
                for (const Insn& ins : b.insns)
                    if (ins.op == OpFunctionCall && ins.args.size() >= 3)
                        work.push_back(ins.args[2]);
        }
    }

    bool Frontend::validate_entry_point_interface(std::string* error) {
        for (uint32_t id : entry_interface_) {
            auto vit = variables_.find(id);
            if (vit != variables_.end()) continue;
            for (const Function& f : functions_)
                if (f.vars.count(id))
                    return fail(error,
                                "OpEntryPoint interface id %" +
                                    std::to_string(id) +
                                    " names a function-scoped variable, not "
                                    "a global OpVariable");
            return fail(error,
                        "OpEntryPoint interface id %" + std::to_string(id) +
                            " is not a declared global OpVariable");
        }
        // Input/Output variables statically referenced by the module's
        // functions must appear in the entry point interface list.
        std::set<uint32_t> used_io;
        std::set<uint32_t> io_vars;
        for (const auto& kv : variables_)
            if (kv.second.storage == StorageInput ||
                kv.second.storage == StorageOutput)
                io_vars.insert(kv.first);
        std::set<uint32_t> reachable;
        collect_reachable_functions(entry_id_, &reachable);
        for (const Function& f : functions_) {
            if (!reachable.count(f.id)) continue;
            for (const Block& b : f.blocks)
                for (const Insn& ins : b.insns)
                    for (uint32_t arg : ins.args)
                        if (io_vars.count(arg)) used_io.insert(arg);
        }
        for (uint32_t id : used_io)
            if (!entry_interface_seen_.count(id))
                return fail(error,
                            "Input/Output variable %" + std::to_string(id) +
                                " is used by the entry point but not listed "
                                "in the OpEntryPoint interface");
        return true;
    }

    bool Frontend::validate_non_semantic_ext_insts(std::string* error) {
        const uint32_t bound = env_.header().bound;
        auto id_in_range = [&](uint32_t id) {
            return id != 0 && id < bound;
        };
        for (const NonSemanticExtInstRecord& rec : non_semantic_records_) {
            const char* name =
                rec.forward_refs ? "OpExtInstWithForwardRefsKHR"
                                 : "OpExtInst";
            if (!id_in_range(rec.result_type))
                return fail(error,
                            std::string(name) + " result type <id> " +
                                std::to_string(rec.result_type) +
                                " is outside the module bound");
            if (!id_in_range(rec.result_id) || !id_in_range(rec.set_id))
                return fail(error,
                            std::string(name) + " result/set <id> is outside "
                                                "the module bound");
            if (duplicate_defined_ids_.count(rec.result_id) != 0)
                return fail(error,
                            std::string(name) +
                                " result id %" +
                                std::to_string(rec.result_id) +
                                " duplicates an existing SPIR-V result id");
            auto tit = defined_at_.find(rec.result_type);
            if (types_.find(rec.result_type) == types_.end())
                return fail(error,
                            std::string(name) + " result type %" +
                                std::to_string(rec.result_type) +
                                " is not a type");
            if (tit == defined_at_.end() ||
                tit->second >= rec.word_index)
                return fail(error,
                            std::string(name) + " result type %" +
                                std::to_string(rec.result_type) +
                                " is not defined before the instruction");
            auto sit = defined_at_.find(rec.set_id);
            if (sit == defined_at_.end() ||
                sit->second >= rec.word_index)
                return fail(error,
                            std::string(name) + " set id %" +
                                std::to_string(rec.set_id) +
                                " is not a previously declared "
                                "OpExtInstImport");
            uint32_t forward_count = 0;
            for (uint32_t id : rec.operands) {
                if (!id_in_range(id))
                    return fail(error,
                                std::string(name) + " operand <id> " +
                                    std::to_string(id) +
                                    " is outside the module bound " +
                                    std::to_string(bound));
                auto dit = defined_at_.find(id);
                if (dit == defined_at_.end())
                    return fail(error,
                                std::string(name) + " operand %" +
                                    std::to_string(id) +
                                    " has no definition (dangling "
                                    "reference)");
                if (duplicate_defined_ids_.count(id) != 0)
                    return fail(error,
                                std::string(name) + " operand %" +
                                    std::to_string(id) +
                                    " names a duplicate SPIR-V result id");
                if (dit->second == rec.word_index)
                    return fail(error,
                                std::string(name) + " operand %" +
                                    std::to_string(id) +
                                    " references its own result id");
                const bool is_forward = dit->second > rec.word_index;
                if (is_forward && !rec.forward_refs)
                    return fail(error,
                                "OpExtInst does not allow forward reference "
                                "operand %" +
                                    std::to_string(id) +
                                    " (use OpExtInstWithForwardRefsKHR with "
                                    "SPV_KHR_relaxed_extended_instruction)");
                if (is_forward) ++forward_count;
            }
            if (rec.forward_refs && forward_count == 0)
                return fail(error,
                            "OpExtInstWithForwardRefsKHR requires at least one "
                            "forward reference operand (use OpExtInst "
                            "otherwise)");
        }
        return true;
    }

    bool Frontend::handle_instruction(uint16_t op, const std::vector<uint32_t>& a,
                            std::string* error) {
        switch (op) {
            case OpCapability: {
                if (a.size() != 1)
                    return fail(error, "malformed OpCapability");
                if (!env_.add_capability(a[0], error)) return false;
                if (a[0] == 4427) {  // DrawParameters
                    has_draw_parameters_cap_ = true;
                    requires_shader_draw_parameters_ = true;
                }
                if (a[0] == CapGroupNonUniformRotateKHR)
                    uses_subgroup_rotate_ = true;
                if (a[0] == CapExpectAssumeKHR)
                    uses_shader_expect_assume_ = true;
                if (a[0] == CapReplicatedCompositesEXT)
                    uses_shader_replicated_composites_ = true;
                if (a[0] == CapFloatControls2)
                    uses_shader_float_controls2_ = true;
                if (a[0] == CapStencilExportEXT)
                    uses_shader_stencil_export_ = true;
                if (a[0] == CapWorkgroupMemoryExplicitLayoutKHR) {
                    uses_workgroup_memory_explicit_layout_ = true;
                } else if (a[0] ==
                           CapWorkgroupMemoryExplicitLayout8BitAccessKHR) {
                    // The 8/16-bit access capabilities implicitly declare
                    // WorkgroupMemoryExplicitLayoutKHR in SPV_KHR_workgroup_
                    // memory_explicit_layout.
                    uses_workgroup_memory_explicit_layout_ = true;
                    uses_workgroup_memory_explicit_layout_8bit_access_ = true;
                } else if (a[0] ==
                           CapWorkgroupMemoryExplicitLayout16BitAccessKHR) {
                    uses_workgroup_memory_explicit_layout_ = true;
                    uses_workgroup_memory_explicit_layout_16bit_access_ =
                        true;
                }
                if (a[0] == kCapImageGatherExtended)
                    uses_image_gather_extended_ = true;
                if (a[0] == CapClipDistance)
                    uses_clip_distance_ = true;
                if (a[0] == CapCullDistance)
                    uses_cull_distance_ = true;
                if (a[0] == kCapMinLod) uses_min_lod_ = true;
                if (a[0] == 34 || a[0] == 45)  // ImageCubeArray/SampledCubeArray
                    uses_image_cube_array_ = true;
                if (a[0] == kCapVariablePointersStorageBuffer) {
                    has_vp_sb_cap_ = true;
                    return true;
                }
                if (a[0] == kCapVariablePointers) {
                    // VariablePointers implies VariablePointersStorageBuffer.
                    has_vp_sb_cap_ = true;
                    has_vp_cap_ = true;
                    uses_vp_sb_ = true;
                    uses_vp_ = true;
                    uses_logical_pointer_values_ = true;
                    return true;
                }
                if (a[0] == 5345) uses_vulkan_memory_model_ = true;
                storage16_.handle_capability(a[0]);
                return true;
            }
            case OpMemoryModel:
                if (a.size() != 2)
                    return fail(error, "malformed OpMemoryModel");
                if (a[1] == 3) uses_vulkan_memory_model_ = true;
                return env_.add_memory_model(a[0], a[1], error);
            case OpEntryPoint: {
                if (a.size() < 3) return fail(error, "malformed OpEntryPoint");
                const uint32_t model = a[0];
                if (model != ExecutionModelGLCompute &&
                    model != ExecutionModelVertex &&
                    model != ExecutionModelFragment) {
                    return fail(error,
                                "execution model " + std::to_string(model) +
                                    " is not supported (GLCompute, Vertex and "
                                    "Fragment only)");
                }
                if (!env_.has_memory_model())
                    return fail(error,
                                "OpEntryPoint appears before OpMemoryModel");
                if (entry_point_by_function_.count(a[1]) != 0)
                    return fail(error,
                                "duplicate OpEntryPoint for function id " +
                                    std::to_string(a[1]));
                EntryPointSpec ep;
                ep.model = model;
                ep.function_id = a[1];
                size_t pos = 2;
                ep.name = decode_string(a, &pos);
                if (ep.name.empty())
                    return fail(error, "OpEntryPoint name must not be empty");
                std::set<uint32_t> seen;
                for (size_t k = pos; k < a.size(); ++k) {
                    if (!seen.insert(a[k]).second)
                        return fail(error,
                                    "duplicate OpEntryPoint interface id %" +
                                        std::to_string(a[k]));
                    ep.interface_ids.push_back(a[k]);
                }
                saw_entry_ = true;
                entry_point_by_function_[ep.function_id] = entry_points_.size();
                entry_point_function_ids_.insert(ep.function_id);
                entry_points_.push_back(std::move(ep));
                return true;
            }
            case OpExecutionMode: {
                if (a.size() < 2) return fail(error, "malformed OpExecutionMode");
                if (!saw_entry_)
                    return fail(error,
                                "OpExecutionMode appears before OpEntryPoint");
                auto eit = entry_point_by_function_.find(a[0]);
                if (eit == entry_point_by_function_.end())
                    return fail(error,
                                "OpExecutionMode targets id " +
                                    std::to_string(a[0]) +
                                    " which is not the entry point");
                const uint32_t target_model =
                    entry_points_[eit->second].model;
                if (a[1] == 38)
                    return fail(error,
                                "LocalSizeId execution mode must be encoded "
                                "with OpExecutionModeId");
                if (a[1] == 17) {
                    if (target_model != ExecutionModelGLCompute)
                        return fail(error,
                                    "LocalSize execution mode is only valid in "
                                    "GLCompute shaders");
                    if (a.size() != 5)
                        return fail(error, "malformed LocalSize execution mode");
                } else if (a[1] == 7 || a[1] == 8 || a[1] == 9 || a[1] == 12 ||
                           a[1] == 14 || a[1] == 15 || a[1] == 16 ||
                           a[1] == ExecutionModeStencilRefReplacingEXT) {
                    if (target_model != ExecutionModelFragment) {
                        const std::string name =
                            a[1] == 7
                                ? "OriginUpperLeft"
                                : (a[1] == 8
                                       ? "OriginLowerLeft"
                                       : (a[1] == 9
                                              ? "EarlyFragmentTests"
                                              : (a[1] == 12
                                                     ? "DepthReplacing"
                                                     : (a[1] ==
                                                                ExecutionModeStencilRefReplacingEXT
                                                            ? "StencilRefReplacingEXT"
                                                            : "depth relation " +
                                                                  std::to_string(
                                                                      a[1])))));
                        return fail(error,
                                    name +
                                        " execution mode is only valid in "
                                        "fragment shaders");
                    }
                    if (a[1] == 8)
                        return fail(error,
                                    "OriginLowerLeft execution mode is not "
                                    "allowed in the Vulkan SPIR-V environment");
                    if (a[1] == ExecutionModeStencilRefReplacingEXT) {
                        if (a.size() != 2)
                            return fail(error,
                                        "malformed StencilRefReplacingEXT "
                                        "execution mode");
                        if (!env_.has_capability(CapStencilExportEXT))
                            return fail(error,
                                        "StencilRefReplacingEXT execution "
                                        "mode requires the StencilExportEXT "
                                        "capability");
                        if (!env_.has_extension(
                                "SPV_EXT_shader_stencil_export"))
                            return fail(error,
                                        "StencilRefReplacingEXT execution "
                                        "mode requires OpExtension "
                                        "\"SPV_EXT_shader_stencil_export\"");
                        for (const ExecutionModeSpec& existing :
                             execution_modes_) {
                            if (existing.target == a[0] &&
                                existing.mode ==
                                    ExecutionModeStencilRefReplacingEXT)
                                return fail(error,
                                            "StencilRefReplacingEXT "
                                            "execution mode is declared more "
                                            "than once");
                        }
                    }
                } else if (a[1] == 4461) {
                    if (!env_.has_capability(4466))
                        return fail(error,
                                    "SignedZeroInfNanPreserve execution mode "
                                    "requires the SignedZeroInfNanPreserve "
                                    "capability");
                    if (a.size() != 3)
                        return fail(error,
                                    "malformed SignedZeroInfNanPreserve "
                                    "execution mode");
                    if (a[2] != 16 && a[2] != 32)
                        return fail(error,
                                    "SignedZeroInfNanPreserve width must be "
                                    "16 or 32 (Float64 is not supported)");
                } else if (a[1] == 4459 || a[1] == 4462) {
                    const bool denorm = a[1] == 4459;
                    const char* name =
                        denorm ? "DenormPreserve" : "RoundingModeRTE";
                    const uint32_t cap = denorm ? 4464 : 4467;
                    if (!env_.has_capability(cap))
                        return fail(error, std::string(name) +
                                               " execution mode requires the " +
                                               name + " capability");
                    if (a.size() != 3)
                        return fail(error, "malformed " + std::string(name) +
                                               " execution mode");
                    if (a[2] != 16 && a[2] != 32)
                        return fail(error, std::string(name) +
                                               " width must be 16 or 32 "
                                               "(Float64 is not supported)");
                } else if (a[1] == 4460) {
                    return fail(error,
                                "DenormFlushToZero execution mode is not "
                                "supported (denormals are preserved)");
                } else if (a[1] == 4463) {
                    return fail(error,
                                "RoundingModeRTZ execution mode is not "
                                "supported (rounding mode is RTE)");
                } else if (a[1] == ExecutionModeFPFastMathDefault) {
                    return fail(error,
                                "FPFastMathDefault execution mode must be "
                                "encoded with OpExecutionModeId");
                } else if (a[1] ==
                           ExecutionModeSubgroupUniformControlFlowKHR) {
                    if (a.size() != 2)
                        return fail(error,
                                    "malformed SubgroupUniformControlFlowKHR "
                                    "execution mode");
                    if (!env_.has_extension(
                            "SPV_KHR_subgroup_uniform_control_flow"))
                        return fail(error,
                                    "SubgroupUniformControlFlowKHR execution "
                                    "mode requires OpExtension "
                                    "\"SPV_KHR_subgroup_uniform_control_flow\"");
                    if (env_.version() < kSpirvVersion13)
                        return fail(error,
                                    "SubgroupUniformControlFlowKHR execution "
                                    "mode requires SPIR-V 1.3 or later");
                    if (!env_.has_capability(CapShader))
                        return fail(error,
                                    "SubgroupUniformControlFlowKHR execution "
                                    "mode requires the Shader capability");
                    if (target_model != ExecutionModelGLCompute)
                        return fail(error,
                                    "SubgroupUniformControlFlowKHR execution "
                                    "mode is only valid in compute shaders "
                                    "(subgroup operations are supported in "
                                    "the compute stage only)");
                    for (const ExecutionModeSpec& existing :
                         execution_modes_) {
                        if (existing.target == a[0] &&
                            existing.mode ==
                                ExecutionModeSubgroupUniformControlFlowKHR)
                            return fail(error,
                                        "SubgroupUniformControlFlowKHR "
                                        "execution mode is declared more "
                                        "than once");
                    }
                } else if (a[1] ==
                           ExecutionModeMaximallyReconvergesKHR) {
                    // SPV_KHR_maximal_reconvergence mode 6023 has no extra
                    // operands, requires the Shader capability and the
                    // SPV_KHR_maximal_reconvergence OpExtension, and the
                    // SPV extension itself only requires SPIR-V 1.0 (mode
                    // grammar version None; the Vulkan implementation-level
                    // SPIR-V 1.3 dependency is enforced by the Vulkan 1.1
                    // device-extension dependency).  Aurora executes the
                    // compute stage only.
                    if (a.size() != 2)
                        return fail(error,
                                    "malformed MaximallyReconvergesKHR "
                                    "execution mode");
                    if (!env_.has_extension(
                            "SPV_KHR_maximal_reconvergence"))
                        return fail(error,
                                    "MaximallyReconvergesKHR execution mode "
                                    "requires OpExtension "
                                    "\"SPV_KHR_maximal_reconvergence\"");
                    if (!env_.has_capability(CapShader))
                        return fail(error,
                                    "MaximallyReconvergesKHR execution mode "
                                    "requires the Shader capability");
                    if (target_model != ExecutionModelGLCompute)
                        return fail(error,
                                    "MaximallyReconvergesKHR execution mode "
                                    "is only supported in compute shaders");
                    for (const ExecutionModeSpec& existing :
                         execution_modes_) {
                        if (existing.target == a[0] &&
                            existing.mode ==
                                ExecutionModeMaximallyReconvergesKHR)
                            return fail(error,
                                        "MaximallyReconvergesKHR execution "
                                        "mode is declared more than once");
                    }
                } else {
                    return fail(error, "unsupported execution mode " +
                                           std::to_string(a[1]));
                }
                ExecutionModeSpec spec;
                spec.target = a[0];
                spec.mode = a[1];
                spec.is_id = false;
                for (size_t k = 2; k < a.size(); ++k)
                    spec.operands.push_back(a[k]);
                execution_modes_.push_back(std::move(spec));
                return true;
            }
            case OpExecutionModeId: {
                if (a.size() < 2)
                    return fail(error, "malformed OpExecutionModeId");
                if (env_.version() < kSpirvVersion12)
                    return fail(error,
                                "OpExecutionModeId requires SPIR-V 1.2 or "
                                "later");
                if (!saw_entry_)
                    return fail(error,
                                "OpExecutionModeId appears before "
                                "OpEntryPoint");
                auto eit = entry_point_by_function_.find(a[0]);
                if (eit == entry_point_by_function_.end())
                    return fail(error,
                                "OpExecutionModeId targets id " +
                                    std::to_string(a[0]) +
                                    " which is not the entry point");
                if (a[1] == ExecutionModeFPFastMathDefault) {
                    if (a.size() != 4)
                        return fail(error,
                                    "malformed FPFastMathDefault execution "
                                    "mode");
                    for (const ExecutionModeSpec& existing :
                         execution_modes_) {
                        if (existing.is_id && existing.target == a[0] &&
                            existing.mode ==
                                ExecutionModeFPFastMathDefault &&
                            !existing.operands.empty() &&
                            existing.operands[0] == a[2])
                            return fail(error,
                                        "FPFastMathDefault execution mode is "
                                        "applied more than once for the same "
                                        "Target Type");
                    }
                } else if (a[1] == 38) {
                    if (entry_points_[eit->second].model !=
                        ExecutionModelGLCompute)
                        return fail(error,
                                    "LocalSizeId execution mode is only "
                                    "valid in GLCompute shaders");
                    if (a.size() != 5)
                        return fail(error,
                                    "malformed LocalSizeId execution mode");
                } else {
                    return fail(error,
                                "OpExecutionModeId execution mode " +
                                    std::to_string(a[1]) +
                                    " is not supported (LocalSizeId and "
                                    "FPFastMathDefault only)");
                }
                ExecutionModeSpec spec;
                spec.target = a[0];
                spec.mode = a[1];
                spec.is_id = true;
                for (size_t k = 2; k < a.size(); ++k)
                    spec.operands.push_back(a[k]);
                execution_modes_.push_back(std::move(spec));
                return true;
            }
            case OpName: {
                if (a.size() >= 2) {
                    size_t pos = 1;
                    names_[a[0]] = decode_string(a, &pos);
                }
                return true;
            }
            case OpExtension: {
                if (a.empty())
                    return fail(error, "malformed OpExtension");
                size_t pos = 0;
                const std::string ext = decode_string(a, &pos);
                if (ext == "SPV_KHR_16bit_storage")
                    has_16bit_storage_extension_ = true;
                if (ext == "SPV_KHR_shader_draw_parameters")
                    requires_shader_draw_parameters_ = true;
                if (ext == "SPV_KHR_vulkan_memory_model")
                    uses_vulkan_memory_model_ = true;
                if (ext == "SPV_KHR_expect_assume")
                    uses_shader_expect_assume_extension_ = true;
                if (ext == "SPV_EXT_replicated_composites")
                    uses_shader_replicated_composites_extension_ = true;
                if (ext == "SPV_KHR_relaxed_extended_instruction")
                    uses_shader_relaxed_extended_instruction_extension_ =
                        true;
                if (ext == "SPV_KHR_non_semantic_info")
                    uses_non_semantic_info_ = true;
                if (ext == "SPV_KHR_float_controls2")
                    uses_shader_float_controls2_extension_ = true;
                if (ext == "SPV_EXT_shader_stencil_export")
                    uses_shader_stencil_export_extension_ = true;
                if (ext == "SPV_KHR_workgroup_memory_explicit_layout")
                    uses_workgroup_memory_explicit_layout_extension_ = true;
                return env_.add_extension(ext, error);
            }
            case OpMemberName:
            case OpSource:
            case OpSourceContinued:
            case OpString:
            case OpLine:
            case OpNoLine:
            case OpModuleProcessed:
                return true;
            case OpSourceExtension: {
                // S5.3 clean-room compiler metadata: a module-level source
                // extension naming the default cache policy for global
                // load/store and texture instructions.  The numeric value is
                // emitted into the instruction sideband by the AISA backend:
                // 0 inherit, 1 default, 2 evict_first, 3 no_allocate; 4..7
                // and unknown/malformed spellings are rejected loudly here.
                size_t pos = 0;
                const std::string ext = decode_string(a, &pos);
                const std::string prefix = "AURORA.cache_policy=";
                if (ext.rfind(prefix, 0) != 0) return true;
                const std::string val = ext.substr(prefix.size());
                uint32_t code = 0;
                bool parsed = false;
                if (val == "inherit") { code = 0; parsed = true; }
                else if (val == "default") { code = 1; parsed = true; }
                else if (val == "evict_first") { code = 2; parsed = true; }
                else if (val == "no_allocate") { code = 3; parsed = true; }
                else if (!val.empty() &&
                         val.find_first_not_of("0123456789") ==
                             std::string::npos &&
                         val.size() <= 2) {
                    code = static_cast<uint32_t>(std::strtoul(val.c_str(),
                                                              nullptr, 10));
                    parsed = true;
                }
                if (!parsed || code >= 4) {
                    return fail(error,
                                "invalid AURORA.cache_policy SPIR-V metadata "
                                "'" + ext + "' (supported: inherit/default/"
                                "evict_first/no_allocate or 0..3; reserved 4..7 "
                                "and malformed values are rejected)");
                }
                if (has_cache_policy_ && cache_policy_ != code) {
                    return fail(error,
                                "conflicting AURORA.cache_policy metadata "
                                "declarations");
                }
                has_cache_policy_ = true;
                cache_policy_ = code;
                return true;
            }
            case OpExtInstImport: {
                if (a.empty()) return fail(error, "malformed OpExtInstImport");
                size_t pos = 1;
                const std::string name = decode_string(a, &pos);
                if (name != "GLSL.std.450" && !is_non_semantic_ext_set(name))
                    return fail(error, "unsupported extended-instruction set '" +
                                           name + "'");
                // SPV_KHR_non_semantic_info: NonSemantic.* imports require the
                // OpExtension or SPIR-V 1.6 (where the rules are core).
                if (name.rfind("NonSemantic.", 0) == 0 &&
                    spv_version_ < kSpirvVersion16 &&
                    !env_.has_extension("SPV_KHR_non_semantic_info"))
                    return fail(error,
                                "NonSemantic extended-instruction set '" +
                                    name +
                                    "' requires OpExtension "
                                    "\"SPV_KHR_non_semantic_info\" or "
                                    "SPIR-V 1.6");
                if (is_non_semantic_ext_set(name))
                    uses_non_semantic_info_ = true;
                ext_imports_[a[0]] = name;
                return true;
            }
            case OpExtInst: {
                if (a.size() < 4) return fail(error, "malformed OpExtInst");
                auto eit = ext_imports_.find(a[2]);
                if (eit == ext_imports_.end())
                    return fail(error,
                                "OpExtInst references an unknown "
                                "extended-instruction set");
                if (is_non_semantic_ext_set(eit->second)) {
                    // Drop non-semantic instructions at any module/function
                    // placement.  Their result has no semantic value; record
                    // the id so a semantic use can be rejected loudly.
                    NonSemanticExtInstRecord rec;
                    rec.word_index = current_word_index_;
                    rec.result_type = a[0];
                    rec.result_id = a[1];
                    rec.set_id = a[2];
                    rec.ext_opcode = a[3];
                    rec.operands.assign(a.begin() + 4, a.end());
                    rec.forward_refs = false;
                    non_semantic_records_.push_back(std::move(rec));
                    non_semantic_result_ids_.insert(a[1]);
                    return true;
                }
                if (!append(op, a))
                    return fail(error,
                                "semantic OpExtInst appears outside a basic "
                                "block");
                return true;
            }
            case OpExtInstWithForwardRefsKHR: {
                if (a.size() < 4)
                    return fail(error,
                                "malformed OpExtInstWithForwardRefsKHR");
                if (!env_.has_extension(
                        "SPV_KHR_relaxed_extended_instruction"))
                    return fail(error,
                                "OpExtInstWithForwardRefsKHR requires "
                                "OpExtension "
                                "\"SPV_KHR_relaxed_extended_instruction\"");
                if (spv_version_ < kSpirvVersion16 &&
                    !env_.has_extension("SPV_KHR_non_semantic_info"))
                    return fail(error,
                                "SPV_KHR_relaxed_extended_instruction requires "
                                "OpExtension \"SPV_KHR_non_semantic_info\" "
                                "(or SPIR-V 1.6)");
                const uint32_t bound = env_.header().bound;
                auto check_id = [&](uint32_t id, const char* role) -> bool {
                    if (id == 0 || id >= bound)
                        return fail(error,
                                    std::string("OpExtInstWithForwardRefsKHR ") +
                                        role + " <id> " +
                                        std::to_string(id) +
                                        " is outside the module bound " +
                                        std::to_string(bound));
                    return true;
                };
                if (!check_id(a[0], "result type") ||
                    !check_id(a[1], "result") ||
                    !check_id(a[2], "set"))
                    return false;
                auto eit = ext_imports_.find(a[2]);
                if (eit == ext_imports_.end() ||
                    !is_non_semantic_ext_set(eit->second))
                    return fail(error,
                                "OpExtInstWithForwardRefsKHR requires an "
                                "imported non-semantic extended-instruction "
                                "set");
                if (!type_of(a[0]))
                    return fail(error,
                                "OpExtInstWithForwardRefsKHR result type %" +
                                    std::to_string(a[0]) +
                                    " is not a defined type");
                if (a.size() < 5)
                    return fail(error,
                                "OpExtInstWithForwardRefsKHR requires at "
                                "least one forward reference operand");
                for (size_t k = 4; k < a.size(); ++k)
                    if (!check_id(a[k], "operand")) return false;
                NonSemanticExtInstRecord rec;
                rec.word_index = current_word_index_;
                rec.result_type = a[0];
                rec.result_id = a[1];
                rec.set_id = a[2];
                rec.ext_opcode = a[3];
                rec.operands.assign(a.begin() + 4, a.end());
                rec.forward_refs = true;
                non_semantic_records_.push_back(std::move(rec));
                non_semantic_result_ids_.insert(a[1]);
                uses_shader_relaxed_extended_instruction_ = true;
                return true;
            }
            case OpTypeVoid:
            case OpTypeBool:
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case OpTypeMatrix:
            case OpTypeRuntimeArray:
            case OpTypeArray:
            case OpTypeStruct:
            case OpTypePointer:
            case OpTypeFunction:
            case OpTypeCooperativeMatrixKHR:
                return handle_type(op, a, error);
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
                return handle_type(op, a, error);
            case OpTypeOpaque:
                return fail(error,
                            "opaque SPIR-V types are not supported");
            case OpTypeForwardPointer:
                if (a.size() != 2)
                    return fail(error, "malformed OpTypeForwardPointer");
                return true;
            case OpConstant:
            case OpConstantTrue:
            case OpConstantFalse:
            case OpConstantComposite:
            case OpConstantNull:
            case OpSpecConstant:
            case OpSpecConstantTrue:
            case OpSpecConstantFalse:
            case OpSpecConstantComposite:
            case OpSpecConstantOp:
                return handle_constant(op, a, error);
            case OpConstantCompositeReplicateEXT:
            case OpSpecConstantCompositeReplicateEXT: {
                const char* name =
                    op == OpConstantCompositeReplicateEXT
                        ? "OpConstantCompositeReplicateEXT"
                        : "OpSpecConstantCompositeReplicateEXT";
                if (in_function_)
                    return fail(error, std::string(name) +
                                           " must appear at module scope");
                if (!env_.has_capability(CapReplicatedCompositesEXT))
                    return fail(error, std::string(name) +
                                           " requires SPIR-V capability "
                                           "ReplicatedCompositesEXT");
                if (a.size() != 3)
                    return fail(error,
                                "malformed " + std::string(name) +
                                    " (expected Result Type, Result and "
                                    "Value operands)");
                return handle_constant(op, a, error);
            }
            case OpCompositeConstructReplicateEXT: {
                if (!env_.has_capability(CapReplicatedCompositesEXT))
                    return fail(error,
                                "OpCompositeConstructReplicateEXT requires "
                                "SPIR-V capability ReplicatedCompositesEXT");
                if (a.size() != 3)
                    return fail(error,
                                "malformed OpCompositeConstructReplicateEXT "
                                "(expected Result Type, Result and Value "
                                "operands)");
                if (!in_function_ || !cur_fn_ || cur_fn_->blocks.empty())
                    return fail(error,
                                "OpCompositeConstructReplicateEXT appears "
                                "outside a basic block");
                const uint32_t bound = env_.header().bound;
                if (a[0] == 0 || a[0] >= bound || a[1] == 0 ||
                    a[1] >= bound || a[2] == 0 || a[2] >= bound)
                    return fail(error,
                                "OpCompositeConstructReplicateEXT "
                                "type/result/value <id> is outside the "
                                "module bound");
                if (defined_at_.count(a[1]) != 0 ||
                    constants_.count(a[1]) != 0)
                    return fail(error,
                                "OpCompositeConstructReplicateEXT result id " +
                                    std::to_string(a[1]) +
                                    " duplicates an existing SPIR-V result "
                                    "id");
                replicated_result_ids_.insert(a[1]);
                return append(op, a);
            }
            case OpUndef: {
                if (a.size() != 2)
                    return fail(error, "malformed OpUndef");
                parsed_value_types_[a[1]] = a[0];
                if (in_function_) return append(op, a);
                // A module-scope OpUndef is a legal constant-shaped value; its
                // contents are undefined, so materialize it as zero.  This is
                // valid for any use that does not observe the undefined value
                // (e.g. OpVectorShuffle padding operands).
                Constant c;
                c.type = a[0];
                c.words = {0u};
                c.null_constant = true;
                constants_[a[1]] = c;
                return true;
            }
            case OpDecorate:
            case OpMemberDecorate:
                if (a.size() < 2)
                    return fail(error, "malformed decoration instruction");
                raw_decorations_.push_back({op, a});
                return true;
            case OpDecorationGroup:
                if (a.size() != 1)
                    return fail(error, "malformed OpDecorationGroup");
                if (!decoration_groups_.insert(a[0]).second)
                    return fail(error,
                                "duplicate OpDecorationGroup result id " +
                                    std::to_string(a[0]));
                return true;
            case OpGroupDecorate:
                if (a.size() < 1)
                    return fail(error, "malformed OpGroupDecorate");
                raw_decorations_.push_back({op, a});
                return true;
            case OpGroupMemberDecorate:
                if (a.size() < 3 || (a.size() % 2) != 1)
                    return fail(error, "malformed OpGroupMemberDecorate");
                raw_decorations_.push_back({op, a});
                return true;
            case OpDecorateId:
                if (a.size() < 3)
                    return fail(error, "malformed OpDecorateId");
                return fail(error,
                            "OpDecorateId decoration " +
                                std::to_string(a[1]) +
                                " is not supported by the Aurora shader "
                                "front-end");
            case OpDecorateString:
            case OpMemberDecorateString:
                return fail(error,
                            "SPIR-V string decorations are not supported by "
                            "the Aurora shader front-end");
            case OpVariable: {
                if (a.size() < 3) return fail(error, "malformed OpVariable");
                Variable v;
                v.type = a[0];
                v.storage = a[2];
                v.initializer = a.size() > 3 ? a[3] : 0;
                parsed_value_types_[a[1]] = a[0];
                v.name = names_.count(a[1]) ? names_[a[1]] : "";
                if (in_function_) {
                    if (v.storage != StorageFunction)
                        return fail(error,
                                    "only Function storage-class variables are "
                                    "allowed inside a function");
                    if (!cur_fn_)
                        return fail(error, "function variable outside a "
                                           "function");
                    if (cur_fn_->vars.count(a[1]) ||
                        variables_.count(a[1]))
                        return fail(error,
                                    "duplicate OpVariable result id " +
                                        std::to_string(a[1]));
                    cur_fn_->vars[a[1]] = v;
                } else {
                    if (variables_.count(a[1]))
                        return fail(error,
                                    "duplicate OpVariable result id " +
                                        std::to_string(a[1]));
                    variables_[a[1]] = v;
                }
                return true;
            }
            case OpFunction: {
                if (in_function_)
                    return fail(error, "nested OpFunction is malformed");
                if (a.size() < 4) return fail(error, "malformed OpFunction");
                in_function_ = true;
                Function f;
                f.id = a[1];
                f.return_type = a[0];
                functions_.push_back(std::move(f));
                cur_fn_ = &functions_.back();
                return true;
            }
            case OpFunctionParameter: {
                if (!in_function_ || !cur_fn_ || a.size() < 2)
                    return fail(error, "malformed OpFunctionParameter");
                cur_fn_->param_types.push_back(a[0]);
                cur_fn_->param_ids.push_back(a[1]);
                parsed_value_types_[a[1]] = a[0];
                return true;
            }
            case OpFunctionEnd:
                if (!in_function_) return fail(error, "stray OpFunctionEnd");
                in_function_ = false;
                cur_fn_ = nullptr;
                return true;
            case OpLabel: {
                if (!in_function_ || !cur_fn_ || a.empty())
                    return fail(error, "stray OpLabel");
                Block b;
                b.id = a[0];
                cur_fn_->blocks.push_back(b);
                return true;
            }
            case OpNop:
                return true;
            default:
                if (!in_function_)
                    return fail(error,
                                "SPIR-V opcode " + std::to_string(op) +
                                    " is not supported at module scope");
                if (!cur_fn_ || cur_fn_->blocks.empty())
                    return fail(error,
                                "SPIR-V opcode " + std::to_string(op) +
                                    " appears outside a basic block");
                return append(op, a);
        }
    }

    bool Frontend::append(uint16_t op, const std::vector<uint32_t>& args) {
        if (!cur_fn_ || cur_fn_->blocks.empty()) return false;
        const uint32_t result_id = instruction_result_id(op, args);
        if (result_id != 0 && args.size() >= 2)
            parsed_value_types_[result_id] = args[0];
        Insn i;
        i.op = op;
        i.args = args;
        cur_fn_->blocks.back().insns.push_back(std::move(i));
        return true;
    }

    bool Frontend::handle_type(uint16_t op, const std::vector<uint32_t>& a,
                     std::string* error) {
        if (a.empty()) return fail(error, "type instruction without result id");
        const uint32_t id = a[0];
        Type t;
        switch (op) {
            case OpTypeVoid: t.kind = Type::Void; break;
            case OpTypeBool: t.kind = Type::Bool; break;
            case OpTypeInt:
                if (a.size() < 3) return fail(error, "malformed OpTypeInt");
                if (a[1] != 8 && a[1] != 16 && a[1] != 32 && a[1] != 64)
                    return fail(error, "unsupported SPIR-V integer width " +
                                           std::to_string(a[1]) +
                                           " (8/16/32/64 bits only)");
                if (a[1] == 8 && !env_.has_capability(CapInt8) &&
                    !env_.has_capability(CapStorageBuffer8BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer8BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant8))
                    return fail(error,
                                "8-bit integer type requires SPIR-V "
                                "Int8 or an 8-bit storage capability");
                if (a[1] == 16 && !env_.has_capability(CapInt16) &&
                    !env_.has_capability(CapStorageBuffer16BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer16BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant16) &&
                    !env_.has_capability(CapStorageInputOutput16))
                    return fail(error,
                                "16-bit integer type requires SPIR-V "
                                "Int16 or a 16-bit storage capability");
                if (a[1] == 64 && !env_.has_capability(CapInt64) &&
                    !env_.has_capability(CapInt64Atomics))
                    return fail(error,
                                "64-bit integer type requires SPIR-V "
                                "Int64 capability");
                if (a[2] != 0 && a[2] != 1)
                    return fail(error,
                                "malformed OpTypeInt signedness " +
                                    std::to_string(a[2]));
                t.kind = Type::Int;
                t.width = a[1];
                t.is_signed = a[2] != 0;
                break;
            case OpTypeFloat:
                if (a.size() < 2) return fail(error, "malformed OpTypeFloat");
                if (a[1] == 64)
                    return fail(error,
                                "Float64 (64-bit floating-point) types are "
                                "not supported by the Aurora shader front-end");
                if (a[1] == 16 &&
                    !env_.has_capability(CapFloat16) &&
                    !env_.has_capability(CapFloat16Buffer) &&
                    !env_.has_capability(CapStorageBuffer16BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer16BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant16) &&
                    !env_.has_capability(CapStorageInputOutput16))
                    return fail(error,
                                "16-bit float type requires SPIR-V Float16 "
                                "or a 16-bit storage capability");
                if (a[1] != 16 && a[1] != 32)
                    return fail(error, "unsupported SPIR-V float width " +
                                           std::to_string(a[1]) +
                                           " (16/32 bits only; Float64 is "
                                           "not supported)");
                t.kind = Type::Float;
                t.width = a[1];
                break;
            case OpTypeVector:
                if (a.size() < 3) return fail(error, "malformed OpTypeVector");
                if (a[2] < 2 || a[2] > 4)
                    return fail(error,
                                "unsupported SPIR-V vector component count " +
                                    std::to_string(a[2]) +
                                    " (2..4 components only)");
                t.kind = Type::Vector;
                t.elem = a[1];
                t.count = a[2];
                break;
            case OpTypeMatrix:
                if (a.size() < 3) return fail(error, "malformed OpTypeMatrix");
                if (a[2] < 2 || a[2] > 4)
                    return fail(error,
                                "unsupported SPIR-V matrix column count " +
                                    std::to_string(a[2]) +
                                    " (2..4 columns only)");
                t.kind = Type::Matrix;
                t.elem = a[1];
                t.count = a[2];
                break;
            case OpTypeRuntimeArray:
                if (a.size() < 2)
                    return fail(error, "malformed OpTypeRuntimeArray");
                t.kind = Type::RuntimeArray;
                t.elem = a[1];
                break;
            case OpTypeArray:
                if (a.size() < 3) return fail(error, "malformed OpTypeArray");
                t.kind = Type::Array;
                t.elem = a[1];
                t.length_id = a[2];
                break;
            case OpTypeStruct:
                t.kind = Type::Struct;
                if (a.empty()) return fail(error, "malformed OpTypeStruct");
                t.members.assign(a.begin() + 1, a.end());
                break;
            case OpTypePointer:
                if (a.size() < 3) return fail(error, "malformed OpTypePointer");
                if (a[1] == StoragePhysicalStorageBuffer &&
                    !env_.has_capability(CapPhysicalStorageBufferAddresses))
                    return fail(error,
                                "PhysicalStorageBuffer pointer requires "
                                "SPIR-V PhysicalStorageBufferAddresses "
                                "capability");
                t.kind = Type::Pointer;
                t.width = a[1];
                t.elem = a[2];
                break;
            case OpTypeFunction:
                t.kind = Type::Function;
                t.elem = a.size() > 1 ? a[1] : 0;
                break;
            case OpTypeImage:
                if (a.size() < 7) return fail(error, "malformed OpTypeImage");
                t.kind = Type::Image;
                t.elem = a[1];
                t.image_dim = a[2];
                t.image_depth = a[3];
                t.image_arrayed = a[4];
                t.image_ms = a[5];
                t.image_sampled = a[6];
                t.image_format = a.size() > 7 ? a[7] : 0;
                break;
            case OpTypeSampler:
                t.kind = Type::Sampler;
                break;
            case OpTypeSampledImage:
                if (a.size() < 2)
                    return fail(error, "malformed OpTypeSampledImage");
                t.kind = Type::SampledImage;
                t.elem = a[1];
                break;
            case OpTypeCooperativeMatrixKHR:
                if (a.size() < 6)
                    return fail(error,
                                "malformed OpTypeCooperativeMatrixKHR");
                if (!env_.has_capability(CapCooperativeMatrixKHR))
                    return fail(error,
                                "OpTypeCooperativeMatrixKHR requires SPIR-V "
                                "CooperativeMatrixKHR capability");
                if (!env_.has_extension("SPV_KHR_cooperative_matrix"))
                    return fail(error,
                                "OpTypeCooperativeMatrixKHR requires the "
                                "SPV_KHR_cooperative_matrix extension");
                t.kind = Type::Coop;
                t.coop_component = a[1];
                t.coop_scope_id = a[2];
                t.coop_rows_id = a[3];
                t.coop_cols_id = a[4];
                t.coop_use_id = a[5];
                break;
            default:
                return fail(error, "unknown type opcode");
        }
        types_[id] = t;
        return true;
    }

    namespace {
    uint32_t spec_f32_to_f16_bits(uint32_t x) {
        const uint32_t sign = (x >> 16) & 0x8000u;
        const uint32_t exp = (x >> 23) & 0xFFu;
        uint32_t mant = x & 0x7FFFFFu;
        if (exp == 0xFFu)
            return sign | 0x7C00u | (mant ? 0x200u : 0u);
        const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
        if (e >= 31) return sign | 0x7C00u;
        if (e <= 0) {
            if (e < -10) return sign;
            mant |= 0x800000u;
            const uint32_t shift = static_cast<uint32_t>(14 - e);
            uint32_t half = mant >> shift;
            const uint32_t rem = mant & ((1u << shift) - 1u);
            const uint32_t halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
            return sign | half;
        }
        uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
        return sign | half;
    }
    uint32_t spec_f16_to_f32_bits(uint32_t h16) {
        const uint32_t h = h16 & 0xFFFFu;
        const uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        if (exp == 0) {
            if (mant == 0) return sign;
            int e = -14;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            return sign | (static_cast<uint32_t>(e + 127) << 23) |
                   (mant << 13);
        }
        if (exp == 31)
            return sign | 0x7F800000u | (mant << 13);
        return sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    }  // namespace

    bool Frontend::handle_spec_constant_op(const std::vector<uint32_t>& a,
                                 std::string* error) {
        if (a.size() < 4)
            return fail(error, "malformed OpSpecConstantOp");
        const uint32_t result_type = a[0];
        const uint32_t result_id = a[1];
        const uint32_t opcode = a[2];
        const Type* rt = type_of(result_type);
        if (!rt)
            return fail(error,
                        "OpSpecConstantOp result type is unknown (id " +
                            std::to_string(result_type) + ")");
        const bool result_bool = rt->kind == Type::Bool;
        const bool result_int =
            rt->kind == Type::Int &&
            (rt->width == 8 || rt->width == 16 || rt->width == 32 ||
             rt->width == 64);
        const bool result_float =
            rt->kind == Type::Float &&
            (rt->width == 16 || rt->width == 32);
        if (!result_bool && !result_int && !result_float)
            return fail(error,
                        "OpSpecConstantOp supports scalar 8/16/32/64-bit "
                        "integer, 16/32-bit float and boolean result types "
                        "only");
        auto mask_for = [](uint32_t bits) -> uint64_t {
            if (bits == 0) return 0;
            if (bits >= 64) return ~uint64_t(0);
            return (uint64_t(1) << bits) - 1;
        };
        auto const_scalar = [&](uint32_t id, uint64_t* value,
                                const Type** ty_out) -> bool {
            auto cit = constants_.find(id);
            if (cit == constants_.end() || cit->second.composite ||
                cit->second.words.empty())
                return false;
            const Constant& c = cit->second;
            const Type* t = type_of(c.type);
            if (!t) return false;
            uint64_t v = 0;
            if (t->kind == Type::Bool) {
                v = c.words[0] & 1u;
            } else if (t->kind == Type::Int &&
                       (t->width == 8 || t->width == 16 ||
                        t->width == 32 || t->width == 64)) {
                v = c.words[0];
                if (t->width == 64) {
                    if (c.words.size() < 2) return false;
                    v |= static_cast<uint64_t>(c.words[1]) << 32;
                } else {
                    v &= mask_for(t->width);
                }
            } else if (t->kind == Type::Float &&
                       (t->width == 16 || t->width == 32)) {
                v = c.words[0] & mask_for(t->width);
            } else {
                return false;
            }
            *value = v;
            if (ty_out) *ty_out = t;
            return true;
        };
        auto operand = [&](size_t idx, uint64_t* value, const Type** ty,
                           uint32_t* width) -> bool {
            if (3 + idx >= a.size())
                return fail(error, "OpSpecConstantOp is missing operand " +
                                       std::to_string(idx));
            const uint32_t id = a[3 + idx];
            if (!const_scalar(id, value, ty))
                return fail(error,
                            "OpSpecConstantOp operand %" + std::to_string(id) +
                                " is not a scalar 8/16/32/64-bit integer, "
                                "16/32-bit float or boolean constant");
            *width = ((*ty)->kind == Type::Bool) ? 1u : (*ty)->width;
            return true;
        };
        auto sx = [&](uint64_t v, uint32_t bits) -> int64_t {
            if (bits >= 64) return static_cast<int64_t>(v);
            const uint64_t m = mask_for(bits);
            uint64_t u = v & m;
            const uint64_t sign = uint64_t(1) << (bits - 1);
            if (u & sign) u |= ~m;
            if (bits <= 32)
                return static_cast<int64_t>(
                    static_cast<int32_t>(static_cast<uint32_t>(u)));
            return static_cast<int64_t>(u);
        };
        auto put_result = [&](uint64_t v) {
            Constant c;
            c.type = result_type;
            c.composite = false;
            if (result_bool) {
                c.words = {v ? 1u : 0u};
            } else if (result_float) {
                c.words = {static_cast<uint32_t>(v & mask_for(rt->width))};
            } else if (rt->width == 64) {
                c.words.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFull));
                c.words.push_back(static_cast<uint32_t>(v >> 32));
            } else {
                c.words = {static_cast<uint32_t>(v & mask_for(rt->width))};
            }
            constants_[result_id] = c;
        };
        auto int_operand_ok = [&](const Type* t) {
            return t && t->kind != Type::Float;
        };
        const uint32_t rbits = result_bool ? 1u : rt->width;
        uint64_t a0 = 0, a1 = 0, a2 = 0;
        const Type* t0 = nullptr;
        const Type* t1 = nullptr;
        const Type* t2 = nullptr;
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        auto need2 = [&]() -> bool {
            return operand(0, &a0, &t0, &w0) &&
                   operand(1, &a1, &t1, &w1);
        };
        auto need2_int = [&]() -> bool {
            if (!need2()) return false;
            if (!int_operand_ok(t0) || !int_operand_ok(t1))
                return fail(error,
                            "OpSpecConstantOp integer/bitwise opcode requires "
                            "integer or boolean operands");
            return true;
        };
        auto check_not_float = [&](const Type* t) -> bool {
            if (t && t->kind == Type::Float)
                return fail(error,
                            "OpSpecConstantOp integer/bitwise opcode requires "
                            "integer or boolean operands");
            return true;
        };
        switch (opcode) {
            case OpIAdd:
                if (!need2_int()) return false;
                put_result((a0 + a1) & mask_for(rbits));
                return true;
            case OpISub:
                if (!need2_int()) return false;
                put_result((a0 - a1) & mask_for(rbits));
                return true;
            case OpIMul:
                if (!need2_int()) return false;
                put_result((a0 * a1) & mask_for(rbits));
                return true;
            case OpUDiv:
            case OpUMod: {
                if (!need2_int()) return false;
                if (a1 == 0)
                    return fail(error,
                                "OpSpecConstantOp division by zero");
                put_result(opcode == OpUDiv ? (a0 / a1) : (a0 % a1));
                return true;
            }
            case OpSDiv:
            case OpSRem:
            case OpSMod: {
                if (!need2_int()) return false;
                const uint32_t bits = w0 == 0 ? 32u : w0;
                const int64_t sa = sx(a0, bits);
                const int64_t sb = sx(a1, bits);
                if (sb == 0)
                    return fail(error,
                                "OpSpecConstantOp division by zero");
                const int64_t min_val =
                    bits >= 64 ? std::numeric_limits<int64_t>::min()
                               : -(int64_t(1) << (bits - 1));
                const bool min_neg = sa == min_val && sb == -1;
                int64_t r = 0;
                if (opcode == OpSDiv) {
                    r = min_neg ? sa : sa / sb;
                } else if (opcode == OpSRem) {
                    r = min_neg ? 0 : (sa % sb);
                } else {
                    if (min_neg) {
                        r = 0;
                    } else {
                        const int64_t rem = sa % sb;
                        r = rem;
                        if (r != 0 && ((r < 0) != (sb < 0))) r += sb;
                    }
                }
                put_result(static_cast<uint64_t>(r) & mask_for(rbits));
                return true;
            }
            case OpSNegate:
                if (!operand(0, &a0, &t0, &w0) || !check_not_float(t0))
                    return false;
                put_result((~a0 + 1ull) & mask_for(rbits));
                return true;
            case OpNot:
                if (!operand(0, &a0, &t0, &w0) || !check_not_float(t0))
                    return false;
                put_result((~a0) & mask_for(rbits));
                return true;
            case OpBitwiseAnd:
            case OpLogicalAnd:
                if (!need2_int()) return false;
                put_result((a0 & a1) & mask_for(rbits));
                return true;
            case OpBitwiseOr:
            case OpLogicalOr:
                if (!need2_int()) return false;
                put_result((a0 | a1) & mask_for(rbits));
                return true;
            case OpBitwiseXor:
                if (!need2_int()) return false;
                put_result((a0 ^ a1) & mask_for(rbits));
                return true;
            case OpLogicalNot:
                if (!operand(0, &a0, &t0, &w0) || !check_not_float(t0))
                    return false;
                put_result((a0 & 1u) ? 0u : 1u);
                return true;
            case OpLogicalEqual:
            case OpLogicalNotEqual:
            case OpIEqual:
            case OpINotEqual:
                if (!need2_int()) return false;
                if (opcode == OpIEqual || opcode == OpINotEqual) {
                    const uint32_t bits = w0 == 0 ? 32u : w0;
                    const uint64_t m = mask_for(bits);
                    const bool eq = (a0 & m) == (a1 & m);
                    put_result((opcode == OpIEqual) == eq ? 1u : 0u);
                } else {
                    const bool eq = (a0 & 1u) == (a1 & 1u);
                    put_result((opcode == OpLogicalEqual) == eq ? 1u : 0u);
                }
                return true;
            case OpUGreaterThan:
            case OpUGreaterThanEqual:
            case OpULessThan:
            case OpULessThanEqual:
            case OpSGreaterThan:
            case OpSGreaterThanEqual:
            case OpSLessThan:
            case OpSLessThanEqual: {
                if (!need2_int()) return false;
                const uint32_t bits = w0 == 0 ? 32u : w0;
                const uint64_t m = mask_for(bits);
                const uint64_t ua = a0 & m, ub = a1 & m;
                const int64_t sa = sx(a0, bits), sb = sx(a1, bits);
                const bool signed_op =
                    t0 && t0->kind == Type::Int && t0->is_signed;
                bool truth = false;
                switch (opcode) {
                    case OpUGreaterThan: truth = ua > ub; break;
                    case OpUGreaterThanEqual: truth = ua >= ub; break;
                    case OpULessThan: truth = ua < ub; break;
                    case OpULessThanEqual: truth = ua <= ub; break;
                    case OpSGreaterThan: truth = signed_op ? (sa > sb) : (ua > ub); break;
                    case OpSGreaterThanEqual: truth = signed_op ? (sa >= sb) : (ua >= ub); break;
                    case OpSLessThan: truth = signed_op ? (sa < sb) : (ua < ub); break;
                    default: truth = signed_op ? (sa <= sb) : (ua <= ub); break;
                }
                put_result(truth ? 1u : 0u);
                return true;
            }
            case OpShiftLeftLogical:
            case OpShiftRightLogical:
            case OpShiftRightArithmetic: {
                if (!need2_int()) return false;
                const uint32_t bits = rbits == 0 ? 32u : rbits;
                if (a1 >= bits)
                    return fail(error,
                                "OpSpecConstantOp shift amount " +
                                    std::to_string(a1) +
                                    " is outside the " +
                                    std::to_string(bits) + "-bit width");
                const uint64_t m = mask_for(bits);
                const uint64_t va = a0 & m;
                uint64_t res = 0;
                if (opcode == OpShiftLeftLogical) {
                    res = (va << a1) & m;
                } else if (opcode == OpShiftRightLogical) {
                    res = (va >> a1) & m;
                } else {
                    const int64_t sv = sx(va, bits);
                    res = static_cast<uint64_t>(sv >> a1) & m;
                }
                put_result(res);
                return true;
            }
            case OpSelect: {
                if (!operand(0, &a0, &t0, &w0) ||
                    !operand(1, &a1, &t1, &w1) ||
                    !operand(2, &a2, &t2, &w2))
                    return false;
                if (!check_not_float(t0)) return false;
                put_result((a0 & 1u) ? a1 : a2);
                return true;
            }
            case OpUConvert:
            case OpSConvert: {
                if (!operand(0, &a0, &t0, &w0)) return false;
                if (!result_int || !int_operand_ok(t0))
                    return fail(error,
                                "OpSpecConstantOp integer conversion requires "
                                "integer result and operand types");
                uint64_t v = a0;
                if (opcode == OpSConvert && t0->kind == Type::Int &&
                    t0->is_signed && w0 < rbits)
                    v = static_cast<uint64_t>(sx(a0, w0));
                else if (opcode == OpSConvert && w0 >= rbits)
                    v &= mask_for(rbits);
                put_result(v & mask_for(rbits));
                return true;
            }
            case OpBitcast: {
                if (!operand(0, &a0, &t0, &w0)) return false;
                if (result_bool || !t0 || t0->kind == Type::Bool ||
                    w0 != rbits)
                    return fail(error,
                                "OpSpecConstantOp Bitcast requires equal-width "
                                "scalar integer/float operand and result");
                put_result(a0 & mask_for(rbits));
                return true;
            }
            case OpFConvert: {
                if (!operand(0, &a0, &t0, &w0)) return false;
                if (!result_float || !t0 || t0->kind != Type::Float ||
                    (w0 != 16 && w0 != 32))
                    return fail(error,
                                "OpSpecConstantOp FConvert requires scalar "
                                "16/32-bit float operand and result");
                if (w0 == rbits) {
                    put_result(a0 & mask_for(rbits));
                } else if (w0 == 32 && rbits == 16) {
                    put_result(spec_f32_to_f16_bits(
                        static_cast<uint32_t>(a0)));
                } else if (w0 == 16 && rbits == 32) {
                    put_result(spec_f16_to_f32_bits(
                        static_cast<uint32_t>(a0)));
                } else {
                    return fail(error,
                                "OpSpecConstantOp FConvert supports only "
                                "16<->32-bit scalar conversion");
                }
                return true;
            }
            case OpCompositeExtract: {
                if (a.size() < 5)
                    return fail(error,
                                "malformed OpSpecConstantOp CompositeExtract");
                uint32_t cur = a[3];
                for (size_t k = 4; k < a.size(); ++k) {
                    auto cit = constants_.find(cur);
                    if (cit == constants_.end() || !cit->second.composite ||
                        cit->second.words.empty())
                        return fail(error,
                                    "OpSpecConstantOp CompositeExtract "
                                    "operand is not a composite constant");
                    const Constant& cc = cit->second;
                    const uint32_t idx = a[k];
                    if (cc.replicated) {
                        auto vit = constants_.find(cc.words[0]);
                        if (vit == constants_.end())
                            return fail(
                                error,
                                "OpSpecConstantOp CompositeExtract replicated "
                                "constant Value is not a constant or OpUndef");
                        uint32_t count = 0;
                        if (!replicated_composite_constituents(
                                cc.type, vit->second.type, &count,
                                "OpSpecConstantOp CompositeExtract replicated "
                                "constant",
                                error))
                            return false;
                        if (idx >= count)
                            return fail(error,
                                        "OpSpecConstantOp CompositeExtract "
                                        "index out of range");
                        cur = cc.words[0];
                    } else {
                        if (idx >= cc.words.size())
                            return fail(error,
                                        "OpSpecConstantOp CompositeExtract "
                                        "index out of range");
                        cur = cc.words[idx];
                    }
                }
                uint64_t value = 0;
                const Type* cty = nullptr;
                if (!const_scalar(cur, &value, &cty))
                    return fail(error,
                                "OpSpecConstantOp CompositeExtract result is "
                                "not a scalar constant");
                put_result(value & mask_for(rbits));
                return true;
            }
            default:
                return fail(error,
                            "OpSpecConstantOp opcode " +
                                std::to_string(opcode) +
                                " is not supported (bounded scalar "
                                "8/16/32/64-bit integer/boolean arithmetic, "
                                "bitwise, shift, compare, logical, select, "
                                "UConvert/SConvert/Bitcast and 16/32-bit "
                                "FConvert ops)");
        }
    }

    bool Frontend::handle_constant(uint16_t op, const std::vector<uint32_t>& a,
                         std::string* error) {
        if (a.size() < 2) return fail(error, "malformed constant");
        parsed_value_types_[a[1]] = a[0];
        if (op == OpConstantCompositeReplicateEXT ||
            op == OpSpecConstantCompositeReplicateEXT) {
            const char* name =
                op == OpConstantCompositeReplicateEXT
                    ? "OpConstantCompositeReplicateEXT"
                    : "OpSpecConstantCompositeReplicateEXT";
            if (a.size() != 3)
                return fail(error,
                            "malformed " + std::string(name) +
                                " (expected Result Type, Result and Value "
                                "operands)");
            const uint32_t bound = env_.header().bound;
            if (a[0] == 0 || a[0] >= bound || a[1] == 0 ||
                a[1] >= bound || a[2] == 0 || a[2] >= bound)
                return fail(error,
                            std::string(name) +
                                " type/result/value <id> is outside the "
                                "module bound");
            if (defined_at_.count(a[1]) != 0 ||
                constants_.count(a[1]) != 0)
                return fail(error,
                            std::string(name) + " result id " +
                                std::to_string(a[1]) +
                                " duplicates an existing SPIR-V result id");
            Constant c;
            c.type = a[0];
            c.composite = true;
            c.replicated = true;
            c.words = {a[2]};
            if (op == OpSpecConstantCompositeReplicateEXT) {
                spec_constant_ids_.insert(a[1]);
                spec_composite_ids_.insert(a[1]);
            }
            constants_[a[1]] = c;
            replicated_result_ids_.insert(a[1]);
            replicated_constant_records_.push_back(
                {op, a[0], a[1], a[2], current_word_index_});
            return true;
        }
        if (op == OpSpecConstantOp) {
            spec_constant_ids_.insert(a[1]);
            spec_op_results_.insert(a[1]);
            // Keep the original operands so a specialization override of an
            // operand can re-fold this operation during prepare().
            spec_op_records_.push_back({a[1], a});
            return handle_spec_constant_op(a, error);
        }
        Constant c;
        c.type = a[0];
        c.composite = (op == OpConstantComposite ||
                       op == OpSpecConstantComposite);
        if (op == OpConstantTrue || op == OpConstantFalse ||
            op == OpSpecConstantTrue || op == OpSpecConstantFalse) {
            c.words = {(op == OpConstantTrue || op == OpSpecConstantTrue) ? 1u
                                                                         : 0u};
        } else if (op == OpConstantNull) {
            c.words = {0u};
            c.null_constant = true;
        } else {
            c.words.assign(a.begin() + 2, a.end());
        }
        const bool is_spec =
            op == OpSpecConstant || op == OpSpecConstantTrue ||
            op == OpSpecConstantFalse || op == OpSpecConstantComposite;
        if (is_spec) {
            spec_constant_ids_.insert(a[1]);
            if (op == OpSpecConstantComposite)
                spec_composite_ids_.insert(a[1]);
        }
        constants_[a[1]] = c;
        return true;
    }

    bool Frontend::validate_fp_fast_math_mask(uint32_t mask, bool is_default,
                                               std::string* error) const {
        if (mask & ~kFpFastMathKnownMask) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "0x%x", static_cast<unsigned>(mask));
            return fail(error,
                        std::string("FP Fast Math Mode mask ") + buf +
                            " contains unsupported bits");
        }
        const uint32_t tf = kFpFastMathAllowTransform;
        const uint32_t cr = kFpFastMathAllowContract | kFpFastMathAllowReassoc;
        if ((mask & tf) != 0 && (mask & cr) != cr)
            return fail(error,
                        "AllowTransform requires AllowContract and "
                        "AllowReassoc in FP Fast Math Mode");
        if (is_default && (mask & kFpFastMathFast) != 0)
            return fail(error,
                        "FPFastMathDefault Fast-Math Mode must not include "
                        "Fast");
        return true;
    }

    bool Frontend::fp_type_widths(uint32_t type_id,
                                  std::set<uint32_t>* widths,
                                  int depth) const {
        if (depth > 16) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        switch (t->kind) {
            case Type::Float:
                widths->insert(t->width);
                return true;
            case Type::Vector:
            case Type::Matrix:
            case Type::Array:
            case Type::RuntimeArray:
                return fp_type_widths(t->elem, widths, depth + 1);
            case Type::Struct: {
                bool any = false;
                for (uint32_t m : t->members)
                    any = fp_type_widths(m, widths, depth + 1) || any;
                return any;
            }
            default:
                return false;
        }
    }

    bool Frontend::fp_fast_math_target_widths(
        uint32_t target, bool* found, std::set<uint32_t>* widths) const {
        *found = false;
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (instruction_result_id(ins.op, ins.args) != target)
                        continue;
                    *found = true;
                    if (ins.args.size() < 2) return true;
                    fp_type_widths(ins.args[0], widths);
                    auto add_operand = [&](uint32_t id) {
                        auto vt = parsed_value_types_.find(id);
                        if (vt != parsed_value_types_.end())
                            fp_type_widths(vt->second, widths);
                    };
                    if (ins.op == OpExtInst) {
                        for (size_t k = 4; k < ins.args.size(); ++k)
                            add_operand(ins.args[k]);
                    } else if (ins.op == OpCompositeExtract) {
                        // Composite operand, then literal component indices.
                        if (ins.args.size() >= 3) add_operand(ins.args[2]);
                    } else if (ins.op == OpCompositeInsert ||
                               ins.op == OpVectorShuffle) {
                        // Two value operands, then literal indices/components.
                        for (size_t k = 2;
                             k < ins.args.size() && k < 4; ++k)
                            add_operand(ins.args[k]);
                    } else {
                        for (size_t k = 2; k < ins.args.size(); ++k)
                            add_operand(ins.args[k]);
                    }
                    return true;
                }
            }
        }
        auto vit = parsed_value_types_.find(target);
        if (vit != parsed_value_types_.end()) {
            *found = true;
            fp_type_widths(vit->second, widths);
            return true;
        }
        return false;
    }

    bool Frontend::validate_float_controls2(std::string* error) {
        if (!uses_fp_fast_math_default_) return true;
        // SPV_KHR_float_controls2 universal validation rules for an entry point
        // using FPFastMathDefault: reachable instructions must not be decorated
        // with NoContraction or with an FPFastMathMode mask containing Fast.
        // (SignedZeroInfNanPreserve/ContractionOff conflicts are checked with
        // the execution modes; NoContraction+FPFastMathMode on one target is
        // rejected during decoration application.)
        std::set<uint32_t> reachable;
        collect_reachable_functions(entry_id_, &reachable);
        for (const Function& f : functions_) {
            if (!reachable.count(f.id)) continue;
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    const uint32_t id =
                        instruction_result_id(ins.op, ins.args);
                    if (id == 0) continue;
                    auto dit = decorations_.find(id);
                    if (dit == decorations_.end()) continue;
                    const Decoration& d = dit->second;
                    if (d.has_no_contraction)
                        return fail(error,
                                    "NoContraction cannot be used by an "
                                    "entry point with the FPFastMathDefault "
                                    "execution mode");
                    if (d.has_fp_fast_math_mode &&
                        (d.fp_fast_math_mode & kFpFastMathFast) != 0)
                        return fail(error,
                                    "FPFastMathMode Fast cannot be used by "
                                    "an entry point with the FPFastMathDefault "
                                    "execution mode");
                }
            }
        }
        return true;
    }

    bool Frontend::apply_decorations(std::string* error) {
        // First collect each OpDecorationGroup's templates (OpDecorate
        // instructions whose target is the group id; offsets/flat/etc. are
        // valid as templates even though they are member/fragment-only on a
        // real target).
        group_decorations_.clear();
        for (const RawDecoration& rec : raw_decorations_) {
            if (rec.op != OpDecorate || rec.args.size() < 2) continue;
            if (!decoration_groups_.count(rec.args[0])) continue;
            const uint32_t dec = rec.args[1];
            const bool known =
                dec == DecBlock || dec == DecBufferBlock ||
                dec == DecRelaxedPrecision || dec == DecRowMajor ||
                dec == DecColMajor || dec == DecArrayStride ||
                dec == DecMatrixStride || dec == DecBuiltIn ||
                dec == DecNoPerspective || dec == DecFlat ||
                dec == DecCentroid || dec == DecSample ||
                dec == DecInvariant || dec == DecRestrict ||
                dec == DecAliased || dec == DecVolatile ||
                dec == DecCoherent || dec == DecNonWritable ||
                dec == DecNonReadable || dec == DecLocation ||
                dec == DecComponent || dec == DecIndex ||
                dec == DecBinding || dec == DecDescriptorSet ||
                dec == DecOffset || dec == DecNoContraction ||
                dec == DecFPFastMathMode || dec == DecFPRoundingMode ||
                dec == DecNoSignedWrap || dec == DecNoUnsignedWrap ||
                dec == DecNonUniform || dec == DecRestrictPointer ||
                dec == DecAliasedPointer;
            if (!known)
                return fail(error,
                            "unsupported SPIR-V decoration " +
                                std::to_string(dec) +
                                " on a decoration group");
            group_decorations_[rec.args[0]].push_back(rec);
        }
        for (const RawDecoration& rec : raw_decorations_) {
            if (rec.op == OpDecorate || rec.op == OpMemberDecorate) {
                if (!rec.args.empty() &&
                    decoration_groups_.count(rec.args[0]))
                    continue;
                if (!handle_decoration(rec.op, rec.args, error)) return false;
                continue;
            }
            if (rec.op == OpGroupDecorate) {
                const uint32_t group = rec.args[0];
                auto git = group_decorations_.find(group);
                for (size_t k = 1; k < rec.args.size(); ++k) {
                    const uint32_t target = rec.args[k];
                    if (git == group_decorations_.end()) continue;
                    for (const RawDecoration& t : git->second) {
                        std::vector<uint32_t> a = t.args;
                        a[0] = target;
                        if (!handle_decoration(OpDecorate, a, error))
                            return false;
                    }
                }
                continue;
            }
            if (rec.op == OpGroupMemberDecorate) {
                const uint32_t group = rec.args[0];
                auto git = group_decorations_.find(group);
                for (size_t k = 1; k + 1 < rec.args.size(); k += 2) {
                    const uint32_t structure = rec.args[k];
                    const uint32_t member = rec.args[k + 1];
                    if (git == group_decorations_.end()) continue;
                    for (const RawDecoration& t : git->second) {
                        const uint32_t dec = t.args[1];
                        std::vector<uint32_t> a{structure, member, dec};
                        for (size_t p = 2; p < t.args.size(); ++p)
                            a.push_back(t.args[p]);
                        if (!handle_decoration(OpMemberDecorate, a, error))
                            return false;
                    }
                }
                continue;
            }
        }
        return true;
    }

    bool Frontend::known_benign_decoration(uint32_t dec) {
        switch (dec) {
            case DecRelaxedPrecision:
            case DecRowMajor:
            case DecColMajor:
            case DecInvariant:
            case DecRestrict:
            case DecAliased:
            case DecVolatile:
            case DecCoherent:
            case DecNonWritable:
            case DecNonReadable:
            case DecNoContraction:
            case DecComponent:
            case DecNonUniform:
            case DecRestrictPointer:
            case DecAliasedPointer:
            case DecNoSignedWrap:
            case DecNoUnsignedWrap:
                return true;
            default:
                return false;
        }
    }

    bool Frontend::handle_decoration(uint16_t op, const std::vector<uint32_t>& a,
                           std::string* error) {
        if (a.size() < 2) return fail(error, "malformed decoration");
        const uint32_t target = a[0];
        if (op == OpDecorate && a.size() >= 3 && a[1] == DecSpecId) {
            Decoration& d = decorations_[target];
            if (d.has_spec_id)
                return fail(error,
                            "duplicate SpecId decoration on SPIR-V id " +
                                std::to_string(target));
            d.has_spec_id = true;
            d.spec_id = a[2];
            return true;
        }
        if (op == OpMemberDecorate) {
            if (a.size() < 3) return fail(error, "malformed OpMemberDecorate");
            const uint32_t member = a[1];
            const uint32_t dec = a[2];
            if (dec == DecOffset) {
                if (a.size() < 4)
                    return fail(error, "malformed Offset member decoration");
                decorations_[target].member_offsets[member] = a[3];
            } else if (dec == DecBuiltIn) {
                if (a.size() < 4)
                    return fail(error, "malformed BuiltIn member decoration");
                if (decorations_[target].member_builtins.count(member))
                    return fail(error,
                                "duplicate BuiltIn decoration on member " +
                                    std::to_string(member) + " of SPIR-V id " +
                                    std::to_string(target));
                decorations_[target].member_builtins[member] = a[3];
            } else if (dec == DecMatrixStride) {
                if (a.size() < 4)
                    return fail(error,
                                "malformed MatrixStride member decoration");
                decorations_[target].member_matrix_strides[member] = a[3];
            } else if (dec == DecRowMajor) {
                decorations_[target].member_row_major.insert(member);
            } else if (dec == DecLocation) {
                if (a.size() < 4)
                    return fail(error, "malformed Location member decoration");
                decorations_[target].member_locations[member] = a[3];
            } else if (dec == DecIndex) {
                if (a.size() < 4)
                    return fail(error, "malformed Index member decoration");
                decorations_[target].member_indices[member] = a[3];
            } else if (dec == DecFlat) {
                decorations_[target].member_flat.insert(member);
            } else if (dec == DecNoPerspective) {
                decorations_[target].member_noperspective.insert(member);
            } else if (dec == DecCentroid) {
                decorations_[target].member_centroid.insert(member);
            } else if (dec == DecSample) {
                decorations_[target].member_sample.insert(member);
            } else if (dec == DecComponent) {
                if (a.size() < 4)
                    return fail(error, "malformed Component member decoration");
                if (a[3] != 0)
                    return fail(error,
                                "non-zero Component member decorations are "
                                "not supported");
            } else if (!known_benign_decoration(dec)) {
                return fail(error,
                            "unsupported SPIR-V member decoration " +
                                std::to_string(dec));
            }
            return true;
        }
        const uint32_t dec = a[1];
        Decoration& d = decorations_[target];
        auto need_operand = [&](const char* name) -> bool {
            if (a.size() < 3)
                return fail(error,
                            std::string("malformed ") + name + " decoration");
            return true;
        };
        switch (dec) {
            case DecBlock: d.block = true; break;
            case DecBufferBlock: d.buffer_block = true; break;
            case DecAliased: d.aliased = true; break;
            case DecArrayStride:
                if (!need_operand("ArrayStride")) return false;
                d.has_stride = true;
                d.array_stride = a[2];
                break;
            case DecMatrixStride:
                if (!need_operand("MatrixStride")) return false;
                d.has_matrix_stride = true;
                d.matrix_stride = a[2];
                break;
            case DecBuiltIn:
                if (a.size() < 3)
                    return fail(error, "malformed BuiltIn decoration");
                if (d.has_builtin)
                    return fail(error,
                                "duplicate BuiltIn decoration on SPIR-V id " +
                                    std::to_string(target));
                d.has_builtin = true;
                d.builtin = a[2];
                break;
            case DecLocation:
                if (!need_operand("Location")) return false;
                d.has_location = true;
                d.location = a[2];
                break;
            case DecIndex:
                if (!need_operand("Index")) return false;
                d.has_index = true;
                d.index = a[2];
                break;
            case DecComponent:
                if (!need_operand("Component")) return false;
                if (d.has_component)
                    return fail(error,
                                "duplicate Component decoration on SPIR-V id " +
                                    std::to_string(target));
                d.has_component = true;
                d.component = a[2];
                break;
            case DecFlat:
                d.has_flat = true;
                break;
            case DecNoPerspective:
                d.has_noperspective = true;
                break;
            case DecCentroid:
                d.has_centroid = true;
                break;
            case DecSample:
                d.has_sample = true;
                break;
            case DecBinding:
                if (!need_operand("Binding")) return false;
                d.has_binding = true;
                d.binding = a[2];
                break;
            case DecDescriptorSet:
                if (!need_operand("DescriptorSet")) return false;
                d.has_set = true;
                d.set = a[2];
                break;
            case DecInputAttachmentIndex:
                if (!need_operand("InputAttachmentIndex")) return false;
                d.has_input_attachment_index = true;
                d.input_attachment_index = a[2];
                break;
            case DecNoContraction:
                if (d.has_fp_fast_math_mode)
                    return fail(error,
                                "FPFastMathMode and NoContraction cannot "
                                "decorate the same target");
                d.has_no_contraction = true;
                break;
            case DecFPFastMathMode: {
                if (a.size() != 3)
                    return fail(error,
                                a.size() < 3
                                    ? "malformed FPFastMathMode decoration"
                                    : "FPFastMathMode decoration takes one "
                                      "literal Fast-Math Mode operand");
                const uint32_t mask = a[2];
                if (!env_.has_capability(CapFloatControls2))
                    return fail(error,
                                "FPFastMathMode decoration requires the "
                                "FloatControls2 capability");
                if (d.has_fp_fast_math_mode)
                    return fail(error,
                                "duplicate FPFastMathMode decoration on "
                                "SPIR-V id " +
                                    std::to_string(target));
                if (d.has_no_contraction)
                    return fail(error,
                                "FPFastMathMode and NoContraction cannot "
                                "decorate the same target");
                if (!validate_fp_fast_math_mask(mask, false, error))
                    return false;
                bool found = false;
                std::set<uint32_t> widths;
                if (!fp_fast_math_target_widths(target, &found, &widths))
                    return fail(error,
                                "FPFastMathMode decoration target id " +
                                    std::to_string(target) +
                                    " is not a defined instruction or value");
                if (widths.empty())
                    return fail(error,
                                "FPFastMathMode decoration on SPIR-V id " +
                                    std::to_string(target) +
                                    " is only valid on an instruction that "
                                    "uses a floating-point result or operand "
                                    "type");
                for (uint32_t width : widths) {
                    if (!signed_zero_inf_nan_preserve_supported(width) &&
                        (mask & (kFpFastMathNSZ | kFpFastMathNotInf |
                                 kFpFastMathNotNaN)) !=
                            (kFpFastMathNSZ | kFpFastMathNotInf |
                             kFpFastMathNotNaN))
                        return fail(error,
                                    "FPFastMathMode for " +
                                        std::to_string(width) +
                                        "-bit float must include NSZ, NotInf "
                                        "and NotNaN flags because "
                                        "shaderSignedZeroInfNanPreserve"
                                        "Float" +
                                        std::to_string(width) +
                                        " is not supported");
                }
                d.has_fp_fast_math_mode = true;
                d.fp_fast_math_mode = mask;
                break;
            }
            case DecFPRoundingMode:
                if (a.size() < 3)
                    return fail(error, "malformed FPRoundingMode decoration");
                if (d.has_fp_rounding)
                    return fail(error,
                                "duplicate FPRoundingMode decoration on "
                                "SPIR-V id " + std::to_string(target));
                if (a[2] != 0 && a[2] != 1)
                    return fail(error,
                                "FPRoundingMode " + std::to_string(a[2]) +
                                    " is not supported (Vulkan allows only "
                                    "RTE (0) and RTZ (1) for shader modules)");
                d.has_fp_rounding = true;
                d.fp_rounding = a[2];
                break;
            default:
                if (!known_benign_decoration(dec))
                    return fail(error,
                                "unsupported SPIR-V decoration " +
                                    std::to_string(dec));
                break;
        }
        return true;
    }

    // ----- type helpers ----------------------------------------------------
    const Type* Frontend::type_of(uint32_t id) const {
        auto it = types_.find(id);
        return it == types_.end() ? nullptr : &it->second;
    }
    // Type id of an SSA value or constant, recorded while lowering and
    // parsing.  Used where an instruction's result type does not describe its
    // operand (OpGroupNonUniformAllEqual, whose result is bool).
    uint32_t Frontend::value_type_id(uint32_t id) const {
        auto vit = value_type_ids_.find(id);
        if (vit != value_type_ids_.end()) return vit->second;
        auto cit = constants_.find(id);
        if (cit != constants_.end()) return cit->second.type;
        return 0;
    }
    // Batch-15 R1: a Uniform storage-class block must point (possibly via
    // descriptor arrays) at a struct carrying the Block decoration.
    bool Frontend::has_uniform_block_decoration(uint32_t type_id) const {
        uint32_t id = type_id;
        for (int depth = 0; depth < 4; ++depth) {
            auto dit = decorations_.find(id);
            if (dit != decorations_.end() && dit->second.block) return true;
            const Type* t = type_of(id);
            if (!t || (t->kind != Type::Array &&
                       t->kind != Type::RuntimeArray))
                return false;
            id = t->elem;
        }
        return false;
    }
    bool Frontend::has_buffer_block_decoration(uint32_t type_id) const {
        uint32_t id = type_id;
        for (int depth = 0; depth < 4; ++depth) {
            auto dit = decorations_.find(id);
            if (dit != decorations_.end() && dit->second.buffer_block)
                return true;
            const Type* t = type_of(id);
            if (!t || (t->kind != Type::Array &&
                       t->kind != Type::RuntimeArray))
                return false;
            id = t->elem;
        }
        return false;
    }
    bool Frontend::constant_u32(uint32_t id, uint32_t* out) const {
        auto it = constants_.find(id);
        if (it == constants_.end() || it->second.words.empty()) return false;
        *out = it->second.words[0];
        return true;
    }
    // Sampled-image component type from an OpTypeImage.  Supported are
    // 32-bit float (sampler2D/sampler2DShadow), 32-bit unsigned (usampler2D)
    // and 32-bit signed (isampler2D).  The sampled type drives both result
    // type validation and the integer TEX/TLD intrinsic selection.
    bool Frontend::sampled_type_info(const Type* image, bool* is_int, bool* is_signed,
                           const std::string& label,
                           std::string* error) const {
        if (!image || image->kind != Type::Image)
            return fail(error, label + " has no OpTypeImage");
        const Type* st = type_of(image->elem);
        if (!st)
            return fail(error, label + " has an unknown sampled type");
        if (st->kind == Type::Float && st->width == 32) {
            *is_int = false;
            *is_signed = false;
            return true;
        }
        if (st->kind == Type::Int && st->width == 32) {
            *is_int = true;
            *is_signed = st->is_signed;
            return true;
        }
        return fail(error, label +
                               " has an unsupported sampled type (only "
                               "32-bit float/uint/int sampled images are "
                               "supported)");
    }
    uint32_t Frontend::array_stride(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit != decorations_.end() && dit->second.has_stride &&
            dit->second.array_stride)
            return dit->second.array_stride;
        const Type* t = type_of(type_id);
        if (!t) return 0;
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return size_bytes(t->elem);
        return 0;
    }
    uint32_t Frontend::struct_member_offset(uint32_t struct_type_id,
                                            uint32_t member) const {
        auto dit = decorations_.find(struct_type_id);
        if (dit != decorations_.end() &&
            dit->second.member_offsets.count(member))
            return dit->second.member_offsets.at(member);
        const Type* t = type_of(struct_type_id);
        if (!t || t->kind != Type::Struct) return 0;
        uint32_t off = 0;
        for (uint32_t m = 0; m < member && m < t->members.size(); ++m) {
            const uint32_t sz = size_bytes(t->members[m]);
            const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
            off += sz;
            off = (off + align - 1) & ~(align - 1);
        }
        return off;
    }
    bool Frontend::constant_index_i64(uint32_t id, int64_t* out) const {
        if (!out) return false;
        auto it = constants_.find(id);
        if (it == constants_.end() || it->second.words.empty()) return false;
        const Type* t = type_of(it->second.type);
        if (!t || t->kind != Type::Int) return false;
        if (t->width == 32) {
            const uint32_t bits = it->second.words[0];
            if (t->is_signed) {
                int32_t v = 0;
                std::memcpy(&v, &bits, 4);
                *out = static_cast<int64_t>(v);
            } else {
                *out = static_cast<int64_t>(bits);
            }
            return true;
        }
        if (t->width == 64) {
            uint64_t bits = it->second.words[0];
            if (it->second.words.size() >= 2)
                bits |= static_cast<uint64_t>(it->second.words[1]) << 32;
            if (t->is_signed) {
                int64_t v = 0;
                std::memcpy(&v, &bits, 8);
                *out = v;
            } else {
                *out = static_cast<int64_t>(bits);
            }
            return true;
        }
        return false;
    }
    // Matrix shape helpers.  A matrix type's `elem` is its column vector type
    // and `count` is the number of columns.
    uint32_t Frontend::matrix_rows(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Matrix) return 0;
        const Type* col = type_of(t->elem);
        return col && col->kind == Type::Vector ? col->count : 0;
    }
    uint32_t Frontend::matrix_cols(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        return t && t->kind == Type::Matrix ? t->count : 0;
    }
    // Column stride of a matrix in memory.  An explicit MatrixStride/ArrayStride
    // wins; otherwise std430's natural stride is used (vec2 -> 8, vec3/vec4 ->
    // 16).  Local matrices are packed and never use this path.
    uint32_t Frontend::matrix_stride(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit != decorations_.end()) {
            if (dit->second.has_matrix_stride && dit->second.matrix_stride)
                return dit->second.matrix_stride;
            if (dit->second.has_stride && dit->second.array_stride)
                return dit->second.array_stride;
        }
        const uint32_t rows = matrix_rows(type_id);
        if (rows == 0) return 0;
        return rows <= 2 ? rows * 4 : 16;
    }
    // Find the matrix at the end of a (possibly nested) array type.  SPIR-V
    // puts MatrixStride/RowMajor on the struct member, so array-of-matrix
    // members inherit the same layout.
    uint32_t Frontend::matrix_leaf_type(uint32_t type_id) const {
        for (int depth = 0; depth < 8; ++depth) {
            const Type* t = type_of(type_id);
            if (!t) return 0;
            if (t->kind == Type::Matrix) return type_id;
            if (t->kind != Type::Array && t->kind != Type::RuntimeArray)
                return 0;
            type_id = t->elem;
        }
        return 0;
    }
    uint32_t Frontend::size_bytes(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t) return 0;
        switch (t->kind) {
            case Type::Bool: return 1;
            case Type::Int:
            case Type::Float: return t->width / 8;
            case Type::Vector: return t->count * size_bytes(t->elem);
            case Type::Matrix:
                return matrix_cols(type_id) * matrix_stride(type_id);
            case Type::Array: {
                auto it = array_lengths_.find(type_id);
                const uint32_t n = it == array_lengths_.end() ? 0 : it->second;
                return n * array_stride(type_id);
            }
            case Type::RuntimeArray: return array_stride(type_id);
            case Type::Struct: {
                uint32_t total = 0;
                for (size_t m = 0; m < t->members.size(); ++m) {
                    uint32_t off = 0;
                    auto dit = decorations_.find(type_id);
                    const uint32_t mi = static_cast<uint32_t>(m);
                    if (dit != decorations_.end() &&
                        dit->second.member_offsets.count(mi))
                        off = dit->second.member_offsets.at(mi);
                    else
                        off = total;
                    const uint32_t sz = [&] {
                        const Type* mt = type_of(t->members[m]);
                        if (mt && mt->kind == Type::Matrix && dit !=
                            decorations_.end() &&
                            dit->second.member_matrix_strides.count(mi)) {
                            const uint32_t stride =
                                dit->second.member_matrix_strides.at(mi);
                            const bool row_major =
                                dit->second.member_row_major.count(mi) != 0;
                            const uint32_t extent =
                                row_major ? matrix_rows(t->members[m])
                                          : matrix_cols(t->members[m]);
                            return extent * stride;
                        }
                        return size_bytes(t->members[m]);
                    }();
                    const uint32_t align = sz >= 16 ? 16 : (sz == 0 ? 1 : sz);
                    uint32_t next = off + sz;
                    if (m + 1 < t->members.size())
                        next = (next + align - 1) & ~(align - 1);
                    total = std::max(total, next);
                }
                return total;
            }
            case Type::Pointer: return 8;
            default: return 0;
        }
    }

    // ----- bounded variable pointers (SPV_KHR_variable_pointers) ----------
    // Logical pointer values are restricted by SPIR-V to StorageBuffer and
    // Workgroup storage classes; PhysicalStorageBuffer pointer values remain
    // on the existing BDA path.  Pointer-valued variables/parameters/phis/
    // selects/loads/stores/access chains are supported in compute shaders
    // only.  The feature bits are recorded for ICD pipeline gating.
    bool Frontend::supported_pointer_value_storage(uint32_t storage) {
        return storage == StorageStorageBuffer ||
               storage == StorageWorkgroup ||
               storage == StoragePhysicalStorageBuffer;
    }

    // SPIR-V variable-pointer restrictions (SPIR-V 1.3+ extension rules):
    // a logical variable pointer must not point to an object that is or
    // contains an OpTypeMatrix (including a matrix column/element), and must
    // not point to an array of structures decorated Block/BufferBlock.
    bool Frontend::type_contains_matrix(uint32_t type_id, int depth) const {
        if (depth > 32) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Matrix) return true;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_matrix(m, depth + 1)) return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return type_contains_matrix(t->elem, depth + 1);
        return false;
    }

    bool Frontend::is_block_structure(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit == decorations_.end()) return false;
        return dit->second.block || dit->second.buffer_block;
    }

    bool Frontend::type_is_array_of_block_structure(uint32_t type_id,
                                          int depth) const {
        if (depth > 32) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Struct) return false;
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray) {
            const Type* elem = type_of(t->elem);
            if (!elem) return false;
            if (elem->kind == Type::Struct)
                return is_block_structure(t->elem);
            if (elem->kind == Type::Array ||
                elem->kind == Type::RuntimeArray)
                return type_is_array_of_block_structure(t->elem, depth + 1);
        }
        return false;
    }

    bool Frontend::constant_is_null(uint32_t id) const {
        auto cit = constants_.find(id);
        return cit != constants_.end() && cit->second.null_constant;
    }

    bool Frontend::type_contains_logical_pointer_value(uint32_t type_id,
                                             int depth) const {
        if (depth > 16) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Pointer)
            return t->width == StorageStorageBuffer ||
                   t->width == StorageWorkgroup;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_logical_pointer_value(m, depth + 1))
                    return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray ||
            t->kind == Type::Vector || t->kind == Type::Matrix)
            return type_contains_logical_pointer_value(t->elem, depth + 1);
        return false;
    }

    bool Frontend::type_contains_pointer_value(uint32_t type_id, int depth) const {
        if (depth > 16) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Pointer) return true;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_pointer_value(m, depth + 1)) return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return type_contains_pointer_value(t->elem, depth + 1);
        if (t->kind == Type::Vector || t->kind == Type::Matrix)
            return type_contains_pointer_value(t->elem, depth + 1);
        return false;
    }

    uint32_t Frontend::pointer_leaf_count(uint32_t type_id, int depth) const {
        if (depth > 16) return 0;
        const Type* t = type_of(type_id);
        if (!t) return 0;
        if (t->kind == Type::Pointer)
            return supported_pointer_value_storage(t->width) ? 1u : 0u;
        if (t->kind == Type::Struct) {
            uint64_t total = 0;
            for (uint32_t m : t->members) {
                const uint32_t n = pointer_leaf_count(m, depth + 1);
                if (n == 0 && type_contains_pointer_value(m, depth + 1))
                    return 0;  // unsupported nested pointer aggregate shape
                total += n;
                if (total > 4096) return 0;
            }
            return static_cast<uint32_t>(total);
        }
        if (t->kind == Type::Array) {
            const uint32_t elem = pointer_leaf_count(t->elem, depth + 1);
            if (elem == 0 && type_contains_pointer_value(t->elem, depth + 1))
                return 0;
            const uint64_t total = static_cast<uint64_t>(elem) * t->count;
            if (total > 4096) return 0;
            return static_cast<uint32_t>(total);
        }
        if (t->kind == Type::RuntimeArray) return 0;
        return 0;
    }

    void Frontend::collect_pointer_types(uint32_t type_id,
                               std::vector<uint32_t>* out,
                               int depth) const {
        if (depth > 16 || !out) return;
        const Type* t = type_of(type_id);
        if (!t) return;
        if (t->kind == Type::Pointer) {
            out->push_back(type_id);
            return;
        }
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                collect_pointer_types(m, out, depth + 1);
            return;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray ||
            t->kind == Type::Vector || t->kind == Type::Matrix)
            collect_pointer_types(t->elem, out, depth + 1);
    }

    bool Frontend::validate_pointer_value_type(uint32_t type_id, const char* what,
                                     std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Pointer)
            return fail(error, std::string(what) +
                                   " requires a pointer type");
        const uint32_t sc = t->width;
        if (!supported_pointer_value_storage(sc))
            return fail(error,
                        std::string(what) + " uses unsupported pointer storage "
                        "class " + std::to_string(sc) +
                        " (only StorageBuffer, Workgroup and "
                        "PhysicalStorageBuffer pointer values are supported)");
        const Type* pointee = type_of(t->elem);
        if (!pointee)
            return fail(error, std::string(what) +
                                   " has an unknown pointee type");
        if (pointee->kind == Type::Pointer)
            return fail(error, std::string(what) +
                                   " cannot be a pointer to a pointer value");
        if (sc == StorageStorageBuffer) {
            if (pointee->kind == Type::Matrix)
                return fail(error, std::string(what) +
                                       " pointer to a matrix is not supported");
            if (type_contains_matrix(t->elem))
                return fail(error,
                            std::string(what) +
                                " must not point to an object containing an "
                                "OpTypeMatrix");
        }
        if (sc == StorageStorageBuffer || sc == StorageWorkgroup) {
            if (type_is_array_of_block_structure(t->elem))
                return fail(error,
                            std::string(what) +
                                " must not point to an array of Block/"
                                "BufferBlock structures");
        }
        if (sc == StorageStorageBuffer) {
            if (!has_vp_sb_cap_)
                return fail(error,
                            std::string(what) +
                                " uses a StorageBuffer pointer value but "
                                "OpCapability VariablePointersStorageBuffer or "
                                "VariablePointers is not declared");
            uses_vp_sb_ = true;
            uses_logical_pointer_values_ = true;
        } else if (sc == StorageWorkgroup) {
            if (!has_vp_cap_)
                return fail(error,
                            std::string(what) +
                                " uses a Workgroup pointer value but "
                                "OpCapability VariablePointers is not declared "
                                "(VariablePointersStorageBuffer alone only "
                                "covers StorageBuffer pointers)");
            uses_vp_sb_ = true;
            uses_vp_ = true;
            uses_logical_pointer_values_ = true;
        }
        return true;
    }

    // Check a pointer typed value's storage class when its SPIR-V type id is
    // not directly available (for example an OpAccessChain result).  `storage`
    // is SPIR-V pointer storage class, not the pointee's memory storage.
    bool Frontend::require_pointer_storage(uint32_t storage, const char* what,
                                 std::string* error) {
        if (storage == StoragePhysicalStorageBuffer) return true;
        if (storage == StorageStorageBuffer) {
            if (!has_vp_sb_cap_)
                return fail(error,
                            std::string(what) +
                                " requires OpCapability "
                                "VariablePointersStorageBuffer or "
                                "VariablePointers");
            uses_vp_sb_ = true;
            uses_logical_pointer_values_ = true;
            return true;
        }
        if (storage == StorageWorkgroup) {
            if (!has_vp_cap_)
                return fail(error,
                            std::string(what) +
                                " requires OpCapability VariablePointers");
            uses_vp_sb_ = true;
            uses_vp_ = true;
            uses_logical_pointer_values_ = true;
            return true;
        }
        return fail(error, std::string(what) + " has unsupported pointer "
                               "storage class " +
                               std::to_string(storage));
    }

    bool Frontend::pointer_constant_null(uint32_t id) const {
        auto cit = constants_.find(id);
        if (cit == constants_.end() || !cit->second.null_constant)
            return false;
        const Type* t = type_of(cit->second.type);
        return t && t->kind == Type::Pointer;
    }

    bool Frontend::validate_pointer_var_initializer(const Variable& v,
                                          const std::string& label,
                                          std::string* error) {
        if (!v.initializer) return true;
        if (pointer_constant_null(v.initializer)) return true;
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail(error, "pointer variable '" + label +
                                   "' has a non-pointer variable type");
        const Type* init_type = nullptr;
        auto cit = constants_.find(v.initializer);
        if (cit != constants_.end()) init_type = type_of(cit->second.type);
        if (cit != constants_.end() && init_type &&
            init_type->kind == Type::Pointer && cit->second.null_constant)
            return true;
        // SPIR-V also permits a global (module-scope) OpVariable as an
        // initializer.  The value of that global must have the pointer type
        // stored into this pointer variable.
        auto vit = variables_.find(v.initializer);
        if (vit != variables_.end()) {
            if (vit->second.type != vt->elem)
                return fail(error,
                            "pointer variable '" + label +
                                "' initializer global variable has a "
                                "mismatched pointer type");
            if (vit->second.storage != StorageStorageBuffer &&
                vit->second.storage != StorageWorkgroup)
                return fail(error,
                            "pointer variable '" + label +
                                "' initializer global must be a StorageBuffer "
                                "or Workgroup variable");
            return validate_pointer_value_type(vt->elem,
                                               "pointer variable initializer",
                                               error);
        }
        return fail(error,
                    "pointer variable '" + label +
                        "' has a non-null initializer; only OpConstantNull or "
                        "a global OpVariable pointer initializer is supported");
    }

    // Validate and describe a helper function's pointer-valued return type.
    // StorageBuffer returns carry the canonical address plus (when robust
    // buffer access is enabled) the [base,end) descriptor window; Workgroup
    // returns carry the shared-memory byte offset; PhysicalStorageBuffer
    // returns carry the 64-bit device address.
    bool Frontend::pointer_return_abi_for(uint32_t return_type_id,
                                PointerReturnAbi* abi, std::string* error) {
        const Type* rt = type_of(return_type_id);
        if (!rt || rt->kind != Type::Pointer)
            return fail(error,
                        "pointer return type is not a pointer type");
        if (rt->width == StorageFunction)
            return fail(error,
                        "helper function returning a Function-storage "
                        "pointer value is not supported (the pointee would "
                        "not outlive the call)");
        if (!validate_pointer_value_type(return_type_id,
                                         "helper function pointer return",
                                         error))
            return false;
        if (!pointer_return_abi(rt->width, opts_.robust_buffer_access, abi,
                                error))
            return false;
        return true;
    }

    std::string Frontend::pack_pointer_return_value(const PointerReturnAbi& abi,
                                          const std::string& addr,
                                          const std::string& base,
                                          const std::string& end,
                                          const std::string& wg,
                                          std::string* error) {
        std::vector<std::string> vals;
        for (const std::string& name : abi.field_names) {
            if (name == "addr")
                vals.push_back(addr);
            else if (name == "base")
                vals.push_back(base);
            else if (name == "end")
                vals.push_back(end);
            else if (name == "wg")
                vals.push_back(wg);
            else {
                fail(error, "pointer return ABI has an unknown component");
                return std::string();
            }
        }
        if (vals.size() == 1) return vals[0];
        std::string cur = "undef";
        for (size_t i = 0; i < vals.size(); ++i)
            cur = tmp_expr("insertvalue " + abi.llvm_type + " " + cur + ", " +
                           abi.field_types[i] + " " + vals[i] + ", " +
                           std::to_string(i));
        return cur;
    }

    // Infer which StorageBuffer descriptor variable each logical pointer
    // value originates from.  Values that select/phi pointers from the same
    // descriptor share one robust window, so the window does not need to be
    // carried as extra phi/select state.
    void Frontend::analyze_pointer_origins() {
        ptr_origin_.clear();
        auto origin = [&](uint32_t id) -> uint32_t {
            auto it = ptr_origin_.find(id);
            return it == ptr_origin_.end() ? 0u : it->second;
        };
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const Type* pt = type_of(vt->elem);
            if (!pt || pt->kind == Type::Pointer) continue;
            // A descriptor array selects different backing buffers per
            // element; its pointer values carry the selected element's
            // robust window instead of a single descriptor-variable origin.
            if (pt->kind == Type::Array || pt->kind == Type::RuntimeArray)
                continue;
            if (v.storage == StorageStorageBuffer)
                ptr_origin_[kv.first] = kv.first;
        }
        auto pointer_storage = [&](uint32_t type_id) -> uint32_t {
            const Type* t = type_of(type_id);
            return (t && t->kind == Type::Pointer) ? t->width : 0u;
        };
        for (int pass = 0; pass < 64; ++pass) {
            bool changed = false;
            for (const Function& f : functions_) {
                for (const Block& b : f.blocks) {
                    for (const Insn& ins : b.insns) {
                        if (ins.args.empty()) continue;
                        uint32_t result = 0, value = 0;
                        if ((ins.op == OpAccessChain ||
                             ins.op == OpInBoundsAccessChain ||
                             ins.op == OpPtrAccessChain ||
                             ins.op == OpInBoundsPtrAccessChain) &&
                            ins.args.size() >= 3) {
                            if (pointer_storage(ins.args[0]) !=
                                StorageStorageBuffer)
                                continue;
                            result = ins.args[1];
                            value = origin(ins.args[2]);
                        } else if (ins.op == OpCopyObject &&
                                   ins.args.size() >= 3 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            value = origin(ins.args[2]);
                        } else if (ins.op == OpSelect &&
                                   ins.args.size() >= 5 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            const uint32_t oa = origin(ins.args[3]);
                            const uint32_t ob = origin(ins.args[4]);
                            value = (oa != 0 && oa == ob) ? oa : 0u;
                        } else if (ins.op == OpPhi && ins.args.size() >= 3 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            bool first = true;
                            bool same = true;
                            uint32_t seen = 0;
                            for (size_t k = 2; k + 1 < ins.args.size();
                                 k += 2) {
                                const uint32_t in = ins.args[k];
                                if (pointer_constant_null(in)) continue;
                                const uint32_t oi = origin(in);
                                if (first) {
                                    seen = oi;
                                    first = false;
                                } else if (oi != seen) {
                                    same = false;
                                }
                            }
                            value = (same && !first) ? seen : 0u;
                        } else {
                            continue;
                        }
                        if (origin(result) != value) {
                            ptr_origin_[result] = value;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) break;
        }

    }

    // With only VariablePointersStorageBuffer declared (not full
    // VariablePointers), a variable pointer must select pointers pointing
    // into the same structure/buffer (or OpConstantNull).  Mixed-buffer
    // OpSelect/OpPhi values are rejected loudly rather than silently
    // carrying one arbitrary robust window.
    bool Frontend::validate_pointer_storage_buffer_scoping(std::string* error) {
        if (has_vp_cap_) return true;
        auto origin_of = [&](uint32_t id) -> uint32_t {
            if (pointer_constant_null(id)) return 0;
            auto it = ptr_origin_.find(id);
            return it == ptr_origin_.end() ? 0u : it->second;
        };
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.args.size() < 3) continue;
                    const Type* rt = nullptr;
                    if (ins.op == OpSelect || ins.op == OpPhi) {
                        rt = type_of(ins.args[0]);
                    } else {
                        continue;
                    }
                    if (!rt || rt->kind != Type::Pointer ||
                        rt->width != StorageStorageBuffer)
                        continue;
                    if (ins.op == OpSelect && ins.args.size() >= 5) {
                        const uint32_t oa = origin_of(ins.args[3]);
                        const uint32_t ob = origin_of(ins.args[4]);
                        if (oa != 0 && ob != 0 && oa != ob)
                            return fail(error,
                                        "OpSelect of StorageBuffer pointer "
                                        "values from different buffers "
                                        "requires OpCapability "
                                        "VariablePointers");
                    } else if (ins.op == OpPhi) {
                        uint32_t seen = 0;
                        for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                            const uint32_t oi = origin_of(ins.args[k]);
                            if (oi == 0) continue;
                            if (seen == 0) seen = oi;
                            else if (seen != oi)
                                return fail(error,
                                            "OpPhi of StorageBuffer pointer "
                                            "values from different buffers "
                                            "requires OpCapability "
                                            "VariablePointers");
                        }
                    }
                }
            }
        }
        return true;
    }

    bool Frontend::validate_pointer_aggregate_var(const Variable& v,
                                        uint32_t required_storage,
                                        const std::string& label,
                                        std::string* error) {
        if (v.storage != required_storage)
            return fail(error,
                        "pointer aggregate OpVariable '" + label +
                            "' must use Function or Private storage class "
                            "(found storage class " +
                            std::to_string(v.storage) + ")");
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail(error, "pointer aggregate variable has a bad type");
        const uint32_t leaves = pointer_leaf_count(vt->elem);
        if (leaves == 0 || leaves > 256)
            return fail(error,
                        "pointer aggregate OpVariable '" + label +
                            "' has an unsupported layout (runtime arrays, "
                            "unsupported pointer storage classes or more "
                            "than 256 pointer leaves)");
        std::vector<uint32_t> ptypes;
        collect_pointer_types(vt->elem, &ptypes);
        for (uint32_t ptid : ptypes)
            if (!validate_pointer_value_type(
                    ptid, "OpVariable pointer aggregate member", error))
                return false;
        if (v.initializer && !constant_is_null(v.initializer))
            return fail(error,
                        "pointer aggregate variable '" + label +
                            "' has a non-null initializer; only "
                            "OpConstantNull is supported");
        return true;
    }

    bool Frontend::validate_variable_pointers(std::string* error) {
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const Type* pt = type_of(vt->elem);
            const std::string module_label =
                v.name.empty() ? std::to_string(kv.first) : v.name;
            if (pt && pt->kind != Type::Pointer &&
                type_contains_logical_pointer_value(vt->elem)) {
                if (!validate_pointer_aggregate_var(
                        v, StoragePrivate, module_label, error))
                    return false;
                continue;
            }
            if (!pt || pt->kind != Type::Pointer) continue;
            if (v.storage != StoragePrivate)
                return fail(error,
                            "pointer-valued OpVariable must use Function or "
                            "Private storage class (found storage class " +
                                std::to_string(v.storage) + ")");
            const std::string label = module_label;
            if (!validate_pointer_value_type(vt->elem,
                                             "OpVariable pointer storage",
                                             error))
                return false;
            if (!validate_pointer_var_initializer(v, label, error))
                return false;
        }
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                if (!vt || vt->kind != Type::Pointer) continue;
                const Type* pt = type_of(vt->elem);
                const std::string local_label =
                    v.name.empty() ? std::to_string(kv.first) : v.name;
                if (pt && pt->kind != Type::Pointer &&
                    type_contains_logical_pointer_value(vt->elem)) {
                    if (!validate_pointer_aggregate_var(
                            v, StorageFunction, local_label, error))
                        return false;
                    continue;
                }
                if (!pt || pt->kind != Type::Pointer) continue;
                if (v.storage != StorageFunction)
                    return fail(error,
                                "pointer-valued OpVariable inside a function "
                                "must use Function storage class (found " +
                                    std::to_string(v.storage) + ")");
                const std::string label = local_label;
                if (!validate_pointer_value_type(vt->elem,
                                                 "OpVariable pointer storage",
                                                 error))
                    return false;
                if (!validate_pointer_var_initializer(v, label, error))
                    return false;
            }
            const Type* rt = type_of(f.return_type);
            if (rt && rt->kind == Type::Pointer) {
                PointerReturnAbi abi;
                if (!pointer_return_abi_for(f.return_type, &abi, error))
                    return false;
            }
            for (uint32_t ptid : f.param_types) {
                const Type* pt = type_of(ptid);
                if (!pt || pt->kind != Type::Pointer) continue;
                // StorageFunction parameters are the existing pointer-to-local
                // convention; direct StorageBuffer/Workgroup pointer value
                // parameters are bounded variable pointers.
                if (pt->width == StorageFunction ||
                    pt->width == StoragePrivate)
                    continue;
                if (!validate_pointer_value_type(ptid,
                                                 "OpFunctionParameter "
                                                 "pointer value",
                                                 error))
                    return false;
            }
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.args.empty()) continue;
                    if (ins.op == OpPhi || ins.op == OpSelect ||
                        ins.op == OpCopyObject || ins.op == OpLoad ||
                        ins.op == OpFunctionCall) {
                        // For OpStore the result-type slot does not exist; its
                        // pointer value is validated when lowered.
                        const Type* rt = type_of(ins.args[0]);
                        if (rt && rt->kind == Type::Pointer) {
                            if (ins.op == OpCopyObject &&
                                ins.args.size() >= 3 &&
                                (variables_.count(ins.args[2]) ||
                                 f.vars.count(ins.args[2])))
                                continue;  // plain alias of a variable pointer
                            // OpSelect of two descriptor-array StorageBuffer
                            // variables is lowered specially (the descriptor
                            // index in the following OpAccessChain selects the
                            // descriptor slot); it bypasses the generic
                            // array-of-Block pointer value rejection.
                            bool descriptor_array_select = false;
                            if (ins.op == OpSelect && ins.args.size() >= 5 &&
                                rt->width == StorageStorageBuffer &&
                                type_is_array_of_block_structure(rt->elem)) {
                                auto is_desc_var = [&](uint32_t id) {
                                    auto vit = variables_.find(id);
                                    if (vit == variables_.end()) return false;
                                    if (vit->second.storage !=
                                        StorageStorageBuffer)
                                        return false;
                                    const Type* vt =
                                        type_of(vit->second.type);
                                    return vt && vt->kind == Type::Pointer &&
                                           type_is_array_of_block_structure(
                                               vt->elem);
                                };
                                descriptor_array_select =
                                    is_desc_var(ins.args[3]) &&
                                    is_desc_var(ins.args[4]);
                            }
                            if (descriptor_array_select) continue;
                            const char* what = ins.op == OpPhi
                                                   ? "OpPhi pointer"
                                                   : (ins.op == OpSelect
                                                          ? "OpSelect pointer"
                                                          : (ins.op ==
                                                                     OpCopyObject
                                                                 ? "OpCopyObject "
                                                                   "pointer"
                                                                 : (ins.op ==
                                                                            OpLoad
                                                                     ? "OpLoad "
                                                                       "pointer"
                                                                     : "OpFunctionCall "
                                                                       "pointer")));
                            if (!validate_pointer_value_type(ins.args[0], what,
                                                             error))
                                return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    // ----- block layout validation (scalar / std430 / std140 / relaxed) ---

    std::string Frontend::llvm_scalar(const Type& t) {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int) {
            switch (t.width) {
                case 8: return "i8";
                case 16: return "i16";
                case 32: return "i32";
                case 64: return "i64";
                default: return "";
            }
        }
        if (t.kind == Type::Float) {
            switch (t.width) {
                case 16: return "half";
                case 32: return "float";
                case 64: return "double";
                default: return "";
            }
        }
        return "";
    }

    bool Frontend::types_logically_match(const Type* a, const Type* b,
                               int depth) const {
        if (depth > 16 || !a || !b) return false;
        if (a == b) return true;
        if (a->kind != b->kind) return false;
        switch (a->kind) {
            case Type::Bool:
            case Type::Void:
            case Type::Sampler:
                return true;
            case Type::Int:
                return a->width == b->width && a->is_signed == b->is_signed;
            case Type::Float:
                return a->width == b->width;
            case Type::Vector:
            case Type::Matrix:
                if (a->count != b->count) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            case Type::Array:
                if (a->count != b->count) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            case Type::Struct:
                if (a->members.size() != b->members.size()) return false;
                for (size_t i = 0; i < a->members.size(); ++i)
                    if (!types_logically_match(type_of(a->members[i]),
                                               type_of(b->members[i]),
                                               depth + 1))
                        return false;
                return true;
            case Type::Pointer:
                if (a->width != b->width) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            default:
                return false;
        }
    }

    bool Frontend::emitted_matches_type(const Emitted& v, const Type* t) const {
        if (!t) return false;
        if (t->kind == Type::Vector) {
            if (!v.is_vector() || v.count() != t->count) return false;
            const Type* et = type_of(t->elem);
            if (!et || et->kind == Type::Vector || et->kind == Type::Matrix ||
                et->kind == Type::Pointer)
                return false;
            const std::string sty = promoted_ty(*et);
            if (sty.empty()) return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector) return false;
            const Type* et = type_of(col->elem);
            if (!et) return false;
            const std::string sty = promoted_ty(*et);
            if (sty.empty() || !v.is_matrix() || v.rows != col->count)
                return false;
            if (v.comps.size() !=
                static_cast<size_t>(t->count) * col->count)
                return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Array || t->kind == Type::Struct) {
            if (t->kind == Type::Array &&
                (!v.array_value || v.array_count != t->count))
                return false;
            if (t->kind == Type::Struct && !v.struct_value) return false;
            const uint32_t expected = value_scalars(t);
            if (v.comps.size() != expected) return false;
            std::vector<const Type*> leaves;
            std::function<bool(const Type*)> collect =
                [&](const Type* ct) -> bool {
                if (!ct) return false;
                if (ct->kind == Type::Vector) {
                    const Type* et = type_of(ct->elem);
                    if (!et || et->kind == Type::Vector ||
                        et->kind == Type::Matrix ||
                        et->kind == Type::Pointer)
                        return false;
                    for (uint32_t k = 0; k < ct->count; ++k)
                        leaves.push_back(et);
                    return true;
                }
                if (ct->kind == Type::Matrix) {
                    const Type* col = type_of(ct->elem);
                    if (!col || col->kind != Type::Vector) return false;
                    const Type* et = type_of(col->elem);
                    if (!et) return false;
                    for (uint32_t c = 0; c < ct->count; ++c)
                        for (uint32_t r = 0; r < col->count; ++r)
                            leaves.push_back(et);
                    return true;
                }
                if (ct->kind == Type::Array || ct->kind == Type::Struct) {
                    if (ct->kind == Type::Array) {
                        if (ct->count == 0) return false;
                        const Type* elem = type_of(ct->elem);
                        if (!elem) return false;
                        for (uint32_t k = 0; k < ct->count; ++k)
                            if (!collect(elem)) return false;
                        return true;
                    }
                    for (uint32_t member : ct->members)
                        if (!collect(type_of(member))) return false;
                    return true;
                }
                if (ct->kind != Type::Bool && ct->kind != Type::Int &&
                    ct->kind != Type::Float)
                    return false;
                leaves.push_back(ct);
                return true;
            };
            if (!collect(t) || leaves.size() != v.comps.size())
                return false;
            for (size_t k = 0; k < leaves.size(); ++k) {
                const std::string sty = promoted_ty(*leaves[k]);
                const Emitted& c = v.comps[k];
                if (sty.empty() || c.is_vector() || c.is_matrix() ||
                    c.is_array() || c.is_struct() || c.ty != sty)
                    return false;
            }
            return true;
        }
        if (t->kind == Type::Struct) {
            if (!v.struct_value) return false;
            const uint32_t expected = value_scalars(t);
            if (expected == 0 || v.comps.size() != expected) return false;
            const Type* st = scalar_of(t);
            if (!st) return false;
            const std::string sty = promoted_ty(*st);
            if (sty.empty()) return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (v.is_vector() || v.is_matrix() || v.is_array() ||
                v.is_struct() || v.tuple)
                return false;
            const std::string sty = promoted_ty(*t);
            return !sty.empty() && v.ty == sty;
        }
        return false;
    }

    // IR type used to carry a SPIR-V scalar.  Sub-word integers are promoted
    // to i32 (AISA has no 8/16-bit ALU); half is carried as raw i16 bits.
    std::string Frontend::promoted_ty(const Type& t) const {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int && t.width < 32) return "i32";
        if (t.kind == Type::Float && t.width == 16) return "i16";
        // Function/private pointer variables hold the 64-bit address; the
        // inttoptr materialisation happens on load (see load()).
        if (t.kind == Type::Pointer) return "i64";
        return llvm_scalar(t);
    }

    uint32_t Frontend::align_of(const std::string& ty) {
        if (ty == "i64" || ty == "double") return 8;
        if (ty == "i8" || ty == "i16") return 2;
        if (ty == "ptr") return 8;
        return 4;
    }

    std::string Frontend::new_tmp() { return "%g" + std::to_string(temp_++); }
    void Frontend::emit_line(const std::string& text) { os_ << "  " << text << "\n"; }
    std::string Frontend::tmp_expr(const std::string& expr) {
        const bool safe_ptr_call =
            expr.rfind("call ptr @aurora.", 0) == 0;
        const bool pure =
            expr.find("load ") == std::string::npos &&
            expr.find("store ") == std::string::npos &&
            (safe_ptr_call ||
             expr.find("call ") == std::string::npos) &&
            expr.find("atomic") == std::string::npos &&
            expr.find("fence") == std::string::npos &&
            expr.find("alloca ") == std::string::npos;
        constexpr uint64_t kExprCacheWindow = 8;
        ++expr_cache_clock_;
        if (expr_cache_enabled_ && pure) {
            auto it = expr_cache_.find(expr);
            if (it != expr_cache_.end() &&
                expr_cache_clock_ - it->second.second <= kExprCacheWindow)
                return it->second.first;
        }
        const std::string t = new_tmp();
        os_ << "  " << t << " = " << expr << "\n";
        if (expr_cache_enabled_ && pure) {
            // Keep only a short emission-distance window so identical
            // address/index chains inside one aggregate operation are shared
            // without merging unrelated statements and extending live ranges
            // across a large block.
            if (expr_cache_.size() > 64) {
                for (auto it = expr_cache_.begin();
                     it != expr_cache_.end();) {
                    if (expr_cache_clock_ - it->second.second >
                        kExprCacheWindow)
                        it = expr_cache_.erase(it);
                    else
                        ++it;
                }
            }
            expr_cache_[expr] = {t, expr_cache_clock_};
        }
        return t;
    }
    // Emit a helper-invocation state query at the current insertion point.
    // `helper_state_ptr_` is the per-invocation alloca in the entry function,
    // or the hidden pointer argument of an inlined helper function.
    std::string Frontend::helper_state_query() {
        const std::string h =
            tmp_expr("load i32, ptr " + helper_state_ptr_ + ", align 4");
        return tmp_expr("icmp ne i32 " + h + ", 0");
    }
    // Guard a side-effecting operation so a demoted invocation performs no
    // memory/output side effect (SPV_EXT_demote_to_helper_invocation).  The
    // diamond is ordinary LLVM structured control flow and lowers through
    // AISA BSSY/BSYNC on both the host and RTL backends.
    void Frontend::helper_guard_begin(std::string* skip_label,
                            std::string* do_label,
                            std::string* merge_label) {
        const std::string is_helper = helper_state_query();
        const uint32_t id = guard_counter_++;
        *skip_label = "hg" + std::to_string(id) + "_skip";
        *do_label = "hg" + std::to_string(id) + "_do";
        *merge_label = "hg" + std::to_string(id) + "_merge";
        emit_line("br i1 " + is_helper + ", label %" + *skip_label +
                  ", label %" + *do_label);
        os_ << *do_label << ":\n";
    }
    void Frontend::helper_guard_end(const std::string& skip_label,
                          const std::string& merge_label) {
        emit_line("br label %" + merge_label);
        os_ << skip_label << ":\n";
        emit_line("br label %" + merge_label);
        os_ << merge_label << ":\n";
    }

    bool Frontend::emit_temp(const std::string& ty, const std::string& expr,
                   bool uniform, Emitted* out) {
        out->ty = ty;
        out->uniform = uniform;
        out->text = tmp_expr(expr);
        return true;
    }
    bool Frontend::emit_value(uint32_t id, const std::string& ty,
                    const std::string& expr, bool uniform, Emitted* out) {
        Emitted e;
        e.ty = ty;
        e.uniform = uniform;
        e.text = "%v" + std::to_string(id);
        values_[id] = e;
        if (out) *out = e;
        emit_line(e.text + " = " + expr);
        return true;
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora

namespace aurora {
namespace llvm_backend {

FrontendResult spirv_to_llvm(const uint8_t* data, size_t size,
                             const CompileOptions& options) {
    if (size % 4 != 0) {
        FrontendResult r;
        r.error = "SPIR-V blob size is not a multiple of 4";
        return r;
    }
    spirv_detail::Frontend f(data, size, options);
    return f.run();
}

}  // namespace llvm_backend
}  // namespace aurora
