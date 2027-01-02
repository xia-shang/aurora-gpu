// Module preparation: bindings, layouts, graphics stage I/O and staging layout.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::validate_replicated_composites(std::string* error) {
        const uint32_t bound = env_.header().bound;
        auto id_in_range = [&](uint32_t id) {
            return id != 0 && id < bound;
        };
        for (uint32_t id : replicated_result_ids_) {
            if (duplicate_defined_ids_.count(id) != 0)
                return fail(error,
                            "SPV_EXT_replicated_composites result id " +
                                std::to_string(id) +
                                " duplicates an existing SPIR-V result id");
        }
        for (const ReplicatedConstantRecord& rec :
             replicated_constant_records_) {
            const char* name =
                rec.op == OpConstantCompositeReplicateEXT
                    ? "OpConstantCompositeReplicateEXT"
                    : "OpSpecConstantCompositeReplicateEXT";
            if (!id_in_range(rec.result_type) ||
                !id_in_range(rec.result_id) || !id_in_range(rec.value_id))
                return fail(error,
                            std::string(name) +
                                " type/result/value <id> is outside the "
                                "module bound");
            if (duplicate_defined_ids_.count(rec.result_id) != 0)
                return fail(error,
                            std::string(name) + " result id " +
                                std::to_string(rec.result_id) +
                                " duplicates an existing SPIR-V result id");
            auto rtit = defined_at_.find(rec.result_type);
            if (types_.find(rec.result_type) == types_.end() ||
                rtit == defined_at_.end() ||
                rtit->second >= rec.word_index)
                return fail(error,
                            std::string(name) + " Result Type <id> " +
                                std::to_string(rec.result_type) +
                                " is not a type defined before the "
                                "instruction");
            auto vit = constants_.find(rec.value_id);
            if (vit == constants_.end())
                return fail(error,
                            std::string(name) + " Value <id> " +
                                std::to_string(rec.value_id) +
                                " is not a constant declaration or OpUndef");
            auto vdit = defined_at_.find(rec.value_id);
            if (vdit == defined_at_.end() ||
                vdit->second >= rec.word_index)
                return fail(error,
                            std::string(name) + " Value <id> " +
                                std::to_string(rec.value_id) +
                                " is not defined before the instruction");
            if (duplicate_defined_ids_.count(rec.value_id) != 0)
                return fail(error,
                            std::string(name) + " Value <id> " +
                                std::to_string(rec.value_id) +
                                " names a duplicate SPIR-V result id");
            if (rec.op == OpConstantCompositeReplicateEXT &&
                spec_constant_ids_.count(rec.value_id) != 0)
                return fail(error,
                            "OpConstantCompositeReplicateEXT Value <id> " +
                                std::to_string(rec.value_id) +
                                " must be a non-specialization constant or "
                                "OpUndef");
            const Constant& vc = vit->second;
            if (!type_of(vc.type))
                return fail(error,
                            std::string(name) +
                                " Value has an unknown type");
            uint32_t constituents = 0;
            if (!replicated_composite_constituents(
                    rec.result_type, vc.type, &constituents, name, error))
                return false;
        }
        return true;
    }

    bool Frontend::prepare(std::string* error) {
        for (const Function& f : functions_) {
            if (f.id != entry_id_) continue;
            if (entry_fn_) return fail(error, "duplicate entry function");
            entry_fn_ = &f;
        }
        if (!entry_fn_)
            return fail(error, "OpEntryPoint does not name the module's "
                               "function");
        if (!opts_.entry_point_name.empty() &&
            opts_.entry_point_name != entry_name_)
            return fail(error,
                        "requested entry point '" + opts_.entry_point_name +
                            "' not found in SPIR-V module (module declares '" +
                            entry_name_ + "')");
        const Type* rt = type_of(entry_fn_->return_type);
        if (!rt || rt->kind != Type::Void)
            return fail(error, "the entry point must return void");
        if (!entry_fn_->param_types.empty())
            return fail(error, "the entry point must not take parameters");
        // Only variables belonging to the selected entry point's interface or
        // referenced by its reachable call graph participate in stage I/O,
        // binding and layout validation.  Other OpEntryPoint declarations in
        // the same module may use their own stage-specific interface.
        active_variable_ids_.clear();
        {
            std::set<uint32_t> reachable;
            collect_reachable_functions(entry_id_, &reachable);
            for (uint32_t id : entry_interface_)
                active_variable_ids_.insert(id);
            for (const Function& f : functions_) {
                if (!reachable.count(f.id)) continue;
                for (const Block& b : f.blocks)
                    for (const Insn& ins : b.insns)
                        for (uint32_t id : ins.args)
                            if (variables_.count(id))
                                active_variable_ids_.insert(id);
            }
        }
        for (const Function& f : functions_) {
            if (f.id == entry_id_) continue;
            for (const Type* bad : {type_of(f.return_type)})
                if (!bad) return fail(error, "helper function has an unknown "
                                             "return type");
            for (uint32_t ptid : f.param_types)
                if (!type_of(ptid))
                    return fail(error, "helper parameter has an unknown type");
        }
        std::map<uint32_t, SpecConstantOverride> overrides =
            opts_.spec_constant_overrides;
        for (const auto& kv : opts_.spec_constant_u32) {
            if (!overrides.count(kv.first))
                overrides[kv.first] =
                    SpecConstantOverride{static_cast<uint64_t>(kv.second), 4u};
        }
        if (!overrides.empty()) {
            // glslang may emit multiple SPIR-V constants carrying the same
            // SpecId (for example the declared constant and a duplicate used
            // by gl_WorkGroupSize).  The application override applies to all
            // scalar results with that SpecId.
            std::map<uint32_t, std::vector<uint32_t>> spec_id_to_results;
            for (uint32_t id : spec_constant_ids_) {
                auto dit = decorations_.find(id);
                if (dit == decorations_.end() || !dit->second.has_spec_id)
                    continue;
                spec_id_to_results[dit->second.spec_id].push_back(id);
            }
            for (const auto& kv : overrides) {
                auto sit = spec_id_to_results.find(kv.first);
                if (sit == spec_id_to_results.end() ||
                    sit->second.empty())
                    // Vulkan spec: VkSpecializationMapEntry values whose
                    // constantID is not a specialization constant in this
                    // shader module are ignored.
                    continue;
                for (const uint32_t id : sit->second) {
                    if (spec_op_results_.count(id))
                        return fail(error,
                                    "specialization override of an "
                                    "OpSpecConstantOp result (SpecId " +
                                        std::to_string(kv.first) +
                                        ") is not supported");
                    if (spec_composite_ids_.count(id))
                        return fail(error,
                                    "specialization override of composite "
                                    "constant (SpecId " +
                                        std::to_string(kv.first) +
                                        ") is not supported");
                    auto cit = constants_.find(id);
                    if (cit == constants_.end())
                        return fail(error,
                                    "specialization constant id " +
                                        std::to_string(kv.first) +
                                        " has no constant value");
                    const Type* ct = type_of(cit->second.type);
                    if (!ct)
                        return fail(error,
                                    "specialization constant SpecId " +
                                        std::to_string(kv.first) +
                                        " has an unknown type");
                    uint32_t expected_size = 0;
                    if (ct->kind == Type::Bool) {
                        expected_size = 4;
                    } else if (ct->kind == Type::Int &&
                               (ct->width == 8 || ct->width == 16 ||
                                ct->width == 32 || ct->width == 64)) {
                        expected_size = ct->width / 8;
                    } else if (ct->kind == Type::Float &&
                               (ct->width == 16 || ct->width == 32)) {
                        expected_size = ct->width / 8;
                    } else {
                        return fail(error,
                                    "specialization override of SpecId " +
                                        std::to_string(kv.first) +
                                        " requires a scalar 8/16/32/64-bit "
                                        "integer, 16/32-bit float or "
                                        "boolean constant");
                    }
                    if (kv.second.size != expected_size)
                        return fail(error,
                                    "specialization override of SpecId " +
                                        std::to_string(kv.first) + " has size " +
                                        std::to_string(kv.second.size) +
                                        " but the constant requires " +
                                        std::to_string(expected_size) +
                                        " bytes");
                    const uint64_t bits = kv.second.bits;
                    if (ct->kind == Type::Bool) {
                        cit->second.words = {bits ? 1u : 0u};
                    } else if (ct->width <= 16) {
                        const uint32_t mask =
                            (1u << static_cast<uint32_t>(ct->width)) - 1u;
                        cit->second.words = {
                            static_cast<uint32_t>(bits) & mask};
                    } else if (ct->width == 32) {
                        cit->second.words = {static_cast<uint32_t>(bits)};
                    } else {
                        cit->second.words = {
                            static_cast<uint32_t>(bits & 0xFFFFFFFFull),
                            static_cast<uint32_t>(bits >> 32)};
                    }
                }
            }
            // Re-fold OpSpecConstantOp results whose scalar operands changed
            // (e.g. an array bound DIM*DIM derived from SpecId DIM).  Records
            // are in module order, so operand operations are updated first.
            for (const auto& rec : spec_op_records_) {
                if (!handle_spec_constant_op(rec.second, error)) return false;
            }
        }
        if (has_local_size_id_) {
            for (int k = 0; k < 3; ++k) {
                auto cit = constants_.find(local_size_id_[k]);
                if (cit == constants_.end())
                    return fail(error,
                                "LocalSizeId operand %" +
                                    std::to_string(local_size_id_[k]) +
                                    " is not a constant");
                const Type* ct = type_of(cit->second.type);
                if (!ct || ct->kind != Type::Int || ct->width != 32 ||
                    cit->second.words.empty())
                    return fail(error,
                                "LocalSizeId operand %" +
                                    std::to_string(local_size_id_[k]) +
                                    " must be a 32-bit integer specialization "
                                    "constant");
                local_size_[k] = cit->second.words[0];
            }
        } else {
            // SPIR-V before LocalSizeId represents specialized workgroup sizes
            // with an OpSpecConstantComposite decorated BuiltIn WorkgroupSize.
            // Its (possibly specialized) component values are authoritative.
            for (const auto& kv : decorations_) {
                if (!kv.second.has_builtin ||
                    kv.second.builtin != BuiltInWorkgroupSize)
                    continue;
                has_workgroup_size_builtin_ = true;
                auto cit = constants_.find(kv.first);
                if (cit == constants_.end() || !cit->second.composite)
                    return fail(error,
                                "WorkgroupSize built-in must be a "
                                "three-component constant composite");
                if (cit->second.replicated) {
                    const Type* wt = type_of(cit->second.type);
                    if (!wt || wt->kind != Type::Vector ||
                        wt->count != 3 || cit->second.words.size() != 1)
                        return fail(error,
                                    "WorkgroupSize built-in replicated "
                                    "constant must have a three-component "
                                    "vector type");
                    auto comp =
                        constants_.find(cit->second.words[0]);
                    if (comp == constants_.end() ||
                        comp->second.words.empty())
                        return fail(error,
                                    "WorkgroupSize replicated constant "
                                    "Value has no constant value");
                    const Type* ct = type_of(comp->second.type);
                    if (!ct || ct->kind != Type::Int || ct->width != 32)
                        return fail(error,
                                    "WorkgroupSize replicated constant "
                                    "Value must be a 32-bit integer "
                                    "constant");
                    for (int k = 0; k < 3; ++k)
                        local_size_[k] = comp->second.words[0];
                    continue;
                }
                if (cit->second.words.size() != 3)
                    return fail(error,
                                "WorkgroupSize built-in must be a "
                                "three-component constant composite");
                for (int k = 0; k < 3; ++k) {
                    auto comp = constants_.find(cit->second.words[k]);
                    if (comp == constants_.end() ||
                        comp->second.words.empty())
                        return fail(error,
                                    "WorkgroupSize component " +
                                        std::to_string(k) +
                                        " has no constant value");
                    const Type* ct = type_of(comp->second.type);
                    if (!ct || ct->kind != Type::Int || ct->width != 32)
                        return fail(error,
                                    "WorkgroupSize component " +
                                        std::to_string(k) +
                                        " must be a 32-bit integer constant");
                    local_size_[k] = comp->second.words[0];
                }
            }
        }
        graphics_ = exec_model_ != ExecutionModelGLCompute;
        if (exec_model_ == ExecutionModelFragment && !origin_upper_left_)
            return fail(error,
                        "fragment shader entry point requires the "
                        "OriginUpperLeft execution mode in the Vulkan "
                        "environment");
        // BuiltIn PrimitiveId is a standalone fragment-stage Input variable.
        // Reject malformed declarations (non-variable targets, output/other
        // storage classes, struct members) before per-variable preparation.
        // The vertex-stage index and Vulkan 1.1 shaderDrawParameters builtins
        // are standalone vertex Input variables and must not appear on
        // outputs or struct members.
        auto vertex_input_builtin_name = [](uint32_t b) -> const char* {
            if (b == BuiltInVertexIndex) return "VertexIndex";
            if (b == BuiltInInstanceIndex) return "InstanceIndex";
            if (b == BuiltInBaseVertex) return "BaseVertex";
            if (b == BuiltInBaseInstance) return "BaseInstance";
            if (b == BuiltInDrawIndex) return "DrawIndex";
            return nullptr;
        };
        for (const auto& kv : decorations_) {
            const Decoration& d = kv.second;
            if (d.has_builtin &&
                d.builtin == BuiltInFragStencilRefEXT) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragStencilRefEXT decoration is only valid "
                                "within the Fragment execution model "
                                "(VUID-FragStencilRefEXT-FragStencilRefEXT-"
                                "04223)");
                if (!env_.has_capability(CapStencilExportEXT))
                    return fail(error,
                                "FragStencilRefEXT requires the SPIR-V "
                                "StencilExportEXT capability");
                auto vit = variables_.find(kv.first);
                if (vit == variables_.end())
                    return fail(error,
                                "FragStencilRefEXT BuiltIn decoration must "
                                "target an Output variable");
                if (vit->second.storage != StorageOutput)
                    return fail(error,
                                "variable decorated with FragStencilRefEXT "
                                "must be declared using the Output storage "
                                "class (VUID-FragStencilRefEXT-FragStencilRef"
                                "EXT-04224)");
            }
            if (d.has_builtin && d.builtin == BuiltInPrimitiveId) {
                auto vit = variables_.find(kv.first);
                if (vit == variables_.end())
                    return fail(error,
                                "PrimitiveId BuiltIn decoration must target an "
                                "Input variable");
                if (vit->second.storage != StorageInput)
                    return fail(error,
                                "PrimitiveId must be an Input variable "
                                "(only the fragment shader input is "
                                "supported)");
            }
            if (d.has_builtin) {
                const char* name = vertex_input_builtin_name(d.builtin);
                if (name) {
                    auto vit = variables_.find(kv.first);
                    if (vit == variables_.end())
                        return fail(error,
                                    std::string(name) +
                                        " BuiltIn decoration must target an "
                                        "Input variable");
                    if (vit->second.storage != StorageInput)
                        return fail(error,
                                    std::string(name) +
                                        " must be an Input variable "
                                        "(the vertex-stage builtin is an "
                                        "input, not an output)");
                }
            }
            for (const auto& mb : d.member_builtins) {
                if (mb.second == BuiltInFragStencilRefEXT)
                    return fail(error,
                                "FragStencilRefEXT must be a standalone Output "
                                "variable, not a struct member");
                if (mb.second == BuiltInPrimitiveId)
                    return fail(error,
                                "PrimitiveId must be a standalone Input "
                                "variable, not a struct member");
                const char* name = vertex_input_builtin_name(mb.second);
                if (name)
                    return fail(error,
                                std::string(name) +
                                    " must be a standalone Input variable, "
                                    "not a struct member");
            }
        }
        // Resolve OpTypeArray lengths first (needed by size_bytes).
        for (const auto& kv : types_) {
            if (kv.second.kind != Type::Array) continue;
            uint32_t n = 0;
            if (!constant_u32(kv.second.length_id, &n))
                return fail(error, "OpTypeArray length is not a constant");
            array_lengths_[kv.first] = n;
            types_[kv.first].count = n;
        }
        if (!validate_replicated_composites(error)) return false;
        if (!resolve_coop_types(error)) return false;
        pointer_phi_operands_.clear();
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op != OpPhi || ins.args.size() < 3) continue;
                    const Type* pt = type_of(ins.args[0]);
                    if (!pt || pt->kind != Type::Pointer) continue;
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2)
                        pointer_phi_operands_.insert(ins.args[k]);
                }
            }
        }
        // RowMajor uniform/storage/push/BDA block matrices are lowered with
        // the member's MatrixStride as the row stride.  Validate the bounded
        // shape here so unsupported decorations fail loudly instead of being
        // silently treated as column-major.
        for (const auto& kv : decorations_) {
            if (kv.second.member_row_major.empty()) continue;
            const Type* st = type_of(kv.first);
            if (!st || st->kind != Type::Struct)
                return fail(error,
                            "RowMajor decoration target must be a struct");
            for (uint32_t member : kv.second.member_row_major) {
                if (member >= st->members.size())
                    return fail(error,
                                "RowMajor decoration names a missing struct "
                                "member");
                const uint32_t matrix_id =
                    matrix_leaf_type(st->members[member]);
                if (matrix_id == 0)
                    return fail(error,
                                "RowMajor decoration requires a matrix or "
                                "array-of-matrix struct member");
                auto sit = kv.second.member_matrix_strides.find(member);
                if (sit == kv.second.member_matrix_strides.end() ||
                    sit->second == 0)
                    return fail(error,
                                "RowMajor matrix member is missing a "
                                "MatrixStride decoration");
                const Type* mt = type_of(matrix_id);
                const Type* col = mt ? type_of(mt->elem) : nullptr;
                const uint32_t elem_size =
                    col ? size_bytes(col->elem) : 0;
                if (elem_size == 0 || (sit->second % elem_size) != 0)
                    return fail(error,
                                "RowMajor MatrixStride must be a multiple of "
                                "the matrix element size");
            }
        }
        // Drop dead plain OpLoad instructions whose result is an opaque
        // sampler/image object and is never consumed by a retained semantic
        // instruction (for example an image loaded only to feed a dropped
        // non-semantic OpExtInst).  Such a load has no semantic effect and its
        // UniformConstant variable must not create a descriptor requirement.
        {
            std::map<uint32_t, int> id_refs;
            for (const Function& f : functions_)
                for (const Block& b : f.blocks)
                    for (const Insn& ins : b.insns)
                        for (uint32_t id : ins.args) ++id_refs[id];
            for (Function& f : functions_) {
                for (Block& b : f.blocks) {
                    std::vector<Insn> kept;
                    kept.reserve(b.insns.size());
                    for (Insn& ins : b.insns) {
                        bool drop = false;
                        if (ins.op == OpLoad && ins.args.size() == 3) {
                            const Type* rt = type_of(ins.args[0]);
                            const bool opaque =
                                rt && (rt->kind == Type::Image ||
                                       rt->kind == Type::Sampler ||
                                       rt->kind == Type::SampledImage);
                            const uint32_t result_id = ins.args[1];
                            const auto rit = id_refs.find(result_id);
                            if (opaque && rit != id_refs.end() &&
                                rit->second == 1)
                                drop = true;
                        }
                        if (!drop) kept.push_back(std::move(ins));
                    }
                    b.insns = std::move(kept);
                }
            }
        }
        static_used_ids_.clear();
        {
            std::set<uint32_t> reachable;
            collect_reachable_functions(entry_id_, &reachable);
            for (const Function& f : functions_) {
                if (!reachable.count(f.id)) continue;
                for (const Block& b : f.blocks)
                    for (const Insn& ins : b.insns)
                        for (uint32_t id : ins.args)
                            static_used_ids_.insert(id);
                for (const auto& kv : f.vars)
                    if (kv.second.initializer)
                        static_used_ids_.insert(kv.second.initializer);
            }
        }
        for (const auto& kv : variables_)
            if (kv.second.initializer)
                static_used_ids_.insert(kv.second.initializer);
        // SPIR-V 1.0 glslang emits GLSL `buffer` blocks with the Uniform
        // storage class and a BufferBlock decoration; normalize them to
        // StorageBuffer so writes/atomics are allowed and descriptors are
        // bound as SSBOs.
        for (auto& kv : variables_) {
            Variable& v = kv.second;
            if (v.storage == StorageUniform) {
                const Type* vt = type_of(v.type);
                if (vt && vt->kind == Type::Pointer &&
                    has_buffer_block_decoration(vt->elem))
                    v.storage = StorageStorageBuffer;
            }
        }
        // Vulkan 1.1 16-bit storage: validate SPIR-V 16-bit type/capability
        // requirements and record the device features each storage class
        // requires.  Type declarations need Int16/Float16 or at least one of
        // the four 16-bit storage capabilities; every variable containing a
        // 16-bit scalar must use a storage class allowed by the declared
        // capability (and, later, by the device's enabled features).
        if (storage16_.any_16bit_storage_cap() &&
            !has_16bit_storage_extension_ &&
            (spv_version_ & 0x00FFFFFFu) < 0x00010300u) {
            return fail(error,
                        "SPIR-V 16-bit storage capabilities require "
                        "OpExtension \"SPV_KHR_16bit_storage\" before "
                        "SPIR-V 1.3");
        }
        for (const auto& kv : types_) {
            const Type& t = kv.second;
            if (t.width != 16) continue;
            if (t.kind == Type::Int &&
                !storage16_.allow_int16_type(error))
                return false;
            if (t.kind == Type::Float &&
                !storage16_.allow_float16_type(error))
                return false;
        }
        // Vulkan VUID-RuntimeSpirv-None-10980 unconditionally forbids 8-bit
        // integer (and floating-point) elements in the Input and Output
        // storage classes.  This is not enabled by the Int8 capability,
        // shaderInt8, or any storage extension, so reject every 8-bit stage
        // interface form (scalars/vectors/arrays/structs/builtins, vertex or
        // fragment, input or output) with an explicit spec-accurate message.
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            if (v.storage != StorageInput && v.storage != StorageOutput)
                continue;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer || !type_contains_8bit(vt->elem))
                continue;
            return fail(
                error,
                std::string("8-bit integer elements are not allowed in the ") +
                    (v.storage == StorageInput ? "Input" : "Output") +
                    " storage class (variable " + std::to_string(kv.first) +
                    "): Vulkan VUID-RuntimeSpirv-None-10980 forbids objects "
                    "containing 8-bit integer elements in Input or Output "
                    "storage classes; the Int8 capability and shaderInt8 "
                    "feature do not enable 8-bit stage interfaces; use 32-bit "
                    "stage interface variables and pack/unpack 8-bit values "
                    "in shader code");
        }
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const bool has_i16 =
                type_contains_16bit_kind(vt->elem, true, false);
            const bool has_f16 =
                type_contains_16bit_kind(vt->elem, false, true);
            if (!storage16_.validate_variable_storage(
                    v.storage, has_i16, has_f16, kv.first, error))
                return false;
        }
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                if (!vt || vt->kind != Type::Pointer) continue;
                const bool has_i16 =
                    type_contains_16bit_kind(vt->elem, true, false);
                const bool has_f16 =
                    type_contains_16bit_kind(vt->elem, false, true);
                if (!storage16_.validate_variable_storage(
                        StorageFunction, has_i16, has_f16, kv.first, error))
                    return false;
            }
        }
        {
            std::set<uint32_t> fconvert_results;
            for (const Function& f : functions_)
                for (const Block& b : f.blocks)
                    for (const Insn& ins : b.insns)
                        if (ins.op == OpFConvert && ins.args.size() >= 2)
                            fconvert_results.insert(ins.args[1]);
            for (const auto& kv : decorations_) {
                if (!kv.second.has_fp_rounding) continue;
                if (!storage16_.any_16bit_storage_cap())
                    return fail(
                        error,
                        "FPRoundingMode decoration requires one of the SPIR-V "
                        "16-bit storage capabilities (StorageBuffer16BitAccess, "
                        "UniformAndStorageBuffer16BitAccess, "
                        "StoragePushConstant16 or StorageInputOutput16)");
                if (!fconvert_results.count(kv.first))
                    return fail(error,
                                "FPRoundingMode decoration can be applied only "
                                "to the result of an OpFConvert instruction "
                                "(id " + std::to_string(kv.first) + ")");
            }
        }
        if (!validate_variable_pointers(error)) return false;
        shared_priv_ids_.clear();
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            if (v.storage != StoragePrivate) continue;
            const Type* vt = type_of(v.type);
            const Type* pt =
                vt && vt->kind == Type::Pointer ? type_of(vt->elem) : nullptr;
            if (!pt) continue;
            if (pt->kind == Type::Pointer || pt->kind == Type::Array ||
                pt->kind == Type::Vector || pt->kind == Type::Matrix ||
                pt->kind == Type::Struct || pt->kind == Type::Coop ||
                pt->kind == Type::RuntimeArray)
                continue;
            shared_priv_ids_.push_back(kv.first);
        }
        analyze_pointer_origins();
        if (!validate_pointer_storage_buffer_scoping(error)) return false;
        if (!validate_block_layouts(error)) return false;
        if (!assign_bindings(error)) return false;

        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const bool io_storage = v.storage == StorageInput ||
                                    v.storage == StorageOutput;
            if (io_storage && !active_variable_ids_.count(kv.first))
                continue;
            const bool descriptor_storage =
                v.storage == StorageStorageBuffer ||
                v.storage == StorageUniform ||
                v.storage == StorageUniformConstant;
            if (descriptor_storage && !static_used_ids_.count(kv.first))
                continue;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer)
                return fail(error, "variable has a non-pointer type");
            const Type* pt = type_of(vt->elem);
            if (!pt) return fail(error, "variable has an unknown pointee type");
            const std::string label =
                v.name.empty() ? std::to_string(kv.first) : v.name;
            const Decoration* dec = nullptr;
            auto dit = decorations_.find(kv.first);
            if (dit != decorations_.end()) dec = &dit->second;
            switch (v.storage) {
                case StorageStorageBuffer:
                    if (!dec || !dec->has_binding || !dec->has_set)
                        return fail(error,
                                    "storage buffer variable '" + label +
                                        "' is missing DescriptorSet/Binding");
                    break;
                case StorageUniform:
                    if (!dec || !dec->has_binding || !dec->has_set)
                        return fail(error,
                                    "uniform block variable '" + label +
                                        "' is missing DescriptorSet/Binding");
                    if (!has_uniform_block_decoration(vt->elem))
                        return fail(error,
                                    "uniform block variable '" + label +
                                        "' must reference a struct with the "
                                        "Block decoration");
                    break;
                case StorageUniformConstant: {
                    if (pt->kind == Type::Sampler)
                        break;
                    if (pt->kind == Type::Array ||
                        pt->kind == Type::RuntimeArray) {
                        const Type* pe = type_of(pt->elem);
                        if (pe && pe->kind == Type::Sampler)
                            return fail(error,
                                        "separate sampler descriptor arrays "
                                        "are not supported (dynamic "
                                        "separate-sampler arrays); declare "
                                        "individual OpTypeSampler bindings");
                    }
                    const Type* elem = pt;
                    bool is_array = false;
                    uint32_t array_count = 1;
                    if (pt->kind == Type::RuntimeArray) {
                        is_array = true;
                        auto cit = descriptor_counts_.find(kv.first);
                        array_count =
                            cit == descriptor_counts_.end() ? 0 : cit->second;
                        if (array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        elem = type_of(pt->elem);
                    } else if (pt->kind == Type::Array) {
                        is_array = true;
                        auto lit = array_lengths_.find(vt->elem);
                        if (lit == array_lengths_.end() || lit->second == 0)
                            return fail(error,
                                        "descriptor array '" + label +
                                            "' has an unknown length");
                        array_count = lit->second;
                        if (array_count > 32)
                            return fail(error,
                                        "descriptor array '" + label +
                                            "' has " +
                                            std::to_string(array_count) +
                                            " elements; the maximum is 32");
                        if (array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        elem = type_of(pt->elem);
                    }
                    if (!elem ||
                        (elem->kind != Type::SampledImage &&
                         elem->kind != Type::Image))
                        return fail(error, "UniformConstant variable '" +
                                               label +
                                               "' is not a sampled image");
                    const Type* image =
                        elem->kind == Type::SampledImage
                            ? type_of(elem->elem)
                            : elem;
                    if (!image || image->kind != Type::Image)
                        return fail(error, "UniformConstant variable '" +
                                               label +
                                               "' has a bad image type");
                    if (image->image_dim == 6) {
                        // G6.9g.2 bounded subpass input attachment.
                        if (exec_model_ != ExecutionModelFragment)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is only valid in a fragment "
                                            "shader");
                        if (is_array || image->image_depth != 0 ||
                            image->image_arrayed != 0 ||
                            image->image_ms != 0 ||
                            image->image_sampled != 2)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' must be a non-arrayed, non-MS "
                                            "1x SubpassData OpTypeImage");
                        bool subpass_int = false, subpass_signed = false;
                        if (!sampled_type_info(image, &subpass_int,
                                               &subpass_signed,
                                               "subpass input attachment '" +
                                                   label + "'",
                                               error))
                            return false;
                        if (!dec || !dec->has_input_attachment_index)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is missing the "
                                            "InputAttachmentIndex decoration");
                        if (texture_slots_.find(kv.first) ==
                            texture_slots_.end())
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    if (image->image_dim == 5) {
                        // Bounded texel buffers (samplerBuffer/imageBuffer).
                        if (is_array && elem->kind != Type::Image &&
                            elem->kind != Type::SampledImage)
                            return fail(error,
                                        "texel buffer array '" + label +
                                            "' must have an image element");
                        if (texel_slots_.find(kv.first) == texel_slots_.end())
                            return fail(error,
                                        "texel buffer '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    if (image->image_sampled == 2) {
                        if (is_array && elem->kind != Type::Image)
                            return fail(error,
                                        "storage image array '" + label +
                                            "' must be an array of "
                                            "OpTypeImage");
                        if (is_array && array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        if (storage_slots_.find(kv.first) ==
                            storage_slots_.end())
                            return fail(error,
                                        "storage image '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    auto sampled_dim_ok = [](const Type* im) {
                        if (im->image_dim == 2)
                            return im->image_arrayed == 0;  // 3D (no array)
                        return im->image_dim == 0 || im->image_dim == 1 ||
                               im->image_dim == 3;  // 1D (incl. 1D array)
                    };
                    const bool sampled_ms_ok =
                        image->image_ms == 1 && image->image_dim == 1 &&
                        image->image_arrayed == 0 && image->image_depth == 0;
                    if (!sampled_dim_ok(image) || image->image_depth > 1 ||
                        image->image_arrayed > 1 || image->image_ms > 1 ||
                        (image->image_ms == 1 && !sampled_ms_ok) ||
                        image->image_sampled != 1)
                        return fail(error,
                                    "sampled image '" + label +
                                        "' is outside the sampled "
                                        "2D/array/cube/3D/sampler2DMS subset");
                    if (is_array && array_count < 2)
                        return fail(error,
                                    "image descriptor array '" + label +
                                        "' must have 2..32 elements");
                    bool sampled_int = false, sampled_signed = false;
                    if (!sampled_type_info(image, &sampled_int,
                                           &sampled_signed,
                                           "sampled image '" + label + "'",
                                           error))
                        return false;
                    if (texture_slots_.find(kv.first) ==
                        texture_slots_.end())
                        return fail(error, "sampled image '" + label +
                                               "' is missing a descriptor "
                                               "slot");
                    break;
                }
                case StoragePushConstant: {
                    if (push_var_ != 0)
                        return fail(error, "multiple push-constant blocks");
                    push_var_ = kv.first;
                    push_bytes_ = std::max(push_bytes_, size_bytes(vt->elem));
                    break;
                }
                case StorageWorkgroup: {
                    if (graphics_)
                        return fail(error,
                                    "graphics shaders cannot use workgroup "
                                    "memory");
                    if (v.initializer) {
                        auto cit = constants_.find(v.initializer);
                        if (cit == constants_.end() ||
                            !cit->second.null_constant)
                            return fail(error,
                                        "workgroup variable '" + label +
                                            "' initializer must be the null "
                                            "constant (OpConstantNull); "
                                            "non-zero workgroup initializers "
                                            "are not supported");
                        if (!opts_.shader_zero_initialize_workgroup_memory)
                            return fail(error,
                                        "workgroup variable '" + label +
                                            "' has a null initializer but "
                                            "shaderZeroInitializeWorkgroupMemory "
                                            "is not enabled");
                        workgroup_zero_init_ = true;
                    }
                    const bool explicit_block =
                        workgroup_explicit_layout_active() &&
                        pt && pt->kind == Type::Struct &&
                        is_explicit_workgroup_block_type(vt->elem);
                    const uint32_t bytes =
                        explicit_block
                            ? layout_type_size(vt->elem, false, 0)
                            : size_bytes(vt->elem);
                    if (bytes == 0 && !is_empty_aggregate_type(vt->elem))
                        return fail(error, "workgroup variable '" + label +
                                               "' has an unsized type");
                    if (explicit_block) {
                        // All explicitly laid out Workgroup Blocks share the
                        // same underlying storage (SPV_KHR_workgroup_memory_
                        // explicit_layout).  Aliased variables are mapped to
                        // shared-memory offset 0 and sized to the largest
                        // block.
                        workgroup_offsets_[kv.first] = 0;
                        if (bytes > smem_bytes_) smem_bytes_ = bytes;
                    } else {
                        smem_bytes_ = (smem_bytes_ + 15) & ~15u;
                        workgroup_offsets_[kv.first] = smem_bytes_;
                        smem_bytes_ += bytes;
                    }
                    break;
                }
                case StorageInput:
                    if (!prepare_input(kv.first, vt->elem, pt, dec, label,
                                       error))
                        return false;
                    break;
                case StorageOutput:
                    if (!graphics_)
                        return fail(error,
                                    "output variables are not valid in compute "
                                    "shaders");
                    if (!prepare_output(kv.first, v, vt->elem, pt, dec, label,
                                        error))
                        return false;
                    break;
                case StoragePrivate:
                case StorageFunction:
                    break;
                default:
                    return fail(error, "storage class " +
                                           std::to_string(v.storage) +
                                           " of variable '" + label +
                                           "' is not supported");
            }
        }
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                const Type* pt = vt && vt->kind == Type::Pointer
                                     ? type_of(vt->elem)
                                     : nullptr;
                if (!pt)
                    return fail(error, "function variable has a bad type");
                if (pt->kind != Type::Coop && size_bytes(vt->elem) == 0 &&
                    !is_empty_aggregate_type(vt->elem))
                    return fail(error,
                                "function variable has an unsized type");
            }
        }
        bool uses_demote_op = false;
        bool uses_demote_query = false;
        bool uses_terminate_op = false;
        bool uses_dot_product = false;
        bool uses_image_query = false;
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op == OpKill || ins.op == OpTerminateInvocation ||
                        ins.op == OpDemoteToHelperInvocation)
                        has_discard_ = true;
                    if (ins.op == OpDemoteToHelperInvocation)
                        uses_demote_op = true;
                    if (ins.op == OpIsHelperInvocationEXT)
                        uses_demote_query = true;
                    if (ins.op == OpTerminateInvocation)
                        uses_terminate_op = true;
                    if (ins.op == OpSDot || ins.op == OpUDot ||
                        ins.op == OpSUDot || ins.op == OpSDotAccSat ||
                        ins.op == OpUDotAccSat || ins.op == OpSUDotAccSat)
                        uses_dot_product = true;
                    if (ins.op == OpImageQuerySize ||
                        ins.op == OpImageQuerySizeLod ||
                        ins.op == OpImageQueryLod ||
                        ins.op == OpImageQueryLevels ||
                        ins.op == OpImageQuerySamples)
                        uses_image_query = true;
                    if (ins.op == OpExtInst && ins.args.size() >= 4) {
                        auto eit = ext_imports_.find(ins.args[2]);
                        if (eit != ext_imports_.end() &&
                            eit->second == "GLSL.std.450") {
                            const uint32_t eop = ins.args[3];
                            if (eop == GlslInterpolateAtCentroid ||
                                eop == GlslInterpolateAtSample ||
                                eop == GlslInterpolateAtOffset) {
                                uses_interpolate_at_ = true;
                                if (eop != GlslInterpolateAtCentroid) {
                                    has_derivatives_ = true;
                                    has_sample_builtins_ = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (uses_dot_product && !env_.has_capability(CapDotProduct))
            return fail(error,
                        "integer dot product instructions require SPIR-V "
                        "capability DotProduct");
        if (uses_image_query && !env_.has_capability(CapImageQuery))
            return fail(error,
                        "image query instructions require SPIR-V capability "
                        "ImageQuery");
        if (uses_demote_op || uses_demote_query) {
            if (exec_model_ != ExecutionModelFragment)
                return fail(error,
                            uses_demote_op
                                ? "OpDemoteToHelperInvocation is only valid "
                                  "in a fragment shader"
                                : "OpIsHelperInvocationEXT is only valid in "
                                  "a fragment shader");
            if (env_.version() < kSpirvVersion16 &&
                !env_.has_extension("SPV_EXT_demote_to_helper_invocation") &&
                !env_.has_extension("SPV_KHR_demote_to_helper_invocation"))
                return fail(error,
                            "demote-to-helper-invocation requires the "
                            "SPV_EXT_demote_to_helper_invocation extension");
            if (!opts_.shader_demote_to_helper_invocation)
                return fail(error,
                            "shader uses demote-to-helper-invocation but the "
                            "shaderDemoteToHelperInvocation feature is not "
                            "enabled");
        }
        if (uses_terminate_op) {
            if (exec_model_ != ExecutionModelFragment)
                return fail(error,
                            "OpTerminateInvocation is only valid in a "
                            "fragment shader");
            if (env_.version() < kSpirvVersion16 &&
                !env_.has_extension("SPV_KHR_terminate_invocation"))
                return fail(error,
                            "OpTerminateInvocation requires the "
                            "SPV_KHR_terminate_invocation extension");
            if (!opts_.shader_terminate_invocation)
                return fail(error,
                            "shader uses OpTerminateInvocation but the "
                            "shaderTerminateInvocation feature is not "
                            "enabled");
        }
        may_demote_ = may_demote_ || uses_demote_op;
        uses_helper_state_ =
            uses_helper_state_ || uses_demote_op || uses_demote_query;
        if (graphics_) {
            if (exec_model_ == ExecutionModelVertex &&
                point_size_declared_) {
                // Detect an actual PointSize write (direct store or through a
                // constant OpAccessChain to the PointSize struct member).
                std::set<uint32_t> ps_ptrs;
                ps_ptrs.insert(point_size_var_id_);
                for (const Block& b : entry_fn_->blocks) {
                    for (const Insn& ins : b.insns) {
                        if (ins.op != OpAccessChain &&
                            ins.op != OpInBoundsAccessChain)
                            continue;
                        if (ins.args.size() < 4 ||
                            ps_ptrs.count(ins.args[2]) == 0)
                            continue;
                        uint32_t member = 0;
                        if (point_size_member_idx_ == 0xFFFFFFFFu) {
                            if (constant_u32(ins.args[3], &member) &&
                                member == 0)
                                ps_ptrs.insert(ins.args[1]);
                        } else if (constant_u32(ins.args[3], &member) &&
                                   member == point_size_member_idx_) {
                            ps_ptrs.insert(ins.args[1]);
                        }
                    }
                }
                bool written = false;
                for (const Block& b : entry_fn_->blocks)
                    for (const Insn& ins : b.insns)
                        if (ins.op == OpStore && ins.args.size() >= 2 &&
                            ps_ptrs.count(ins.args[0]) != 0)
                            written = true;
                vertex_point_size_output_ = written;
            }
            if (exec_model_ == ExecutionModelVertex &&
                viewport_index_declared_) {
                // The standalone int32 Output variable must actually be
                // written; a declaration-only interface cannot select a
                // viewport and is rejected instead of silently using slot 0.
                bool written = false;
                for (const Function& f : functions_)
                    for (const Block& b : f.blocks)
                        for (const Insn& ins : b.insns)
                            if (ins.op == OpStore && ins.args.size() >= 2 &&
                                ins.args[0] == viewport_index_var_id_)
                                written = true;
                if (!written)
                    return fail(error,
                                "vertex shader declares gl_ViewportIndex but "
                                "never writes it");
                vertex_viewport_index_output_ = true;
            }
            if (exec_model_ == ExecutionModelVertex && layer_declared_) {
                // Vertex-stage BuiltIn Layer output: like ViewportIndex the
                // declaration must actually be written; a declaration-only
                // interface cannot select a layer and is rejected loudly.
                bool written = false;
                for (const Function& f : functions_)
                    for (const Block& b : f.blocks)
                        for (const Insn& ins : b.insns)
                            if (ins.op == OpStore && ins.args.size() >= 2 &&
                                ins.args[0] == layer_var_id_)
                                written = true;
                if (!written)
                    return fail(error,
                                "vertex shader declares gl_Layer but never "
                                "writes it");
                if (!env_.has_capability(CapShaderLayer) &&
                    !env_.has_capability(CapShaderViewportIndexLayerEXT))
                    return fail(error,
                                "vertex gl_Layer output requires the SPIR-V "
                                "ShaderLayer or "
                                "ShaderViewportIndexLayerEXT capability");
                vertex_layer_output_ = true;
            }
            if (exec_model_ == ExecutionModelVertex &&
                clip_distance_declared_) {
                const bool written = builtin_output_written(
                    clip_distance_is_member_, clip_distance_var_id_,
                    clip_distance_member_idx_);
                if (written) {
                    if (!env_.has_capability(CapClipDistance))
                        return fail(error,
                                    "vertex shader writes gl_ClipDistance "
                                    "without the SPIR-V ClipDistance "
                                    "capability");
                    has_clip_distance_ = true;
                    uses_clip_distance_ = true;
                }
            }
            if (exec_model_ == ExecutionModelVertex &&
                cull_distance_declared_) {
                const bool written = builtin_output_written(
                    cull_distance_is_member_, cull_distance_var_id_,
                    cull_distance_member_idx_);
                if (written) {
                    if (!env_.has_capability(CapCullDistance))
                        return fail(error,
                                    "vertex shader writes gl_CullDistance "
                                    "without the SPIR-V CullDistance "
                                    "capability");
                    has_cull_distance_ = true;
                    uses_cull_distance_ = true;
                }
            }
            if (!finalize_graphics(error)) return false;
        } else if (!has_local_size_literal_ && !has_local_size_id_ &&
                   !has_workgroup_size_builtin_) {
            return fail(error,
                        "GLCompute entry point requires LocalSize, "
                        "LocalSizeId or a WorkgroupSize builtin");
        } else if (local_size_[0] * local_size_[1] * local_size_[2] == 0) {
            return fail(error, "LocalSize must be non-zero");
        } else if (!graphics_ &&
                   (local_size_[0] > 128 || local_size_[1] > 128 ||
                    local_size_[2] > 128 ||
                    uint64_t(local_size_[0]) * local_size_[1] *
                            local_size_[2] > 128)) {
            return fail(error, "LocalSize (" +
                                   std::to_string(local_size_[0]) + "x" +
                                   std::to_string(local_size_[1]) + "x" +
                                   std::to_string(local_size_[2]) +
                                   ") exceeds the AISA limits (max 128 per "
                                   "axis and max 128 invocations per "
                                   "workgroup)");
        }
        if (has_coop_) {
            if (local_size_[0] != 32)
                return fail(error,
                            "cooperative matrix lowering requires "
                            "local_size_x = 32 (one subgroup per workgroup)");
            if (local_size_[1] != 1)
                return fail(error,
                            "cooperative matrix lowering requires "
                            "local_size_y = 1");
        }
        return true;
    }

    bool Frontend::resolve_coop_types(std::string* error) {
        for (auto& kv : types_) {
            Type& t = kv.second;
            if (t.kind != Type::Coop) continue;
            has_coop_ = true;
            uint32_t scope = 0, rows = 0, cols = 0, use = 0;
            if (!constant_u32(t.coop_scope_id, &scope) ||
                !constant_u32(t.coop_rows_id, &rows) ||
                !constant_u32(t.coop_cols_id, &cols) ||
                !constant_u32(t.coop_use_id, &use))
                return fail(error,
                            "cooperative matrix type has non-constant shape "
                            "operands");
            t.coop_rows = rows;
            t.coop_cols = cols;
            t.coop_use = use;
            if (scope != 3)
                return fail(error,
                            "cooperative matrix Scope must be Subgroup(3)");
            if (rows != 16 || cols != 16)
                return fail(error,
                            "unsupported cooperative matrix shape " +
                                std::to_string(rows) + "x" +
                                std::to_string(cols) +
                                " (the AISA MMA lowering supports 16x16x16)");
            const Type* comp = type_of(t.coop_component);
            if (!comp || (comp->kind != Type::Int && comp->kind != Type::Float))
                return fail(error,
                            "cooperative matrix component type is not scalar");
            if (comp->width != 8 && comp->width != 16 && comp->width != 32)
                return fail(error,
                            "cooperative matrix component width " +
                                std::to_string(comp->width) +
                                " is not supported");
            if (use == 0 || use == 1) {
                if (!((comp->kind == Type::Int && comp->width == 8) ||
                      (comp->kind == Type::Float && comp->width == 16)))
                    return fail(error,
                                "cooperative matrix input component width " +
                                    std::to_string(comp->width) +
                                    " is not supported (INT8 or FP16 only)");
            } else if (use == 2) {
                if (!((comp->kind == Type::Int && comp->width == 32) ||
                      (comp->kind == Type::Float && comp->width == 32)))
                    return fail(error,
                                "cooperative matrix accumulator component "
                                "width " +
                                    std::to_string(comp->width) +
                                    " is not supported (INT32 or FP32 only)");
            } else {
                return fail(error, "unknown cooperative matrix use " +
                                       std::to_string(use));
            }
        }
        return true;
    }

    bool Frontend::assign_bindings(std::string* error) {
        struct D {
            uint32_t set, binding, id;
            aurora::BindingSlot::Kind kind;
            aurora::BindingSlot::SampledType sampled;
            aurora::BindingSlot::StorageFormat storage_format =
                aurora::BindingSlot::StorageFormat::Rgba8Unorm;
            bool sampled_arrayed = false;
            bool sampled_cube = false;
            bool sampled_volume = false;
            bool sampled_1d = false;
            bool sampled_depth = false;
            bool sampled_ms = false;
            bool storage_1d = false;
            bool storage_arrayed = false;
            bool storage_3d = false;
            bool image_array = false;
            bool runtime_array = false;
            bool separate_image = false;
            uint32_t count;
            uint32_t input_attachment_index = 0;
        };
        std::vector<D> descs;
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const bool descriptor_storage =
                v.storage == StorageStorageBuffer ||
                v.storage == StorageUniform ||
                v.storage == StorageUniformConstant;
            if (descriptor_storage && !static_used_ids_.count(kv.first))
                continue;
            aurora::BindingSlot::Kind kind = aurora::BindingSlot::Kind::Buffer;
            aurora::BindingSlot::SampledType sampled =
                aurora::BindingSlot::SampledType::Float;
            aurora::BindingSlot::StorageFormat storage_format =
                aurora::BindingSlot::StorageFormat::Rgba8Unorm;
            bool sampled_arrayed = false;
            bool sampled_cube = false;
            bool sampled_volume = false;
            bool sampled_1d = false;
            bool sampled_depth = false;
            bool sampled_ms = false;
            bool storage_1d = false;
            bool storage_arrayed = false;
            bool storage_3d = false;
            bool image_array = false;
            bool runtime_array = false;
            bool separate_image = false;
            uint32_t count = 1;
            uint32_t input_attachment_index = 0;
            if (v.storage == StorageUniformConstant) {
                const Type* vt = type_of(v.type);
                const Type* pt =
                    vt && vt->kind == Type::Pointer ? type_of(vt->elem)
                                                    : nullptr;
                if (!pt)
                    return fail(error, "sampled-image variable has a bad "
                                       "type");
                if (pt->kind == Type::Sampler) {
                    // Bounded separate sampler object: a single non-arrayed
                    // OpTypeSampler uniform constant bound to SAMPLER.
                    kind = aurora::BindingSlot::Kind::Sampler;
                    auto dit = decorations_.find(kv.first);
                    if (dit == decorations_.end() ||
                        !dit->second.has_binding || !dit->second.has_set)
                        return fail(error,
                                    "separate sampler variable '" + v.name +
                                        "' is missing DescriptorSet/Binding");
                    descs.push_back({dit->second.set, dit->second.binding,
                                     kv.first, kind, sampled, storage_format,
                                     sampled_arrayed, sampled_cube,
                                     sampled_volume, sampled_1d, sampled_depth,
                                     sampled_ms, storage_1d, storage_arrayed,
                                     storage_3d, image_array, runtime_array,
                                     separate_image, count,
                                     input_attachment_index});
                    continue;
                }
                if (pt->kind == Type::Array ||
                    pt->kind == Type::RuntimeArray) {
                    const Type* pe = type_of(pt->elem);
                    if (pe && pe->kind == Type::Sampler)
                        return fail(error,
                                    "separate sampler descriptor arrays are "
                                    "not supported (dynamic separate-sampler "
                                    "arrays); declare individual OpTypeSampler "
                                    "bindings");
                }
                const Type* elem = pt;
                if (pt->kind == Type::RuntimeArray) {
                    auto dit0 = decorations_.find(kv.first);
                    if (dit0 == decorations_.end() ||
                        !dit0->second.has_binding || !dit0->second.has_set)
                        return fail(error, "descriptor variable '" +
                                               v.name +
                                               "' is missing "
                                               "DescriptorSet/Binding");
                    auto bit = opts_.binding_counts.find(
                        {dit0->second.set, dit0->second.binding});
                    if (bit == opts_.binding_counts.end())
                        return fail(error,
                                    "runtime image descriptor array '" +
                                        v.name +
                                        "' requires a pipeline layout "
                                        "descriptorCount (set " +
                                        std::to_string(dit0->second.set) +
                                        " binding " +
                                        std::to_string(dit0->second.binding) +
                                        ")");
                    count = bit->second;
                    if (count == 0 || count > 32)
                        return fail(error,
                                    "runtime image descriptor array '" +
                                        v.name + "' layout descriptorCount " +
                                        std::to_string(count) +
                                        " is outside 1..32");
                    if (count < 2)
                        return fail(error,
                                    "image descriptor array '" + v.name +
                                        "' must have 2..32 elements");
                    runtime_array = true;
                    image_array = true;
                    elem = type_of(pt->elem);
                } else if (pt->kind == Type::Array) {
                    auto lit = array_lengths_.find(vt->elem);
                    if (lit == array_lengths_.end() || lit->second == 0)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has an unknown length");
                    count = lit->second;
                    if (count > 32)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has " + std::to_string(count) +
                                        " elements; the maximum is 32");
                    if (count < 2)
                        return fail(error,
                                    "image descriptor array '" + v.name +
                                        "' must have 2..32 elements");
                    image_array = true;
                    elem = type_of(pt->elem);
                }
                if (!elem ||
                    (elem->kind != Type::SampledImage &&
                     elem->kind != Type::Image))
                    return fail(error,
                                "UniformConstant variable is not an image");
                const Type* image =
                    elem->kind == Type::SampledImage ? type_of(elem->elem)
                                                     : elem;
                if (!image || image->kind != Type::Image)
                    return fail(error,
                                "UniformConstant variable has a bad image "
                                "type");
                if (image->image_dim == 6) {
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' is only valid in a fragment "
                                        "shader");
                    if (image_array || image->image_depth != 0 ||
                        image->image_arrayed != 0 || image->image_ms != 0 ||
                        image->image_sampled != 2)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' must be a non-arrayed, non-MS 1x "
                                        "SubpassData OpTypeImage");
                    bool subpass_int = false, subpass_signed = false;
                    if (!sampled_type_info(image, &subpass_int,
                                           &subpass_signed,
                                           "subpass input attachment '" +
                                               v.name + "'",
                                           error))
                        return false;
                    if (subpass_int)
                        sampled = subpass_signed
                                      ? aurora::BindingSlot::SampledType::Sint
                                      : aurora::BindingSlot::SampledType::Uint;
                    auto dit_id = decorations_.find(kv.first);
                    if (dit_id == decorations_.end() ||
                        !dit_id->second.has_input_attachment_index)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' is missing the "
                                        "InputAttachmentIndex decoration");
                    kind = aurora::BindingSlot::Kind::InputAttachment;
                    input_attachment_index =
                        dit_id->second.input_attachment_index;
                } else if (image->image_dim == 5) {
                    // Bounded Vulkan texel buffers: OpTypeImage Dim=Buffer.
                    // Uniform texel buffers (samplerBuffer/usamplerBuffer/
                    // isamplerBuffer, Sampled=1) lower to OpImageFetch with a
                    // scalar coordinate over the R32 format selected by the
                    // sampled type.  Storage texel buffers (imageBuffer,
                    // Sampled=2) lower to OpImageRead/Write and bounded
                    // R32_UINT/R32_SINT image atomics over the layout(rX)
                    // format.
                    if (image->image_depth != 0 || image->image_arrayed != 0 ||
                        image->image_ms != 0)
                        return fail(error,
                                    "texel buffer '" + v.name +
                                        "' must be a non-arrayed, non-MS, "
                                        "non-depth OpTypeImage Dim=Buffer");
                    const Type* st = type_of(image->elem);
                    if (image->image_sampled == 2) {
                        if (image_array && elem->kind != Type::Image)
                            return fail(error,
                                        "storage texel buffer array '" +
                                            v.name +
                                            "' must be an array of "
                                            "OpTypeImage");
                        bool ok_fmt = false;
                        bool float_fmt = false;
                        bool int_signed = false;
                        switch (image->image_format) {
                            case 33:  // R32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Uint;
                                ok_fmt = true;
                                break;
                            case 24:  // R32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 3:  // R32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 0:
                            case 4:  // rgba8
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Unorm;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 2:  // rgba16f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16f;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 5:  // rgba8snorm
                                storage_format = aurora::BindingSlot::
                                    StorageFormat::Rgba8Snorm;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 32:  // rgba8ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Uint;
                                ok_fmt = true;
                                break;
                            case 23:  // rgba8i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 31:  // rgba16ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16Uint;
                                ok_fmt = true;
                                break;
                            case 22:  // rgba16i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 35:  // rg32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Uint;
                                ok_fmt = true;
                                break;
                            case 25:  // rg32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 6:  // rg32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 30:  // rgba32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Uint;
                                ok_fmt = true;
                                break;
                            case 21:  // rgba32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 1:  // rgba32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            default:
                                break;
                        }
                        if (!ok_fmt)
                            return fail(error,
                                        "storage texel buffer '" + v.name +
                                            "' format " +
                                            std::to_string(
                                                image->image_format) +
                                            " is not supported (bounded "
                                            "texel formats: R32_SFLOAT, "
                                            "R32_UINT, R32_SINT, RGBA8_UNORM "
                                            "and RGBA16F)");
                        if (float_fmt) {
                            if (!st || st->kind != Type::Float ||
                                st->width != 32)
                                return fail(error,
                                            "storage texel buffer '" +
                                                v.name +
                                                "' float format requires a "
                                                "32-bit float sampled type");
                        } else {
                            if (!st || st->kind != Type::Int ||
                                st->width != 32 ||
                                st->is_signed != int_signed)
                                return fail(error,
                                            "storage texel buffer '" + v.name +
                                                "' integer format requires a "
                                                "matching 32-bit signed/"
                                                "unsigned sampled type");
                        }
                        kind = aurora::BindingSlot::Kind::StorageTexelBuffer;
                    } else if (image->image_sampled == 1) {
                        if (image_array && elem->kind != Type::SampledImage &&
                            elem->kind != Type::Image)
                            return fail(error,
                                        "uniform texel buffer array '" +
                                            v.name +
                                            "' must be an array of "
                                            "samplerBuffer images");
                        bool is_int = false, is_signed = false;
                        if (!sampled_type_info(
                                image, &is_int, &is_signed,
                                "uniform texel buffer '" + v.name + "'",
                                error))
                            return false;
                        uint32_t expect_fmt = 0;  // Unknown
                        if (!is_int) {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Sfloat;
                            sampled = aurora::BindingSlot::SampledType::Float;
                            expect_fmt = 3;
                        } else if (is_signed) {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Sint;
                            sampled = aurora::BindingSlot::SampledType::Sint;
                            expect_fmt = 24;
                        } else {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Uint;
                            sampled = aurora::BindingSlot::SampledType::Uint;
                            expect_fmt = 33;
                        }
                        if (image->image_format != 0 &&
                            image->image_format != expect_fmt)
                            return fail(error,
                                        "uniform texel buffer '" + v.name +
                                            "' must use R32_SFLOAT/R32_UINT/"
                                            "R32_SINT (samplerBuffer format " +
                                            std::to_string(
                                                image->image_format) +
                                            " is outside the bounded slice)");
                        kind =
                            aurora::BindingSlot::Kind::UniformTexelBuffer;
                    } else {
                        return fail(error,
                                    "texel buffer '" + v.name +
                                        "' must be declared sampled "
                                        "(samplerBuffer) or storage "
                                        "(imageBuffer)");
                    }
                } else if (image->image_sampled == 2) {
                    if (image_array && elem->kind != Type::Image)
                        return fail(error,
                                    "storage image array '" + v.name +
                                        "' must be an array of OpTypeImage");
                    if (image->image_dim == 2 && image_array)
                        return fail(error,
                                    "3D storage image array '" + v.name +
                                        "' is not supported (bounded to a "
                                        "single non-arrayed image3D/uimage3D/"
                                        "iimage3D descriptor)");
                    const bool storage_dim_ok =
                        image->image_dim == 1 || image->image_dim == 0 ||
                        image->image_dim == 2;
                    const bool storage_arrayed_ok =
                        image->image_dim == 0 || image->image_arrayed == 0;
                    if (!storage_dim_ok || image->image_depth != 0 ||
                        image->image_ms != 0 || !storage_arrayed_ok)
                        return fail(error,
                                    "storage image '" + v.name +
                                        "' must be a non-MS 1D/1DArray or a "
                                        "non-arrayed 2D/3D image");
                    const Type* st = type_of(image->elem);
                    struct StorageFmtCase {
                        uint32_t image_format;
                        aurora::BindingSlot::StorageFormat fmt;
                        int sampled;  // 0 float, 1 uint, 2 sint
                        const char* spelling;
                    };
                    static const StorageFmtCase kStorageFormats[] = {
                        {33, aurora::BindingSlot::StorageFormat::R32Uint, 1,
                         "layout(r32ui) uniform uimage2D"},
                        {24, aurora::BindingSlot::StorageFormat::R32Sint, 2,
                         "layout(r32i) uniform iimage2D"},
                        {32, aurora::BindingSlot::StorageFormat::Rgba8Uint, 1,
                         "layout(rgba8ui) uniform uimage2D"},
                        {23, aurora::BindingSlot::StorageFormat::Rgba8Sint, 2,
                         "layout(rgba8i) uniform iimage2D"},
                        {2, aurora::BindingSlot::StorageFormat::Rgba16f, 0,
                         "layout(rgba16f) uniform image2D"},
                        {3, aurora::BindingSlot::StorageFormat::R32Sfloat, 0,
                         "layout(r32f) uniform image2D"},
                        {31, aurora::BindingSlot::StorageFormat::Rgba16Uint, 1,
                         "layout(rgba16ui) uniform uimage2D"},
                        {22, aurora::BindingSlot::StorageFormat::Rgba16Sint, 2,
                         "layout(rgba16i) uniform iimage2D"},
                        {0, aurora::BindingSlot::StorageFormat::Rgba8Unorm, 0,
                         "layout(rgba8) uniform image2D"},
                        {4, aurora::BindingSlot::StorageFormat::Rgba8Unorm, 0,
                         "layout(rgba8) uniform image2D"},
                        {39, aurora::BindingSlot::StorageFormat::R8Uint, 1,
                         "layout(r8ui) uniform uimage2D"},
                        {29, aurora::BindingSlot::StorageFormat::R8Sint, 2,
                         "layout(r8i) uniform iimage2D"},
                        {38, aurora::BindingSlot::StorageFormat::R16Uint, 1,
                         "layout(r16ui) uniform uimage2D"},
                        {28, aurora::BindingSlot::StorageFormat::R16Sint, 2,
                         "layout(r16i) uniform iimage2D"},
                        {9, aurora::BindingSlot::StorageFormat::R16Sfloat, 0,
                         "layout(r16f) uniform image2D"},
                        {36, aurora::BindingSlot::StorageFormat::Rg16Uint, 1,
                         "layout(rg16ui) uniform uimage2D"},
                        {26, aurora::BindingSlot::StorageFormat::Rg16Sint, 2,
                         "layout(rg16i) uniform iimage2D"},
                        {7, aurora::BindingSlot::StorageFormat::Rg16Sfloat, 0,
                         "layout(rg16f) uniform image2D"},
                        {5, aurora::BindingSlot::StorageFormat::Rgba8Snorm, 0,
                         "layout(rgba8_snorm) uniform image2D"},
                        {35, aurora::BindingSlot::StorageFormat::Rg32Uint, 1,
                         "layout(rg32ui) uniform uimage2D"},
                        {25, aurora::BindingSlot::StorageFormat::Rg32Sint, 2,
                         "layout(rg32i) uniform iimage2D"},
                        {6, aurora::BindingSlot::StorageFormat::Rg32Sfloat, 0,
                         "layout(rg32f) uniform image2D"},
                        {30, aurora::BindingSlot::StorageFormat::Rgba32Uint, 1,
                         "layout(rgba32ui) uniform uimage2D"},
                        {21, aurora::BindingSlot::StorageFormat::Rgba32Sint, 2,
                         "layout(rgba32i) uniform iimage2D"},
                        {1, aurora::BindingSlot::StorageFormat::Rgba32Sfloat, 0,
                         "layout(rgba32f) uniform image2D"},
                    };
                    const StorageFmtCase* sf = nullptr;
                    for (const StorageFmtCase& fc : kStorageFormats) {
                        if (fc.image_format == image->image_format) {
                            sf = &fc;
                            break;
                        }
                    }
                    if (!sf) {
                        return fail(error,
                                    "storage image '" + v.name + "' format " +
                                        std::to_string(image->image_format) +
                                        " is not supported (supported formats: "
                                        "RGBA8_UNORM/SNORM/UINT/SINT, R32_"
                                        "UINT/SINT/SFLOAT, RGBA16F/UINT/SINT, "
                                        "R8/R16/RG16 UINT/SINT/SFLOAT, RG32_"
                                        "UINT/SINT/SFLOAT and RGBA32_UINT/"
                                        "SINT/SFLOAT)");
                    }
                    if (sf->sampled == 0) {
                        if (!st || st->kind != Type::Float || st->width != 32)
                            return fail(error,
                                        "storage image '" + v.name +
                                            "' format requires a 32-bit "
                                            "float sampled type (" +
                                            sf->spelling + ")");
                    } else {
                        const bool want_signed = sf->sampled == 2;
                        if (!st || st->kind != Type::Int || st->width != 32 ||
                            st->is_signed != want_signed)
                            return fail(error,
                                        "storage image '" + v.name +
                                            "' format requires a 32-bit " +
                                            (want_signed ? "signed"
                                                         : "unsigned") +
                                            " integer sampled type (" +
                                            sf->spelling + ")");
                    }
                    storage_format = sf->fmt;
                    storage_1d = image->image_dim == 0;
                    storage_3d = image->image_dim == 2;
                    storage_arrayed = image->image_arrayed != 0;
                    kind = aurora::BindingSlot::Kind::StorageImage;
                } else {
                    kind = aurora::BindingSlot::Kind::SampledImage;
                    separate_image = elem->kind == Type::Image;
                    bool is_int = false, is_signed = false;
                    if (!sampled_type_info(
                            image, &is_int, &is_signed,
                            "sampled image '" + v.name + "'", error))
                        return false;
                    sampled_arrayed = image->image_arrayed != 0;
                    sampled_cube = image->image_dim == 3;
                    if (sampled_cube && sampled_arrayed)
                        uses_image_cube_array_ = true;
                    sampled_volume = image->image_dim == 2;
                    sampled_1d = image->image_dim == 0;
                    sampled_depth = image->image_depth != 0;
                    sampled_ms = image->image_ms != 0;
                    sampled =
                        !is_int
                            ? aurora::BindingSlot::SampledType::Float
                            : (is_signed
                                   ? aurora::BindingSlot::SampledType::Sint
                                   : aurora::BindingSlot::SampledType::Uint);
                }
            } else if (v.storage == StorageStorageBuffer ||
                       v.storage == StorageUniform) {
                const Type* vt = type_of(v.type);
                const Type* pt =
                    vt && vt->kind == Type::Pointer ? type_of(vt->elem)
                                                    : nullptr;
                if (!pt) return fail(error, "descriptor variable has a bad "
                                           "type");
                if (pt->kind == Type::RuntimeArray) {
                    auto dit0 = decorations_.find(kv.first);
                    if (dit0 == decorations_.end() ||
                        !dit0->second.has_binding || !dit0->second.has_set)
                        return fail(error, "descriptor variable '" +
                                               v.name +
                                               "' is missing "
                                               "DescriptorSet/Binding");
                    auto bit = opts_.binding_counts.find(
                        {dit0->second.set, dit0->second.binding});
                    if (bit == opts_.binding_counts.end())
                        return fail(error,
                                    "runtime descriptor array '" + v.name +
                                        "' requires a pipeline layout "
                                        "descriptorCount (set " +
                                        std::to_string(dit0->second.set) +
                                        " binding " +
                                        std::to_string(dit0->second.binding) +
                                        ")");
                    count = bit->second;
                    if (count == 0 || count > 32)
                        return fail(error,
                                    "runtime descriptor array '" + v.name +
                                        "' layout descriptorCount " +
                                        std::to_string(count) +
                                        " is outside 1..32");
                    runtime_array = true;
                } else if (pt->kind == Type::Array) {
                    auto lit = array_lengths_.find(vt->elem);
                    if (lit == array_lengths_.end() || lit->second == 0)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has an unknown length");
                    count = lit->second;
                    if (count > 32)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has " + std::to_string(count) +
                                        " elements; the maximum is 32");
                }
            } else if (v.storage != StorageUniform) {
                continue;
            }
            if (v.storage == StorageUniform) {
                kind = aurora::BindingSlot::Kind::UniformBuffer;
            }
            auto dit = decorations_.find(kv.first);
            if (dit == decorations_.end() || !dit->second.has_binding ||
                !dit->second.has_set)
                return fail(error, "descriptor variable '" + v.name +
                                       "' is missing DescriptorSet/Binding");
            if (v.storage == StorageUniform &&
                opts_.inline_uniform_offsets.count(
                    {dit->second.set, dit->second.binding}) != 0) {
                // The layout binding is VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
                // this StorageClass Uniform Block variable is an inline block.
                kind = aurora::BindingSlot::Kind::InlineUniformBlock;
            }
            descs.push_back({dit->second.set, dit->second.binding, kv.first,
                             kind, sampled, storage_format, sampled_arrayed,
                             sampled_cube, sampled_volume, sampled_1d,
                             sampled_depth, sampled_ms, storage_1d,
                             storage_arrayed, storage_3d, image_array,
                             runtime_array, separate_image, count,
                             input_attachment_index});
        }
        std::sort(descs.begin(), descs.end(), [](const D& a, const D& b) {
            if (a.set != b.set) return a.set < b.set;
            return a.binding < b.binding;
        });
        for (size_t i = 0; i < descs.size(); ++i) {
            BindingSlot slot;
            slot.set = descs[i].set;
            slot.binding = descs[i].binding;
            slot.kind = descs[i].kind;
            slot.sampled = descs[i].sampled;
            slot.storage_format = descs[i].storage_format;
            slot.sampled_arrayed = descs[i].sampled_arrayed;
            slot.sampled_cube = descs[i].sampled_cube;
            slot.sampled_volume = descs[i].sampled_volume;
            slot.sampled_1d = descs[i].sampled_1d;
            slot.sampled_depth = descs[i].sampled_depth;
            slot.sampled_ms = descs[i].sampled_ms;
            slot.storage_1d = descs[i].storage_1d;
            slot.storage_arrayed = descs[i].storage_arrayed;
            slot.storage_3d = descs[i].storage_3d;
            slot.separate_image = descs[i].separate_image;
            slot.input_attachment_index =
                descs[i].input_attachment_index;
            slot.count = descs[i].count;
            slot.runtime_array = descs[i].runtime_array;
            const uint32_t extra_null =
                descs[i].image_array ? 1u : 0u;
            const bool inline_kind =
                slot.kind == aurora::BindingSlot::Kind::InlineUniformBlock;
            if (inline_kind) {
                auto oit = opts_.inline_uniform_offsets.find(
                    {slot.set, slot.binding});
                auto sit = opts_.inline_uniform_sizes.find(
                    {slot.set, slot.binding});
                if (oit == opts_.inline_uniform_offsets.end() ||
                    sit == opts_.inline_uniform_sizes.end())
                    return fail(error,
                                "inline uniform block binding is missing "
                                "constant-bank layout metadata");
                const uint32_t capacity = sit->second;
                slot.const_bank_offset = oit->second;
                slot.count = 1;
                auto vit = variables_.find(descs[i].id);
                if (vit == variables_.end())
                    return fail(error,
                                "inline uniform block variable is unknown");
                const Type* ptype = type_of(vit->second.type);
                if (!ptype || ptype->kind != Type::Pointer ||
                    !type_of(ptype->elem))
                    return fail(error,
                                "inline uniform block variable has a bad "
                                "type");
                slot.inline_size = size_bytes(ptype->elem);
                if (slot.inline_size == 0 ||
                    slot.inline_size > capacity)
                    return fail(error,
                                "inline uniform block size " +
                                    std::to_string(slot.inline_size) +
                                    " exceeds layout capacity " +
                                    std::to_string(capacity));
                if (slot.const_bank_offset <
                        aurora::abi::INLINE_UNIFORM_TABLE ||
                    static_cast<uint64_t>(slot.const_bank_offset) + capacity >
                        aurora::abi::CONST_BANK_BYTES)
                    return fail(error,
                                "inline uniform block constant-bank offset "
                                "out of range");
            } else if (!opts_.binding_offsets.empty()) {
                auto it = opts_.binding_offsets.find({slot.set, slot.binding});
                if (it == opts_.binding_offsets.end())
                    return fail(error, "pipeline layout has no slot for "
                                       "descriptor set " +
                                           std::to_string(slot.set) +
                                           " binding " +
                                           std::to_string(slot.binding));
                slot.const_bank_offset = it->second;
            } else {
                // Auto-assignment packs descriptor arrays into consecutive
                // 16-byte slots.  An image array reserves one trailing null
                // descriptor slot so an out-of-range dynamic index selects a
                // valid zero descriptor.
                static constexpr uint32_t kFirst = 0x100;
                uint32_t cursor = kFirst;
                for (size_t k = 0; k < i; ++k)
                    cursor += 16 * (descs[k].count +
                                    (descs[k].image_array ? 1u : 0u));
                slot.const_bank_offset = cursor;
            }
            if (!inline_kind &&
                (slot.const_bank_offset < 0x100 ||
                 slot.const_bank_offset + 16 * (slot.count + extra_null) >
                     0x800))
                return fail(error, "descriptor slot offset out of range");
            const uint32_t slot_index =
                (slot.const_bank_offset - abi::DESCRIPTOR_TABLE) /
                abi::DESCRIPTOR_SLOT_BYTES;
            if (!inline_kind &&
                (descs[i].kind == aurora::BindingSlot::Kind::SampledImage ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::InputAttachment) &&
                slot_index + slot.count + extra_null >
                    abi::TEXTURE_DESCRIPTOR_MAX)
                return fail(error,
                            "sampled-image descriptor array exceeds the "
                            "constant-bank TEX table");
            if (!inline_kind &&
                (descs[i].kind == aurora::BindingSlot::Kind::StorageImage ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::UniformTexelBuffer ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::StorageTexelBuffer) &&
                slot_index + slot.count + extra_null >
                    abi::STORAGE_IMAGE_DESCRIPTOR_MAX)
                return fail(error,
                            "storage-image/texel-buffer descriptor array "
                            "exceeds the constant-bank storage-image table");
            bindings_.push_back(slot);
            descriptor_binding_keys_[descs[i].id] = {slot.set, slot.binding};
            if (inline_kind) {
                // Inline uniform block data lives in its own constant-bank
                // table slot; it is not a descriptor-pair slot.
            } else if (descs[i].kind == aurora::BindingSlot::Kind::Sampler) {
                sampler_slots_[descs[i].id] = {slot.set, slot.binding};
            } else if (descs[i].kind == aurora::BindingSlot::Kind::SampledImage ||
                       descs[i].kind ==
                           aurora::BindingSlot::Kind::InputAttachment)
                texture_slots_[descs[i].id] = abi::texture_descriptor_offset(
                    slot.const_bank_offset);
            else if (descs[i].kind ==
                     aurora::BindingSlot::Kind::StorageImage) {
                storage_slots_[descs[i].id] =
                    abi::storage_image_descriptor_offset(
                        slot.const_bank_offset);
                storage_formats_[descs[i].id] = descs[i].storage_format;
            } else if (descs[i].kind ==
                           aurora::BindingSlot::Kind::UniformTexelBuffer ||
                       descs[i].kind ==
                           aurora::BindingSlot::Kind::StorageTexelBuffer) {
                texel_slots_[descs[i].id] =
                    abi::storage_image_descriptor_offset(
                        slot.const_bank_offset);
                storage_formats_[descs[i].id] = descs[i].storage_format;
                texel_uniform_[descs[i].id] =
                    descs[i].kind ==
                    aurora::BindingSlot::Kind::UniformTexelBuffer;
            } else {
                buffer_slots_[descs[i].id] = slot.const_bank_offset;
                descriptor_counts_[descs[i].id] = descs[i].count;
            }
            descriptor_counts_[descs[i].id] = descs[i].count;
        }
        // Reserve constant-bank TEX descriptor table indices already used by
        // sampled/input-attachment bindings (and any layout-declared
        // reservations supplied by the ICD).  Merged separate image+sampler
        // descriptors are allocated from the remaining indices.
        pair_reserved_tex_slots_ = opts_.reserved_tex_slots;
        sampled_image_pairs_.clear();
        pair_tex_slots_.clear();
        for (const aurora::BindingSlot& slot : bindings_) {
            if (slot.kind != aurora::BindingSlot::Kind::SampledImage &&
                slot.kind != aurora::BindingSlot::Kind::InputAttachment)
                continue;
            if (slot.const_bank_offset < abi::DESCRIPTOR_TABLE) continue;
            const uint32_t slot_index =
                (slot.const_bank_offset - abi::DESCRIPTOR_TABLE) /
                abi::DESCRIPTOR_SLOT_BYTES;
            uint32_t span = slot.count ? slot.count : 1u;
            if (slot.kind == aurora::BindingSlot::Kind::SampledImage &&
                slot.count > 1)
                span += 1u;  // trailing null descriptor slot
            for (uint32_t k = 0; k < span && slot_index + k < 32; ++k)
                pair_reserved_tex_slots_ |= 1u << (slot_index + k);
        }
        return true;
    }

    // Recursively detect 16-bit scalar components in a type.  `want_int` and
    // `want_float` select integer/float components; the combined helper is
    // used to reject 16-bit builtins, matrices, arrays and output-block
    // members loudly in the bounded StorageInputOutput16 graphics subset.
    bool Frontend::type_contains_16bit_kind(uint32_t type_id, bool want_int,
                                  bool want_float,
                                  int depth) const {
        if (depth > 8) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        switch (t->kind) {
            case Type::Int:
                return want_int && t->width == 16;
            case Type::Float:
                return want_float && t->width == 16;
            case Type::Vector:
            case Type::Matrix:
                return type_contains_16bit_kind(t->elem, want_int, want_float,
                                                depth + 1);
            case Type::Array:
            case Type::RuntimeArray:
                return type_contains_16bit_kind(t->elem, want_int, want_float,
                                                depth + 1);
            case Type::Struct:
                for (uint32_t m : t->members)
                    if (type_contains_16bit_kind(m, want_int, want_float,
                                                 depth + 1))
                        return true;
                return false;
            default:
                return false;
        }
    }
    bool Frontend::type_contains_16bit(uint32_t type_id, int depth) const {
        return type_contains_16bit_kind(type_id, true, true, depth);
    }

    bool Frontend::type_contains_8bit(uint32_t type_id, int depth) const {
        if (depth > 8) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        switch (t->kind) {
            case Type::Int:
                return t->width == 8;
            case Type::Vector:
            case Type::Matrix:
            case Type::Array:
            case Type::RuntimeArray:
                return type_contains_8bit(t->elem, depth + 1);
            case Type::Struct:
                for (uint32_t m : t->members)
                    if (type_contains_8bit(m, depth + 1)) return true;
                return false;
            default:
                return false;
        }
    }

    // Full arithmetic on 16-bit values requires the Int16/Float16
    // capabilities; the 16-bit storage capabilities without those only allow
    // memory interface loads/stores and width-only conversions.
    bool Frontend::require_full_16bit_cap(uint32_t type_id, const char* what,
                                std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t) return true;
        if (t->kind == Type::Vector || t->kind == Type::Matrix)
            return require_full_16bit_cap(t->elem, what, error);
        if (t->kind == Type::Int && t->width == 16 &&
            !storage16_.int16_cap) {
            return fail(error, std::string(what) +
                                   " on 16-bit integers requires the Int16 "
                                   "capability");
        }
        if (t->kind == Type::Float && t->width == 16 &&
            !storage16_.float16_cap) {
            return fail(error, std::string(what) +
                                   " on 16-bit floats requires the Float16 "
                                   "capability");
        }
        return true;
    }

    // Parse a location-decorated graphics varying type.  The 32-bit scalar
    // and vec1..4 forms keep the legacy ABI; with allow16 the Vulkan 1.1
    // StorageInputOutput16 scalar/vec2..4 float16/int16/uint16 forms are
    // accepted (requiring the capability).  Matrices, arrays and structs are
    // always rejected, with a specific 16-bit diagnostic when relevant.
    bool Frontend::classify_stage_varying(const Type* pt, const std::string& what,
                                const std::string& label, bool allow16,
                                const std::string& reject16_msg,
                                StageScalar* scalar, uint32_t* components,
                                std::string* error) {
        if (!pt) return fail(error, what + " '" + label +
                                       "' has an unknown type");
        const Type* elem = nullptr;
        uint32_t comps = 1;
        if (pt->kind == Type::Int || pt->kind == Type::Float) {
            elem = pt;
        } else if (pt->kind == Type::Vector) {
            if (pt->count < 1 || pt->count > 4)
                return fail(error, what + " '" + label +
                                       "' must be a scalar or 1-4 component "
                                       "vector");
            elem = type_of(pt->elem);
            comps = pt->count;
        } else if (pt->kind == Type::Matrix || pt->kind == Type::Array ||
                   pt->kind == Type::RuntimeArray) {
            if (type_contains_16bit(pt->elem) ||
                (pt->kind == Type::Matrix && type_contains_16bit(pt->elem))) {
                return fail(error, what + " '" + label +
                                       "' uses a 16-bit matrix or array, "
                                       "which is not supported by the "
                                       "bounded StorageInputOutput16 subset");
            }
            return fail(error, what + " '" + label +
                                   "' must be a scalar or 1-4 component "
                                   "vector");
        } else {
            return fail(error, what + " '" + label +
                                   "' must be a scalar or 1-4 component "
                                   "vector");
        }
        if (!elem) return fail(error, what + " '" + label +
                                       "' has an unknown component type");
        bool is16 = false;
        if (elem->kind == Type::Float && elem->width == 16) {
            is16 = true;
            *scalar = StageScalar::Float16;
        } else if (elem->kind == Type::Float && elem->width == 32) {
            *scalar = StageScalar::Float32;
        } else if (elem->kind == Type::Int && elem->width == 16) {
            is16 = true;
            *scalar = elem->is_signed ? StageScalar::SInt16
                                      : StageScalar::UInt16;
        } else if (elem->kind == Type::Int && elem->width == 32) {
            *scalar = elem->is_signed ? StageScalar::SInt32
                                      : StageScalar::UInt32;
        } else {
            if (elem->kind == Type::Float || elem->kind == Type::Int)
                return fail(error, what + " '" + label +
                                       "' has unsupported " +
                                       std::to_string(elem->width) +
                                       "-bit components (only 16-bit "
                                       "StorageInputOutput16 and 32-bit "
                                       "float/integer stage I/O are "
                                       "supported)");
            return fail(error, what + " '" + label +
                                   "' must have 32-bit float or integer "
                                   "components");
        }
        if (is16 && !allow16)
            return fail(error, what + " '" + label + "' " + reject16_msg);
        if (is16 && !storage16_.input_output_cap)
            return fail(error, what + " '" + label +
                                   "' uses 16-bit components but the module "
                                   "does not declare the SPIR-V "
                                   "StorageInputOutput16 capability");
        if (components) *components = comps;
        return true;
    }

    bool Frontend::stage_is_int(const Type* pt) const {
        if (!pt) return false;
        if (pt->kind == Type::Int) return true;
        if (pt->kind == Type::Vector) {
            const Type* e = type_of(pt->elem);
            return e && e->kind == Type::Int;
        }
        return false;
    }

    bool Frontend::is_32bit_int(const Type* pt) const {
        return pt && pt->kind == Type::Int && pt->width == 32;
    }

    // gl_SampleMask/gl_SampleMaskIn are declared as a one-element array of
    // 32-bit int in GLSL; accept a scalar as a bounded convenience.
    bool Frontend::is_sample_mask_type(const Type* pt) const {
        if (!pt) return false;
        if (pt->kind == Type::Array) {
            uint32_t n = 0;
            if (!constant_u32(pt->length_id, &n) || n != 1) return false;
            return is_32bit_int(type_of(pt->elem));
        }
        return is_32bit_int(pt);
    }

    bool Frontend::register_stage_input_varying(
        uint32_t location, const Type* pt, bool has_flat,
        bool has_noperspective, bool has_centroid, bool has_sample,
        const std::string& label, std::string* error) {
        if (!pt) return fail(error, "graphics input '" + label +
                                        "' has an unknown type");
        if (pt->kind == Type::Array || pt->kind == Type::Matrix) {
            if (type_contains_16bit(pt->elem))
                return fail(error,
                            "graphics input '" + label +
                                "' uses a 16-bit matrix or array, which is "
                                "not supported by the bounded "
                                "StorageInputOutput16 subset");
            if (pt->kind == Type::Array) {
                if (pt->count == 0 || pt->count > 16)
                    return fail(error, "graphics input array '" + label +
                                           "' has an unsupported length " +
                                           std::to_string(pt->count));
                const Type* elem = type_of(pt->elem);
                if (!elem)
                    return fail(error, "graphics input array '" + label +
                                           "' has an unknown element type");
                for (uint32_t e = 0; e < pt->count; ++e)
                    if (!register_stage_input_varying(
                            location + e, elem, has_flat, has_noperspective,
                            has_centroid, has_sample, label, error))
                        return false;
                return true;
            }
            const Type* col = type_of(pt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "graphics input matrix '" + label +
                                       "' has a non-vector column type");
            for (uint32_t c = 0; c < pt->count; ++c)
                if (!register_stage_input_varying(
                        location + c, col, has_flat, has_noperspective,
                        has_centroid, has_sample, label, error))
                    return false;
            return true;
        }
        if (pt->kind == Type::Struct)
            return fail(error, "graphics input interface block member '" +
                                   label +
                                   "' must be a scalar, vector or array of "
                                   "scalars/vectors");
        const bool frag_in = exec_model_ == ExecutionModelFragment;
        StageScalar in_scalar = StageScalar::Float32;
        uint32_t in_components = 1;
        if (!classify_stage_varying(
                pt, "graphics input", label, true,
                "uses 16-bit components, which are not supported by the "
                "bounded StorageInputOutput16 subset",
                &in_scalar, &in_components, error))
            return false;
        if (location >= 16)
            return fail(error, "graphics input location " +
                                   std::to_string(location) +
                                   " is outside the 0..15 subset");
        if (frag_in) {
            if (stage_is_int(pt) && !has_flat)
                return fail(error, "integer fragment input '" + label +
                                       "' must use a flat interpolation "
                                       "qualifier");
            if (has_flat) {
                flat_input_locations_.insert(location);
            } else {
                if (has_centroid && has_sample)
                    return fail(error, "fragment input '" + label +
                                           "' combines Centroid and Sample "
                                           "interpolation decorations");
                if (has_noperspective)
                    noperspective_input_locations_.insert(location);
                if (has_centroid) centroid_input_locations_.insert(location);
                if (has_sample) sample_input_locations_.insert(location);
            }
            StageVarying sv;
            sv.location = location;
            sv.components = in_components;
            sv.scalar = in_scalar;
            fragment_inputs_[location] = sv;
        } else {
            StageVarying sv;
            sv.location = location;
            sv.components = in_components;
            sv.scalar = in_scalar;
            vertex_inputs_[location] = sv;
        }
        input_locations_.insert(location);
        max_in_location_ = std::max(max_in_location_, location);
        return true;
    }

    bool Frontend::register_stage_output_varying(
        uint32_t location, const Type* pt, bool has_index, uint32_t index,
        const std::string& label, std::string* error, bool has_component,
        uint32_t component) {
        if (!pt) return fail(error, "graphics output '" + label +
                                        "' has an unknown type");
        if (pt->kind == Type::Array || pt->kind == Type::Matrix) {
            if (type_contains_16bit(pt->elem))
                return fail(error,
                            "graphics output '" + label +
                                "' uses a 16-bit matrix or array, which is "
                                "not supported by the bounded "
                                "StorageInputOutput16 subset");
            if (has_index)
                return fail(error,
                            "graphics output matrix/array '" + label +
                                "' must not carry an Index decoration");
            if (has_component)
                return fail(error,
                            "graphics output matrix/array '" + label +
                                "' must not carry a Component decoration");
            if (pt->kind == Type::Array) {
                if (pt->count == 0 || pt->count > 16)
                    return fail(error, "graphics output array '" + label +
                                           "' has an unsupported length " +
                                           std::to_string(pt->count));
                const Type* elem = type_of(pt->elem);
                if (!elem)
                    return fail(error, "graphics output array '" + label +
                                           "' has an unknown element type");
                for (uint32_t e = 0; e < pt->count; ++e)
                    if (!register_stage_output_varying(
                            location + e, elem, false, 0, label, error))
                        return false;
                return true;
            }
            const Type* col = type_of(pt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "graphics output matrix '" + label +
                                       "' has a non-vector column type");
            for (uint32_t c = 0; c < pt->count; ++c)
                if (!register_stage_output_varying(
                        location + c, col, false, 0, label, error))
                    return false;
            return true;
        }
        if (pt->kind == Type::Struct)
            return fail(error, "graphics output interface block member '" +
                                   label +
                                   "' must be a scalar, vector or array of "
                                   "scalars/vectors");
        const bool frag_out = exec_model_ == ExecutionModelFragment;
        const bool vert_out = exec_model_ == ExecutionModelVertex;
        StageScalar out_scalar = StageScalar::Float32;
        uint32_t out_components = 1;
        if (!classify_stage_varying(
                pt, "graphics output", label, true,
                "uses 16-bit components, which are not supported by the "
                "bounded StorageInputOutput16 subset",
                &out_scalar, &out_components, error))
            return false;
        if (frag_out && location > 3)
            return fail(error, "fragment outputs support only locations 0..3 "
                               "(maxFragmentOutputAttachments=4)");
        if (has_index) {
            if (!frag_out || index > 1)
                return fail(error,
                            "fragment output Index must be 0 or 1");
            if (index == 1 && location != 0)
                return fail(error,
                            "dual-source output Index=1 requires Location 0");
        }
        if (location >= 16)
            return fail(error, "graphics output location " +
                                   std::to_string(location) +
                                   " is outside the 0..15 subset");
        if (vert_out) {
            StageVarying sv;
            sv.location = location;
            sv.components = out_components;
            sv.scalar = out_scalar;
            vertex_outputs_[location] = sv;
            output_locations_.insert(location);
            max_out_location_ = std::max(max_out_location_, location);
            return true;
        }
        if (!frag_out) {
            // Only Vertex and Fragment graphics stages are accepted by the
            // front-end; reaching here would be an internal inconsistency.
            return fail(error, "unsupported graphics output stage on '" +
                                   label + "'");
        }
        const uint32_t out_index = has_index ? index : 0u;
        uint32_t out_component = 0;
        if (has_component) {
            out_component = component;
            if (out_component > 3)
                return fail(error,
                            "Component decoration value " +
                                std::to_string(out_component) +
                                " on fragment output '" + label +
                                "' must be 0..3");
            if (out_component + out_components > 4)
                return fail(error,
                            "fragment output '" + label +
                                "' Component " + std::to_string(out_component) +
                                " plus " + std::to_string(out_components) +
                                " component(s) exceeds the 4-component "
                                "Location width");
        }
        auto scalar_it = fragment_output_location_scalar_.find(location);
        if (scalar_it != fragment_output_location_scalar_.end() &&
            scalar_it->second != out_scalar) {
            return fail(error,
                        "fragment outputs at Location " +
                            std::to_string(location) +
                            " must have the same numeric type (component "
                            "type/signedness mismatch between '" + label +
                            "' and another output at that Location)");
        }
        fragment_output_location_scalar_[location] = out_scalar;
        const uint32_t comp_mask =
            ((1u << out_components) - 1u) << out_component;
        const uint64_t slot_key =
            (static_cast<uint64_t>(location) << 32) | out_index;
        uint32_t& used_mask = fragment_output_component_masks_[slot_key];
        if ((used_mask & comp_mask) != 0)
            return fail(error,
                        "fragment output '" + label + "' at Location " +
                            std::to_string(location) + " Index " +
                            std::to_string(out_index) + " overlaps another "
                            "fragment output's Component slots");
        used_mask |= comp_mask;
        if (out_index == 1) fragment_dual_source_output_ = true;
        StageVarying sv;
        sv.location = location;
        sv.component = out_component;
        sv.components = out_components;
        sv.index = out_index;
        sv.scalar = out_scalar;
        fragment_outputs_.push_back(sv);
        output_locations_.insert(location);
        max_out_location_ = std::max(max_out_location_, location);
        return true;
    }

    bool Frontend::register_clip_cull_output(bool is_clip, uint32_t id,
                                              bool is_member,
                                              uint32_t member_idx,
                                              const Type* pt,
                                              const std::string& label,
                                              std::string* error) {
        const char* bname = is_clip ? "ClipDistance" : "CullDistance";
        if (!pt || pt->kind != Type::Array || pt->count == 0 ||
            pt->count > 8) {
            return fail(error,
                        std::string("gl_") + bname + " output '" + label +
                            "' must be an array of 1..8 32-bit floats");
        }
        const Type* elem = type_of(pt->elem);
        if (!elem || elem->kind != Type::Float || elem->width != 32) {
            return fail(error,
                        std::string("gl_") + bname + " output '" + label +
                            "' must be an array of 1..8 32-bit floats");
        }
        bool& declared =
            is_clip ? clip_distance_declared_ : cull_distance_declared_;
        if (declared) {
            return fail(error,
                        std::string("multiple gl_") + bname +
                            " output declarations are not supported");
        }
        const uint32_t other_count =
            is_clip ? (cull_distance_declared_ ? cull_distance_count_ : 0u)
                    : (clip_distance_declared_ ? clip_distance_count_ : 0u);
        if (other_count + pt->count > 8) {
            return fail(error,
                        "combined gl_ClipDistance/gl_CullDistance array "
                        "sizes " + std::to_string(other_count) + " + " +
                            std::to_string(pt->count) +
                            " exceed maxCombinedClipAndCullDistances (8)");
        }
        declared = true;
        if (is_clip) {
            clip_distance_is_member_ = is_member;
            clip_distance_var_id_ = id;
            clip_distance_member_idx_ = is_member ? member_idx : 0u;
            clip_distance_count_ = pt->count;
        } else {
            cull_distance_is_member_ = is_member;
            cull_distance_var_id_ = id;
            cull_distance_member_idx_ = is_member ? member_idx : 0u;
            cull_distance_count_ = pt->count;
        }
        return true;
    }

    bool Frontend::builtin_output_written(bool is_member, uint32_t var_id,
                                          uint32_t member_idx) const {
        std::set<uint32_t> ptrs;
        if (!is_member) ptrs.insert(var_id);
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if ((ins.op == OpAccessChain ||
                         ins.op == OpInBoundsAccessChain) &&
                        ins.args.size() >= 4 && ins.args[2] == var_id) {
                        uint32_t member = 0;
                        if (is_member && constant_u32(ins.args[3], &member) &&
                            member == member_idx)
                            ptrs.insert(ins.args[1]);
                    }
                }
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const Function& f : functions_) {
                for (const Block& b : f.blocks) {
                    for (const Insn& ins : b.insns) {
                        if ((ins.op == OpAccessChain ||
                             ins.op == OpInBoundsAccessChain) &&
                            ins.args.size() >= 3 &&
                            ptrs.count(ins.args[2]) != 0) {
                            if (ptrs.insert(ins.args[1]).second)
                                changed = true;
                        }
                    }
                }
            }
        }
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if ((ins.op == OpStore || ins.op == OpCopyMemory) &&
                        ins.args.size() >= 2 && ptrs.count(ins.args[0]) != 0)
                        return true;
                }
            }
        }
        return false;
    }

    bool Frontend::prepare_input(uint32_t id, uint32_t type_id, const Type* pt,
                       const Decoration* dec,
                       const std::string& label, std::string* error) {
        if (dec && dec->has_component)
            return fail(error,
                        "Component decoration on graphics input '" + label +
                            "' is not supported by the bounded compiler "
                            "(only fragment outputs support Component)");
        if (dec && dec->has_builtin) {
            const uint32_t builtin = dec->builtin;
            // Builtins keep their 32-bit interface types; a 16-bit builtin
            // is outside the bounded StorageInputOutput16 location-varying
            // subset and is rejected loudly.
            const Type* bst = pt ? scalar_of(pt) : nullptr;
            if (bst && (bst->kind == Type::Float || bst->kind == Type::Int) &&
                bst->width == 16) {
                return fail(error, "16-bit builtin input '" + label +
                                       "' is not supported by the bounded "
                                       "StorageInputOutput16 subset");
            }
            if (builtin == BuiltInClipDistance ||
                builtin == BuiltInCullDistance) {
                const char* bname = builtin == BuiltInClipDistance
                                        ? "ClipDistance"
                                        : "CullDistance";
                if (exec_model_ == ExecutionModelFragment) {
                    return fail(error,
                                std::string(bname) +
                                    " fragment input reads are not supported "
                                    "by the bounded compiler (only "
                                    "vertex-stage output builtins are "
                                    "supported)");
                }
                return fail(error,
                            std::string(bname) +
                                " is a vertex-stage output builtin and "
                                "cannot be a shader input");
            }
            if (builtin == BuiltInGlobalInvocationId ||
                builtin == BuiltInLocalInvocationId ||
                builtin == BuiltInWorkgroupId ||
                builtin == BuiltInNumWorkGroups) {
                if (graphics_)
                    return fail(error, "compute builtin " +
                                           std::to_string(builtin) +
                                           " used in a graphics stage");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInLocalInvocationIndex) {
                if (graphics_)
                    return fail(error, "compute builtin " +
                                           std::to_string(builtin) +
                                           " used in a graphics stage");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    pt->is_signed)
                    return fail(error, "LocalInvocationIndex must be a "
                                       "32-bit unsigned scalar");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInVertexIndex ||
                builtin == BuiltInInstanceIndex) {
                const char* bname = builtin == BuiltInVertexIndex
                                        ? "VertexIndex"
                                        : "InstanceIndex";
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                std::string(bname) +
                                    " is a vertex-stage builtin (fragment, "
                                    "compute and pre-rasterization stages are "
                                    "unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                std::string(bname) +
                                    " must be a 32-bit scalar integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry a Location/Index "
                                    "decoration (a builtin cannot alias a "
                                    "location)");
                if (dec->has_flat || dec->has_noperspective ||
                    dec->has_centroid || dec->has_sample)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry an interpolation "
                                    "qualifier");
                bool& declared = builtin == BuiltInVertexIndex
                                     ? declared_vertex_index_
                                     : declared_instance_index_;
                if (declared)
                    return fail(error,
                                "multiple vertex " + std::string(bname) +
                                    " declarations are not supported");
                declared = true;
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInBaseVertex ||
                builtin == BuiltInBaseInstance ||
                builtin == BuiltInDrawIndex) {
                const char* bname =
                    builtin == BuiltInBaseVertex
                        ? "BaseVertex"
                        : (builtin == BuiltInBaseInstance ? "BaseInstance"
                                                          : "DrawIndex");
                if (!has_draw_parameters_cap_)
                    return fail(error,
                                std::string(bname) +
                                    " requires the SPIR-V DrawParameters "
                                    "capability "
                                    "(SPV_KHR_shader_draw_parameters)");
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                std::string(bname) +
                                    " is a vertex-stage builtin (fragment, "
                                    "compute and pre-rasterization stages are "
                                    "unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                std::string(bname) +
                                    " must be a 32-bit scalar integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry a Location/Index "
                                    "decoration (a builtin cannot alias a "
                                    "location)");
                if (dec->has_flat || dec->has_noperspective ||
                    dec->has_centroid || dec->has_sample)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry an interpolation "
                                    "qualifier");
                bool& declared =
                    builtin == BuiltInBaseVertex
                        ? declared_base_vertex_
                        : (builtin == BuiltInBaseInstance
                               ? declared_base_instance_
                               : declared_draw_index_);
                if (declared)
                    return fail(error,
                                "multiple vertex " + std::string(bname) +
                                    " declarations are not supported");
                declared = true;
                input_builtins_[id] = builtin;
                uses_shader_draw_parameters_ = true;
                return true;
            }
            if (builtin == BuiltInPrimitiveId) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "PrimitiveId is a fragment-stage builtin "
                                "(vertex, compute and pre-rasterization "
                                "stages are unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    !pt->is_signed)
                    return fail(error,
                                "PrimitiveId must be a signed 32-bit scalar "
                                "integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "PrimitiveId must not carry a Location/Index "
                                "decoration (a builtin cannot alias a "
                                "location)");
                if (dec->has_noperspective || dec->has_centroid ||
                    dec->has_sample)
                    return fail(error,
                                "PrimitiveId must not carry an unsupported "
                                "interpolation qualifier");
                if (uses_primitive_id_)
                    return fail(error,
                                "multiple fragment PrimitiveId declarations "
                                "are not supported");
                input_builtins_[id] = builtin;
                uses_primitive_id_ = true;
                return true;
            }
            if (builtin == BuiltInViewIndex) {
                // Core Vulkan 1.1 multiview (SPV_KHR_multiview promoted):
                // ViewIndex is a 32-bit scalar input in pre-rasterization and
                // fragment stages.  Geometry/tessellation stages are rejected
                // earlier as unsupported execution models.
                if (!env_.has_capability(CapMultiView))
                    return fail(error,
                                "ViewIndex requires the SPIR-V MultiView "
                                "capability (SPV_KHR_multiview)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "ViewIndex must be a scalar 32-bit integer");
                input_builtins_[id] = builtin;
                uses_view_index_ = true;
                return true;
            }
            if (builtin == BuiltInDeviceIndex) {
                // Core Vulkan 1.1 device-group builtin (SPV_KHR_device_group):
                // the Aurora device is always a single-device group, so the
                // device index is the constant 0.
                if (!env_.has_capability(CapDeviceGroup))
                    return fail(error,
                                "DeviceIndex requires the SPIR-V DeviceGroup "
                                "capability (SPV_KHR_device_group)");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    !pt->is_signed)
                    return fail(error,
                                "DeviceIndex must be a signed 32-bit scalar "
                                "integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "DeviceIndex must not carry a Location/Index "
                                "decoration");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInViewportIndex) {
                if (exec_model_ == ExecutionModelFragment)
                    return fail(error,
                                "fragment ViewportIndex input is not "
                                "supported by the bounded compiler");
                return fail(error,
                            "ViewportIndex is not a vertex shader input "
                            "(it is an output builtin)");
            }
            if (builtin == BuiltInLayer) {
                // Fragment input Layer is the selected layer of the primitive:
                // the vertex shader's Layer output, the current view index in
                // a multiview pass, or 0.  Vertex-stage Layer is an output
                // builtin handled in the output path below.
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "Layer input is only supported in fragment "
                                "shaders (vertex Layer is an output builtin)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "Layer must be a scalar 32-bit integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "Layer must not carry a Location/Index "
                                "decoration (a builtin cannot alias a "
                                "location)");
                if (uses_layer_input_)
                    return fail(error,
                                "multiple fragment Layer declarations are "
                                "not supported");
                input_builtins_[id] = builtin;
                uses_layer_input_ = true;
                return true;
            }
            if (builtin == BuiltInPointCoord) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "PointCoord is a fragment-stage builtin");
                if (!pt || pt->kind != Type::Vector || pt->count != 2)
                    return fail(error,
                                "PointCoord must be a two-component float "
                                "vector");
                const Type* et = type_of(pt->elem);
                if (!et || et->kind != Type::Float || et->width != 32)
                    return fail(error,
                                "PointCoord must be a vec2 of 32-bit float");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "PointCoord must not carry a Location/Index "
                                "decoration");
                input_builtins_[id] = builtin;
                has_point_coord_ = true;
                return true;
            }
            if (builtin == BuiltInFragCoord ||
                builtin == BuiltInFrontFacing) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragCoord/FrontFacing are fragment-stage "
                                "builtins");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInHelperInvocation) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "HelperInvocation is a fragment-stage "
                                "builtin");
                if (!pt || pt->kind != Type::Bool)
                    return fail(error,
                                "HelperInvocation must be a boolean scalar");
                input_builtins_[id] = builtin;
                uses_helper_state_ = true;
                return true;
            }
            if (builtin == BuiltInSampleId) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleId is a fragment-stage builtin");
                if (!is_32bit_int(pt))
                    return fail(error, "SampleId must be a 32-bit integer");
                input_builtins_[id] = builtin;
                uses_sample_id_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSamplePosition) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SamplePosition is a fragment-stage builtin");
                const Type* et = nullptr;
                if (pt->kind == Type::Vector && pt->count == 2)
                    et = type_of(pt->elem);
                else
                    return fail(error,
                                "SamplePosition must be a two-component "
                                "float vector");
                if (!et || et->kind != Type::Float || et->width != 32)
                    return fail(error,
                                "SamplePosition must be a vec2 of 32-bit "
                                "float");
                input_builtins_[id] = builtin;
                uses_sample_position_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSampleMask) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleMaskIn is a fragment-stage builtin");
                if (!is_sample_mask_type(pt))
                    return fail(error,
                                "SampleMaskIn must be a one-element int array "
                                "or 32-bit int");
                input_builtins_[id] = builtin;
                uses_sample_mask_in_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSubgroupSize ||
                builtin == BuiltInSubgroupMaxSize ||
                builtin == BuiltInNumSubgroups ||
                builtin == BuiltInSubgroupId ||
                builtin == BuiltInSubgroupLocalInvocationId) {
                if (graphics_)
                    return fail(error,
                                "subgroup builtin is only supported in "
                                "compute shaders");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    pt->is_signed)
                    return fail(error,
                                "subgroup builtins must be 32-bit unsigned "
                                "scalars");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInSubgroupEqMask ||
                builtin == BuiltInSubgroupGeMask ||
                builtin == BuiltInSubgroupGtMask ||
                builtin == BuiltInSubgroupLeMask ||
                builtin == BuiltInSubgroupLtMask) {
                if (graphics_)
                    return fail(error,
                                "subgroup builtin is only supported in "
                                "compute shaders");
                if (!pt || pt->kind != Type::Vector || pt->count != 4 ||
                    !is_32bit_int(type_of(pt->elem)) ||
                    type_of(pt->elem)->is_signed)
                    return fail(error,
                                "subgroup ballot-mask builtins must be a "
                                "uvec4");
                input_builtins_[id] = builtin;
                return true;
            }
            return fail(error, "unsupported input builtin " +
                                   std::to_string(builtin) + " on '" + label +
                                   "'");
        }
        if (!graphics_)
            return fail(error, "input variable '" + label +
                                   "' has no BuiltIn decoration");
        auto register_input = [&](uint32_t loc, const Type* t, bool flat,
                                  bool np, bool cent, bool samp) -> bool {
            if (!register_stage_input_varying(loc, t, flat, np, cent, samp,
                                              label, error))
                return false;
            return true;
        };
        if (pt->kind == Type::Struct) {
            auto sdit = decorations_.find(type_id);
            if (sdit == decorations_.end() || !sdit->second.block)
                return fail(error, "graphics input interface block '" + label +
                                       "' must carry the Block decoration");
            const Decoration& sd = sdit->second;
            if (!sd.member_builtins.empty())
                return fail(error, "graphics input interface block '" + label +
                                       "' must not contain BuiltIn members");
            const bool has_base = dec && dec->has_location;
            if (sd.member_locations.empty() && !has_base)
                return fail(error, "graphics input interface block '" + label +
                                       "' is missing member Location "
                                       "decorations");
            uint32_t cursor = has_base ? dec->location : 0;
            uint32_t min_loc = UINT32_MAX;
            for (size_t m = 0; m < pt->members.size(); ++m) {
                const uint32_t mi = static_cast<uint32_t>(m);
                auto mlit = sd.member_locations.find(mi);
                uint32_t loc = 0;
                if (mlit != sd.member_locations.end())
                    loc = mlit->second;
                else if (has_base)
                    loc = cursor;
                else
                    return fail(error,
                                "graphics input interface block member " +
                                    std::to_string(mi) + " of '" + label +
                                    "' is missing a Location decoration");
                const Type* mt = type_of(pt->members[m]);
                if (!mt)
                    return fail(error,
                                "graphics input interface block member " +
                                    std::to_string(mi) + " has an unknown "
                                    "type");
                const std::string mlabel =
                    label + "." + std::to_string(mi);
                if (!register_input(loc, mt,
                                    sd.member_flat.count(mi) != 0,
                                    sd.member_noperspective.count(mi) != 0,
                                    sd.member_centroid.count(mi) != 0,
                                    sd.member_sample.count(mi) != 0))
                    return false;
                min_loc = std::min(min_loc, loc);
                if (has_base && mlit == sd.member_locations.end()) {
                    const uint32_t span = location_span(pt->members[m]);
                    if (span == 0)
                        return fail(error,
                                    "graphics input interface block member " +
                                        std::to_string(mi) + " of '" + label +
                                        "' has an unsupported Location span");
                    cursor = loc + span;
                }
            }
            if (min_loc == UINT32_MAX)
                return fail(error, "empty graphics input interface block '" +
                                       label + "'");
            stage_var_base_loc_[id] = min_loc;
            return true;
        }
        if (pt->kind == Type::Array) {
            if (!dec || !dec->has_location)
                return fail(error, "graphics input '" + label +
                                       "' is missing a Location decoration");
            stage_var_base_loc_[id] = dec->location;
            return register_input(dec->location, pt, dec->has_flat,
                                  dec->has_noperspective, dec->has_centroid,
                                  dec->has_sample);
        }
        if (!dec || !dec->has_location)
            return fail(error, "graphics input '" + label +
                                   "' is missing a Location decoration");
        stage_var_base_loc_[id] = dec->location;
        return register_input(dec->location, pt, dec->has_flat,
                              dec->has_noperspective, dec->has_centroid,
                              dec->has_sample);
    }

    bool Frontend::prepare_output(uint32_t id, const Variable& v, uint32_t vt_pointee,
                        const Type* pt, const Decoration* dec,
                        const std::string& label, std::string* error) {
        (void)v;
        if (dec && dec->has_builtin) {
            if (dec->has_component)
                return fail(error,
                            "built-in output '" + label +
                                "' must not carry a Component decoration");
            if (dec->builtin == BuiltInVertexIndex ||
                dec->builtin == BuiltInInstanceIndex ||
                dec->builtin == BuiltInBaseVertex ||
                dec->builtin == BuiltInBaseInstance ||
                dec->builtin == BuiltInDrawIndex) {
                const char* bname =
                    dec->builtin == BuiltInVertexIndex
                        ? "VertexIndex"
                        : (dec->builtin == BuiltInInstanceIndex
                               ? "InstanceIndex"
                               : (dec->builtin == BuiltInBaseVertex
                                      ? "BaseVertex"
                                      : (dec->builtin == BuiltInBaseInstance
                                             ? "BaseInstance"
                                             : "DrawIndex")));
                return fail(error,
                            std::string(bname) +
                                " is a vertex-stage input builtin and "
                                "cannot be an output");
            }
            if (dec->builtin == BuiltInFragDepth) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragDepth is a fragment-stage builtin");
                if (!pt || pt->kind != Type::Float || pt->width != 32)
                    return fail(error,
                                "gl_FragDepth must be a 32-bit float scalar");
                if (has_frag_depth_)
                    return fail(error, "multiple gl_FragDepth outputs");
                has_frag_depth_ = true;
                return true;
            }
            if (dec->builtin == BuiltInFragStencilRefEXT) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragStencilRefEXT is a fragment-stage "
                                "builtin");
                if (!env_.has_capability(CapStencilExportEXT))
                    return fail(error,
                                "FragStencilRefEXT requires the SPIR-V "
                                "StencilExportEXT capability");
                if (!pt || pt->kind != Type::Int)
                    return fail(error,
                                "FragStencilRefEXT must be a scalar integer "
                                "value (VUID-FragStencilRefEXT-FragStencilRef"
                                "EXT-04225)");
                if (pt->width != 16 && pt->width != 32 && pt->width != 64)
                    return fail(error,
                                "FragStencilRefEXT integer width " +
                                    std::to_string(pt->width) +
                                    " is not supported (8-bit stage interface "
                                    "elements are forbidden by "
                                    "VUID-RuntimeSpirv-None-10980; supported "
                                    "widths are 16, 32 and 64)");
                if (stencil_ref_declared_)
                    return fail(error,
                                "multiple FragStencilRefEXT outputs");
                stencil_ref_declared_ = true;
                stencil_ref_var_id_ = id;
                uses_shader_stencil_export_ = true;
                return true;
            }
            if (dec->builtin == BuiltInLayer) {
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "Layer output is only supported in vertex "
                                "shaders (geometry/tessellation and fragment "
                                "outputs are unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "gl_Layer must be a 32-bit integer scalar");
                if (layer_declared_)
                    return fail(error, "multiple gl_Layer outputs");
                layer_declared_ = true;
                layer_var_id_ = id;
                return true;
            }
            if (dec->builtin == BuiltInSampleMask) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleMask is a fragment-stage builtin");
                if (!is_sample_mask_type(pt))
                    return fail(error,
                                "SampleMask must be a one-element int array "
                                "or 32-bit int");
                has_sample_mask_ = true;
                return true;
            }
            if (dec->builtin == BuiltInClipDistance ||
                dec->builtin == BuiltInCullDistance) {
                const bool is_clip = dec->builtin == BuiltInClipDistance;
                const char* bname = is_clip ? "ClipDistance" : "CullDistance";
                if (exec_model_ != ExecutionModelVertex) {
                    return fail(error,
                                std::string(bname) +
                                    " output is only supported in vertex "
                                    "shaders (fragment/geometry/tessellation "
                                    "stages are unsupported)");
                }
                if (dec->has_location || dec->has_index) {
                    return fail(error,
                                std::string(bname) +
                                    " output must not carry a Location or "
                                    "Index decoration");
                }
                if (dec->has_flat || dec->has_noperspective ||
                    dec->has_centroid || dec->has_sample) {
                    return fail(error,
                                std::string(bname) +
                                    " output must not carry an interpolation "
                                    "qualifier");
                }
                return register_clip_cull_output(is_clip, id, false, 0, pt,
                                                 label, error);
            }
            if (dec->builtin == BuiltInPointSize) {
                if (!pt || pt->kind != Type::Float || pt->width != 32)
                    return fail(error,
                                "gl_PointSize must be a 32-bit float scalar");
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "PointSize is a vertex-stage builtin");
                point_size_declared_ = true;
                point_size_var_id_ = id;
                point_size_member_idx_ = 0xFFFFFFFFu;
                return true;
            }
            if (dec->builtin == BuiltInViewportIndex) {
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "ViewportIndex output is only supported in "
                                "vertex shaders (geometry/tessellation and "
                                "fragment outputs are unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "gl_ViewportIndex must be a 32-bit integer "
                                "scalar");
                if (viewport_index_declared_)
                    return fail(error,
                                "multiple gl_ViewportIndex outputs");
                viewport_index_declared_ = true;
                viewport_index_var_id_ = id;
                return true;
            }
            return fail(error, "unsupported output builtin " +
                                   std::to_string(dec->builtin) +
                                   " on '" + label + "'");
        }
        const bool frag_out = exec_model_ == ExecutionModelFragment;
        if (dec && dec->has_component && !frag_out)
            return fail(error,
                        "Component decoration on graphics output '" + label +
                            "' is only supported on fragment outputs");
        if (pt->kind == Type::Struct) {
            auto sdit = decorations_.find(vt_pointee);
            const bool has_position =
                sdit != decorations_.end() &&
                sdit->second.member_builtins.count(0) != 0 &&
                sdit->second.member_builtins.at(0) == BuiltInPosition;
            if (!has_position) {
                // Location-decorated interface block (ARB_enhanced_layouts /
                // Vulkan multiple interpolation blocks).
                if (sdit == decorations_.end() || !sdit->second.block)
                    return fail(error, "graphics output interface block '" +
                                           label +
                                           "' must carry the Block "
                                           "decoration");
                const Decoration& sd = sdit->second;
                if (!sd.member_builtins.empty())
                    return fail(error,
                                "graphics output interface block '" + label +
                                    "' must not contain BuiltIn members");
                const bool has_base = dec && dec->has_location;
                if (sd.member_locations.empty() && !has_base)
                    return fail(error,
                                "graphics output interface block '" + label +
                                    "' is missing member Location "
                                    "decorations");
                uint32_t cursor = has_base ? dec->location : 0;
                uint32_t min_loc = UINT32_MAX;
                for (size_t m = 0; m < pt->members.size(); ++m) {
                    const uint32_t mi = static_cast<uint32_t>(m);
                    auto mlit = sd.member_locations.find(mi);
                    uint32_t loc = 0;
                    if (mlit != sd.member_locations.end())
                        loc = mlit->second;
                    else if (has_base)
                        loc = cursor;
                    else
                        return fail(error,
                                    "graphics output interface block member " +
                                        std::to_string(mi) + " of '" + label +
                                        "' is missing a Location decoration");
                    const Type* mt = type_of(pt->members[m]);
                    if (!mt)
                        return fail(error,
                                    "graphics output interface block member " +
                                        std::to_string(mi) +
                                        " has an unknown type");
                    auto iit = sd.member_indices.find(mi);
                    if (!register_stage_output_varying(
                            loc, mt, iit != sd.member_indices.end(),
                            iit != sd.member_indices.end() ? iit->second : 0,
                            label, error))
                        return false;
                    min_loc = std::min(min_loc, loc);
                    if (has_base && mlit == sd.member_locations.end()) {
                        const uint32_t span = location_span(pt->members[m]);
                        if (span == 0)
                            return fail(error,
                                        "graphics output interface block "
                                        "member " +
                                            std::to_string(mi) + " of '" +
                                            label +
                                            "' has an unsupported Location "
                                            "span");
                        cursor = loc + span;
                    }
                }
                if (min_loc == UINT32_MAX)
                    return fail(error,
                                "empty graphics output interface block '" +
                                    label + "'");
                stage_var_base_loc_[id] = min_loc;
                return true;
            }
            if (exec_model_ != ExecutionModelVertex)
                return fail(error, "fragment outputs must be "
                                   "location-decorated vectors, not structs");
            for (size_t m = 0; m < pt->members.size(); ++m) {
                if (type_contains_16bit(pt->members[m]))
                    return fail(error,
                                "16-bit vertex output block member types on '" +
                                    label + "' are not supported by the "
                                    "bounded StorageInputOutput16 subset");
            }
            const Type* pos_t =
                pt->members.empty() ? nullptr : type_of(pt->members[0]);
            if (!pos_t || pos_t->kind != Type::Vector || pos_t->count != 4) {
                return fail(error,
                            "gl_Position must be a vec4 of 32-bit floats");
            }
            const Type* pos_e = type_of(pos_t->elem);
            if (!pos_e || pos_e->kind != Type::Float ||
                pos_e->width != 32) {
                return fail(error,
                            "gl_Position must be a vec4 of 32-bit floats");
            }
            if (has_position_)
                return fail(error, "multiple gl_Position outputs");
            has_position_ = true;
            // gl_PerVertex commonly also carries gl_PointSize (member 1,
            // offset 16).  It occupies the dedicated slot at byte 16 and
            // vertex varyings follow at byte 32 only when the shader actually
            // writes PointSize; merely declaring the standard gl_PerVertex
            // block must keep the legacy output layout/stride.
            if (sdit != decorations_.end()) {
                for (const auto& mb : sdit->second.member_builtins) {
                    if (mb.second == BuiltInPosition) {
                        continue;
                    } else if (mb.second == BuiltInPointSize) {
                        point_size_declared_ = true;
                        point_size_var_id_ = id;
                        point_size_member_idx_ = mb.first;
                    } else if (mb.second == BuiltInViewportIndex) {
                        return fail(error,
                                    "ViewportIndex must be a standalone "
                                    "Output variable, not an output-struct "
                                    "member");
                    } else if (mb.second == BuiltInLayer) {
                        return fail(error,
                                    "Layer must be a standalone Output "
                                    "variable, not an output-struct member");
                    } else if (mb.second == BuiltInClipDistance ||
                               mb.second == BuiltInCullDistance) {
                        if (mb.first >= pt->members.size())
                            return fail(error,
                                        "output struct builtin member index "
                                        "is out of range");
                        if (!register_clip_cull_output(
                                mb.second == BuiltInClipDistance, id, true,
                                mb.first, type_of(pt->members[mb.first]),
                                label, error))
                            return false;
                    } else {
                        return fail(error,
                                    "unsupported vertex output builtin " +
                                        std::to_string(mb.second) +
                                        " in gl_PerVertex block '" + label +
                                        "'");
                    }
                }
            }
            return true;
        }
        if (pt->kind != Type::Array &&
            (!dec || !dec->has_location))
            return fail(error, "graphics output '" + label +
                                   "' is missing a Location decoration");
        if (!dec || !dec->has_location)
            return fail(error, "graphics output '" + label +
                                   "' is missing a Location decoration");
        stage_var_base_loc_[id] = dec->location;
        return register_stage_output_varying(
            dec->location, pt, dec->has_index, dec->index, label, error,
            dec->has_component, dec->component);
    }

    bool Frontend::finalize_graphics(std::string* error) {
        if (exec_model_ == ExecutionModelVertex) {
            if (!has_position_)
                return fail(error, "vertex shader must write gl_Position");
            graphics_in_stride_ =
                input_locations_.empty() ? 0 : 16 * (max_in_location_ + 1);
            const uint32_t builtin_slots =
                (vertex_point_size_output_ ? 1u : 0u) +
                (vertex_viewport_index_output_ ? 1u : 0u) +
                (vertex_layer_output_ ? 1u : 0u);
            viewport_index_offset_ =
                vertex_viewport_index_output_
                    ? (vertex_point_size_output_ ? 32u : 16u)
                    : 0u;
            layer_offset_ =
                vertex_layer_output_
                    ? (16u + (vertex_point_size_output_ ? 16u : 0u) +
                       (vertex_viewport_index_output_ ? 16u : 0u))
                    : 0u;
            const uint32_t varying_base = 16u + 16u * builtin_slots;
            const uint32_t varying_end =
                varying_base +
                16 * (output_locations_.empty() ? 0 : max_out_location_ + 1);
            clip_distance_offset_ = 0;
            cull_distance_offset_ = 0;
            uint32_t stride_end = varying_end;
            if (has_clip_distance_) {
                clip_distance_offset_ = stride_end;
                stride_end += 32u;
            }
            if (has_cull_distance_) {
                cull_distance_offset_ = stride_end;
                stride_end += 32u;
            }
            graphics_out_stride_ = stride_end;
        } else {
            // G6.2e: the RTL/graphics pipeline interpolates at most four
            // non-flat (smooth/noperspective) fragment input locations; flat
            // locations use the provoking-vertex path. Reject 5+ non-flat
            // locations loudly at pipeline creation instead of silently
            // dropping one.
            const size_t nonflat =
                input_locations_.size() - flat_input_locations_.size();
            if (nonflat > 4) {
                return fail(error,
                            "fragment shader has " +
                                std::to_string(nonflat) +
                                " non-flat varying locations; at most four "
                                "are supported");
            }
            const uint32_t locs =
                input_locations_.empty() ? 0 : max_in_location_ + 1;
            deriv_base_ = 32 + 16 * locs;
            const uint32_t after_inputs =
                deriv_base_ + (has_derivatives_ ? 32 * locs : 0);
            uint32_t builtin_cursor = after_inputs;
            if (has_sample_builtins_) {
                sample_builtins_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                sample_builtins_offset_ = 0;
            }
            if (uses_primitive_id_) {
                primitive_id_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                primitive_id_offset_ = 0;
            }
            if (has_point_coord_) {
                point_coord_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                point_coord_offset_ = 0;
            }
            if (uses_layer_input_) {
                layer_input_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                layer_input_offset_ = 0;
            }
            graphics_in_stride_ = builtin_cursor;
            // Colour outputs occupy 16*location; a shader with outputs at
            // locations 0..N-1 uses 16*N bytes.  The discard status word is
            // placed after the last colour slot so it can never alias a
            // secondary render target (legacy single-output shaders keep their
            // byte-16 status word).  A shader-written sample mask gets its own
            // 16-byte slot after that.
            if (stencil_ref_declared_) {
                const bool initialized =
                    variables_.count(stencil_ref_var_id_) != 0 &&
                    variables_.at(stencil_ref_var_id_).initializer != 0;
                const bool written =
                    builtin_output_written(false, stencil_ref_var_id_, 0);
                if (written || initialized) {
                    if (!stencil_ref_replacing_)
                        return fail(error,
                                    "writing or initializing FragStencilRefEXT "
                                    "requires the StencilRefReplacingEXT "
                                    "execution mode");
                    if (!initialized && entry_fn_) {
                        std::map<uint32_t, const Block*> block_by_id;
                        std::map<uint32_t, bool> block_writes;
                        std::map<uint32_t, std::vector<uint32_t>> succ;
                        std::set<uint32_t> reachable;
                        for (const Block& b : entry_fn_->blocks)
                            block_by_id[b.id] = &b;
                        const Block* entry_block =
                            entry_fn_->blocks.empty() ? nullptr
                                                      : &entry_fn_->blocks[0];
                        if (entry_block &&
                            block_by_id.count(entry_block->id) != 0) {
                            std::vector<uint32_t> work{entry_block->id};
                            while (!work.empty()) {
                                const uint32_t bid = work.back();
                                work.pop_back();
                                if (!reachable.insert(bid).second) continue;
                                auto bit = block_by_id.find(bid);
                                if (bit == block_by_id.end()) continue;
                                const Block& b = *bit->second;
                                bool writes = false;
                                std::vector<uint32_t> s;
                                for (const Insn& ins : b.insns) {
                                    if ((ins.op == OpStore ||
                                         ins.op == OpCopyMemory) &&
                                        ins.args.size() >= 2 &&
                                        ins.args[0] == stencil_ref_var_id_)
                                        writes = true;
                                    if (ins.op == OpFunctionCall ||
                                        ins.op ==
                                            OpDemoteToHelperInvocation)
                                        writes = true;
                                    if (ins.op == OpBranch &&
                                        ins.args.size() >= 1) {
                                        s.push_back(ins.args[0]);
                                    } else if (ins.op == OpBranchConditional &&
                                               ins.args.size() >= 3) {
                                        s.push_back(ins.args[1]);
                                        s.push_back(ins.args[2]);
                                    } else if (ins.op == OpSwitch &&
                                               ins.args.size() >= 2) {
                                        s.push_back(ins.args[1]);
                                        for (size_t k = 3;
                                             k < ins.args.size(); k += 2)
                                            s.push_back(ins.args[k]);
                                    }
                                }
                                block_writes[bid] = writes;
                                succ[bid] = s;
                                for (uint32_t sid : s) work.push_back(sid);
                            }
                            std::map<uint32_t, bool> in;
                            for (uint32_t bid : reachable)
                                in[bid] = true;
                            in[entry_block->id] = false;
                            bool changed = true;
                            while (changed) {
                                changed = false;
                                for (uint32_t bid : reachable) {
                                    const bool outst = in[bid] ||
                                        block_writes[bid];
                                    for (uint32_t sid : succ[bid]) {
                                        if (!reachable.count(sid)) continue;
                                        const bool nv = in[sid] && outst;
                                        if (nv != in[sid]) {
                                            in[sid] = nv;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                            for (uint32_t bid : reachable) {
                                const Block& b = *block_by_id.at(bid);
                                const bool outst = in[bid] ||
                                    block_writes[bid];
                                bool returns = false;
                                for (const Insn& ins : b.insns) {
                                    if (ins.op == OpReturn ||
                                        ins.op == OpReturnValue)
                                        returns = true;
                                }
                                if (returns && !outst)
                                    return fail(
                                        error,
                                        "FragStencilRefEXT must be written, "
                                        "initialized, or discarded on every "
                                        "non-helper execution path "
                                        "(VUID-VkPipelineShaderStageCreateInfo-"
                                        "stage-06686)");
                            }
                        }
                    }
                    has_stencil_ref_ = true;
                    uses_shader_stencil_export_ = true;
                }
            }
            const uint32_t out_count = output_locations_.empty()
                                           ? 1u
                                           : max_out_location_ + 1u;
            graphics_out_stride_ = 16u * out_count;
            dual_source_offset_ = graphics_out_stride_;
            if (fragment_dual_source_output_) graphics_out_stride_ += 16u;
            discard_offset_ = graphics_out_stride_;
            if (has_discard_) graphics_out_stride_ += 16u;
            sample_mask_offset_ = graphics_out_stride_;
            if (has_sample_mask_) graphics_out_stride_ += 16u;
            frag_depth_offset_ = graphics_out_stride_;
            if (has_frag_depth_) graphics_out_stride_ += 16u;
            stencil_ref_offset_ = graphics_out_stride_;
            if (has_stencil_ref_) graphics_out_stride_ += 16u;
        }
        local_size_[0] = opts_.graphics_block;
        local_size_[1] = 1;
        local_size_[2] = 1;
        return true;
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
