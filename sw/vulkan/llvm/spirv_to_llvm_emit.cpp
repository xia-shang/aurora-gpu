// LLVM IR emission setup and operand/pointer materialisation helpers.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::is_empty_aggregate_type(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (!is_empty_aggregate_type(m)) return false;
            return true;
        }
        if (t->kind == Type::Array) {
            return t->count > 0 && is_empty_aggregate_type(t->elem);
        }
        return false;
    }

    uint32_t Frontend::value_scalars(const Type* t) const {
        if (!t) return 0;
        if (t->kind == Type::Vector) return t->count;
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            return col && col->kind == Type::Vector
                       ? t->count * col->count
                       : 0;
        }
        if (t->kind == Type::Array) {
            if (t->count == 0) return 0;
            const uint32_t en = value_scalars(type_of(t->elem));
            if (en == 0 && !is_empty_aggregate_type(t->elem)) return 0;
            return t->count * en;
        }
        if (t->kind == Type::Struct) {
            uint32_t total = 0;
            for (uint32_t m : t->members) {
                const uint32_t n = value_scalars(type_of(m));
                if (n == 0 && !is_empty_aggregate_type(m)) return 0;
                if (total > 4096 - n) return 0;
                total += n;
            }
            return total;
        }
        return t->kind == Type::Void ? 0 : 1;
    }

    bool Frontend::replicated_composite_constituents(
        uint32_t result_type_id, uint32_t value_type_id,
        uint32_t* constituents, const char* what, std::string* error) const {
        const Type* rt = type_of(result_type_id);
        if (!rt)
            return fail(error,
                        std::string(what) + " Result Type is unknown");
        const Type* vt = type_of(value_type_id);
        if (!vt)
            return fail(error,
                        std::string(what) + " Value type is unknown");
        uint32_t n = 0;
        switch (rt->kind) {
            case Type::Vector:
            case Type::Matrix:
                if (rt->elem != value_type_id)
                    return fail(error,
                                std::string(what) +
                                    " Value type must equal the result's "
                                    "element type");
                n = rt->count;
                break;
            case Type::Array: {
                if (rt->elem != value_type_id)
                    return fail(error,
                                std::string(what) +
                                    " Value type must equal the result's "
                                    "element type");
                n = rt->count;
                if (n == 0) {
                    // Before prepare() resolves array types, read the
                    // (possibly specialization-default) length constant.
                    auto lit = constants_.find(rt->length_id);
                    if (lit != constants_.end() &&
                        !lit->second.words.empty())
                        n = lit->second.words[0];
                }
                break;
            }
            case Type::Struct:
                if (rt->members.empty())
                    return fail(error,
                                std::string(what) +
                                    " requires a non-empty struct; an empty "
                                    "struct has no constituent type");
                for (uint32_t member : rt->members)
                    if (member != value_type_id)
                        return fail(error,
                                    std::string(what) +
                                        " requires a homogeneous composite: "
                                        "Value type must equal every struct "
                                        "member type");
                n = static_cast<uint32_t>(rt->members.size());
                break;
            case Type::Coop:
                return fail(error,
                            std::string(what) +
                                " does not support cooperative matrix result "
                                "types");
            default:
                return fail(error,
                            std::string(what) +
                                " Result Type must be a homogeneous composite "
                                "type (Vector, Matrix, Array or Struct)");
        }
        if (n == 0)
            return fail(error,
                        std::string(what) +
                            " result type has no constituents (empty struct "
                            "or zero/unknown array length)");
        const uint32_t per = value_scalars(vt);
        if (per == 0 || n > 4096 || per > 4096 || n > 4096 / per)
            return fail(error,
                        std::string(what) +
                            " expansion exceeds 4096 scalar components or has "
                            "an empty constituent type");
        if (constituents) *constituents = n;
        return true;
    }

    const Type* Frontend::scalar_of(const Type* t) const {
        if (!t) return nullptr;
        if (t->kind == Type::Vector) return type_of(t->elem);
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            return col && col->kind == Type::Vector ? type_of(col->elem)
                                                    : nullptr;
        }
        if (t->kind == Type::Array) return scalar_of(type_of(t->elem));
        if (t->kind == Type::Struct) {
            const Type* common = nullptr;
            for (uint32_t member : t->members) {
                const Type* mt = type_of(member);
                const Type* st = scalar_of(mt);
                if (!st) return nullptr;
                if (!common) common = st;
                else if (!types_logically_match(common, st)) return nullptr;
            }
            return common;
        }
        return t;
    }

    bool Frontend::leaf_scalar_types(uint32_t type_id,
                                     std::vector<uint32_t>* out,
                                     std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t)
            return fail(error, "aggregate type " + std::to_string(type_id) +
                                   " is unknown");
        switch (t->kind) {
            case Type::Bool:
            case Type::Int:
            case Type::Float:
                out->push_back(type_id);
                return true;
            case Type::Vector: {
                const uint32_t n = t->count;
                for (uint32_t k = 0; k < n; ++k) out->push_back(t->elem);
                return true;
            }
            case Type::Matrix: {
                const Type* col = type_of(t->elem);
                if (!col || col->kind != Type::Vector)
                    return fail(error, "matrix type has a malformed column");
                for (uint32_t c = 0; c < t->count; ++c)
                    for (uint32_t r = 0; r < col->count; ++r)
                        out->push_back(col->elem);
                return true;
            }
            case Type::Array: {
                if (t->count == 0)
                    return fail(error, "array type has unknown length");
                std::vector<uint32_t> elem;
                if (!leaf_scalar_types(t->elem, &elem, error)) return false;
                for (uint32_t i = 0; i < t->count; ++i)
                    out->insert(out->end(), elem.begin(), elem.end());
                return true;
            }
            case Type::Struct: {
                for (uint32_t member : t->members)
                    if (!leaf_scalar_types(member, out, error)) return false;
                return true;
            }
            case Type::Void:
                return true;
            default:
                return fail(error,
                            "type is not a composite of scalar leaves");
        }
    }

    bool Frontend::flatten_emitted_scalars(const Emitted& v,
                                           std::vector<Emitted>* out,
                                           std::string* error) const {
        if (v.is_vector() || v.is_matrix() || v.is_array() ||
            v.is_struct()) {
            for (const Emitted& c : v.comps)
                if (!flatten_emitted_scalars(c, out, error)) return false;
            return true;
        }
        if (v.tuple)
            return fail(error,
                        "extended-arithmetic tuple cannot be nested in a "
                        "composite");
        if (!v.coop && !v.sampled_image && !v.image_only && !v.storage_image &&
            !v.texel_buffer && v.ty != "ptr") {
            out->push_back(v);
            return true;
        }
        return fail(error, "composite operand is not a scalar aggregate");
    }

    bool Frontend::build_aggregate_view(uint32_t type_id,
                                        const std::vector<Emitted>& flat,
                                        size_t offset, bool uniform,
                                        Emitted* out,
                                        std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t)
            return fail(error, "aggregate view type is unknown");
        const uint32_t n = value_scalars(t);
        if (offset > flat.size() || n > flat.size() - offset)
            return fail(error, "aggregate component slice is out of bounds");
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (n != 1)
                return fail(error, "scalar aggregate view has bad size");
            *out = flat[offset];
            return true;
        }
        Emitted e;
        e.uniform = uniform;
        if (t->kind == Type::Vector) {
            const Type* et = type_of(t->elem);
            if (!et) return fail(error, "vector element type is unknown");
            e.ty = promoted_ty(*et);
        } else if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix type has a bad column type");
            const Type* st = type_of(col->elem);
            if (!st) return fail(error, "matrix scalar type is unknown");
            e.matrix = true;
            e.rows = col->count;
            e.ty = promoted_ty(*st);
        } else if (t->kind == Type::Array) {
            const Type* st = scalar_of(t);
            if (st) e.ty = promoted_ty(*st);
            e.array_value = true;
            e.array_count = t->count;
            e.aggregate_type = type_id;
        } else if (t->kind == Type::Struct) {
            e.struct_value = true;
            e.aggregate_type = type_id;
            if (n != 0) e.ty = flat[offset].ty;
        } else {
            return fail(error, "aggregate view type is not composite");
        }
        for (uint32_t k = 0; k < n; ++k) {
            const Emitted& c = flat[offset + k];
            e.comps.push_back(c);
            e.uniform = e.uniform && c.uniform;
        }
        *out = e;
        return true;
    }

    bool Frontend::materialize_zero_value(uint32_t type_id, Emitted* out,
                                          std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "zero value has an unknown type");
        if (t->kind == Type::Pointer ||
            t->kind == Type::Image || t->kind == Type::Sampler ||
            t->kind == Type::SampledImage || t->kind == Type::Coop)
            return fail(error, "OpUndef/null of this type is not supported");
        std::vector<uint32_t> leaves;
        if (!leaf_scalar_types(type_id, &leaves, error)) return false;
        std::vector<Emitted> flat;
        flat.reserve(leaves.size());
        for (uint32_t leaf : leaves) {
            const Type* st = type_of(leaf);
            if (!st) return fail(error, "zero value leaf type is unknown");
            const std::string sty = promoted_ty(*st);
            if (sty.empty())
                return fail(error, "zero value leaf type is unsupported");
            Emitted ce;
            ce.ty = sty;
            ce.text = zero_literal(sty);
            ce.uniform = true;
            if (sty == "float") {
                ce.gx = Emitted::kZeroGrad;
                ce.gy = Emitted::kZeroGrad;
            }
            flat.push_back(ce);
        }
        return build_aggregate_view(type_id, flat, 0, true, out, error);
    }

    // LLVM type used for a by-value helper-function parameter or return.
    // Scalars keep their promoted type; vectors and matrices become a literal
    // struct of scalars.  AlwaysInliner + instcombine remove the packaging.
    bool Frontend::signature_type(const Type* t, std::string* out, std::string* error) {
        out->clear();
        if (!t) return fail(error, "signature has an unknown type");
        if (t->kind == Type::Void) {
            *out = "void";
            return true;
        }
        if (t->kind == Type::Pointer) {
            *out = "ptr";
            return true;
        }
        std::vector<std::string> tys;
        std::function<bool(const Type*)> collect =
            [&](const Type* ct) -> bool {
            if (!ct) return false;
            if (ct->kind == Type::Vector) {
                const Type* et = type_of(ct->elem);
                if (!et) return false;
                const std::string sty = promoted_ty(*et);
                if (sty.empty()) return false;
                for (uint32_t k = 0; k < ct->count; ++k)
                    tys.push_back(sty);
                return true;
            }
            if (ct->kind == Type::Matrix) {
                const Type* col = type_of(ct->elem);
                if (!col || col->kind != Type::Vector) return false;
                const Type* et = type_of(col->elem);
                if (!et) return false;
                const std::string sty = promoted_ty(*et);
                if (sty.empty()) return false;
                for (uint32_t c = 0; c < ct->count; ++c)
                    for (uint32_t r = 0; r < col->count; ++r)
                        tys.push_back(sty);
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
            const std::string sty = promoted_ty(*ct);
            if (sty.empty()) return false;
            tys.push_back(sty);
            return true;
        };
        if (!collect(t))
            return fail(error, "signature scalar type is not supported");
        if (tys.empty())
            return fail(error, "signature type has zero scalar elements");
        if (tys.size() == 1) {
            *out = tys.front();
            return true;
        }
        *out = "{ ";
        for (size_t i = 0; i < tys.size(); ++i) {
            if (i) *out += ", ";
            *out += tys[i];
        }
        *out += " }";
        return true;
    }

    bool Frontend::emit_function(const Function& f, bool entry, std::string* error) {
        values_.clear();
        ptrs_.clear();
        alloca_names_.clear();
        aggregate_slots_.clear();
        call_arg_slots_.clear();
        call_ret_slots_.clear();
        coop_var_tiles_.clear();
        forward_ids_.clear();
        switch_blocks_.clear();
        block_serial_ = 0;
        uniform_fetch_counter_ = 0;
        desc_base_cache_.clear();
        desc_range_cache_.clear();
        emit_fn_ = &f;

        const Type* ret = type_of(f.return_type);
        const bool ret_aggregate =
            ret && (ret->kind == Type::Vector || ret->kind == Type::Matrix ||
                    ret->kind == Type::Array || ret->kind == Type::Struct);
        std::string ret_ty;
        if (ret_aggregate) {
            // Aggregate returns use a hidden caller-provided scalar-slot
            // buffer instead of a first-class struct return.  After helper
            // inlining and SROA/SimplifyCFG this scalarises merges into
            // per-component phis (the AISA backend has no struct SSA/phi
            // representation) and avoids struct-typed control-flow values.
            ret_ty = "void";
        } else if (ret && ret->kind == Type::Pointer) {
            PointerReturnAbi abi;
            if (!pointer_return_abi_for(f.return_type, &abi, error))
                return false;
            ret_ty = abi.llvm_type;
        } else if (!signature_type(ret, &ret_ty, error)) {
            return false;
        }

        std::vector<std::string> param_tys;
        for (uint32_t ptid : f.param_types) {
            const Type* pt = type_of(ptid);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                param_tys.push_back("");  // expanded pointer-value components
                continue;
            }
            std::string pty;
            if (!signature_type(pt, &pty, error)) return false;
            param_tys.push_back(pty);
        }

        os_ << "define " << (entry ? "" : "internal ") << ret_ty
            << " @" << (entry ? "main" : ("fn" + std::to_string(f.id)))
            << "(";
        bool need_param_comma = false;
        auto param_sep = [&]() {
            if (need_param_comma) os_ << ", ";
            need_param_comma = true;
        };
        for (size_t i = 0; i < f.param_ids.size(); ++i) {
            const uint32_t id = f.param_ids[i];
            const Type* pt = type_of(f.param_types[i]);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                const uint32_t sc = pt->width;
                if (sc == StorageStorageBuffer) {
                    param_sep();
                    os_ << "i64 " << pointer_component_name(id, "addr");
                    if (opts_.robust_buffer_access) {
                        param_sep();
                        os_ << "i64 " << pointer_component_name(id, "base");
                        param_sep();
                        os_ << "i64 " << pointer_component_name(id, "end");
                    }
                } else if (sc == StorageWorkgroup) {
                    param_sep();
                    os_ << "i32 " << pointer_component_name(id, "wg");
                } else if (sc == StoragePhysicalStorageBuffer) {
                    param_sep();
                    os_ << "i64 " << pointer_component_name(id, "addr");
                } else {
                    return fail(error,
                                "unsupported helper pointer parameter "
                                "storage class " + std::to_string(sc));
                }
                continue;
            }
            param_sep();
            os_ << param_tys[i] << " %p" << id;
        }
        if (!entry && ret_aggregate) {
            param_sep();
            os_ << "ptr %ret_out";
        }
        if (!entry && uses_helper_state_) {
            param_sep();
            os_ << "ptr %helper_state_arg";
        }
        if (!entry) {
            for (uint32_t id : shared_priv_ids_) {
                param_sep();
                os_ << "ptr %privarg" << id;
            }
        }
        os_ << ")" << (entry ? "" : " alwaysinline") << " {\n";

        helper_state_ptr_ =
            uses_helper_state_ ? (entry ? "%helper_state"
                                        : "%helper_state_arg")
                               : "";
        const std::streampos params_begin = os_.tellp();
        if (!bind_parameters(f, param_tys, error)) return false;
        const bool header_code = os_.tellp() != params_begin;
        if (header_code && !f.blocks.empty())
            os_ << "  br label %bb" << f.blocks.front().id << "\n";
        const bool zero_wg = entry && workgroup_zero_init_;
        bool first = true;
        if (entry && graphics_) {
            // A graphics stage runs as a whole-block grid; mask padded
            // invocations so out-of-range lanes cannot execute storage stores
            // or atomics.  Keep the guard in its own entry block so the
            // original SPIR-V block labels remain the predecessors named by
            // lowered LLVM phis.
            os_ << "gfx_entry:\n";
            if (!emit_function_prologue(f, entry, error)) return false;
            if (entry && has_cache_policy_) {
                os_ << "  call void @aurora.cache_policy(i32 "
                    << cache_policy_ << ")\n";
            }
            os_ << "  %gfx_inv = call i32 "
                   "@aurora.graphics_invocation_index()\n";
            os_ << "  %gfx_cnt = call i32 "
                   "@aurora.graphics_invocation_count()\n";
            os_ << "  %gfx_oob = icmp uge i32 %gfx_inv, %gfx_cnt\n";
            os_ << "  br i1 %gfx_oob, label %gfx_exit, label %bb"
                << (f.blocks.empty() ? 0u : f.blocks.front().id) << "\n";
            first = false;
        }
        if (zero_wg) {
            os_ << "wg_entry:\n";
            if (!emit_function_prologue(f, entry, error)) return false;
            if (entry && has_cache_policy_) {
                os_ << "  call void @aurora.cache_policy(i32 "
                    << cache_policy_ << ")\n";
            }
            if (!f.blocks.empty()) {
                if (!emit_workgroup_zero_init(f.blocks.front().id, error))
                    return false;
            }
            first = false;
        }
        bool output_init_done = false;
        for (const Block& b : f.blocks) {
            ++block_serial_;
            expr_cache_.clear();
            expr_cache_clock_ = 0;
            // Helpers are inlined later, so their small blocks benefit from
            // short-window address-expression reuse; avoid applying it to the
            // whole entry block where a long straight-line shader can be
            // close to the backend register budget.
            expr_cache_enabled_ = !entry;
            os_ << "bb" << b.id << ":\n";
            if (first) {
                if (!emit_function_prologue(f, entry, error)) return false;
                if (entry && has_cache_policy_) {
                    os_ << "  call void @aurora.cache_policy(i32 "
                        << cache_policy_ << ")\n";
                }
                first = false;
            }
            // Output variables with an OpVariable initializer start their
            // staging slot at the constant value.  Emit this after the
            // graphics invocation guard so padded lanes never write the
            // staging record.
            if (entry && graphics_ && !output_init_done) {
                output_init_done = true;
                for (const auto& kv : variables_) {
                    if (kv.second.storage != StorageOutput ||
                        !kv.second.initializer)
                        continue;
                    if (!active_variable_ids_.count(kv.first)) continue;
                    const Type* vt = type_of(kv.second.type);
                    if (!vt || vt->kind != Type::Pointer)
                        return fail(error,
                                    "output variable has a non-pointer type");
                    auto pit = ptrs_.find(kv.first);
                    if (pit == ptrs_.end())
                        return fail(error,
                                    "output variable has no staging pointer");
                    Insn st;
                    st.op = OpStore;
                    st.args = {kv.first, kv.second.initializer};
                    if (!store(st, error)) return false;
                }
            }
            for (size_t bi = 0; bi < b.insns.size(); ++bi) {
                const Insn& ins = b.insns[bi];
                if (ins.op == OpVariable) continue;
                // Fold the straight-line copy-through-temporary idiom
                // (OpCopyMemory temp, src; OpCopyMemory dst, temp) into a
                // direct src->dst copy.  Scalarised Function arrays would
                // otherwise promote every element into an SSA value live
                // across the whole block and exhaust the 23-GPR budget.
                if (ins.op == OpCopyMemory && ins.args.size() >= 2 &&
                    bi + 1 < b.insns.size()) {
                    const Insn& next = b.insns[bi + 1];
                    if (next.op == OpCopyMemory && next.args.size() >= 2 &&
                        next.args[1] == ins.args[0]) {
                        auto pit = ptrs_.find(ins.args[0]);
                        if (pit != ptrs_.end() &&
                            pit->second.space == Ptr::Space::Function &&
                            !pit->second.scalars.empty()) {
                            Insn fused;
                            fused.op = OpCopyMemory;
                            fused.args = {next.args[0], ins.args[1]};
                            if (!lower_insn(fused, error)) return false;
                            ++bi;
                            continue;
                        }
                    }
                }
                if (!lower_insn(ins, error)) return false;
                if (produces_result(ins.op) && ins.args.size() > 1)
                    if (!alias_forward_result(ins.args[1], error))
                        return false;
            }
        }
        for (const std::string& block : switch_blocks_) os_ << block;
        // Single exit block for graphics entry points: every OpReturn/OpKill
        // branches here so the CFG has one post-dominant exit after all body
        // blocks (the mask-stack region for the invocation guard encloses the
        // whole shader body).
        expr_cache_enabled_ = false;
        if (entry && graphics_) os_ << "gfx_exit:\n  ret void\n";
        os_ << "}\n";
        return true;
    }

    // Materialise helper-function parameters as the scalarised SSA values the
    // rest of the front-end uses.
    bool Frontend::bind_parameters(const Function& f,
                         const std::vector<std::string>& param_tys,
                         std::string* error) {
        for (size_t i = 0; i < f.param_ids.size(); ++i) {
            const uint32_t id = f.param_ids[i];
            value_type_ids_[id] = f.param_types[i];
            const Type* t = type_of(f.param_types[i]);
            if (!t) return fail(error, "helper parameter has a bad type");
            Emitted e;
            const std::string arg = "%p" + std::to_string(id);
            if (param_tys[i] == "void")
                return fail(error, "helper parameter cannot be void");
            if (t->kind == Type::Pointer) {
                const Type* pointee = type_of(t->elem);
                if (!pointee)
                    return fail(error,
                                "helper pointer parameter has an unknown "
                                "pointee type");
                if (t->width != StorageFunction &&
                    t->width != StoragePrivate) {
                    if (!validate_pointer_value_type(
                            f.param_types[i],
                            "OpFunctionParameter pointer value", error))
                        return false;
                    Ptr p;
                    p.cur_type = t->elem;
                    p.pointer_value_ready = true;
                    p.variable_pointer = true;
                    if (t->width == StorageStorageBuffer) {
                        p.space = Ptr::Space::Storage;
                        p.storage = StorageStorageBuffer;
                        p.val_addr = pointer_component_name(id, "addr");
                        if (opts_.robust_buffer_access) {
                            p.val_base =
                                pointer_component_name(id, "base");
                            p.val_end = pointer_component_name(id, "end");
                        }
                    } else if (t->width == StorageWorkgroup) {
                        p.space = Ptr::Space::Shared;
                        p.storage = StorageWorkgroup;
                        p.val_wg = pointer_component_name(id, "wg");
                    } else {
                        p.space = Ptr::Space::Physical;
                        p.storage = StoragePhysicalStorageBuffer;
                        p.val_addr = pointer_component_name(id, "addr");
                        Emitted iv;
                        iv.ty = "i64";
                        iv.text = p.val_addr;
                        values_[id] = iv;
                        uses_bda_ = true;
                    }
                    ptrs_[id] = p;
                    continue;
                }
                Ptr p;
                p.space = Ptr::Space::Function;
                p.llvm = arg;
                p.cur_type = t->elem;
                // Aggregate pointer arguments are passed through a
                // contiguous temporary and copied back after the call, so
                // writes through the parameter are preserved.
                p.helper_aggregate = false;
                ptrs_[id] = p;
                continue;
            }
            if (t->kind == Type::Vector || t->kind == Type::Matrix ||
                t->kind == Type::Array || t->kind == Type::Struct) {
                std::vector<uint32_t> leaf_ids;
                if (!leaf_scalar_types(f.param_types[i], &leaf_ids, error))
                    return false;
                if (leaf_ids.empty())
                    return fail(error,
                                "helper aggregate parameter has no scalar "
                                "elements");
                std::vector<Emitted> flat;
                flat.reserve(leaf_ids.size());
                for (size_t k = 0; k < leaf_ids.size(); ++k) {
                    const Type* lt = type_of(leaf_ids[k]);
                    const std::string sty = lt ? promoted_ty(*lt) : "";
                    if (sty.empty())
                        return fail(error,
                                    "helper aggregate parameter element type "
                                    "is unsupported");
                    Emitted ce;
                    ce.ty = sty;
                    ce.uniform = false;
                    if (leaf_ids.size() == 1) {
                        ce.text = arg;
                    } else {
                        ce.text = tmp_expr(
                            "extractvalue " + param_tys[i] + " " + arg +
                            ", " + std::to_string(k));
                    }
                    flat.push_back(ce);
                }
                if (!build_aggregate_view(f.param_types[i], flat, 0, false, &e,
                                          error))
                    return false;
                e.uniform = false;
                for (Emitted& c : e.comps) c.uniform = false;
            } else {
                e.ty = promoted_ty(*t);
                e.text = arg;
                e.uniform = false;
            }
            values_[id] = e;
        }
        return true;
    }

    bool Frontend::emit(std::string* error) {
        os_ << "; Aurora SPIR-V -> LLVM IR front-end\n";
        os_ << "; entry point: " << entry_name_ << "\n";
        for (const char* decl : {
                 "declare i32 @aurora.global_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.global_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.global_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_x() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_y() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_z() readnone nounwind willreturn",
                 "declare i32 @aurora.local_index() readnone nounwind willreturn",
                 "declare i32 @aurora.graphics_invocation_index() readnone nounwind willreturn",
                 "declare i32 @aurora.graphics_invocation_count() readnone nounwind willreturn",
                 "declare i32 @aurora.vertex_index() readnone nounwind willreturn",
                 "declare i32 @aurora.instance_index() readnone nounwind willreturn",
                 "declare i32 @aurora.base_vertex() readnone nounwind willreturn",
                 "declare i32 @aurora.base_instance() readnone nounwind willreturn",
                 "declare i32 @aurora.draw_index() readnone nounwind willreturn",
                 "declare i32 @aurora.view_index() readnone nounwind willreturn",
                 "declare i32 @aurora.push_i32(i32)",
                 "declare float @aurora.push_f32(i32)",
                 "declare i32 @aurora.inline_i32(i32)",
                 "declare float @aurora.inline_f32(i32)",
                 "declare ptr @aurora.buffer(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.uniform_buffer(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.buffer_array(i32, i32, i32)",
                 "declare ptr @aurora.uniform_buffer_array(i32, i32, i32)",
                 "declare ptr @aurora.shared(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.shared_ptr(i32)",
                 "declare i32 @aurora.shared_offset(ptr)",
                 "declare ptr @aurora.buffer_ptr(i64)",
                 "declare ptr @aurora.stage_in(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.stage_out(i32) readnone nounwind willreturn",
                 "declare void @aurora.barrier()",
                 "declare void @aurora.barrier_scoped(i32, i32)",
                 "declare void @aurora.memory_barrier(i32, i32)",
                 "declare void @aurora.discard()",
                 "declare void @aurora.cache_policy(i32)",
                 "declare float @aurora.f16_to_f32(i16) readnone nounwind willreturn",
                 "declare i16 @aurora.f32_to_f16(float) readnone nounwind willreturn",
                 "declare i16 @aurora.f32_to_f16_rtz(float) readnone nounwind willreturn",
                 "declare i32 @aurora.dot_i8(i32, i32)",
                 "declare i32 @aurora.dot_u8(i32, i32)",
                 "declare i32 @aurora.dot_i8_sat(i32, i32, i32)",
                 "declare i32 @aurora.dot_u8_sat(i32, i32, i32)",
                 "declare i32 @aurora.dot_i8x4(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.dot_u8x4(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_fill(i32, i32)",
                 "declare void @aurora.coop_copy(i32, i32)",
                 "declare void @aurora.coop_load(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_store(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_muladd(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_sample(i32, float, float, i32)",
                 "declare float @aurora.texture_sample_array"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_3d"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_cube"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_cube_array"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_grad"
                 "(i32, float, float, float, float, float, float, i32, float)",
                 "declare float @aurora.texture_sample_grad_array"
                 "(i32, float, float, float, float, float, float, float, i32, float)",
                 "declare float @aurora.texture_sample_grad_3d"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, i32, float)",
                 "declare float @aurora.texture_sample_grad_cube"
                 "(i32, float, float, float, float, float, float, float, i32, float)",
                 "declare float @aurora.texture_sample_grad_cube_array"
                 "(i32, float, float, float, float, float, float, float, float, i32, float)",
                 "declare float @aurora.texture_sample_dref"
                 "(i32, float, float, float)",
                 "declare float @aurora.texture_sample_dref_array"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_3d"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_cube"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_cube_array"
                 "(i32, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad"
                 "(i32, float, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_array"
                 "(i32, float, float, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_3d"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_cube"
                 "(i32, float, float, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_cube_array"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, float)",
                 "declare float @aurora.texture_sample_dref_lod"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_lod_array"
                 "(i32, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_lod_3d"
                 "(i32, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_lod"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_array"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_3d"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_cube"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_cube_array"
                 "(i32, float, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_width(i32)",
                 "declare i32 @aurora.texture_height(i32)",
                 "declare i32 @aurora.texture_mip_count(i32)",
                 "declare i32 @aurora.texture_layers(i32)",
                 "declare i32 @aurora.texture_depth(i32)",
                 "declare i32 @aurora.texture_flags(i32)",
                 "declare i32 @aurora.texture_format(i32)",
                 "declare i32 @aurora.texture_address_u(i32)",
                 "declare i32 @aurora.texture_address_v(i32)",
                 "declare i32 @aurora.texture_sample_count(i32)",
                 "declare float @aurora.texture_fetch(i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_array"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_3d"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_lod"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_lod_array"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_lod_3d"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_ms"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_cube"
                 "(i32, float, float, float, i32, i32)",
                 "declare float @aurora.texture_fetch_cube_array"
                 "(i32, float, float, float, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_cube_texel"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_cube_texel_lod"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_sample_grad_i32"
                 "(i32, float, float, float, float, float, float, i32, float)",
                 "declare i32 @aurora.texture_sample_grad_i32_array"
                 "(i32, float, float, float, float, float, float, float, i32, float)",
                 "declare i32 @aurora.texture_sample_grad_i32_3d"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, i32, float)",
                 "declare i32 @aurora.texture_sample_grad_i32_cube"
                 "(i32, float, float, float, float, float, float, float, i32, float)",
                 "declare i32 @aurora.texture_sample_grad_i32_cube_array"
                 "(i32, float, float, float, float, float, float, float, float, i32, float)",
                 "declare i32 @aurora.texture_sample_lod_i32"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_lod_i32_array"
                 "(i32, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_lod_i32_3d"
                 "(i32, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_lod_i32_cube"
                 "(i32, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_lod_i32_cube_array"
                 "(i32, float, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32"
                 "(i32, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_array"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_3d"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_cube"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_cube_array"
                 "(i32, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_fetch_i32(i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_array"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_3d"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_lod_i32"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_lod_i32_array"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_lod_i32_3d"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_ms"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_cube"
                 "(i32, float, float, float, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_cube_array"
                 "(i32, float, float, float, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_cube_texel_i32"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_cube_texel_lod_i32"
                 "(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load(i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store(i32, i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_dim(i32, i32)",
                 "declare i32 @aurora.storage_image_format(i32)",
                 "declare i32 @aurora.storage_image_format_array(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_meta(i32)",
                 "declare i32 @aurora.storage_image_meta_array(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_dim_array(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_u32(i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_u32(i32, i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_u32_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_u32_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b8(i32, i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_b8(i32, i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_b8_array(i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b8_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b16(i32, i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_b16(i32, i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_b16_array(i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b16_array(i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_rgba16f(i32, i32, i32, ...)",
                 "declare i64 @aurora.storage_image_load_rgba16f_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_rgba16f(i32, i32, i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_rgba16f_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_pair(i32, i32, i32, ...)",
                 "declare i64 @aurora.storage_image_load_pair_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_pair(i32, i32, i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_pair_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w0(i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_quad_w1(i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_quad_w2(i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_quad_w3(i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_quad_lo(i32, i32, i32, i32, i32, ...)",
                 "declare void @aurora.storage_image_store_quad_hi(i32, i32, i32, i32, i32, ...)",
                 "declare i32 @aurora.storage_image_load_quad_w0_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w1_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w2_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w3_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_lo_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_hi_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_array(i32, i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_s32(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_s32_array(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.buffer_range(i32)",
                 "declare i64 @aurora.buffer_array_range(i32, i32, i32)",
                 "declare ptr @aurora.null_load_ptr()",
                 "declare ptr @aurora.null_store_ptr()",
                 "declare float @aurora.fabs(float) readnone nounwind willreturn",
                 "declare float @aurora.fsqrt(float) readnone nounwind willreturn",
                 "declare float @aurora.ffma(float, float, float) readnone nounwind willreturn",
                 "declare float @aurora.fmin(float, float) readnone nounwind willreturn",
                 "declare float @aurora.fmax(float, float) readnone nounwind willreturn",
                 "declare float @aurora.ftrunc(float) readnone nounwind willreturn",
                 "declare float @aurora.ffloor(float) readnone nounwind willreturn",
                 "declare float @aurora.fceil(float) readnone nounwind willreturn",
                 "declare float @aurora.ffract(float) readnone nounwind willreturn",
                 "declare i32 @aurora.iabs(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.imin(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.imax(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.umin(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.umax(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.atomic_i32(ptr, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.atomic_i64(ptr, i64, i64, i32, i32, i32, i32, i32)",
                 "declare i1 @aurora.subgroup_elect()",
                 "declare i1 @aurora.subgroup_all(i32)",
                 "declare i1 @aurora.subgroup_any(i32)",
                 "declare i1 @aurora.subgroup_all_equal(i32, i32)",
                 "declare i32 @aurora.subgroup_ballot(i32)",
                 "declare i32 @aurora.subgroup_shfl(i32, i32, i32)",
                 "declare i64 @aurora.subgroup_shfl64(i64, i32, i32)",
                 "declare i32 @aurora.subgroup_broadcast_first(i32)",
                 "declare i32 @aurora.subgroup_reduce(i32, i32, i32)",
                 "declare i64 @aurora.subgroup_reduce64(i64, i32, i32)",
                 "declare i1 @aurora.subgroup_all_equal64(i64)",
                 "declare i32 @aurora.subgroup_local_id() readnone nounwind willreturn",
                 "declare i32 @aurora.subgroup_id() readnone nounwind willreturn",
                 "declare i32 @aurora.num_subgroups() readnone nounwind willreturn",
                 "declare i32 @aurora.popc(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.clz(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.brev(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.ctz(i32) readnone nounwind willreturn",
             }) {
            os_ << decl << "\n";
        }
        os_ << "\n";
        // Scalar float32 atomic RMW helpers: a bitwise-compare CAS loop over
        // the existing 32-bit integer atomic intrinsic.  The helpers are
        // internal alwaysinline and removed by globaldce when unused, so
        // shaders without float atomics keep byte-identical code.  Opt
        // inlines them before the AISA backend, preserving constants and
        // structured control flow/phis in the caller.
        bool uses_fatom_add = false, uses_fatom_min = false,
             uses_fatom_max = false;
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op == OpAtomicFAddEXT) uses_fatom_add = true;
                    if (ins.op == OpAtomicFMinEXT) uses_fatom_min = true;
                    if (ins.op == OpAtomicFMaxEXT) uses_fatom_max = true;
                }
            }
        }
        auto emit_fatom_helper = [&](const char* name, const char* opname,
                                     const char* call_expr) {
            if (std::strcmp(name, "__aurora_fatomic_add") == 0) {
                os_ << "define internal i32 @" << name
                    << "(ptr %p, i32 %val, i32 %scope, i32 %sem) "
                       "alwaysinline {\n"
                       "entry:\n"
                       "  br label %loop\n"
                       "loop:\n"
                       "  %guess = phi i32 [ 0, %entry ], "
                       "[ %old, %loop ]\n"
                       "  %gf = bitcast i32 %guess to float\n"
                       "  %vf = bitcast i32 %val to float\n"
                       "  %res = fadd float %gf, %vf\n"
                       "  %next = bitcast float %res to i32\n"
                       "  %old = call i32 @aurora.atomic_i32(ptr %p, i32 "
                       "%next, i32 %guess, i32 7, i32 4, i32 %scope, i32 "
                       "%sem)\n"
                       "  %done = icmp eq i32 %old, %guess\n"
                       "  br i1 %done, label %exit, label %loop\n"
                       "exit:\n"
                       "  ret i32 %old\n"
                       "}\n\n";
            } else {
                os_ << "define internal i32 @" << name
                    << "(ptr %p, i32 %val, i32 %scope, i32 %sem) "
                       "alwaysinline {\n"
                       "entry:\n"
                       "  br label %loop\n"
                       "loop:\n"
                       "  %guess = phi i32 [ 0, %entry ], "
                       "[ %old, %loop ]\n"
                       "  %gf = bitcast i32 %guess to float\n"
                       "  %vf = bitcast i32 %val to float\n"
                       "  %res = call float " << call_expr
                    << "(float %gf, float %vf)\n"
                       "  %next = bitcast float %res to i32\n"
                       "  %old = call i32 @aurora.atomic_i32(ptr %p, i32 "
                       "%next, i32 %guess, i32 7, i32 4, i32 %scope, i32 "
                       "%sem)\n"
                       "  %done = icmp eq i32 %old, %guess\n"
                       "  br i1 %done, label %exit, label %loop\n"
                       "exit:\n"
                       "  ret i32 %old\n"
                       "}\n\n";
            }
            (void)opname;
        };
        if (uses_fatom_add)
            emit_fatom_helper("__aurora_fatomic_add", "add", "");
        if (uses_fatom_min)
            emit_fatom_helper("__aurora_fatomic_min", "min", "@aurora.fmin");
        if (uses_fatom_max)
            emit_fatom_helper("__aurora_fatomic_max", "max", "@aurora.fmax");
        // Helper functions first (in any order; calls may be forward).
        for (const Function& f : functions_) {
            if (f.id == entry_id_) continue;
            if (entry_point_function_ids_.count(f.id)) continue;
            if (!emit_function(f, false, error)) return false;
            os_ << "\n";
        }
        for (const Function& f : functions_) {
            if (f.id != entry_id_) continue;
            if (!emit_function(f, true, error)) return false;
        }
        if (!deferred_functions_.empty()) os_ << deferred_functions_;
        return true;
    }

    // Emit the workgroup-memory zero-initialization prologue required by
    // shaderZeroInitializeWorkgroupMemory for Workgroup variables carrying an
    // OpConstantNull initializer.  Every invocation walks disjoint 4-byte
    // words (with a bounded tail for sub-word-sized allocations), then the
    // whole workgroup synchronizes at a barrier before user code starts.  The
    // stores/barrier execute through the ordinary AISA LDS/STS path on both
    // RefBackend and the RTL SimBackend.
    bool Frontend::emit_workgroup_zero_init(uint32_t first_bb_id, std::string* error) {
        (void)error;
        const std::string first_bb = "bb" + std::to_string(first_bb_id);
        const uint32_t total_bytes = smem_bytes_;
        if (total_bytes == 0) {
            emit_line("br label %" + first_bb);
            return true;
        }
        const uint32_t word_count = total_bytes / 4;
        const uint32_t tail = total_bytes % 4;
        const uint32_t local_total =
            local_size_[0] * local_size_[1] * local_size_[2];
        std::string lane = tmp_expr("call i32 @aurora.local_index()");
        if (word_count > 0 && local_total > 0) {
            const uint32_t iters =
                (word_count + local_total - 1) / local_total;
            emit_line("br label %wg_init_loop");
            os_ << "wg_init_loop:\n";
            os_ << "  %wg_iter = phi i32 [ 0, %wg_entry ], "
                   "[ %wg_iter_next, %wg_init_loop ]\n";
            const std::string base = tmp_expr(
                "mul i32 %wg_iter, " + std::to_string(local_total));
            const std::string idx0 =
                tmp_expr("add i32 " + base + ", " + lane);
            const std::string oob = tmp_expr(
                "icmp uge i32 " + idx0 + ", " + std::to_string(word_count));
            const std::string last = tmp_expr(
                "sub i32 " + std::to_string(word_count) + ", 1");
            const std::string idx =
                tmp_expr("select i1 " + oob + ", i32 " + last + ", i32 " +
                         idx0);
            const std::string off = tmp_expr("shl i32 " + idx + ", 2");
            const std::string basep =
                tmp_expr("call ptr @aurora.shared(i32 0)");
            const std::string p = tmp_expr(
                "getelementptr i8, ptr " + basep + ", i32 " + off);
            emit_line("store i32 0, ptr " + p + ", align 4");
            os_ << "  %wg_iter_next = add i32 %wg_iter, 1\n";
            const std::string more = tmp_expr(
                "icmp ult i32 %wg_iter_next, " + std::to_string(iters));
            emit_line("br i1 " + more + ", label %wg_init_loop, label "
                      "%wg_init_done");
            os_ << "wg_init_done:\n";
        }
        if (tail > 0) {
            const std::string is0 =
                tmp_expr("icmp eq i32 " + lane + ", 0");
            emit_line("br i1 " + is0 + ", label %wg_tail, label %wg_tail_done");
            os_ << "wg_tail:\n";
            const uint32_t off = word_count * 4;
            const std::string p = tmp_expr(
                "call ptr @aurora.shared(i32 " + std::to_string(off) + ")");
            if (tail >= 2) {
                emit_line("store i16 0, ptr " + p + ", align 2");
                if (tail == 3) {
                    const std::string p2 = tmp_expr(
                        "getelementptr i8, ptr " + p + ", i32 2");
                    emit_line("store i8 0, ptr " + p2 + ", align 1");
                }
            } else {
                emit_line("store i8 0, ptr " + p + ", align 1");
            }
            emit_line("br label %wg_tail_done");
            os_ << "wg_tail_done:\n";
        }
        emit_line("call void @aurora.barrier()");
        emit_line("br label %" + first_bb);
        return true;
    }

    // Flatten a constant aggregate (private/function array or vector) into
    // scalar Emitted values for scalarised slot initialization.
    bool Frontend::flatten_constant_scalars(uint32_t id, std::vector<Emitted>* out,
                                  std::string* error) {
        auto cit = constants_.find(id);
        if (cit == constants_.end())
            return fail(error, "aggregate initializer is not a constant");
        const Constant& c = cit->second;
        const Type* t = type_of(c.type);
        if (!t) return fail(error, "aggregate initializer has unknown type");
        if (t->kind == Type::Array || t->kind == Type::Struct) {
            if (c.composite) {
                if (c.replicated) {
                    if (c.words.size() != 1)
                        return fail(error,
                                    "replicated composite constant has a "
                                    "malformed Value operand");
                    auto vit = constants_.find(c.words[0]);
                    if (vit == constants_.end())
                        return fail(error,
                                    "replicated composite constant Value %" +
                                        std::to_string(c.words[0]) +
                                        " is not a constant or OpUndef");
                    uint32_t count = 0;
                    if (!replicated_composite_constituents(
                            c.type, vit->second.type, &count,
                            "Replicated composite constant", error))
                        return false;
                    for (uint32_t i = 0; i < count; ++i)
                        if (!flatten_constant_scalars(c.words[0], out,
                                                      error))
                            return false;
                    return true;
                }
                for (uint32_t w : c.words)
                    if (!flatten_constant_scalars(w, out, error)) return false;
                return true;
            }
            if (c.null_constant) {
                Emitted z;
                if (!materialize_zero_value(c.type, &z, error)) return false;
                return flatten_emitted_scalars(z, out, error);
            }
            const uint32_t n = value_scalars(t);
            const Type* st = scalar_of(t);
            const std::string sty = st ? promoted_ty(*st) : "";
            if (sty.empty() || sty == "ptr")
                return fail(error, "unsupported aggregate element type");
            for (uint32_t k = 0; k < n; ++k) {
                Emitted e;
                e.ty = sty;
                e.text = zero_literal(sty);
                e.uniform = true;
                out->push_back(e);
            }
            return true;
        }
        Emitted e;
        if (!operand(id, &e, error)) return false;
        return flatten_emitted_scalars(e, out, error);
    }

    bool Frontend::init_scalar_slots(const std::vector<std::string>& slots,
                           const std::vector<std::string>& slot_tys,
                           uint32_t initializer,
                           std::string* error) {
        if (!initializer) return true;
        std::vector<Emitted> vals;
        if (!flatten_constant_scalars(initializer, &vals, error)) return false;
        if (vals.size() != slots.size() || slot_tys.size() != slots.size())
            return fail(error, "aggregate initializer size does not match "
                               "its scalar slots");
        for (size_t k = 0; k < slots.size(); ++k) {
            if (vals[k].ty != slot_tys[k])
                return fail(error, "aggregate initializer element type "
                                   "mismatch");
            emit_line("store " + slot_tys[k] + " " + vals[k].text + ", ptr " +
                      slots[k] + ", align " +
                      std::to_string(align_of(slot_tys[k])));
        }
        return true;
    }

    // Function-storage prologue.  Scalars use a single alloca; vectors and
    // matrices become one alloca per scalar element so mem2reg can promote
    // them (LLVM's mem2reg does not promote aggregate allocas).
    bool Frontend::emit_function_prologue(const Function& f, bool entry,
                                std::string* error) {
        if (entry && uses_helper_state_) {
            os_ << "  %helper_state = alloca i32, align 4\n";
            os_ << "  store i32 0, ptr %helper_state, align 4\n";
        }
        // Hoist the scalarized aggregate staging allocas for helper-call
        // pointer arguments into the function entry block so SROA/mem2reg can
        // promote them after always-inline expansion.
        for (const Block& b : f.blocks) {
            for (const Insn& ins : b.insns) {
                if (ins.op != OpFunctionCall || ins.args.size() < 3) continue;
                const Function* callee = nullptr;
                for (const Function& cf : functions_)
                    if (cf.id == ins.args[2]) callee = &cf;
                if (!callee) continue;
                if (callee->param_types.size() + 3 != ins.args.size())
                    continue;
                for (size_t i = 0; i < callee->param_types.size(); ++i) {
                    const Type* pt = type_of(callee->param_types[i]);
                    if (!pt || pt->kind != Type::Pointer) continue;
                    const Type* pointee = type_of(pt->elem);
                    if (!pointee || (pointee->kind != Type::Vector &&
                                     pointee->kind != Type::Matrix))
                        continue;
                    const bool mat = pointee->kind == Type::Matrix;
                    const Type* et = mat ? type_of(type_of(pointee->elem)->elem)
                                         : type_of(pointee->elem);
                    if (!et) continue;
                    std::string elem_ty = llvm_scalar(*et);
                    if (elem_ty.empty()) continue;
                    const uint32_t rows =
                        mat ? matrix_rows(pt->elem) : 0;
                    const uint32_t cols =
                        mat ? matrix_cols(pt->elem) : 0;
                    const uint32_t stride =
                        mat ? (matrix_stride(pt->elem)
                                   ? matrix_stride(pt->elem)
                                   : 4 * rows)
                            : 4;
                    const uint32_t words =
                        mat ? cols * (stride / 4) : pointee->count;
                    if (words == 0) continue;
                    const std::string slot =
                        "%callslot" + std::to_string(ins.args[1]) + "_" +
                        std::to_string(i);
                    call_arg_slots_[{ins.args[1], static_cast<uint32_t>(i)}] =
                        slot;
                    os_ << "  " << slot << " = alloca [" << words << " x "
                        << elem_ty << "], align 16\n";
                }
                const Type* crt = type_of(callee->return_type);
                if (crt && (crt->kind == Type::Vector ||
                            crt->kind == Type::Matrix ||
                            crt->kind == Type::Array ||
                            crt->kind == Type::Struct)) {
                    std::string agg_sig;
                    if (is_empty_aggregate_type(callee->return_type)) {
                        agg_sig = "i8";
                    } else if (!signature_type(crt, &agg_sig, error)) {
                        return false;
                    }
                    const std::string rslot =
                        "%callret" + std::to_string(ins.args[1]);
                    call_ret_slots_[ins.args[1]] = rslot;
                    os_ << "  " << rslot << " = alloca " << agg_sig
                        << ", align 16\n";
                }
            }
        }
        for (const auto& kv : f.vars) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Pointer) {
                Ptr p;
                p.var_id = kv.first;
                p.cur_type = vt->elem;
                p.storage = v.storage;
                if (!setup_pointer_var(pt, "%var" + std::to_string(kv.first),
                                       &p, error))
                    return false;
                ptrs_[kv.first] = p;
                continue;
            }
            if (type_contains_logical_pointer_value(vt->elem)) {
                Ptr p;
                p.var_id = kv.first;
                p.storage = v.storage;
                if (!setup_pointer_aggregate_var(
                        vt->elem, "%var" + std::to_string(kv.first), &p,
                        error))
                    return false;
                ptrs_[kv.first] = p;
                continue;
            }
            if (pt->kind == Type::Coop) {
                const uint32_t tile = alloc_coop_tile();
                coop_var_tiles_[kv.first] = tile;
                uint32_t bits = 0;
                if (v.initializer) {
                    auto cit = constants_.find(v.initializer);
                    if (cit != constants_.end() && !cit->second.words.empty()) {
                        const uint32_t first = cit->second.words[0];
                        auto sub = constants_.find(first);
                        bits = (cit->second.composite && sub != constants_.end() &&
                                !sub->second.words.empty())
                                   ? sub->second.words[0]
                                   : first;
                    }
                }
                emit_line("call void @aurora.coop_fill(i32 " +
                          std::to_string(tile) + ", i32 " +
                          std::to_string(bits) + ")");
                continue;
            }
            if (is_empty_aggregate_type(vt->elem)) {
                const std::string name =
                    "%var" + std::to_string(kv.first);
                alloca_names_[kv.first] = name;
                os_ << "  " << name << " = alloca i8, align 1\n";
                os_ << "  store i8 0, ptr " << name << ", align 1\n";
                continue;
            }
            if (pt->kind == Type::Vector || pt->kind == Type::Matrix ||
                pt->kind == Type::Array || pt->kind == Type::Struct) {
                std::vector<uint32_t> leaf_ids;
                if (!leaf_scalar_types(vt->elem, &leaf_ids, error))
                    return false;
                if (leaf_ids.empty() || leaf_ids.size() > 4096)
                    return fail(error, "unsupported aggregate variable size");
                std::vector<std::string> slots;
                std::vector<std::string> slot_tys;
                slots.reserve(leaf_ids.size());
                slot_tys.reserve(leaf_ids.size());
                for (size_t k = 0; k < leaf_ids.size(); ++k) {
                    const Type* lt = type_of(leaf_ids[k]);
                    const std::string sty = lt ? promoted_ty(*lt) : "";
                    if (sty.empty() || sty == "ptr")
                        return fail(error,
                                    "unsupported aggregate variable element "
                                    "type");
                    const std::string name =
                        "%var" + std::to_string(kv.first) + "_" +
                        std::to_string(k);
                    slots.push_back(name);
                    slot_tys.push_back(sty);
                    os_ << "  " << name << " = alloca " << sty << ", align "
                        << align_of(sty) << "\n";
                    os_ << "  store " << sty << " " << zero_literal(sty)
                        << ", ptr " << name << ", align " << align_of(sty)
                        << "\n";
                }
                if (!init_scalar_slots(slots, slot_tys, v.initializer, error))
                    return false;
                aggregate_slots_[kv.first] = std::move(slots);
                continue;
            }
            const std::string ty = promoted_ty(*pt);
            if (ty.empty() || ty == "ptr")
                return fail(error, "unsupported function variable type");
            const std::string name = "%var" + std::to_string(kv.first);
            alloca_names_[kv.first] = name;
            os_ << "  " << name << " = alloca " << ty << ", align "
                << align_of(ty) << "\n";
            os_ << "  store " << ty << " " << zero_literal(ty) << ", ptr "
                << name << ", align " << align_of(ty) << "\n";
            if (v.initializer) {
                Emitted iv;
                if (!operand(v.initializer, &iv, error)) return false;
                if (iv.is_vector() || iv.is_matrix() || iv.ty != ty)
                    return fail(error,
                                "function scalar variable initializer type "
                                "does not match the variable type");
                std::string lit = iv.text;
                if (ty == "i1") lit = (lit == "1") ? "true" : "false";
                emit_line("store " + ty + " " + lit + ", ptr " + name +
                          ", align " + std::to_string(align_of(ty)));
            }
        }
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
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) continue;
            Ptr p;
            p.var_id = kv.first;
            p.cur_type = vt->elem;
            p.storage = v.storage;
            switch (v.storage) {
                case StorageStorageBuffer:
                case StorageUniform: {
                    // The descriptor base is materialised lazily at first use
                    // so long straight-line shaders with many buffers do not
                    // keep every 64-bit descriptor pair live at once.
                    // Uniform blocks use the same {base,size} slot with a
                    // read-only Ptr::storage marker (StorageUniform).
                    // Vulkan 1.3 inline uniform blocks are identified by the
                    // pipeline-layout map (descriptor type is not encoded in
                    // SPIR-V): their constant-bank data offset comes from the
                    // layout and loads lower to LDC instead of a descriptor
                    // pair + LDG.
                    auto decit = decorations_.find(kv.first);
                    const bool is_inline =
                        v.storage == StorageUniform && decit != decorations_.end() &&
                        decit->second.has_set && decit->second.has_binding &&
                        opts_.inline_uniform_offsets.count(
                            {decit->second.set, decit->second.binding}) != 0;
                    if (is_inline) {
                        const std::pair<uint32_t, uint32_t> key = {
                            decit->second.set, decit->second.binding};
                        const uint32_t base =
                            opts_.inline_uniform_offsets.at(key);
                        auto sit = opts_.inline_uniform_sizes.find(key);
                        if (sit == opts_.inline_uniform_sizes.end())
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' has no layout byte capacity");
                        const uint32_t cap = sit->second;
                        const uint32_t block_bytes = size_bytes(vt->elem);
                        if (block_bytes == 0 || cap == 0 ||
                            (cap % 4) != 0)
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' has invalid layout capacity " +
                                            std::to_string(cap) + " bytes");
                        if (block_bytes > cap)
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' is " +
                                            std::to_string(block_bytes) +
                                            " bytes but the pipeline layout "
                                            "descriptorCount is " +
                                            std::to_string(cap) + " bytes");
                        if (base < aurora::abi::INLINE_UNIFORM_TABLE ||
                            static_cast<uint64_t>(base) + cap >
                                aurora::abi::CONST_BANK_BYTES)
                            return fail(error,
                                        "inline uniform block constant-bank "
                                        "range is outside the inline table");
                        p.space = Ptr::Space::InlineUniform;
                        p.storage = StorageUniform;
                        p.inline_base = base;
                        p.inline_capacity = cap;
                        break;
                    }
                    p.space = Ptr::Space::Storage;
                    auto cit = descriptor_counts_.find(kv.first);
                    const uint32_t count =
                        cit == descriptor_counts_.end() ? 1 : cit->second;
                    const Type* at = type_of(p.cur_type);
                    const bool is_array =
                        at && (at->kind == Type::Array ||
                               at->kind == Type::RuntimeArray);
                    if (count > 1 || is_array) {
                        if (!is_array)
                            return fail(error,
                                        "descriptor array metadata does not "
                                        "match the variable type");
                        p.descriptor_array = true;
                        p.descriptor_count = count;
                    }
                    break;
                }
                case StorageUniformConstant: {
                    // The sampler/image handle is not a memory pointer: it is
                    // the constant-bank offset resolved at OpLoad.  Storage
                    // images use their own descriptor table.
                    auto sit = storage_slots_.find(kv.first);
                    auto tit = texel_slots_.find(kv.first);
                    auto smit = sampler_slots_.find(kv.first);
                    if (smit != sampler_slots_.end()) {
                        p.space = Ptr::Space::SampledImage;
                        // Separate sampler handle: its set/binding identity is
                        // resolved at OpLoad/OpSampledImage, not a TEX slot.
                    } else if (tit != texel_slots_.end()) {
                        p.space = Ptr::Space::TexelBuffer;
                        p.storage_desc = tit->second;
                        p.storage_format = storage_formats_[kv.first];
                        p.texel_uniform = texel_uniform_[kv.first];
                    } else if (sit != storage_slots_.end()) {
                        p.space = Ptr::Space::StorageImage;
                        p.storage_desc = sit->second;
                        p.storage_format = storage_formats_[kv.first];
                        const Type* img_t = nullptr;
                        if (pt->kind == Type::Image) {
                            img_t = pt;
                        } else if (pt->kind == Type::Array ||
                                   pt->kind == Type::RuntimeArray) {
                            const Type* e = type_of(pt->elem);
                            if (e && e->kind == Type::Image) img_t = e;
                        }
                        if (img_t) {
                            p.storage_1d = img_t->image_dim == 0;
                            p.storage_arrayed = img_t->image_arrayed != 0;
                            p.storage_3d = img_t->image_dim == 2;
                        }
                    } else {
                        p.space = Ptr::Space::SampledImage;
                        p.tex_desc =
                            std::to_string(texture_slots_.at(kv.first));
                    }
                    auto cit = descriptor_counts_.find(kv.first);
                    const uint32_t count =
                        cit == descriptor_counts_.end() ? 1 : cit->second;
                    const Type* at = type_of(p.cur_type);
                    const bool is_array =
                        at && (at->kind == Type::Array ||
                               at->kind == Type::RuntimeArray);
                    if (count > 1 || is_array) {
                        if (!is_array)
                            return fail(error,
                                        "image descriptor array metadata "
                                        "does not match the variable type");
                        p.descriptor_array = true;
                        p.descriptor_count = count;
                    }
                    break;
                }
                case StorageWorkgroup:
                    p.space = Ptr::Space::Shared;
                    p.llvm = tmp_expr(
                        "call ptr @aurora.shared(i32 " +
                        std::to_string(workgroup_offsets_.at(kv.first)) + ")");
                    break;
                case StoragePushConstant:
                    p.space = Ptr::Space::Push;
                    break;
                case StoragePrivate: {
                    p.space = Ptr::Space::Function;
                    if (!entry &&
                        std::find(shared_priv_ids_.begin(),
                                  shared_priv_ids_.end(),
                                  kv.first) != shared_priv_ids_.end()) {
                        p.llvm = "%privarg" + std::to_string(kv.first);
                        p.storage = StoragePrivate;
                        break;
                    }
                    if (pt->kind == Type::Pointer) {
                        if (!setup_pointer_var(
                                pt, "%priv" + std::to_string(kv.first), &p,
                                error))
                            return false;
                        break;
                    }
                    if (type_contains_logical_pointer_value(vt->elem)) {
                        if (!setup_pointer_aggregate_var(
                                vt->elem, "%priv" + std::to_string(kv.first),
                                &p, error))
                            return false;
                        break;
                    }
                    if (is_empty_aggregate_type(vt->elem)) {
                        const std::string name =
                            "%priv" + std::to_string(kv.first);
                        os_ << "  " << name << " = alloca i8, align 1\n";
                        os_ << "  store i8 0, ptr " << name << ", align 1\n";
                        p.llvm = name;
                        break;
                    }
                    if (pt->kind == Type::Array ||
                        pt->kind == Type::Vector ||
                        pt->kind == Type::Matrix ||
                        pt->kind == Type::Struct) {
                        std::vector<uint32_t> leaf_ids;
                        if (!leaf_scalar_types(vt->elem, &leaf_ids, error))
                            return false;
                        if (leaf_ids.empty() || leaf_ids.size() > 4096)
                            return fail(error,
                                        "unsupported private aggregate-size");
                        std::vector<std::string> slots;
                        std::vector<std::string> slot_tys;
                        slots.reserve(leaf_ids.size());
                        slot_tys.reserve(leaf_ids.size());
                        for (size_t k = 0; k < leaf_ids.size(); ++k) {
                            const Type* lt = type_of(leaf_ids[k]);
                            const std::string sty =
                                lt ? promoted_ty(*lt) : "";
                            if (sty.empty() || sty == "ptr")
                                return fail(error,
                                            "unsupported private variable "
                                            "element type");
                            const std::string name =
                                "%priv" + std::to_string(kv.first) + "_" +
                                std::to_string(k);
                            slots.push_back(name);
                            slot_tys.push_back(sty);
                            os_ << "  " << name << " = alloca " << sty
                                << ", align " << align_of(sty) << "\n";
                            os_ << "  store " << sty << " "
                                << zero_literal(sty) << ", ptr " << name
                                << ", align " << align_of(sty) << "\n";
                        }
                        if (!init_scalar_slots(slots, slot_tys, v.initializer,
                                               error))
                            return false;
                        aggregate_slots_[kv.first] = std::move(slots);
                        p.scalars = aggregate_slots_[kv.first];
                        break;
                    }
                    const std::string ty = promoted_ty(*pt);
                    if (ty.empty() || ty == "ptr")
                        return fail(error,
                                    "unsupported private variable type");
                    const std::string name =
                        "%priv" + std::to_string(kv.first);
                    alloca_names_[kv.first] = name;
                    os_ << "  " << name << " = alloca " << ty << ", align "
                        << align_of(ty) << "\n";
                    os_ << "  store " << ty << " " << zero_literal(ty)
                        << ", ptr " << name << ", align " << align_of(ty)
                        << "\n";
                    if (v.initializer) {
                        Emitted iv;
                        if (!operand(v.initializer, &iv, error))
                            return false;
                        if (iv.is_vector() || iv.is_matrix() || iv.ty != ty)
                            return fail(error,
                                        "private scalar variable initializer "
                                        "type does not match the variable "
                                        "type");
                        std::string lit = iv.text;
                        if (ty == "i1")
                            lit = (lit == "1") ? "true" : "false";
                        emit_line("store " + ty + " " + lit + ", ptr " +
                                  name + ", align " +
                                  std::to_string(align_of(ty)));
                    }
                    p.llvm = name;
                    break;
                }
                case StorageInput:
                    if (input_builtins_.count(kv.first)) {
                        const uint32_t b = input_builtins_.at(kv.first);
                        if (b == BuiltInFragCoord) {
                            // FragCoord reads the fragment record header:
                            // x/y are integer pixel coordinates at 0/4,
                            // depth and 1/w are floats at 8/12.
                            p.space = Ptr::Space::StageIn;
                            p.builtin = b;
                            p.llvm = tmp_expr(
                                "call ptr @aurora.stage_in(i32 0)");
                        } else {
                            p.space = Ptr::Space::InputBuiltin;
                            p.builtin = b;
                        }
                    } else {
                        p.space = Ptr::Space::StageIn;
                        uint32_t loc = 0;
                        auto blit = stage_var_base_loc_.find(kv.first);
                        if (blit != stage_var_base_loc_.end()) {
                            loc = blit->second;
                        } else {
                            auto dit = decorations_.find(kv.first);
                            if (dit == decorations_.end() ||
                                !dit->second.has_location)
                                return fail(error,
                                            "graphics input variable has no "
                                            "location");
                            loc = dit->second.location;
                        }
                        const uint32_t base =
                            exec_model_ == ExecutionModelVertex
                                ? 16 * loc
                                : 32 + 16 * loc;
                        p.location = static_cast<int32_t>(loc);
                        p.stage_base = base;
                    }
                    break;
                case StorageOutput: {
                    p.space = Ptr::Space::StageOut;
                    uint32_t base = 0;
                    auto odit = decorations_.find(kv.first);
                    if (odit != decorations_.end() &&
                        odit->second.has_builtin &&
                        odit->second.builtin == BuiltInSampleMask) {
                        p.builtin = BuiltInSampleMask;
                        base = sample_mask_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInPointSize) {
                        p.builtin = BuiltInPointSize;
                        base = 16u;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInViewportIndex) {
                        p.builtin = BuiltInViewportIndex;
                        base = viewport_index_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInLayer) {
                        p.builtin = BuiltInLayer;
                        base = layer_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInClipDistance) {
                        p.builtin = BuiltInClipDistance;
                        base = clip_distance_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInCullDistance) {
                        p.builtin = BuiltInCullDistance;
                        base = cull_distance_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInFragDepth) {
                        p.builtin = BuiltInFragDepth;
                        base = frag_depth_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin ==
                                   BuiltInFragStencilRefEXT) {
                        p.builtin = BuiltInFragStencilRefEXT;
                        base = stencil_ref_offset_;
                    } else if (pt->kind != Type::Struct ||
                               stage_var_base_loc_.count(kv.first) != 0) {
                        uint32_t loc = 0;
                        auto blit = stage_var_base_loc_.find(kv.first);
                        if (blit != stage_var_base_loc_.end()) {
                            loc = blit->second;
                        } else if (odit != decorations_.end() &&
                                   odit->second.has_location) {
                            loc = odit->second.location;
                        } else {
                            return fail(error,
                                        "graphics output variable has no "
                                        "location");
                        }
                        const Decoration& d = decorations_.at(kv.first);
                        const uint32_t component_off =
                            (d.has_component ? d.component : 0u) * 4u;
                        p.location = static_cast<int32_t>(loc);
                        if (exec_model_ == ExecutionModelVertex) {
                            base = 16u +
                                   (vertex_point_size_output_ ? 16u : 0u) +
                                   (vertex_viewport_index_output_ ? 16u : 0u) +
                                   (vertex_layer_output_ ? 16u : 0u) +
                                   16 * loc;
                        } else if (odit != decorations_.end() &&
                                   odit->second.has_index &&
                                   odit->second.index == 1) {
                            base = dual_source_offset_ + component_off;
                        } else {
                            base = 16 * loc + component_off;
                        }
                    }
                    p.stage_base = base;
                    break;
                }
                default:
                    continue;
            }
            ptrs_[kv.first] = p;
        }
        if (entry && graphics_ && has_sample_mask_) {
            const std::string sp = tmp_expr(
                "call ptr @aurora.stage_out(i32 " +
                std::to_string(sample_mask_offset_) + ")");
            emit_line("store i32 -1, ptr " + sp + ", align 4");
        }
        for (const auto& kv : f.vars) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Pointer) continue;  // set up above
            if (ptrs_.count(kv.first)) continue;  // pointer aggregate set up above
            Ptr p;
            p.var_id = kv.first;
            p.cur_type = vt->elem;
            if (is_empty_aggregate_type(vt->elem)) {
                p.space = Ptr::Space::Function;
                p.llvm = alloca_names_.at(kv.first);
                ptrs_[kv.first] = p;
                continue;
            }
            if (pt->kind == Type::Coop) {
                p.space = Ptr::Space::Coop;
                p.coop_tile = coop_var_tiles_.at(kv.first);
            } else if (pt->kind == Type::Vector ||
                       pt->kind == Type::Matrix ||
                       pt->kind == Type::Array ||
                       pt->kind == Type::Struct) {
                p.space = Ptr::Space::Function;
                p.scalars = aggregate_slots_.at(kv.first);
            } else {
                p.space = Ptr::Space::Function;
                p.llvm = alloca_names_.at(kv.first);
            }
            ptrs_[kv.first] = p;
        }
        // Pointer phi operands from module-level descriptor variables are
        // materialised once in the entry prologue so the phi itself only
        // emits SSA phi instructions.
        for (uint32_t id : pointer_phi_operands_) {
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || pit->second.pointer_var) continue;
            if (pit->second.pointer_value_ready) continue;
            if (pit->second.space != Ptr::Space::Storage &&
                pit->second.space != Ptr::Space::Shared)
                continue;
            if (!materialize_pointer_value(id, &pit->second, error))
                return false;
        }
        // Pointer-valued variables with a non-null initializer (a module
        // scope OpVariable) are stored after every global descriptor pointer
        // slot has been materialised.
        auto init_pointer_var = [&](uint32_t id, const Variable& v) -> bool {
            if (!v.initializer || pointer_constant_null(v.initializer))
                return true;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) return true;
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || !pit->second.pointer_var) return true;
            std::string addr, base, end, wg;
            if (!pointer_value_components(v.initializer, vt->elem, &addr,
                                          &base, &end, &wg, error))
                return false;
            return store_pointer_var_slots(pit->second, addr, base, end, wg,
                                           error);
        };
        for (const auto& kv : f.vars)
            if (!init_pointer_var(kv.first, kv.second)) return false;
        for (const auto& kv : variables_)
            if (!init_pointer_var(kv.first, kv.second)) return false;
        return true;
    }

    std::string Frontend::zero_literal(const std::string& ty) {
        if (ty == "float") return "0.000000e+00";
        if (ty == "double") return "0.000000e+00";
        if (ty == "i1") return "false";
        return "0";
    }

    bool Frontend::produces_result(uint16_t op) {
        switch (op) {
            case OpUndef:
            case OpLoad:
            case OpAccessChain:
            case OpInBoundsAccessChain:
            case OpPtrAccessChain:
            case OpInBoundsPtrAccessChain:
            case OpArrayLength:
            case OpPtrEqual:
            case OpPtrNotEqual:
            case OpPtrDiff:
            case OpCopyObject:
            case OpCopyLogical:
            case OpExpectKHR:
            case OpCompositeConstruct:
            case OpCompositeConstructReplicateEXT:
            case OpCompositeExtract:
            case OpCompositeInsert:
            case OpVectorShuffle:
            case OpVectorExtractDynamic:
            case OpVectorInsertDynamic:
            case OpTranspose:
            case OpOuterProduct:
            case OpMatrixTimesScalar:
            case OpVectorTimesScalar:
            case OpMatrixTimesVector:
            case OpVectorTimesMatrix:
            case OpMatrixTimesMatrix:
            case OpDot:
            case OpFunctionCall:
            case OpSelect:
            case OpIAdd: case OpFAdd: case OpISub: case OpFSub:
            case OpIMul: case OpFMul: case OpUDiv: case OpSDiv:
            case OpFDiv: case OpUMod: case OpSRem: case OpSMod:
            case OpFRem: case OpShiftLeftLogical:
            case OpShiftRightLogical: case OpShiftRightArithmetic:
            case OpBitwiseAnd: case OpBitwiseOr: case OpBitwiseXor:
            case OpLogicalAnd: case OpLogicalOr: case OpLogicalNot:
            case OpAll: case OpAny:
            case OpLogicalEqual: case OpLogicalNotEqual:
            case OpIEqual: case OpINotEqual:
            case OpUGreaterThan: case OpSGreaterThan:
            case OpUGreaterThanEqual: case OpSGreaterThanEqual:
            case OpULessThan: case OpSLessThan:
            case OpULessThanEqual: case OpSLessThanEqual:
            case OpFOrdEqual: case OpFUnordEqual:
            case OpFOrdNotEqual: case OpFUnordNotEqual:
            case OpFOrdLessThan: case OpFUnordLessThan:
            case OpFOrdGreaterThan: case OpFUnordGreaterThan:
            case OpFOrdLessThanEqual: case OpFUnordLessThanEqual:
            case OpFOrdGreaterThanEqual: case OpFUnordGreaterThanEqual:
            case OpIsNan: case OpIsInf: case OpIsFinite:
            case OpIsNormal: case OpSignBitSet:
            case OpFMod:
            case OpNot: case OpSNegate: case OpFNegate:
            case OpBitFieldInsert: case OpBitFieldSExtract:
            case OpBitFieldUExtract: case OpBitReverse: case OpBitCount:
            case OpIAddCarry: case OpISubBorrow:
            case OpUMulExtended: case OpSMulExtended:
            case OpDPdx: case OpDPdy: case OpFwidth:
            case OpDPdxFine: case OpDPdyFine: case OpFwidthFine:
            case OpDPdxCoarse: case OpDPdyCoarse: case OpFwidthCoarse:
            case OpConvertFToU: case OpConvertFToS:
            case OpConvertSToF: case OpConvertUToF:
            case OpBitcast: case OpFConvert: case OpSConvert: case OpUConvert:
            case OpConvertUToPtr: case OpConvertPtrToU:
            case OpPhi:
            case OpIsHelperInvocationEXT:
            case OpSDot: case OpUDot: case OpSUDot:
            case OpSDotAccSat: case OpUDotAccSat: case OpSUDotAccSat:
            case OpCooperativeMatrixLoadKHR:
            case OpCooperativeMatrixMulAddKHR:
            case OpCooperativeMatrixLengthKHR:
            case OpExtInst:
            case OpImage:
            case OpSampledImage:
            case OpImageTexelPointer:
            case OpImageRead:
            case OpImageQuerySize:
            case OpImageQuerySizeLod:
            case OpImageQueryLod:
            case OpImageQueryLevels:
            case OpImageQuerySamples:
            case OpImageFetch:
            case OpImageGather:
            case OpImageDrefGather:
            case OpImageSampleImplicitLod:
            case OpImageSampleExplicitLod:
            case OpImageSampleDrefImplicitLod:
            case OpImageSampleDrefExplicitLod:
            case OpImageSampleProjImplicitLod:
            case OpImageSampleProjExplicitLod:
            case OpImageSampleProjDrefImplicitLod:
            case OpImageSampleProjDrefExplicitLod:
            case OpAtomicLoad:
            case OpAtomicExchange:
            case OpAtomicCompareExchange:
            case OpAtomicCompareExchangeWeak:
            case OpAtomicIIncrement:
            case OpAtomicIDecrement:
            case OpAtomicIAdd:
            case OpAtomicISub:
            case OpAtomicSMin:
            case OpAtomicUMin:
            case OpAtomicSMax:
            case OpAtomicUMax:
            case OpAtomicAnd:
            case OpAtomicOr:
            case OpAtomicXor:
            case OpAtomicFAddEXT:
            case OpAtomicFMinEXT:
            case OpAtomicFMaxEXT:
            case OpAtomicFlagTestAndSet:
            case OpGroupNonUniformElect:
            case OpGroupNonUniformAll:
            case OpGroupNonUniformAny:
            case OpGroupNonUniformAllEqual:
            case OpGroupNonUniformBroadcast:
            case OpGroupNonUniformBroadcastFirst:
            case OpGroupNonUniformBallot:
            case OpGroupNonUniformInverseBallot:
            case OpGroupNonUniformBallotBitExtract:
            case OpGroupNonUniformBallotBitCount:
            case OpGroupNonUniformBallotFindLSB:
            case OpGroupNonUniformBallotFindMSB:
            case OpGroupNonUniformShuffle:
            case OpGroupNonUniformShuffleXor:
            case OpGroupNonUniformShuffleUp:
            case OpGroupNonUniformShuffleDown:
            case OpGroupNonUniformIAdd:
            case OpGroupNonUniformFAdd:
            case OpGroupNonUniformIMul:
            case OpGroupNonUniformFMul:
            case OpGroupNonUniformSMin:
            case OpGroupNonUniformUMin:
            case OpGroupNonUniformFMin:
            case OpGroupNonUniformSMax:
            case OpGroupNonUniformUMax:
            case OpGroupNonUniformFMax:
            case OpGroupNonUniformBitwiseAnd:
            case OpGroupNonUniformBitwiseOr:
            case OpGroupNonUniformBitwiseXor:
            case OpGroupNonUniformLogicalAnd:
            case OpGroupNonUniformLogicalOr:
            case OpGroupNonUniformLogicalXor:
            case OpGroupNonUniformQuadBroadcast:
            case OpGroupNonUniformQuadSwap:
            case OpGroupNonUniformRotateKHR:
                return true;
            default:
                return false;
        }
    }

    // A phi may textually precede the value defined on its backedge.  When
    // such a value is later emitted under an internal %g name, give it the
    // canonical %v<id> name the phi already references.
    bool Frontend::alias_forward_result(uint32_t id, std::string* error) {
        if (!forward_ids_.count(id)) return true;
        auto pit = ptrs_.find(id);
        if (pit != ptrs_.end() && !pit->second.pointer_var &&
            pit->second.space != Ptr::Space::Physical) {
            Ptr& p = pit->second;
            if (p.space == Ptr::Space::Storage ||
                p.space == Ptr::Space::Shared) {
                if (!materialize_pointer_value(id, &p, error)) return false;
            } else if (!p.pointer_value_ready) {
                if (!materialize_pointer_value(id, &p, error)) return false;
            }
            auto alias_field = [&](std::string& field, const char* suffix,
                                   const char* ty) {
                if (field.empty()) return;
                const std::string alias =
                    pointer_component_name(id, suffix);
                if (field == alias) return;
                if (field[0] == '%') {
                    emit_line(alias + " = add " + ty + " " + field + ", 0");
                    field = alias;
                }
            };
            if (p.space == Ptr::Space::Storage) {
                alias_field(p.val_addr, "addr", "i64");
                if (opts_.robust_buffer_access) {
                    alias_field(p.val_base, "base", "i64");
                    alias_field(p.val_end, "end", "i64");
                }
            } else if (p.space == Ptr::Space::Shared) {
                alias_field(p.val_wg, "wg", "i32");
            }
        }
        auto it = values_.find(id);
        if (it == values_.end()) return true;
        Emitted& e = it->second;
        if (e.coop || e.is_vector()) return true;
        if (e.text.size() < 2 || e.text[0] != '%' || e.text[1] != 'g')
            return true;
        const std::string alias = "%v" + std::to_string(id);
        if (e.ty == "float")
            emit_line(alias + " = fadd float " + e.text + ", 0.0");
        else if (e.ty == "i16" || e.ty == "i32" || e.ty == "i64")
            emit_line(alias + " = add " + e.ty + " " + e.text + ", 0");
        else
            return true;
        e.text = alias;
        return true;
    }

    uint32_t Frontend::alloc_coop_tile() {
        // One 32-bit shared slot per matrix element: a 16x16 tile is 1 KiB.
        smem_bytes_ = (smem_bytes_ + 15) & ~15u;
        const uint32_t tile = smem_bytes_;
        smem_bytes_ += 16 * 16 * 4;
        return tile;
    }

    // ----- operands and constants -----------------------------------------
    // Format a float as an LLVM textual constant.  LLVM 18 requires the
    // decimal to round-trip to the exact binary32 value, so print enough
    // digits (%.9e is insufficient for values such as 1/255) and make sure
    // the result reads as a floating constant ("1" would be an integer
    // literal).
    std::string Frontend::float_literal_bits(uint32_t bits) {
        const uint32_t exp = (bits >> 23) & 0xFFu;
        if (exp == 0xFFu) {
            // LLVM textual IR accepts exact hexadecimal double literals for
            // float constants; map binary32 inf/NaN to the equivalent
            // binary64 bit pattern (preserving sign and payload) so NaN and
            // infinity constants do not print as invalid "nan"/"inf" tokens.
            const uint64_t dbits =
                (static_cast<uint64_t>(bits >> 31) << 63) |
                (static_cast<uint64_t>(0x7FFu) << 52) |
                (static_cast<uint64_t>(bits & 0x7FFFFFu) << 29);
            char hbuf[32];
            std::snprintf(hbuf, sizeof hbuf, "0x%016llx",
                          static_cast<unsigned long long>(dbits));
            return std::string(hbuf);
        }
        float f;
        std::memcpy(&f, &bits, 4);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", static_cast<double>(f));
        std::string s(buf);
        if (s.find('.') == std::string::npos &&
            s.find('e') == std::string::npos &&
            s.find('E') == std::string::npos)
            s += ".0";
        return s;
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
