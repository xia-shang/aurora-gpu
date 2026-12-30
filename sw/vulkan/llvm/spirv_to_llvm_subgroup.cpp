// Subgroup operation lowering and lane-mask helpers.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::is_subgroup_mask_builtin(uint32_t b) {
        return b == BuiltInSubgroupEqMask || b == BuiltInSubgroupGeMask ||
               b == BuiltInSubgroupGtMask || b == BuiltInSubgroupLeMask ||
               b == BuiltInSubgroupLtMask;
    }

    // Wave32 subgroup local invocation id (0..31).  Explicitly masking the
    // raw lane-id intrinsic lets LLVM prove the range for shifts and switches
    // (e.g. gl_SubgroupInvocationID / 32 is always 0).
    std::string Frontend::subgroup_local_id_expr() {
        const std::string raw =
            tmp_expr("call i32 @aurora.subgroup_local_id()");
        return tmp_expr("and i32 " + raw + ", 31");
    }

    bool Frontend::subgroup_mask_component(uint32_t builtin, uint32_t comp,
                                 Emitted* out, std::string* error) {
        Emitted e;
        e.ty = "i32";
        e.uniform = false;
        if (comp != 0) {
            e.integer_constant = true;
            e.integer = 0;
            e.text = "0";
            *out = e;
            return true;
        }
        const std::string lane =
            subgroup_local_id_expr();
        auto mask_lt = [&]() -> std::string {
            const std::string shifted =
                tmp_expr("shl i32 1, " + lane);
            return tmp_expr("sub i32 " + shifted + ", 1");
        };
        auto mask_le = [&]() -> std::string {
            const std::string allones = tmp_expr("sub i32 0, 1");
            const std::string plus1 =
                tmp_expr("add i32 " + lane + ", 1");
            const std::string shamt =
                tmp_expr("and i32 " + plus1 + ", 31");
            const std::string shifted =
                tmp_expr("shl i32 1, " + shamt);
            const std::string le = tmp_expr("sub i32 " + shifted + ", 1");
            const std::string is31 =
                tmp_expr("icmp eq i32 " + lane + ", 31");
            return tmp_expr("select i1 " + is31 + ", i32 " + allones +
                            ", i32 " + le);
        };
        switch (builtin) {
            case BuiltInSubgroupEqMask:
                e.text = tmp_expr("shl i32 1, " + lane);
                break;
            case BuiltInSubgroupLtMask:
                e.text = mask_lt();
                break;
            case BuiltInSubgroupLeMask:
                e.text = mask_le();
                break;
            case BuiltInSubgroupGtMask: {
                const std::string le = mask_le();
                const std::string plus1 = tmp_expr("add i32 " + le + ", 1");
                e.text = tmp_expr("sub i32 0, " + plus1);
                break;
            }
            case BuiltInSubgroupGeMask: {
                const std::string shifted = tmp_expr("shl i32 1, " + lane);
                e.text = tmp_expr("sub i32 0, " + shifted);
                break;
            }
            default:
                return fail(error, "not a subgroup mask builtin");
        }
        *out = e;
        return true;
    }

    bool Frontend::subgroup_bool_bits(const Emitted& v, Emitted* out,
                            std::string* error) {
        if (v.is_vector() || v.is_matrix() || v.ty != "i1")
            return fail(error, "subgroup vote/ballot operand must be bool");
        out->ty = "i32";
        out->uniform = v.uniform;
        if (v.integer_constant) {
            out->integer_constant = true;
            out->integer = v.integer ? 1 : 0;
            out->text = out->integer ? "1" : "0";
            return true;
        }
        out->text =
            tmp_expr("select i1 " + v.text + ", i32 1, i32 0");
        return true;
    }

    bool Frontend::subgroup_value_bits_typed(const Emitted& v, const Type* t,
                                   Emitted* out, std::string* error) {
        if (t && t->kind == Type::Int && t->width < 32) {
            if (v.is_vector() || v.is_matrix())
                return fail(error, "subgroup scalar operand required");
            if (v.ty != "i32" && v.ty != "i8" && v.ty != "i16")
                return fail(error, "unsupported subgroup integer operand '" +
                                       v.ty + "'");
            std::string text = v.text;
            if (v.ty != "i32")
                text = tmp_expr("zext " + v.ty + " " + text + " to i32");
            if (t->is_signed) {
                const int sh = 32 - static_cast<int>(t->width);
                text = tmp_expr("shl i32 " + text + ", " +
                                std::to_string(sh));
                text = tmp_expr("ashr i32 " + text + ", " +
                                std::to_string(sh));
            } else {
                const uint32_t mask = (1u << t->width) - 1u;
                text = tmp_expr("and i32 " + text + ", " +
                                std::to_string(mask));
            }
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = text;
            return true;
        }
        return subgroup_value_bits(v, out, error);
    }

    bool Frontend::subgroup_value_bits(const Emitted& v, Emitted* out,
                             std::string* error) {
        if (v.is_vector() || v.is_matrix())
            return fail(error, "subgroup scalar operand required (vectors "
                               "are lowered component-wise)");
        if (v.ty == "i1") return subgroup_bool_bits(v, out, error);
        if (v.ty == "i32") {
            *out = v;
            return true;
        }
        if (v.ty == "i8" || v.ty == "i16") {
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = tmp_expr("zext " + v.ty + " " + v.text + " to i32");
            return true;
        }
        if (v.ty == "float") {
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = tmp_expr("bitcast float " + v.text + " to i32");
            return true;
        }
        if (v.ty == "i64" || v.ty == "double")
            return fail(error, "64-bit floating-point subgroup operations are "
                               "not supported (Float64 is not advertised)");
        return fail(error, "unsupported subgroup scalar type '" + v.ty + "'");
    }

    bool Frontend::subgroup_bits_to_type(const Emitted& bits, const Type* rt,
                               Emitted* out, std::string* error) {
        if (!rt) return fail(error, "subgroup result type is unknown");
        out->uniform = bits.uniform;
        if (rt->kind == Type::Bool) {
            if (bits.integer_constant) {
                out->ty = "i1";
                out->integer_constant = true;
                out->integer = bits.integer != 0 ? 1 : 0;
                out->text = out->integer ? "1" : "0";
                return true;
            }
            out->ty = "i1";
            out->text = tmp_expr("icmp ne i32 " + bits.text + ", 0");
            return true;
        }
        if (rt->kind == Type::Int) {
            if (rt->width == 32) {
                out->ty = "i32";
                out->text = bits.text;
                out->integer_constant = bits.integer_constant;
                out->integer = bits.integer;
                return true;
            }
            if (rt->width == 8 || rt->width == 16) {
                const std::string raw_ty = rt->width == 8 ? "i8" : "i16";
                const std::string tr = tmp_expr(
                    "trunc i32 " + bits.text + " to " + raw_ty);
                out->ty = "i32";
                out->text = tmp_expr(
                    std::string(rt->is_signed ? "sext " : "zext ") + raw_ty +
                    " " + tr + " to i32");
                return true;
            }
            if (rt->width == 64 && bits.ty == "i64") {
                out->ty = "i64";
                out->text = bits.text;
                return true;
            }
            return fail(error, "subgroup integer results must be 8/16/32/64-bit");
        }
        if (rt->kind == Type::Float) {
            if (rt->width == 16) {
                // Half values are carried as raw i16 bit patterns.
                out->ty = "i16";
                out->text = tmp_expr("trunc i32 " + bits.text + " to i16");
                return true;
            }
            if (rt->width != 32)
                return fail(error,
                            "subgroup float results must be 16 or 32-bit "
                            "(Float64 is not advertised)");
            out->ty = "float";
            out->text = tmp_expr("bitcast i32 " + bits.text + " to float");
            return true;
        }
        return fail(error, "unsupported subgroup result type");
    }

    bool Frontend::subgroup_is_i64(const Type* t) {
        return t && t->kind == Type::Int && t->width == 64;
    }
    bool Frontend::subgroup_is_f16(const Type* t) {
        return t && t->kind == Type::Float && t->width == 16;
    }

    // Subgroup half conversion uses the exact integer-ALU binary16<->binary32
    // expansion shared with graphics stage I/O instead of the legacy
    // @aurora.f16_to_f32/@aurora.f32_to_f16 intrinsics (F2F.F32/F2F.F16),
    // which the RTL FPU does not implement.  This keeps compute subgroup
    // float16 operations executable on both RefBackend and RTL.
    std::string Frontend::subgroup_f16_to_f32(const std::string& i16_text) {
        const std::string h32 =
            tmp_expr("zext i16 " + i16_text + " to i32");
        const std::string bits = storage_f16_to_f32_bits(h32);
        return tmp_expr("bitcast i32 " + bits + " to float");
    }
    std::string Frontend::subgroup_f32_to_f16(const std::string& f32_text) {
        const std::string bits =
            tmp_expr("bitcast float " + f32_text + " to i32");
        const std::string h32 = storage_f32_to_f16_bits(bits);
        return tmp_expr("trunc i32 " + h32 + " to i16");
    }

    // Split an i64 SSA value into its two 32-bit halves, run the existing
    // 32-bit subgroup shuffle primitive on each half, and reassemble.
    bool Frontend::subgroup_shuffle_i64(const Emitted& value, const std::string& amount,
                              int mode, Emitted* out, std::string* error) {
        if (value.ty != "i64" || value.is_vector() || value.is_matrix())
            return fail(error, "64-bit subgroup shuffle operand must be i64");
        // Keep the low/high pair shuffle inside the backend so its two SHFL
        // words use the reserved scratch window instead of materialising
        // zext/shl/or SSA temporaries under the 23-GPR budget.
        out->ty = "i64";
        out->uniform = false;
        out->text = tmp_expr(
            "call i64 @aurora.subgroup_shfl64(i64 " + value.text + ", i32 " +
            amount + ", i32 " + std::to_string(mode) + ")");
        return true;
    }

    bool Frontend::subgroup_broadcast_first_i64(const Emitted& value, Emitted* out,
                                      std::string* error) {
        if (value.ty != "i64" || value.is_vector() || value.is_matrix())
            return fail(error, "64-bit subgroup broadcast operand must be i64");
        const std::string lo = tmp_expr("trunc i64 " + value.text + " to i32");
        const std::string hi_sh = tmp_expr("lshr i64 " + value.text + ", 32");
        const std::string hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
        const std::string slo = tmp_expr(
            "call i32 @aurora.subgroup_broadcast_first(i32 " + lo + ")");
        const std::string shi = tmp_expr(
            "call i32 @aurora.subgroup_broadcast_first(i32 " + hi + ")");
        const std::string lo64 = tmp_expr("zext i32 " + slo + " to i64");
        const std::string hi64 = tmp_expr("zext i32 " + shi + " to i64");
        const std::string hi_shl = tmp_expr("shl i64 " + hi64 + ", 32");
        out->ty = "i64";
        out->uniform = false;
        out->text = tmp_expr("or i64 " + lo64 + ", " + hi_shl);
        return true;
    }

    bool Frontend::subgroup_scalar_i32(const Emitted& v, const char* what,
                             std::string* text, std::string* error) {
        if (v.is_vector() || v.is_matrix())
            return fail(error, std::string(what) +
                                   " must be a scalar 32-bit integer");
        if (v.ty == "i32") {
            *text = v.text;
            return true;
        }
        if (v.ty == "i8" || v.ty == "i16") {
            *text = tmp_expr("zext " + v.ty + " " + v.text + " to i32");
            return true;
        }
        return fail(error, std::string(what) +
                               " must be a 32-bit integer (got '" + v.ty +
                               "')");
    }

    bool Frontend::subgroup_shuffle_scalar(const Type* rt, const Emitted& value,
                                 const std::string& amount, int mode,
                                 Emitted* out, std::string* error) {
        if (subgroup_is_i64(rt))
            return subgroup_shuffle_i64(value, amount, mode, out, error);
        Emitted vb;
        if (!subgroup_value_bits_typed(value, rt, &vb, error)) return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_shfl(i32 " +
                             vb.text + ", i32 " + amount + ", i32 " +
                             std::to_string(mode) + ")");
        return subgroup_bits_to_type(bits, rt, out, error);
    }

    bool Frontend::subgroup_broadcast_first_scalar(const Type* rt, const Emitted& value,
                                         Emitted* out, std::string* error) {
        if (subgroup_is_i64(rt))
            return subgroup_broadcast_first_i64(value, out, error);
        Emitted vb;
        if (!subgroup_value_bits_typed(value, rt, &vb, error)) return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_broadcast_first(i32 " +
                             vb.text + ")");
        return subgroup_bits_to_type(bits, rt, out, error);
    }

    bool Frontend::subgroup_reduce_scalar(uint16_t op, const Type* elem_rt,
                                const Emitted& value, int group,
                                Emitted* out, std::string* error) {
        namespace sgo = subgroup_ops;
        int opcode = -1;
        bool logical = false, is_float = false;
        switch (op) {
            case OpGroupNonUniformIAdd: opcode = sgo::kAdd; break;
            case OpGroupNonUniformIMul: opcode = sgo::kMul; break;
            case OpGroupNonUniformSMin: opcode = sgo::kSMin; break;
            case OpGroupNonUniformSMax: opcode = sgo::kSMax; break;
            case OpGroupNonUniformUMin: opcode = sgo::kUMin; break;
            case OpGroupNonUniformUMax: opcode = sgo::kUMax; break;
            case OpGroupNonUniformBitwiseAnd: opcode = sgo::kBitwiseAnd; break;
            case OpGroupNonUniformBitwiseOr: opcode = sgo::kBitwiseOr; break;
            case OpGroupNonUniformBitwiseXor: opcode = sgo::kBitwiseXor; break;
            case OpGroupNonUniformFAdd:
                opcode = sgo::kFAdd;
                is_float = true;
                break;
            case OpGroupNonUniformFMul:
                opcode = sgo::kFMul;
                is_float = true;
                break;
            case OpGroupNonUniformFMin:
                opcode = sgo::kFMin;
                is_float = true;
                break;
            case OpGroupNonUniformFMax:
                opcode = sgo::kFMax;
                is_float = true;
                break;
            case OpGroupNonUniformLogicalAnd:
                opcode = sgo::kBitwiseAnd;
                logical = true;
                break;
            case OpGroupNonUniformLogicalOr:
                opcode = sgo::kBitwiseOr;
                logical = true;
                break;
            case OpGroupNonUniformLogicalXor:
                opcode = sgo::kBitwiseXor;
                logical = true;
                break;
            default:
                return fail(error, "unsupported subgroup reduction opcode");
        }
        if (!elem_rt) return fail(error, "subgroup reduction has no type");
        if (logical) {
            if (elem_rt->kind != Type::Bool)
                return fail(error, "logical subgroup reduction requires a "
                                   "bool result");
            if (value.ty != "i1" || value.is_vector())
                return fail(error, "logical subgroup reduction operand must "
                                   "be scalar bool");
        } else if (is_float) {
            if (elem_rt->kind != Type::Float ||
                (elem_rt->width != 16 && elem_rt->width != 32))
                return fail(error, "floating-point subgroup reductions "
                                   "require 16 or 32-bit float (Float64 is "
                                   "not advertised)");
            if (elem_rt->width == 32 &&
                (value.ty != "float" || value.is_vector()))
                return fail(error, "floating-point subgroup reduction "
                                   "operand must be scalar float");
            if (elem_rt->width == 16 &&
                (value.ty != "i16" || value.is_vector()))
                return fail(error, "16-bit floating-point subgroup reduction "
                                   "operand must be scalar float16");
        } else if (elem_rt->kind == Type::Int && elem_rt->width == 64) {
            if (value.ty != "i64" || value.is_vector())
                return fail(error, "64-bit subgroup reduction operand must "
                                   "be scalar i64");
            Emitted bits;
            bits.ty = "i64";
            bits.uniform = false;
            bits.text = tmp_expr(
                "call i64 @aurora.subgroup_reduce64(i64 " + value.text +
                ", i32 " + std::to_string(opcode) + ", i32 " +
                std::to_string(group) + ")");
            out->ty = "i64";
            out->uniform = bits.uniform;
            out->text = bits.text;
            return true;
        } else {
            if (elem_rt->kind != Type::Int ||
                (elem_rt->width != 8 && elem_rt->width != 16 &&
                 elem_rt->width != 32))
                return fail(error, "integer subgroup reductions are "
                                   "supported for 8/16/32/64-bit integers");
        }
        if (!logical && !is_float && group != 0 &&
            elem_rt->kind == Type::Int &&
            (elem_rt->width == 8 || elem_rt->width == 16) &&
            (opcode == sgo::kSMin || opcode == sgo::kSMax)) {
            const bool is_min = opcode == sgo::kSMin;
            if (elem_rt->width == 8)
                opcode = is_min ? sgo::kSMin8 : sgo::kSMax8;
            else
                opcode = is_min ? sgo::kSMin16 : sgo::kSMax16;
        }
        if (is_float && elem_rt->width == 16) {
            // Half values are raw i16 bits: widen to f32 for the shared
            // 32-bit float reduction path, then round back to half.  Use the
            // integer-ALU conversion (no F2F.F16/F2F.F32) so compute
            // subgroups execute identically on RTL, which has no FP16
            // conversion unit.
            const std::string f32 = subgroup_f16_to_f32(value.text);
            const std::string bits32 =
                tmp_expr("bitcast float " + f32 + " to i32");
            const std::string resbits = tmp_expr(
                "call i32 @aurora.subgroup_reduce(i32 " + bits32 +
                ", i32 " + std::to_string(opcode) + ", i32 " +
                std::to_string(group) + ")");
            const std::string rf =
                tmp_expr("bitcast i32 " + resbits + " to float");
            out->ty = "i16";
            out->uniform = false;
            out->text = subgroup_f32_to_f16(rf);
            return true;
        }
        Emitted vb;
        if (!subgroup_value_bits_typed(value, elem_rt, &vb, error))
            return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_reduce(i32 " +
                             vb.text + ", i32 " + std::to_string(opcode) +
                             ", i32 " + std::to_string(group) + ")");
        return subgroup_bits_to_type(bits, elem_rt, out, error);
    }

    bool Frontend::subgroup_insn(const Insn& ins, std::string* error) {
        if (graphics_)
            return fail(error,
                        "SPIR-V subgroup operations are only supported in "
                        "compute shaders (the subgroup mapping is one 32-lane "
                        "wave per subgroup)");
        if (ins.args.size() < 3)
            return fail(error, "malformed subgroup operation");
        const uint16_t op = ins.op;
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "subgroup operation has an unknown type");
        uint32_t scope = 0;
        if (!constant_u32(ins.args[2], &scope))
            return fail(error, "subgroup operation scope must be a constant");
        if (scope != ScopeSubgroup)
            return fail(error,
                        "subgroup operation scope " + std::to_string(scope) +
                            " is not supported (Scope must be Subgroup(3))");
        if (env_.version() < kSpirvVersion13)
            return fail(error,
                        "GroupNonUniform operations require SPIR-V 1.3 or "
                        "later (Vulkan 1.1 subgroup environment)");
        if (!env_.has_capability(CapGroupNonUniform) &&
            !(op == OpGroupNonUniformRotateKHR &&
              env_.has_capability(CapGroupNonUniformRotateKHR)))
            return fail(error,
                        "subgroup operation requires SPIR-V capability "
                        "GroupNonUniform");

        auto need_args = [&](size_t n) -> bool {
            if (ins.args.size() != n)
                return fail(error, "malformed subgroup operation (opcode " +
                                       std::to_string(op) + ", expected " +
                                       std::to_string(n) + " operands)");
            return true;
        };

        switch (op) {
            case OpGroupNonUniformElect: {
                if (!need_args(3)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformElect result must "
                                       "be bool");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("call i1 @aurora.subgroup_elect()");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformAll:
            case OpGroupNonUniformAny: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformAll/Any result must "
                                       "be bool");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                Emitted bits;
                if (!subgroup_bool_bits(v, &bits, error)) return false;
                const char* fn = op == OpGroupNonUniformAll
                                     ? "@aurora.subgroup_all"
                                     : "@aurora.subgroup_any";
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr(std::string("call i1 ") + fn + "(i32 " +
                                  bits.text + ")");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformAllEqual: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformAllEqual result must "
                                       "be bool");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                // The result is bool; recover the operand's declared type to
                // distinguish float16 from int16 and to select the 64-bit
                // integer equality path.
                const Type* vt = type_of(value_type_id(ins.args[3]));
                const Type* et = vt;
                if (vt && vt->kind == Type::Vector)
                    et = type_of(vt->elem);
                auto scalar_equal = [&](const Emitted& c, Emitted* out) -> bool {
                    if (subgroup_is_i64(et) ||
                        (et == nullptr && c.ty == "i64")) {
                        if (c.ty != "i64" || c.is_vector())
                            return fail(error, "64-bit subgroup allEqual "
                                               "operand must be i64");
                        Emitted e;
                        e.ty = "i1";
                        e.uniform = false;
                        e.text = tmp_expr(
                            "call i1 @aurora.subgroup_all_equal64(i64 " +
                            c.text + ")");
                        *out = e;
                        return true;
                    }
                    Emitted bits;
                    if (subgroup_is_f16(et)) {
                        if (c.ty != "i16" || c.is_vector())
                            return fail(error, "float16 subgroup allEqual "
                                               "operand must be float16");
                        const std::string f = subgroup_f16_to_f32(c.text);
                        bits.ty = "i32";
                        bits.uniform = false;
                        bits.text =
                            tmp_expr("bitcast float " + f + " to i32");
                        Emitted e;
                        e.ty = "i1";
                        e.uniform = false;
                        e.text = tmp_expr(
                            "call i1 @aurora.subgroup_all_equal(i32 " +
                            bits.text + ", i32 1)");
                        *out = e;
                        return true;
                    }
                    if (!subgroup_value_bits(c, &bits, error)) return false;
                    const int is_float = c.ty == "float" ? 1 : 0;
                    Emitted e;
                    e.ty = "i1";
                    e.uniform = false;
                    e.text = tmp_expr("call i1 @aurora.subgroup_all_equal(i32 " +
                                      bits.text + ", i32 " +
                                      std::to_string(is_float) + ")");
                    *out = e;
                    return true;
                };
                if (v.is_vector()) {
                    if (v.comps.empty())
                        return fail(error, "empty vector in subgroup allEqual");
                    Emitted acc;
                    // Reuse identical component evaluations (splat vectors and
                    // constants) so a 4-component AllEqual does not duplicate
                    // four identical lane-vote sequences and inflate GPR
                    // pressure.
                    std::map<std::string, Emitted> equal_cache;
                    for (size_t k = 0; k < v.comps.size(); ++k) {
                        const std::string key =
                            v.comps[k].ty + ":" + v.comps[k].text;
                        auto kit = equal_cache.find(key);
                        Emitted part;
                        if (kit != equal_cache.end()) {
                            part = kit->second;
                        } else {
                            if (!scalar_equal(v.comps[k], &part)) return false;
                            equal_cache.emplace(key, part);
                        }
                        if (k == 0) {
                            acc = part;
                        } else {
                            Emitted comb;
                            comb.ty = "i1";
                            comb.uniform = false;
                            comb.text = tmp_expr(
                                "and i1 " + acc.text + ", " + part.text);
                            acc = comb;
                        }
                    }
                    values_[result_id] = acc;
                    return true;
                }
                Emitted e;
                if (!scalar_equal(v, &e)) return false;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallot: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Vector || rt->count != 4)
                    return fail(error, "OpGroupNonUniformBallot result must "
                                       "be a four-component uint vector");
                const Type* et = type_of(rt->elem);
                if (!et || et->kind != Type::Int || et->width != 32)
                    return fail(error, "OpGroupNonUniformBallot result "
                                       "component must be 32-bit integer");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                Emitted bits;
                if (!subgroup_bool_bits(v, &bits, error)) return false;
                Emitted out;
                out.ty = "i32";
                out.uniform = false;
                Emitted c0;
                c0.ty = "i32";
                c0.uniform = false;
                c0.text = tmp_expr("call i32 @aurora.subgroup_ballot(i32 " +
                                   bits.text + ")");
                out.comps.push_back(c0);
                for (int c = 1; c < 4; ++c) {
                    Emitted z;
                    z.ty = "i32";
                    z.uniform = true;
                    z.integer_constant = true;
                    z.integer = 0;
                    z.text = "0";
                    out.comps.push_back(z);
                }
                values_[result_id] = out;
                return true;
            }
            case OpGroupNonUniformInverseBallot: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformInverseBallot result "
                                       "must be bool");
                Emitted b;
                if (!operand(ins.args[3], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformInverseBallot "
                                       "operand must be a four-component "
                                       "uint vector");
                const std::string lane =
                    subgroup_local_id_expr();
                const std::string shifted =
                    tmp_expr("lshr i32 " + b.comp(0).text + ", " + lane);
                const std::string bit = tmp_expr("and i32 " + shifted + ", 1");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("icmp ne i32 " + bit + ", 0");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotBitExtract: {
                if (!need_args(5)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformBallotBitExtract "
                                       "result must be bool");
                Emitted b, idx;
                if (!operand(ins.args[3], &b, error) ||
                    !operand(ins.args[4], &idx, error))
                    return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotBitExtract "
                                       "ballot operand must be a uvec4");
                std::string itext;
                if (!subgroup_scalar_i32(idx, "BallotBitExtract index", &itext,
                                         error))
                    return false;
                // Wave32: one subgroup is covered by component 0; the upper
                // three words of a valid ballot are zero.  Masking the index
                // to 5 bits leaves out-of-range indices undefined per SPIR-V.
                const std::string sh = tmp_expr("and i32 " + itext + ", 31");
                const std::string shifted = tmp_expr(
                    "lshr i32 " + b.comp(0).text + ", " + sh);
                const std::string bit =
                    tmp_expr("and i32 " + shifted + ", 1");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("icmp ne i32 " + bit + ", 0");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotBitCount: {
                if (!need_args(5)) return false;
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "OpGroupNonUniformBallotBitCount "
                                       "result must be 32-bit integer");
                const uint32_t group = ins.args[3];
                if (group > 2)
                    return fail(error,
                                "OpGroupNonUniformBallotBitCount group "
                                "operation " +
                                    std::to_string(group) +
                                    " is not supported (Reduce, InclusiveScan "
                                    "and ExclusiveScan only)");
                Emitted b;
                if (!operand(ins.args[4], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotBitCount "
                                       "ballot operand must be a uvec4");
                auto popc = [&](const std::string& x) -> std::string {
                    return tmp_expr("call i32 @aurora.popc(i32 " + x + ")");
                };
                std::string result;
                if (group == 0) {
                    // Wave32 subgroup: only the 32 bits of component 0 are
                    // inside the subgroup; upper ballot words are zero.
                    result = popc(b.comp(0).text);
                } else {
                    const std::string lane =
                        subgroup_local_id_expr();
                    std::string mask;
                    if (group == 2) {
                        const std::string shifted =
                            tmp_expr("shl i32 1, " + lane);
                        mask = tmp_expr("sub i32 " + shifted + ", 1");
                    } else {
                        const std::string allones = tmp_expr("sub i32 0, 1");
                        const std::string plus1 =
                            tmp_expr("add i32 " + lane + ", 1");
                        const std::string shamt =
                            tmp_expr("and i32 " + plus1 + ", 31");
                        const std::string shifted =
                            tmp_expr("shl i32 1, " + shamt);
                        const std::string le =
                            tmp_expr("sub i32 " + shifted + ", 1");
                        const std::string is31 =
                            tmp_expr("icmp eq i32 " + lane + ", 31");
                        mask = tmp_expr("select i1 " + is31 + ", i32 " +
                                        allones + ", i32 " + le);
                    }
                    const std::string masked =
                        tmp_expr("and i32 " + b.comp(0).text + ", " + mask);
                    result = popc(masked);
                }
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = result;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotFindLSB:
            case OpGroupNonUniformBallotFindMSB: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "OpGroupNonUniformBallotFindLSB/MSB "
                                       "result must be 32-bit integer");
                Emitted b;
                if (!operand(ins.args[3], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotFindLSB/MSB "
                                       "ballot operand must be a uvec4");
                std::string res;
                const std::string b0 = b.comp(0).text;
                if (op == OpGroupNonUniformBallotFindLSB) {
                    // ctz(0) is 32 in AISA; map only that out-of-range value
                    // to the SPIR-V-required -1 without a lane-varying select.
                    const std::string c = tmp_expr(
                        "call i32 @aurora.ctz(i32 " + b0 + ")");
                    const std::string low =
                        tmp_expr("and i32 " + c + ", 31");
                    const std::string hi =
                        tmp_expr("lshr i32 " + c + ", 5");
                    res = tmp_expr("sub i32 " + low + ", " + hi);
                } else {
                    // clz(0) is 32, so 31 - clz(0) is the required -1.
                    const std::string clz = tmp_expr(
                        "call i32 @aurora.clz(i32 " + b0 + ")");
                    res = tmp_expr("sub i32 31, " + clz);
                }
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = res;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBroadcast:
            case OpGroupNonUniformBroadcastFirst:
            case OpGroupNonUniformShuffle:
            case OpGroupNonUniformShuffleXor:
            case OpGroupNonUniformShuffleUp:
            case OpGroupNonUniformShuffleDown:
            case OpGroupNonUniformQuadBroadcast:
            case OpGroupNonUniformQuadSwap: {
                const bool first = op == OpGroupNonUniformBroadcastFirst;
                if (!need_args(first ? 4 : 5)) return false;
                Emitted value;
                if (!operand(ins.args[3], &value, error)) return false;
                int mode = 0;
                std::string amount;
                if (op == OpGroupNonUniformShuffleXor ||
                    op == OpGroupNonUniformQuadSwap)
                    mode = 1;
                else if (op == OpGroupNonUniformShuffleUp)
                    mode = 2;
                else if (op == OpGroupNonUniformShuffleDown)
                    mode = 3;
                if (op == OpGroupNonUniformQuadSwap) {
                    uint32_t dir = 0;
                    if (!constant_u32(ins.args[4], &dir))
                        return fail(error, "OpGroupNonUniformQuadSwap "
                                           "Direction must be a constant 0..2");
                    if (dir > 2)
                        return fail(error, "OpGroupNonUniformQuadSwap "
                                           "Direction " +
                                               std::to_string(dir) +
                                               " is not supported (0..2)");
                    // Horizontal = XOR 1, vertical = XOR 2, diagonal = XOR 3.
                    amount = std::to_string(dir == 0 ? 1u : dir == 1 ? 2u : 3u);
                } else if (op == OpGroupNonUniformQuadBroadcast) {
                    Emitted id;
                    if (!operand(ins.args[4], &id, error)) return false;
                    std::string itext;
                    if (!subgroup_scalar_i32(id, "QuadBroadcast index", &itext,
                                             error))
                        return false;
                    const std::string lane =
                        subgroup_local_id_expr();
                    const std::string hi = tmp_expr("lshr i32 " + lane + ", 2");
                    const std::string base =
                        tmp_expr("shl i32 " + hi + ", 2");
                    const std::string qid =
                        tmp_expr("and i32 " + itext + ", 3");
                    amount = tmp_expr("or i32 " + base + ", " + qid);
                } else if (!first && op != OpGroupNonUniformBroadcastFirst) {
                    Emitted amt;
                    if (!operand(ins.args[4], &amt, error)) return false;
                    if (!subgroup_scalar_i32(amt,
                                             op == OpGroupNonUniformBroadcast
                                                 ? "Broadcast id"
                                                 : "Shuffle source index",
                                             &amount, error))
                        return false;
                }
                if (rt->kind == Type::Vector) {
                    if (!value.is_vector() || value.count() != rt->count)
                        return fail(error, "subgroup vector shuffle/broadcast "
                                           "operand width mismatch");
                    const Type* et = type_of(rt->elem);
                    Emitted out;
                    out.ty = promoted_ty(*et);
                    out.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (op == OpGroupNonUniformBroadcastFirst) {
                            if (!subgroup_broadcast_first_scalar(
                                    et, value.comp(c), &ce, error))
                                return false;
                        } else {
                            if (!subgroup_shuffle_scalar(
                                    et, value.comp(c), amount, mode, &ce,
                                    error))
                                return false;
                        }
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                Emitted e;
                if (op == OpGroupNonUniformBroadcastFirst) {
                    if (!subgroup_broadcast_first_scalar(rt, value, &e, error))
                        return false;
                } else {
                    if (!subgroup_shuffle_scalar(rt, value, amount, mode, &e,
                                                 error))
                        return false;
                }
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformRotateKHR: {
                if (ins.args.size() != 5 && ins.args.size() != 6)
                    return fail(error,
                                "OpGroupNonUniformRotateKHR expects 5 or 6 "
                                "operands");
                if (!env_.has_capability(CapGroupNonUniformRotateKHR))
                    return fail(error,
                                "OpGroupNonUniformRotateKHR requires SPIR-V "
                                "capability GroupNonUniformRotateKHR");
                uses_subgroup_rotate_ = true;
                Emitted value;
                if (!operand(ins.args[3], &value, error)) return false;
                Emitted delta_v;
                if (!operand(ins.args[4], &delta_v, error)) return false;
                std::string delta;
                if (!subgroup_scalar_i32(delta_v, "Rotate delta", &delta,
                                         error))
                    return false;
                const std::string lane = subgroup_local_id_expr();
                const std::string sum =
                    tmp_expr("add i32 " + lane + ", " + delta);
                std::string source;
                if (ins.args.size() == 6) {
                    uint32_t cluster = 0;
                    if (!constant_u32(ins.args[5], &cluster))
                        return fail(error,
                                    "OpGroupNonUniformRotateKHR ClusterSize "
                                    "must be a compile-time constant");
                    if (cluster == 0 ||
                        (cluster & (cluster - 1u)) != 0)
                        return fail(error,
                                    "OpGroupNonUniformRotateKHR ClusterSize " +
                                        std::to_string(cluster) +
                                        " must be a non-zero power of two");
                    uses_subgroup_rotate_clustered_ = true;
                    // ClusterSize greater than the wave32 subgroup size is
                    // undefined behavior in SPIR-V; accept it so unreachable
                    // switch arms still compile, and lower it over the full
                    // subgroup.
                    if (cluster >= 32) {
                        source = tmp_expr("and i32 " + sum + ", 31");
                    } else {
                        const uint32_t mask = cluster - 1u;
                        const int32_t keep =
                            static_cast<int32_t>(~mask);
                        const std::string base = tmp_expr(
                            "and i32 " + lane + ", " +
                            std::to_string(keep));
                        const std::string low = tmp_expr(
                            "and i32 " + sum + ", " +
                            std::to_string(mask));
                        source = tmp_expr("or i32 " + base + ", " + low);
                    }
                } else {
                    // Rotate is defined modulo the wave32 subgroup size:
                    // result lane L reads lane (L + delta) mod 32.
                    source = tmp_expr("and i32 " + sum + ", 31");
                }
                if (rt->kind == Type::Vector) {
                    if (!value.is_vector() || value.count() != rt->count)
                        return fail(error, "subgroup rotate vector operand "
                                           "width mismatch");
                    const Type* et = type_of(rt->elem);
                    if (!et)
                        return fail(error,
                                    "subgroup rotate element type is unknown");
                    Emitted out;
                    out.ty = promoted_ty(*et);
                    out.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (!subgroup_shuffle_scalar(et, value.comp(c), source,
                                                     0, &ce, error))
                            return false;
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                Emitted e;
                if (!subgroup_shuffle_scalar(rt, value, source, 0, &e, error))
                    return false;
                values_[result_id] = e;
                return true;
            }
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
            case OpGroupNonUniformLogicalXor: {
                if (ins.args.size() < 5)
                    return fail(error, "malformed subgroup reduction");
                const uint32_t group = ins.args[3];
                if (group > 2)
                    return fail(error,
                                "subgroup reduction group operation " +
                                    std::to_string(group) +
                                    " is not supported (Reduce, "
                                    "InclusiveScan and ExclusiveScan only)");
                if (ins.args.size() != 5)
                    return fail(error,
                                "clustered/extra-operand subgroup reductions "
                                "are not supported");
                Emitted value;
                if (!operand(ins.args[4], &value, error)) return false;
                if (rt->kind == Type::Vector) {
                    if (!value.is_vector() || value.count() != rt->count)
                        return fail(error, "subgroup vector reduction operand "
                                           "width mismatch");
                    const Type* et = type_of(rt->elem);
                    Emitted out;
                    out.ty = promoted_ty(*et);
                    out.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (!subgroup_reduce_scalar(op, et, value.comp(c),
                                                    static_cast<int>(group),
                                                    &ce, error))
                            return false;
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                Emitted e;
                if (!subgroup_reduce_scalar(op, rt, value,
                                            static_cast<int>(group), &e,
                                            error))
                    return false;
                values_[result_id] = e;
                return true;
            }
            default:
                return fail(error, "unsupported subgroup operation opcode " +
                                       std::to_string(op));
        }
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
