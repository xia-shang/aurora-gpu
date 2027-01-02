// Matrix, dot, function calls, GLSL.std.450, derivatives and instruction dispatch.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::vector_times_scalar(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpVectorTimesScalar");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector)
            return fail(error,
                        "OpVectorTimesScalar result must be a vector");
        Emitted v, s;
        if (!operand(ins.args[2], &v, error) ||
            !operand(ins.args[3], &s, error))
            return false;
        const Type* et = type_of(rt->elem);
        if (!et) return fail(error, "OpVectorTimesScalar has no element type");
        const bool half = et->kind == Type::Float && et->width == 16;
        if (!half && (et->kind != Type::Float || et->width != 32))
            return fail(error, "OpVectorTimesScalar requires 16/32-bit float "
                               "components");
        if (!v.is_vector() || v.count() != rt->count)
            return fail(error,
                        "OpVectorTimesScalar vector width mismatch");
        if (s.is_vector() || s.ty != (half ? "i16" : "float"))
            return fail(error,
                        "OpVectorTimesScalar scalar does not match the "
                        "vector component type");
        for (const Emitted& c : v.comps) {
            if (c.is_vector() || c.ty != (half ? "i16" : "float"))
                return fail(error,
                            "OpVectorTimesScalar vector operand type "
                            "mismatch");
        }
        Emitted out;
        out.ty = half ? "i16" : "float";
        out.uniform = v.uniform && s.uniform;
        for (uint32_t c = 0; c < rt->count; ++c) {
            Emitted ce;
            ce.ty = half ? "i16" : "float";
            ce.uniform = out.uniform;
            if (half) {
                const std::string a = f16_to_f32_value(v.comp(c).text);
                const std::string b = f16_to_f32_value(s.text);
                const std::string r =
                    tmp_expr("fmul float " + a + ", " + b);
                ce.text = f32_to_f16_value(r);
            } else {
                ce.text =
                    tmp_expr("fmul float " + v.comp(c).text + ", " + s.text);
                ce.deriv_uses_flat =
                    v.comp(c).deriv_uses_flat || s.deriv_uses_flat;
                std::string vx, vy, sx, sy;
                if (value_derivative(v.comp(c), false, &vx, error) &&
                    value_derivative(v.comp(c), true, &vy, error) &&
                    value_derivative(s, false, &sx, error) &&
                    value_derivative(s, true, &sy, error)) {
                    const std::string gx0 =
                        tmp_expr("fmul float " + vx + ", " + s.text);
                    const std::string gx1 =
                        tmp_expr("fmul float " + v.comp(c).text + ", " + sx);
                    const std::string gy0 =
                        tmp_expr("fmul float " + vy + ", " + s.text);
                    const std::string gy1 =
                        tmp_expr("fmul float " + v.comp(c).text + ", " + sy);
                    ce.gx = tmp_expr("fadd float " + gx0 + ", " + gx1);
                    ce.gy = tmp_expr("fadd float " + gy0 + ", " + gy1);
                }
            }
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    // ----- matrix arithmetic ----------------------------------------------
    // SPIR-V matrices are column-major: `comps[c*rows + r]` is column c,
    // row r.  All operations scalarise to fmul/fadd SSA; the AISA backend
    // then sees plain float arithmetic (no matrix instruction exists).
    bool Frontend::matrix_math(const Insn& ins, std::string* error) {
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "matrix op has an unknown result type");
        Emitted a, b;
        if (!operand(ins.args[2], &a, error)) return false;
        if (ins.op != OpTranspose)
            if (!operand(ins.args[3], &b, error)) return false;

        auto fmul = [&](const Emitted& x, const Emitted& y) {
            return tmp_expr("fmul float " + x.text + ", " + y.text);
        };
        auto sum_terms = [&](std::vector<std::string> terms) {
            std::string acc = terms.front();
            for (size_t i = 1; i < terms.size(); ++i)
                acc = tmp_expr("fadd float " + acc + ", " + terms[i]);
            return acc;
        };

        if (ins.op == OpTranspose) {
            const uint32_t rows = a.rows;
            const uint32_t cols = a.is_matrix()
                                      ? static_cast<uint32_t>(a.comps.size()) /
                                            (rows ? rows : 1)
                                      : 0;
            if (!a.is_matrix() || rows == 0 || cols == 0)
                return fail(error, "OpTranspose operand is not a matrix");
            if (matrix_rows(result_type) != cols ||
                matrix_cols(result_type) != rows)
                return fail(error, "OpTranspose result shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = cols;  // transposed rows = original columns
            out.ty = a.ty;
            out.uniform = a.uniform;
            for (uint32_t j = 0; j < rows; ++j)
                for (uint32_t i = 0; i < cols; ++i)
                    out.comps.push_back(a.comps[i * rows + j]);
            values_[result_id] = out;
            return true;
        }

        const Type* scalar_t = nullptr;
        if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (col && col->kind == Type::Vector)
                scalar_t = type_of(col->elem);
        } else if (rt->kind == Type::Vector) {
            scalar_t = type_of(rt->elem);
        } else if (rt->kind == Type::Float) {
            scalar_t = rt;
        }
        const bool half_result = scalar_t && scalar_t->kind == Type::Float &&
                                 scalar_t->width == 16;
        auto to_f32_value = [&](Emitted& v) -> bool {
            if (v.is_matrix() || v.is_vector()) {
                v.ty = "float";
                for (Emitted& c : v.comps) {
                    if (c.ty == "i16") {
                        c.text = f16_to_f32_value(c.text);
                        c.ty = "float";
                    } else if (c.ty != "float") {
                        return false;
                    }
                }
            } else if (v.ty == "i16") {
                v.text = f16_to_f32_value(v.text);
                v.ty = "float";
            } else if (v.ty != "float") {
                return false;
            }
            return true;
        };
        const bool lazy_half_mm =
            half_result && ins.op == OpMatrixTimesMatrix;
        auto validate_half_operand = [&](const Emitted& v) -> bool {
            if (v.is_matrix() || v.is_vector()) {
                if (v.comps.empty()) return false;
                for (const Emitted& c : v.comps)
                    if (c.ty != "i16" && c.ty != "float") return false;
                return true;
            }
            return v.ty == "i16" || v.ty == "float";
        };
        if (half_result) {
            if (lazy_half_mm) {
                if (!validate_half_operand(a) ||
                    !validate_half_operand(b))
                    return fail(error, "matrix op half operand type mismatch");
            } else if (!to_f32_value(a) || !to_f32_value(b)) {
                return fail(error, "matrix op half operand type mismatch");
            }
        }
        auto mul_f32 = [&](const Emitted& x, const Emitted& y) -> std::string {
            // Half matrix*matrix converts operands at each dot term so the
            // scalarized operand matrices do not all need widened f32 SSA
            // values live simultaneously; other ops keep the eager widening
            // above (their shapes have enough headroom and benefit from one
            // conversion per component).
            if (lazy_half_mm) {
                const std::string xs =
                    x.ty == "i16" ? f16_to_f32_value(x.text) : x.text;
                const std::string ys =
                    y.ty == "i16" ? f16_to_f32_value(y.text) : y.text;
                return tmp_expr("fmul float " + xs + ", " + ys);
            }
            return fmul(x, y);
        };
        auto store_comp = [&](const std::string& f32_expr, Emitted* ce) {
            if (half_result) {
                ce->ty = "i16";
                ce->text = f32_to_f16_value(f32_expr);
            } else {
                ce->ty = "float";
                ce->text = f32_expr;
            }
        };
        auto dot_f32 = [&](const Emitted& x0, const Emitted& y0,
                           auto&& more) -> std::string {
            std::string acc = mul_f32(x0, y0);
            more([&](const Emitted& x, const Emitted& y) {
                const std::string term = mul_f32(x, y);
                acc = tmp_expr("fadd float " + acc + ", " + term);
            });
            return acc;
        };

        if (ins.op == OpOuterProduct) {
            if (rt->kind != Type::Matrix || !a.is_vector() ||
                !b.is_vector())
                return fail(error,
                            "OpOuterProduct needs two vectors and a matrix "
                            "result");
            const uint32_t rows = a.count();
            const uint32_t cols = b.count();
            if (matrix_rows(result_type) != rows ||
                matrix_cols(result_type) != cols)
                return fail(error, "OpOuterProduct shape mismatch");
            if (!half_result && (a.ty != "float" || b.ty != "float"))
                return fail(error, "OpOuterProduct needs 32-bit float "
                                   "vectors");
            Emitted out;
            out.matrix = true;
            out.rows = rows;
            out.ty = half_result ? "i16" : "float";
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    Emitted ce;
                    ce.uniform = out.uniform;
                    store_comp(mul_f32(a.comp(r), b.comp(c)), &ce);
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesScalar) {
            if (!a.is_matrix() || rt->kind != Type::Matrix)
                return fail(error,
                            "OpMatrixTimesScalar needs matrix operands");
            if (matrix_rows(result_type) != a.rows ||
                matrix_cols(result_type) * a.rows != a.comps.size())
                return fail(error, "OpMatrixTimesScalar shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = a.rows;
            out.ty = half_result ? "i16" : "float";
            out.uniform = a.uniform;
            for (const Emitted& c : a.comps) {
                Emitted ce;
                ce.uniform = a.uniform;
                store_comp(mul_f32(c, b), &ce);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesVector ||
            ins.op == OpVectorTimesMatrix) {
            if (rt->kind != Type::Vector)
                return fail(error, "matrix*vector result must be a vector");
            const bool vec_left = ins.op == OpVectorTimesMatrix;
            if (vec_left ? (!a.is_vector() || !b.is_matrix())
                         : (!a.is_matrix() || !b.is_vector()))
                return fail(error, "matrix*vector operand shape mismatch");
            const Emitted& v = vec_left ? a : b;
            const Emitted& m = vec_left ? b : a;
            const uint32_t mrows = m.rows;
            const uint32_t mcols = m.comps.size() / (mrows ? mrows : 1);
            Emitted out;
            out.ty = half_result ? "i16" : "float";
            out.uniform = a.uniform && b.uniform;
            if (!vec_left) {
                if (v.count() != mcols || rt->count != mrows)
                    return fail(error, "matrix*vector shape mismatch");
                for (uint32_t r = 0; r < mrows; ++r) {
                    const std::string acc = dot_f32(
                        m.comps[r], v.comps[0], [&](auto&& add_term) {
                            for (uint32_t c = 1; c < mcols; ++c)
                                add_term(m.comps[c * mrows + r],
                                         v.comps[c]);
                        });
                    Emitted ce;
                    ce.uniform = out.uniform;
                    store_comp(acc, &ce);
                    out.comps.push_back(ce);
                }
            } else {
                if (v.count() != mrows || rt->count != mcols)
                    return fail(error, "vector*matrix shape mismatch");
                for (uint32_t c = 0; c < mcols; ++c) {
                    const std::string acc = dot_f32(
                        v.comps[0], m.comps[c * mrows], [&](auto&& add_term) {
                            for (uint32_t r = 1; r < mrows; ++r)
                                add_term(v.comps[r],
                                         m.comps[c * mrows + r]);
                        });
                    Emitted ce;
                    ce.uniform = out.uniform;
                    store_comp(acc, &ce);
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesMatrix) {
            if (rt->kind != Type::Matrix || !a.is_matrix() || !b.is_matrix())
                return fail(error, "OpMatrixTimesMatrix needs matrix operands");
            const uint32_t arows = a.rows;
            const uint32_t acols =
                a.comps.size() / (arows ? arows : 1);
            const uint32_t brows = b.rows;
            const uint32_t bcols =
                b.comps.size() / (brows ? brows : 1);
            if (acols != brows)
                return fail(error, "OpMatrixTimesMatrix inner shape mismatch");
            if (matrix_rows(result_type) != arows ||
                matrix_cols(result_type) != bcols)
                return fail(error,
                            "OpMatrixTimesMatrix result shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = arows;
            out.ty = half_result ? "i16" : "float";
            out.uniform = a.uniform && b.uniform;
            out.comps.resize(static_cast<size_t>(arows) * bcols);
            auto compute_cell = [&](uint32_t c, uint32_t r) {
                const std::string acc = dot_f32(
                    a.comps[r], b.comps[c * brows], [&](auto&& add_term) {
                        for (uint32_t k = 1; k < acols; ++k)
                            add_term(a.comps[k * arows + r],
                                     b.comps[c * brows + k]);
                    });
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = acc;
                out.comps[c * arows + r] = ce;
            };
            // Keep the smaller operand matrix live across the result sweep:
            // column-major result order retains all of A, row-major retains
            // all of B.  Each output dot product keeps its k-order unchanged.
            if (a.comps.size() <= b.comps.size()) {
                for (uint32_t c = 0; c < bcols; ++c)
                    for (uint32_t r = 0; r < arows; ++r) compute_cell(c, r);
            } else {
                for (uint32_t r = 0; r < arows; ++r)
                    for (uint32_t c = 0; c < bcols; ++c) compute_cell(c, r);
            }
            // Convert matrix results after all arithmetic so the widened
            // operands are dead before the half conversion expansions run.
            if (half_result) {
                for (Emitted& c : out.comps) {
                    c.ty = "i16";
                    c.text = f32_to_f16_value(c.text);
                }
            }
            values_[result_id] = out;
            return true;
        }
        return fail(error, "unsupported matrix opcode");
    }

    // OpDot: GLSL `dot()` inside helper functions and shader bodies.
    bool Frontend::dot_product(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed OpDot");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || (rt->kind != Type::Float ||
                    (rt->width != 32 && rt->width != 16)))
            return fail(error, "OpDot result must be a 16/32-bit float");
        const bool half = rt->width == 16;
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (!a.is_vector() || !b.is_vector() ||
            a.comps.size() != b.comps.size())
            return fail(error, "OpDot operand shape mismatch");
        if (a.comps.empty()) return fail(error, "OpDot of a zero-width vector");
        const std::string comp_ty = half ? "i16" : "float";
        for (size_t i = 0; i < a.comps.size(); ++i) {
            if (a.comps[i].ty != comp_ty || b.comps[i].ty != comp_ty)
                return fail(error, "OpDot operand element type mismatch");
        }
        auto to_f32 = [&](const Emitted& c) {
            return half ? f16_to_f32_value(c.text) : c.text;
        };
        std::string acc = tmp_expr("fmul float " + to_f32(a.comps[0]) +
                                   ", " + to_f32(b.comps[0]));
        for (size_t i = 1; i < a.comps.size(); ++i) {
            const std::string term = tmp_expr(
                "fmul float " + to_f32(a.comps[i]) + ", " +
                to_f32(b.comps[i]));
            acc = tmp_expr("fadd float " + acc + ", " + term);
        }
        Emitted e;
        e.ty = half ? "i16" : "float";
        e.uniform = a.uniform && b.uniform;
        e.text = half ? f32_to_f16_value(acc) : acc;
        values_[result_id] = e;
        return true;
    }

    // Materialise the pointer components returned by an inlined helper.
    // The call's LLVM return value is unpacked according to the canonical
    // pointer-return ABI in pointer_values.hpp.
    bool Frontend::bind_pointer_return_value(uint32_t result_type_id, uint32_t result_id,
                                   const std::string& value_name,
                                   std::string* error) {
        PointerReturnAbi abi;
        if (!pointer_return_abi_for(result_type_id, &abi, error))
            return false;
        const Type* pt = type_of(result_type_id);
        if (!pt || pt->kind != Type::Pointer)
            return fail(error, "pointer return has a non-pointer type");
        Ptr p;
        p.cur_type = pt->elem;
        p.storage = pt->width;
        p.pointer_value_ready = true;
        p.variable_pointer = true;
        if (pt->width == StorageStorageBuffer) {
            p.space = Ptr::Space::Storage;
            if (opts_.robust_buffer_access) {
                p.val_addr = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                      value_name + ", 0");
                p.val_base = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                      value_name + ", 1");
                p.val_end = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                     value_name + ", 2");
            } else {
                p.val_addr = value_name;
            }
        } else if (pt->width == StorageWorkgroup) {
            p.space = Ptr::Space::Shared;
            p.val_wg = value_name;
        } else if (pt->width == StoragePhysicalStorageBuffer) {
            p.space = Ptr::Space::Physical;
            p.val_addr = value_name;
            p.llvm = tmp_expr("inttoptr i64 " + value_name + " to ptr");
            uses_bda_ = true;
            Emitted iv;
            iv.ty = "i64";
            iv.uniform = false;
            iv.text = value_name;
            values_[result_id] = iv;
        } else {
            return fail(error, "pointer return storage class " +
                                   std::to_string(pt->width) +
                                   " is not supported");
        }
        auto oit = ptr_origin_.find(result_id);
        p.origin_var = oit == ptr_origin_.end() ? 0u : oit->second;
        ptrs_[result_id] = p;
        return true;
    }

    // OpFunctionCall.  The callee stays a real LLVM function here; `opt`'s
    // AlwaysInliner expands every helper into @main before the AISA backend,
    // which has no call/return instruction.  Vectors and matrices cross the
    // signature as scalar structs.
    bool Frontend::function_call(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpFunctionCall");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t callee_id = ins.args[2];
        const Function* callee = nullptr;
        for (const Function& f : functions_)
            if (f.id == callee_id) callee = &f;
        if (!callee)
            return fail(error, "OpFunctionCall names an unknown function");
        if (callee->id == entry_id_)
            return fail(error,
                        "recursive/cross-entry OpFunctionCall is not "
                        "supported");
        if (result_type != callee->return_type)
            return fail(error,
                        "OpFunctionCall result type does not match the callee");
        if (callee->param_ids.size() != ins.args.size() - 3)
            return fail(error, "OpFunctionCall argument count mismatch");

        const Type* ret = type_of(callee->return_type);
        const bool ret_aggregate =
            ret && (ret->kind == Type::Vector || ret->kind == Type::Matrix ||
                    ret->kind == Type::Array || ret->kind == Type::Struct);
        std::string ret_sig;
        PointerReturnAbi ret_abi;
        const bool ret_is_pointer = ret && ret->kind == Type::Pointer;
        if (ret_aggregate && is_empty_aggregate_type(callee->return_type)) {
            ret_sig.clear();  // empty aggregate has no component loads
        } else if (ret_is_pointer) {
            if (!pointer_return_abi_for(callee->return_type, &ret_abi, error))
                return false;
            ret_sig = ret_abi.llvm_type;
        } else if (!signature_type(ret, &ret_sig, error)) {
            return false;
        }

        std::string ret_slot;
        if (ret_aggregate) {
            auto rit = call_ret_slots_.find(ins.args[1]);
            if (rit == call_ret_slots_.end())
                return fail(error, "aggregate helper call is missing its "
                                   "hoisted return buffer");
            ret_slot = rit->second;
        }
        struct AggregateCopyBack {
            uint32_t ptr_id = 0;
            uint32_t pointee = 0;
            std::string slot;
            bool is_matrix = false;
            uint32_t matrix_stride = 0;
        };
        std::vector<AggregateCopyBack> copy_backs;
        std::string call =
            std::string("call ") + (ret_aggregate ? "void" : ret_sig) +
            " @fn" + std::to_string(callee->id) + "(";
        bool need_arg_comma = false;
        auto append_arg = [&](const std::string& typed_text) {
            if (need_arg_comma) call += ", ";
            call += typed_text;
            need_arg_comma = true;
        };
        for (size_t i = 0; i < callee->param_ids.size(); ++i) {
            const uint32_t ptid = callee->param_types[i];
            const Type* pt = type_of(ptid);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                if (!validate_pointer_value_type(
                        ptid, "OpFunctionCall pointer argument", error))
                    return false;
                std::string addr, base, end, wg;
                if (!pointer_value_components(ins.args[3 + i], ptid, &addr,
                                              &base, &end, &wg, error))
                    return false;
                if (pt->width == StorageStorageBuffer) {
                    append_arg("i64 " + addr);
                    if (opts_.robust_buffer_access) {
                        append_arg("i64 " + base);
                        append_arg("i64 " + end);
                    }
                } else if (pt->width == StorageWorkgroup) {
                    append_arg("i32 " + wg);
                } else if (pt->width == StoragePhysicalStorageBuffer) {
                    append_arg("i64 " + addr);
                } else {
                    return fail(error,
                                "unsupported helper pointer parameter "
                                "storage class " +
                                    std::to_string(pt->width));
                }
                continue;
            }
            std::string sig;
            if (!signature_type(pt, &sig, error)) return false;
            Emitted arg;
            std::string text;
            if (pt && pt->kind == Type::Pointer) {
                if (!pointer_argument(ins.args[3 + i], pt, ins.args[1],
                                      static_cast<uint32_t>(i), &text, error))
                    return false;
                if (pt->width == StorageFunction) {
                    auto apit = ptrs_.find(ins.args[3 + i]);
                    if (apit != ptrs_.end() &&
                        !apit->second.scalars.empty()) {
                        AggregateCopyBack cb;
                        cb.ptr_id = ins.args[3 + i];
                        cb.pointee = pt->elem;
                        cb.slot = text;
                        const Type* it = type_of(pt->elem);
                        if (it && it->kind == Type::Matrix) {
                            cb.is_matrix = true;
                            cb.matrix_stride =
                                matrix_stride(pt->elem)
                                    ? matrix_stride(pt->elem)
                                    : 4u * matrix_rows(pt->elem);
                        }
                        copy_backs.push_back(cb);
                    }
                }
            } else {
                if (!operand(ins.args[3 + i], &arg, error)) return false;
                if (!pack_value(pt, arg, &text, error)) return false;
            }
            append_arg(sig + " " + text);
        }
        if (ret_aggregate) append_arg("ptr " + ret_slot);
        if (uses_helper_state_)
            append_arg("ptr " + helper_state_ptr_);
        for (uint32_t id : shared_priv_ids_) {
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || pit->second.llvm.empty())
                return fail(error,
                            "shared Private variable '" +
                                std::to_string(id) +
                                "' has no storage pointer");
            append_arg("ptr " + pit->second.llvm);
        }
        call += ")";
        auto apply_copy_backs = [&]() -> bool {
            for (const AggregateCopyBack& cb : copy_backs) {
                Ptr temp;
                temp.space = Ptr::Space::Function;
                temp.llvm = cb.slot;
                temp.cur_type = cb.pointee;
                if (cb.is_matrix) temp.matrix_stride = cb.matrix_stride;
                Emitted v;
                if (!load_ptr_value(temp, cb.pointee, &v, error))
                    return false;
                auto apit = ptrs_.find(cb.ptr_id);
                if (apit == ptrs_.end())
                    return fail(error,
                                "helper argument copy-back lost its pointer");
                if (!store_ptr_value(apit->second, cb.pointee, v, error))
                    return false;
            }
            return true;
        };
        if (ret_aggregate) {
            emit_line(call);
            if (!apply_copy_backs()) return false;
            std::vector<uint32_t> leaf_ids;
            if (!leaf_scalar_types(callee->return_type, &leaf_ids, error))
                return false;
            if (leaf_ids.empty()) {
                if (!is_empty_aggregate_type(callee->return_type))
                    return fail(error,
                                "aggregate helper return has no scalar "
                                "elements");
                Emitted out;
                if (!build_aggregate_view(callee->return_type, {}, 0, false,
                                          &out, error))
                    return false;
                values_[result_id] = out;
                return true;
            }
            std::vector<Emitted> flat;
            flat.reserve(leaf_ids.size());
            for (size_t k = 0; k < leaf_ids.size(); ++k) {
                const Type* lt = type_of(leaf_ids[k]);
                const std::string sty = lt ? promoted_ty(*lt) : "";
                if (sty.empty())
                    return fail(error,
                                "aggregate helper return element type is "
                                "unsupported");
                std::string ptr;
                if (leaf_ids.size() == 1) {
                    ptr = ret_slot;
                } else {
                    ptr = tmp_expr(
                        "getelementptr inbounds " + ret_sig + ", ptr " +
                        ret_slot + ", i32 0, i32 " + std::to_string(k));
                }
                Emitted ce;
                ce.ty = sty;
                ce.uniform = false;
                ce.text = tmp_expr("load " + sty + ", ptr " + ptr +
                                   ", align " + std::to_string(align_of(sty)));
                flat.push_back(ce);
            }
            Emitted out;
            if (!build_aggregate_view(callee->return_type, flat, 0, false,
                                      &out, error))
                return false;
            out.uniform = false;
            for (Emitted& c : out.comps) c.uniform = false;
            values_[result_id] = out;
            return true;
        }
        if (ret->kind == Type::Void) {
            emit_line(call);
            if (!apply_copy_backs()) return false;
            return true;
        }
        const std::string res = tmp_expr(call);
        if (!apply_copy_backs()) return false;
        if (ret_is_pointer)
            return bind_pointer_return_value(result_type, result_id, res,
                                             error);
        Emitted out;
        out.ty = promoted_ty(*ret);
        out.text = res;
        out.uniform = false;
        values_[result_id] = out;
        return true;
    }

    // Pointer argument to an LLVM helper.  glslang passes function parameters
    // as pointers into Function storage.  Scalars already have one alloca;
    // vectors/matrices are stored scalar-wise, so they are packed into a
    // fresh contiguous alloca that SROA removes after inlining.
    bool Frontend::pointer_argument(uint32_t ptr_id, const Type* ptr_type,
                          uint32_t call_id, uint32_t arg_index,
                          std::string* out, std::string* error) {
        if (!ptr_type || ptr_type->kind != Type::Pointer)
            return fail(error, "helper pointer argument has a bad type");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "helper pointer argument is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Function)
            return fail(error, "helper pointer argument must be Function "
                               "storage");
        if (p.scalars.empty() && p.llvm.empty())
            return fail(error, "helper pointer argument has no address");
        if (p.scalars.empty()) {
            Ptr q = p;
            flush_ptr(&q);
            *out = q.llvm;
            return true;
        }
        const uint32_t pointee = ptr_type->elem;
        const Type* t = type_of(pointee);
        if (!t || (t->kind != Type::Vector && t->kind != Type::Matrix &&
                   t->kind != Type::Array && t->kind != Type::Struct))
            return fail(error, "unsupported aggregate helper argument");
        // Load the aggregate through the normal load path (it emits loads
        // from the per-element allocas).
        const uint32_t saved = temp_value_id_;
        Insn li;
        li.op = OpLoad;
        li.args = {pointee, saved, ptr_id};
        if (!load(li, error)) return false;
        Emitted v;
        auto vit = values_.find(saved);
        if (vit == values_.end())
            return fail(error, "aggregate helper argument load failed");
        v = vit->second;
        values_.erase(saved);

        if (t->kind == Type::Array || t->kind == Type::Struct) {
            const uint32_t bytes = size_bytes(pointee);
            if (bytes == 0)
                return fail(error,
                            "aggregate helper argument has zero size");
            std::string slot;
            auto sit = call_arg_slots_.find({call_id, arg_index});
            if (sit != call_arg_slots_.end()) {
                slot = sit->second;
            } else {
                slot = new_tmp();
                os_ << "  " << slot << " = alloca [" << bytes
                    << " x i8], align 16\n";
            }
            Ptr temp;
            temp.space = Ptr::Space::Function;
            temp.llvm = slot;
            temp.cur_type = pointee;
            if (!store_ptr_value(temp, pointee, v, error)) return false;
            *out = slot;
            return true;
        }
        const bool mat = t->kind == Type::Matrix;
        const uint32_t rows = mat ? matrix_rows(pointee) : 0;
        const uint32_t cols = mat ? matrix_cols(pointee) : 0;
        const uint32_t stride =
            mat ? (matrix_stride(pointee) ? matrix_stride(pointee) : 4 * rows)
                : 4;
        const uint32_t words =
            mat ? cols * (stride / 4) : static_cast<uint32_t>(v.comps.size());
        const std::string elem_ty = v.ty.empty() ? "float" : v.ty;
        const Type* st = scalar_of(t);
        const uint32_t elem_bytes =
            st && st->kind == Type::Bool
                ? 1u
                : (st && (st->kind == Type::Int || st->kind == Type::Float) &&
                           st->width >= 8
                       ? st->width / 8u
                       : 4u);
        std::string slot;
        auto sit = call_arg_slots_.find({call_id, arg_index});
        if (sit != call_arg_slots_.end()) {
            slot = sit->second;
        } else {
            slot = new_tmp();
            os_ << "  " << slot << " = alloca [" << words << " x "
                << elem_ty << "], align 16\n";
        }        for (uint32_t k = 0; k < v.comps.size(); ++k) {
            const uint32_t word =
                mat ? (k / rows) * (stride / 4) + (k % rows) : k;
            const std::string at = new_tmp();
            os_ << "  " << at << " = getelementptr i8, ptr " << slot
                << ", i64 " << (mat ? word * 4u : word * elem_bytes)
                << "\n";
            os_ << "  store " << elem_ty << " " << v.comps[k].text
                << ", ptr " << at << ", align 4\n";
        }
        *out = slot;
        return true;
    }

    // Package a scalarised Emitted value into the LLVM type used by a helper
    // signature (scalar passthrough, or an insertvalue struct).
    bool Frontend::pack_value(const Type* t, const Emitted& v, std::string* text,
                    std::string* error) {
        std::string sig;
        if (!signature_type(t, &sig, error)) return false;
        if (t->kind != Type::Vector && t->kind != Type::Matrix &&
            t->kind != Type::Array && t->kind != Type::Struct) {
            *text = v.text;
            return true;
        }
        std::vector<Emitted> flat;
        if (!flatten_emitted_scalars(v, &flat, error)) return false;
        const uint32_t n = value_scalars(t);
        if (flat.size() != n || n == 0)
            return fail(error, "helper call argument shape mismatch");
        if (n == 1) {
            *text = flat.front().text;
            return true;
        }
        std::string cur = "undef";
        for (uint32_t k = 0; k < n; ++k)
            cur = tmp_expr("insertvalue " + sig + " " + cur + ", " +
                           flat[k].ty + " " + flat[k].text + ", " +
                           std::to_string(k));
        *text = cur;
        return true;
    }

    // Vector-wide and matrix GLSL.std.450 operations (length/distance/cross/
    // normalize/faceforward/reflect/refract and square-matrix determinant/
    // inverse).  These need whole-operand access rather than the componentwise
    // scalariser used for ordinary unary/binary extended instructions.
    bool Frontend::glsl_vector_op(uint32_t op, uint32_t result_type,
                        const std::vector<Emitted>& args, uint32_t result_id,
                        std::string* error) {
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "GLSL.std.450 op has an unknown type");
        const Type* scalar_rt = nullptr;
        if (rt->kind == Type::Float) scalar_rt = rt;
        else if (rt->kind == Type::Vector) scalar_rt = type_of(rt->elem);
        else if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (col && col->kind == Type::Vector)
                scalar_rt = type_of(col->elem);
        }
        if (!scalar_rt || scalar_rt->kind != Type::Float ||
            (scalar_rt->width != 16 && scalar_rt->width != 32))
            return fail(error, "GLSL.std.450 vector/matrix op requires "
                               "16/32-bit float components");
        const bool half_result = scalar_rt->width == 16;
        std::vector<Emitted> converted;
        if (half_result) {
            converted.reserve(args.size());
            for (const Emitted& e : args) {
                Emitted f;
                f.uniform = e.uniform;
                f.ty = "float";
                if (e.is_matrix()) {
                    f.matrix = true;
                    f.rows = e.rows;
                    for (const Emitted& c : e.comps) {
                        if (c.ty != "i16")
                            return fail(error, "GLSL.std.450 half matrix "
                                               "operand type mismatch");
                        Emitted fc;
                        fc.ty = "float";
                        fc.uniform = c.uniform;
                        fc.text = f16_to_f32_value(c.text);
                        f.comps.push_back(fc);
                    }
                } else if (e.is_vector()) {
                    for (const Emitted& c : e.comps) {
                        if (c.ty != "i16")
                            return fail(error, "GLSL.std.450 half vector "
                                               "operand type mismatch");
                        Emitted fc;
                        fc.ty = "float";
                        fc.uniform = c.uniform;
                        fc.text = f16_to_f32_value(c.text);
                        f.comps.push_back(fc);
                    }
                } else {
                    if (e.ty == "i16")
                        f.text = f16_to_f32_value(e.text);
                    else if (e.ty == "float")
                        f.text = e.text;
                    else
                        return fail(error, "GLSL.std.450 half scalar operand "
                                           "type mismatch");
                }
                converted.push_back(f);
            }
        }
        const std::vector<Emitted>& A = half_result ? converted : args;
        auto wrap_scalar = [&](Emitted* o) {
            if (half_result) {
                o->ty = "i16";
                o->text = f32_to_f16_value(o->text);
            } else {
                o->ty = "float";
            }
        };
        auto wrap_composite = [&](Emitted* o) {
            if (half_result) {
                o->ty = "i16";
                for (Emitted& c : o->comps) {
                    c.ty = "i16";
                    c.text = f32_to_f16_value(c.text);
                }
            } else {
                o->ty = "float";
            }
        };
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        auto fbin = [&](const char* name, const std::string& x,
                        const std::string& y) {
            return tmp_expr(std::string(name) + " float " + x + ", " + y);
        };
        auto require_vec = [&](const Emitted& e, uint32_t n) -> bool {
            if (!e.is_vector() || e.count() != n)
                return fail(error, "GLSL.std.450 vector operand width "
                                   "mismatch");
            for (const Emitted& c : e.comps)
                if (c.ty != "float")
                    return fail(error, "GLSL.std.450 vector operand must be "
                                       "32-bit float");
            return true;
        };
        auto dot_of = [&](const Emitted& a, const Emitted& b,
                          std::string* out) -> bool {
            if (a.count() != b.count() || a.count() == 0)
                return fail(error, "GLSL.std.450 dot operand width mismatch");
            for (uint32_t i = 0; i < a.count(); ++i)
                if (a.comp(i).ty != "float" || b.comp(i).ty != "float")
                    return fail(error, "GLSL.std.450 dot needs 32-bit float "
                                       "operands");
            std::string acc =
                fbin("fmul", a.comp(0).text, b.comp(0).text);
            for (uint32_t i = 1; i < a.count(); ++i) {
                const std::string term =
                    fbin("fmul", a.comp(i).text, b.comp(i).text);
                acc = fbin("fadd", acc, term);
            }
            *out = acc;
            return true;
        };

        if (op == GlslDeterminant || op == GlslMatrixInverse) {
            if (A.size() != 1)
                return fail(error, "GLSL.std.450 matrix op expects one "
                                   "operand");
            const Emitted& m = A[0];
            if (!m.is_matrix())
                return fail(error, "GLSL.std.450 determinant/inverse needs a "
                                   "matrix operand");
            const uint32_t rows = m.rows;
            if (rows == 0 || rows > 4 || m.comps.size() != rows * rows)
                return fail(error, "GLSL.std.450 determinant/inverse supports "
                                   "square 1x1..4x4 matrices only");
            std::vector<std::string> ent(rows * rows);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t c = 0; c < rows; ++c)
                    ent[r * rows + c] = m.comps[c * rows + r].text;
            std::function<std::string(int, const std::vector<std::string>&)>
                det = [&](int n, const std::vector<std::string>& e) {
                    if (n == 1) return e[0];
                    if (n == 2)
                        return fbin("fsub", fbin("fmul", e[0], e[3]),
                                    fbin("fmul", e[1], e[2]));
                    std::string acc;
                    for (int c = 0; c < n; ++c) {
                        std::vector<std::string> sub;
                        for (int r = 1; r < n; ++r)
                            for (int cc = 0; cc < n; ++cc)
                                if (cc != c) sub.push_back(e[r * n + cc]);
                        const std::string term =
                            fbin("fmul", e[c], det(n - 1, sub));
                        if (c == 0) acc = term;
                        else if (c & 1) acc = fbin("fsub", acc, term);
                        else acc = fbin("fadd", acc, term);
                    }
                    return acc;
                };
            const std::string d = det(static_cast<int>(rows), ent);
            if (op == GlslDeterminant) {
                if (rt->kind != Type::Float ||
                    (rt->width != 32 && rt->width != 16))
                    return fail(error, "GLSL.std.450 Determinant result must "
                                       "be a 16/32-bit float");
                Emitted out;
                out.uniform = m.uniform;
                out.text = d;
                wrap_scalar(&out);
                values_[result_id] = out;
                return true;
            }
            if (rt->kind != Type::Matrix ||
                matrix_rows(result_type) != rows ||
                matrix_cols(result_type) != rows)
                return fail(error, "GLSL.std.450 MatrixInverse result shape "
                                   "mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = rows;
            out.ty = "float";
            out.uniform = m.uniform;
            const std::string invdet = fbin("fdiv", flit(1.0f), d);
            for (uint32_t c = 0; c < rows; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    std::string cof;
                    if (rows == 1) {
                        cof = flit(1.0f);
                    } else {
                        std::vector<std::string> sub;
                        for (uint32_t rr = 0; rr < rows; ++rr) {
                            if (rr == c) continue;
                            for (uint32_t cc = 0; cc < rows; ++cc)
                                if (cc != r)
                                    sub.push_back(ent[rr * rows + cc]);
                        }
                        cof = det(static_cast<int>(rows - 1), sub);
                    }
                    if ((r + c) & 1u)
                        cof = fbin("fsub", flit(0.0f), cof);
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = fbin("fmul", cof, invdet);
                    out.comps.push_back(ce);
                }
            }
            wrap_composite(&out);
            values_[result_id] = out;
            return true;
        }

        if (op == GlslLength) {
            if (A.size() != 1)
                return fail(error, "GLSL.std.450 Length expects one operand");
            if (rt->kind != Type::Float ||
                (rt->width != 32 && rt->width != 16))
                return fail(error, "GLSL.std.450 Length result must be a "
                                   "16/32-bit float");
            Emitted out;
            out.uniform = A[0].uniform;
            if (A[0].is_vector()) {
                if (!require_vec(A[0], A[0].count())) return false;
                std::string dot;
                if (!dot_of(A[0], A[0], &dot)) return false;
                out.text =
                    tmp_expr("call float @aurora.fsqrt(float " + dot + ")");
            } else {
                if (A[0].ty != "float")
                    return fail(error, "GLSL.std.450 Length needs a float "
                                       "operand");
                out.text =
                    tmp_expr("call float @aurora.fabs(float " +
                             A[0].text + ")");
            }
            wrap_scalar(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslDistance) {
            if (A.size() != 2)
                return fail(error, "GLSL.std.450 Distance expects two "
                                   "operands");
            if (rt->kind != Type::Float ||
                (rt->width != 32 && rt->width != 16))
                return fail(error, "GLSL.std.450 Distance result must be a "
                                   "16/32-bit float");
            const bool vec = A[0].is_vector() || A[1].is_vector();
            std::string sum;
            const uint32_t count = vec ? A[0].count() : 1u;
            if (vec && (!require_vec(A[0], count) ||
                        !require_vec(A[1], count)))
                return false;
            if (!vec && (A[0].ty != "float" || A[1].ty != "float"))
                return fail(error, "GLSL.std.450 Distance needs float "
                                   "operands");
            for (uint32_t i = 0; i < count; ++i) {
                const std::string a0 =
                    vec ? A[0].comp(i).text : A[0].text;
                const std::string b0 =
                    vec ? A[1].comp(i).text : A[1].text;
                const std::string d = fbin("fsub", a0, b0);
                const std::string sq = fbin("fmul", d, d);
                sum = i == 0 ? sq : fbin("fadd", sum, sq);
            }
            Emitted out;
            out.ty = "float";
            out.uniform = A[0].uniform && A[1].uniform;
            out.text =
                tmp_expr("call float @aurora.fsqrt(float " + sum + ")");
            wrap_scalar(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslCross) {
            if (A.size() != 2)
                return fail(error, "GLSL.std.450 Cross expects two operands");
            if (rt->kind != Type::Vector || rt->count != 3)
                return fail(error, "GLSL.std.450 Cross result must be vec3");
            if (!require_vec(A[0], 3) || !require_vec(A[1], 3))
                return false;
            const Emitted& a = A[0];
            const Emitted& b = A[1];
            Emitted out;
            out.ty = "float";
            out.uniform = a.uniform && b.uniform;
            const uint32_t idx[3][2][2] = {
                {{1, 2}, {2, 1}}, {{2, 0}, {0, 2}}, {{0, 1}, {1, 0}}};
            for (int k = 0; k < 3; ++k) {
                const std::string p0 = fbin(
                    "fmul", a.comp(idx[k][0][0]).text,
                    b.comp(idx[k][0][1]).text);
                const std::string p1 = fbin(
                    "fmul", a.comp(idx[k][1][0]).text,
                    b.comp(idx[k][1][1]).text);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fsub", p0, p1);
                out.comps.push_back(ce);
            }
            wrap_composite(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslNormalize) {
            if (A.size() != 1)
                return fail(error, "GLSL.std.450 Normalize expects one "
                                   "operand");
            if (rt->kind == Type::Float) {
                if (A[0].ty != "float" || A[0].is_vector())
                    return fail(error, "GLSL.std.450 scalar Normalize needs "
                                       "a float operand");
                const std::string len =
                    tmp_expr("call float @aurora.fabs(float " + A[0].text +
                             ")");
                Emitted out;
                out.uniform = A[0].uniform;
                out.text = fbin("fdiv", A[0].text, len);
                wrap_scalar(&out);
                values_[result_id] = out;
                return true;
            }
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Normalize result must be a "
                                   "vector or scalar");
            if (!require_vec(A[0], rt->count)) return false;
            std::string dot;
            if (!dot_of(A[0], A[0], &dot)) return false;
            const std::string len =
                tmp_expr("call float @aurora.fsqrt(float " + dot + ")");
            Emitted out;
            out.ty = "float";
            out.uniform = A[0].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fdiv", A[0].comp(i).text, len);
                out.comps.push_back(ce);
            }
            wrap_composite(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslFaceForward) {
            if (A.size() != 3)
                return fail(error, "GLSL.std.450 FaceForward expects three "
                                   "operands");
            if (rt->kind == Type::Float) {
                for (const Emitted& e : A)
                    if (e.ty != "float" || e.is_vector())
                        return fail(error, "GLSL.std.450 scalar FaceForward "
                                           "needs float operands");
                const std::string dot = fbin("fmul", A[2].text, A[1].text);
                const std::string neg = tmp_expr(
                    "fcmp olt float " + dot + ", " + flit(0.0f));
                const std::string nn = fbin("fsub", flit(0.0f), A[0].text);
                Emitted out;
                out.uniform =
                    A[0].uniform && A[1].uniform && A[2].uniform;
                out.text = tmp_expr("select i1 " + neg + ", float " +
                                    A[0].text + ", float " + nn);
                wrap_scalar(&out);
                values_[result_id] = out;
                return true;
            }
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 FaceForward result must be "
                                   "a vector or scalar");
            if (!require_vec(A[0], rt->count) ||
                !require_vec(A[1], rt->count) ||
                !require_vec(A[2], rt->count))
                return false;
            std::string dot;
            if (!dot_of(A[2], A[1], &dot)) return false;
            const std::string neg = tmp_expr(
                "fcmp olt float " + dot + ", " + flit(0.0f));
            Emitted out;
            out.ty = "float";
            out.uniform =
                A[0].uniform && A[1].uniform && A[2].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                const std::string n = A[0].comp(i).text;
                const std::string nn = fbin("fsub", flit(0.0f), n);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = tmp_expr("select i1 " + neg + ", float " + n +
                                   ", float " + nn);
                out.comps.push_back(ce);
            }
            wrap_composite(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslReflect) {
            if (A.size() != 2)
                return fail(error, "GLSL.std.450 Reflect expects two "
                                   "operands");
            if (rt->kind == Type::Float) {
                if (A[0].ty != "float" || A[1].ty != "float" ||
                    A[0].is_vector() || A[1].is_vector())
                    return fail(error, "GLSL.std.450 scalar Reflect needs "
                                       "float operands");
                const std::string dot = fbin("fmul", A[1].text, A[0].text);
                const std::string two = fbin("fmul", flit(2.0f), dot);
                const std::string p = fbin("fmul", two, A[1].text);
                Emitted out;
                out.uniform = A[0].uniform && A[1].uniform;
                out.text = fbin("fsub", A[0].text, p);
                wrap_scalar(&out);
                values_[result_id] = out;
                return true;
            }
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Reflect result must be a "
                                   "vector or scalar");
            if (!require_vec(A[0], rt->count) ||
                !require_vec(A[1], rt->count))
                return false;
            std::string dot;
            if (!dot_of(A[1], A[0], &dot)) return false;
            const std::string two = fbin("fmul", flit(2.0f), dot);
            Emitted out;
            out.ty = "float";
            out.uniform = A[0].uniform && A[1].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                const std::string p =
                    fbin("fmul", two, A[1].comp(i).text);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fsub", A[0].comp(i).text, p);
                out.comps.push_back(ce);
            }
            wrap_composite(&out);
            values_[result_id] = out;
            return true;
        }
        if (op == GlslRefract) {
            if (A.size() != 3)
                return fail(error, "GLSL.std.450 Refract expects three "
                                   "operands");
            const bool scalar = rt->kind == Type::Float;
            if (!scalar && rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Refract result must be a "
                                   "vector or scalar");
            if (scalar) {
                if (A[0].ty != "float" || A[1].ty != "float" ||
                    A[2].ty != "float" || A[0].is_vector() ||
                    A[1].is_vector() || A[2].is_vector())
                    return fail(error, "GLSL.std.450 scalar Refract needs "
                                       "float operands");
            } else if (!require_vec(A[0], rt->count) ||
                       !require_vec(A[1], rt->count)) {
                return false;
            }
            if (A[2].ty != "float" || A[2].is_vector())
                return fail(error, "GLSL.std.450 Refract eta must be a float");
            const std::string eta = A[2].text;
            std::string dot;
            if (scalar)
                dot = fbin("fmul", A[1].text, A[0].text);
            else if (!dot_of(A[1], A[0], &dot))
                return false;
            const std::string eta2 = fbin("fmul", eta, eta);
            const std::string dot2 = fbin("fmul", dot, dot);
            const std::string omd = fbin("fsub", flit(1.0f), dot2);
            const std::string k =
                fbin("fsub", flit(1.0f), fbin("fmul", eta2, omd));
            const std::string under =
                tmp_expr("fcmp olt float " + k + ", " + flit(0.0f));
            const std::string sk =
                tmp_expr("call float @aurora.fsqrt(float " + k + ")");
            const std::string coef =
                fbin("fadd", fbin("fmul", eta, dot), sk);
            Emitted out;
            out.ty = "float";
            out.uniform = A[0].uniform && A[1].uniform &&
                          A[2].uniform;
            if (scalar) {
                const std::string ei = fbin("fmul", eta, A[0].text);
                const std::string cn = fbin("fmul", coef, A[1].text);
                const std::string val = fbin("fsub", ei, cn);
                out.text = tmp_expr("select i1 " + under + ", float " +
                                    flit(0.0f) + ", float " + val);
                wrap_scalar(&out);
            } else {
                for (uint32_t i = 0; i < rt->count; ++i) {
                    const std::string ei =
                        fbin("fmul", eta, A[0].comp(i).text);
                    const std::string cn =
                        fbin("fmul", coef, A[1].comp(i).text);
                    const std::string val = fbin("fsub", ei, cn);
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = tmp_expr("select i1 " + under + ", float " +
                                       flit(0.0f) + ", float " + val);
                    out.comps.push_back(ce);
                }
                wrap_composite(&out);
            }
            values_[result_id] = out;
            return true;
        }
        return fail(error, "GLSL.std.450 op " + std::to_string(op) +
                               " is not a vector/matrix operation");
    }

    // Bounded GLSL.std.450 pack/unpack family (2x16 and 4x8 snorm/unorm,
    // plus half2x16).  Every step lowers to existing AISA integer/FP
    // operations and the existing f16 conversion intrinsics.
    bool Frontend::glsl_pack_unpack(uint32_t op, uint32_t result_type,
                          const std::vector<Emitted>& args, uint32_t result_id,
                          std::string* error) {
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "GLSL.std.450 pack/unpack has an unknown "
                                   "result type");
        if (args.size() != 1)
            return fail(error, "GLSL.std.450 pack/unpack expects one operand");
        const Emitted& a = args[0];
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const bool packing = op == GlslPackSnorm4x8 ||
                             op == GlslPackUnorm4x8 ||
                             op == GlslPackSnorm2x16 ||
                             op == GlslPackUnorm2x16 ||
                             op == GlslPackHalf2x16;
        if (packing) {
            if (rt->kind != Type::Int || rt->width != 32)
                return fail(error, "GLSL.std.450 pack result must be a "
                                   "32-bit integer");
            const bool half = op == GlslPackHalf2x16;
            const bool lanes16 = op == GlslPackSnorm2x16 ||
                                 op == GlslPackUnorm2x16 || half;
            const bool snorm = op == GlslPackSnorm4x8 ||
                               op == GlslPackSnorm2x16;
            const uint32_t count = lanes16 ? 2u : 4u;
            if (!a.is_vector() || a.count() != count)
                return fail(error, "GLSL.std.450 pack operand width does not "
                                   "match the instruction");
            for (uint32_t c = 0; c < count; ++c)
                if (a.comp(c).ty != "float")
                    return fail(error, "GLSL.std.450 pack needs 32-bit float "
                                       "components");
            const uint32_t width = lanes16 ? 16u : 8u;
            const uint32_t mask = (1u << width) - 1u;
            const float scale = snorm ? (lanes16 ? 32767.0f : 127.0f)
                                      : (lanes16 ? 65535.0f : 255.0f);
            std::string acc;
            for (uint32_t c = 0; c < count; ++c) {
                std::string part;
                if (half) {
                    const std::string h = f32_to_f16_value(a.comp(c).text);
                    part = tmp_expr("zext i16 " + h + " to i32");
                } else {
                    std::string x = a.comp(c).text;
                    if (snorm) {
                        x = tmp_expr("call float @aurora.fmax(float " + x +
                                     ", float " + flit(-1.0f) + ")");
                        x = tmp_expr("call float @aurora.fmin(float " + x +
                                     ", float " + flit(1.0f) + ")");
                    } else {
                        x = tmp_expr("call float @aurora.fmax(float " + x +
                                     ", float " + flit(0.0f) + ")");
                        x = tmp_expr("call float @aurora.fmin(float " + x +
                                     ", float " + flit(1.0f) + ")");
                    }
                    const std::string scaled = tmp_expr(
                        "fmul float " + x + ", " + flit(scale));
                    std::string rounded;
                    if (snorm) {
                        const std::string neg = tmp_expr(
                            "fcmp olt float " + scaled + ", " +
                            flit(0.0f));
                        const std::string adj = tmp_expr(
                            "select i1 " + neg + ", float " + flit(-0.5f) +
                            ", float " + flit(0.5f));
                        const std::string adjv =
                            tmp_expr("fadd float " + scaled + ", " + adj);
                        rounded =
                            tmp_expr("fptosi float " + adjv + " to i32");
                    } else {
                        const std::string adjv =
                            tmp_expr("fadd float " + scaled + ", " +
                                     flit(0.5f));
                        rounded =
                            tmp_expr("fptoui float " + adjv + " to i32");
                    }
                    part = tmp_expr("and i32 " + rounded + ", " +
                                    std::to_string(mask));
                }
                if (c > 0)
                    part = tmp_expr("shl i32 " + part + ", " +
                                    std::to_string(width * c));
                acc = c == 0 ? part
                             : tmp_expr("or i32 " + acc + ", " + part);
            }
            Emitted out;
            out.ty = "i32";
            out.uniform = a.uniform;
            out.text = acc;
            values_[result_id] = out;
            return true;
        }
        const bool unpacking = op == GlslUnpackSnorm2x16 ||
                               op == GlslUnpackUnorm2x16 ||
                               op == GlslUnpackHalf2x16 ||
                               op == GlslUnpackSnorm4x8 ||
                               op == GlslUnpackUnorm4x8;
        if (!unpacking)
            return fail(error, "GLSL.std.450 pack/unpack opcode " +
                                   std::to_string(op) + " is not supported");
        if (a.ty != "i32" || a.is_vector())
            return fail(error, "GLSL.std.450 unpack operand must be a scalar "
                               "32-bit integer");
        if (rt->kind != Type::Vector)
            return fail(error, "GLSL.std.450 unpack result must be a vector");
        const Type* et = type_of(rt->elem);
        if (!et || et->kind != Type::Float || et->width != 32)
            return fail(error, "GLSL.std.450 unpack result must be a 32-bit "
                               "float vector");
        const bool half = op == GlslUnpackHalf2x16;
        const bool lanes16 = op == GlslUnpackSnorm2x16 ||
                             op == GlslUnpackUnorm2x16 || half;
        const bool snorm = op == GlslUnpackSnorm2x16 ||
                           op == GlslUnpackSnorm4x8;
        const uint32_t count = lanes16 ? 2u : 4u;
        if (rt->count != count)
            return fail(error, "GLSL.std.450 unpack result width does not "
                               "match the instruction");
        const uint32_t width = lanes16 ? 16u : 8u;
        const uint32_t mask = (1u << width) - 1u;
        const float scale = snorm ? (lanes16 ? 32767.0f : 127.0f)
                                  : (lanes16 ? 65535.0f : 255.0f);
        Emitted out;
        out.ty = "float";
        out.uniform = a.uniform;
        for (uint32_t c = 0; c < count; ++c) {
            std::string raw = a.text;
            if (width * c > 0)
                raw = tmp_expr("lshr i32 " + a.text + ", " +
                               std::to_string(width * c));
            if (width < 32)
                raw = tmp_expr("and i32 " + raw + ", " +
                               std::to_string(mask));
            std::string f;
            if (half) {
                const std::string h =
                    tmp_expr("trunc i32 " + raw + " to i16");
                f = f16_to_f32_value(h);
            } else if (snorm) {
                const std::string sh = std::to_string(32 - width);
                const std::string sx = tmp_expr(
                    "ashr i32 " + tmp_expr("shl i32 " + raw + ", " + sh) +
                    ", " + sh);
                const std::string ff =
                    tmp_expr("sitofp i32 " + sx + " to float");
                // Scale by the pre-rounded reciprocal rather than emitting
                // FDIV, which the bounded AISA FPU does not implement.
                std::string v = tmp_expr("fmul float " + ff + ", " +
                                         flit(1.0f / scale));
                v = tmp_expr("call float @aurora.fmax(float " + v +
                             ", float " + flit(-1.0f) + ")");
                f = tmp_expr("call float @aurora.fmin(float " + v +
                             ", float " + flit(1.0f) + ")");
            } else {
                const std::string ff =
                    tmp_expr("uitofp i32 " + raw + " to float");
                f = tmp_expr("fmul float " + ff + ", " +
                             flit(1.0f / scale));
            }
            Emitted ce;
            ce.ty = "float";
            ce.uniform = a.uniform;
            ce.text = f;
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    std::string Frontend::emit_float_log2(const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        // Handle zero/subnormal normalisation: a subnormal has a zero biased
        // exponent; multiply by 2^24 and subtract 24 from the exponent.
        const std::string bits0 = tmp_expr("bitcast float " + x + " to i32");
        const std::string exp0 = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + bits0 + ", 23") + ", 255");
        const std::string is_sub = tmp_expr("icmp eq i32 " + exp0 + ", 0");
        const std::string scaled = tmp_expr(
            "fmul float " + x + ", " + flit(16777216.0f));
        const std::string xadj = tmp_expr(
            "select i1 " + is_sub + ", float " + scaled + ", float " + x);
        const std::string bits = tmp_expr("bitcast float " + xadj + " to i32");
        const std::string exp_raw = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + bits + ", 23") + ", 255");
        const std::string e0 = tmp_expr("sub i32 " + exp_raw + ", 127");
        const std::string esub = tmp_expr("sub i32 " + e0 + ", 24");
        const std::string ei = tmp_expr(
            "select i1 " + is_sub + ", i32 " + esub + ", i32 " + e0);
        const std::string mant = tmp_expr(
            "or i32 " +
            tmp_expr("and i32 " + bits + ", 8388607") + ", 1065353216");
        const std::string m0 = tmp_expr("bitcast i32 " + mant + " to float");
        // Range reduce the mantissa to [sqrt(1/2), sqrt(2)] so |t| <= 0.4143,
        // keeping the log(1+t) series well conditioned.
        const std::string half = flit(0.5f);
        const std::string above = tmp_expr(
            "fcmp ogt float " + m0 + ", " + flit(1.41421356237f));
        const std::string mhalf = tmp_expr("fmul float " + m0 + ", " + half);
        const std::string m = tmp_expr(
            "select i1 " + above + ", float " + mhalf + ", float " + m0);
        const std::string eplus = tmp_expr("add i32 " + ei + ", 1");
        const std::string ef = tmp_expr(
            "select i1 " + above + ", i32 " + eplus + ", i32 " + ei);
        const std::string t = tmp_expr("fsub float " + m + ", " + flit(1.0f));
        // log(1+t) = sum_{k=1..10} (-1)^(k+1) t^k / k; Horner form.
        std::string poly = flit(-0.1f);
        const float coeffs[9] = {1.0f / 9.0f, -1.0f / 8.0f, 1.0f / 7.0f,
                                 -1.0f / 6.0f, 1.0f / 5.0f, -1.0f / 4.0f,
                                 1.0f / 3.0f, -1.0f / 2.0f, 1.0f};
        for (float c : coeffs) {
            const std::string prod = tmp_expr("fmul float " + t + ", " + poly);
            poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        const std::string ln = tmp_expr("fmul float " + t + ", " + poly);
        const std::string log2_m = tmp_expr(
            "fmul float " + ln + ", " + flit(1.4426950408889634f));
        const std::string eff = tmp_expr("sitofp i32 " + ef + " to float");
        const std::string finite = tmp_expr("fadd float " + eff + ", " + log2_m);
        // IEEE special cases without host intrinsics.
        const std::string pos_inf = tmp_expr(
            "bitcast i32 2139095040 to float");
        const std::string neg_inf = tmp_expr(
            "bitcast i32 4286578688 to float");
        const std::string nanv = tmp_expr("bitcast i32 2143289344 to float");
        const std::string is_neg = tmp_expr(
            "fcmp olt float " + x + ", " + flit(0.0f));
        const std::string is_zero = tmp_expr(
            "fcmp oeq float " + x + ", " + flit(0.0f));
        const std::string is_inf = tmp_expr(
            "fcmp oeq float " + x + ", " + pos_inf);
        // NaN: exponent all ones and nonzero mantissa.  LLVM opt would
        // canonicalize an fcmp-based NaN test to fcmp uno, which the bounded
        // AISA FPU does not implement, so test the IEEE bits directly.
        const std::string exp_all = tmp_expr(
            "icmp eq i32 " + exp0 + ", 255");
        const std::string mant_nz = tmp_expr(
            "icmp ne i32 " +
            tmp_expr("and i32 " + bits0 + ", 8388607") + ", 0");
        const std::string is_nan = tmp_expr(
            "and i1 " + exp_all + ", " + mant_nz);
        std::string res = tmp_expr(
            "select i1 " + is_inf + ", float " + pos_inf + ", float " + finite);
        res = tmp_expr(
            "select i1 " + is_neg + ", float " + nanv + ", float " + res);
        res = tmp_expr(
            "select i1 " + is_zero + ", float " + neg_inf + ", float " + res);
        res = tmp_expr(
            "select i1 " + is_nan + ", float " + nanv + ", float " + res);
        return res;
    }

    std::string Frontend::emit_float_exp2_safe(const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string bits = tmp_expr("bitcast float " + x + " to i32");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string is_nan = tmp_expr(
            "icmp ugt i32 " + absb + ", 2139095040");
        const std::string is_pos_inf =
            tmp_expr("icmp eq i32 " + bits + ", 2139095040");
        const std::string is_neg_inf =
            tmp_expr("icmp eq i32 " + bits + ", 4286578688");
        const std::string hi = tmp_expr(
            "fcmp oge float " + x + ", " + flit(128.0f));
        const std::string lo = tmp_expr(
            "fcmp olt float " + x + ", " + flit(-150.0f));
        const std::string n = tmp_expr(
            "call float @aurora.ffloor(float " + x + ")");
        const std::string t = tmp_expr("fsub float " + x + ", " + n);
        // 2^t for t in [0,1): degree-8 Taylor polynomial of exp(t*ln2).
        std::string poly = flit(1.32154868e-6f);
        for (float c : {1.52527338e-5f, 1.54035304e-4f, 1.33335581e-3f,
                        9.61812911e-3f, 5.55041087e-2f, 2.40226507e-1f,
                        6.93147181e-1f}) {
            const std::string prod = tmp_expr("fmul float " + t + ", " + poly);
            poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        {
            const std::string prod = tmp_expr("fmul float " + t + ", " + poly);
            poly = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
        }
        const std::string ni =
            tmp_expr("fptosi float " + n + " to i32");
        const std::string e_dir = tmp_expr("add i32 " + ni + ", 127");
        const std::string pow_dir = tmp_expr(
            "bitcast i32 " + tmp_expr("shl i32 " + e_dir + ", 23") +
            " to float");
        const std::string is_low = tmp_expr("icmp slt i32 " + ni + ", -126");
        const std::string e_low = tmp_expr("add i32 " + ni + ", 159");
        const std::string pow_k = tmp_expr(
            "bitcast i32 " + tmp_expr("shl i32 " + e_low + ", 23") +
            " to float");
        const std::string scaled = tmp_expr(
            "fmul float " + poly + ", " + pow_k);
        const std::string res_low = tmp_expr(
            "fmul float " + scaled + ", " + flit(2.3283064365386963e-10f));
        const std::string res_hi =
            tmp_expr("fmul float " + poly + ", " + pow_dir);
        std::string res = tmp_expr(
            "select i1 " + is_low + ", float " + res_low + ", float " +
            res_hi);
        const std::string infv =
            tmp_expr("bitcast i32 2139095040 to float");
        res = tmp_expr("select i1 " + hi + ", float " + infv + ", float " +
                       res);
        res = tmp_expr("select i1 " + lo + ", float " + flit(0.0f) +
                       ", float " + res);
        res = tmp_expr("select i1 " + is_neg_inf + ", float " +
                       flit(0.0f) + ", float " + res);
        res = tmp_expr("select i1 " + is_pos_inf + ", float " + infv +
                       ", float " + res);
        res = tmp_expr("select i1 " + is_nan + ", float " + x + ", float " +
                       res);
        return res;
    }

    std::string Frontend::emit_float_exp(const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string y = tmp_expr(
            "fmul float " + x + ", " + flit(1.4426950408889634f));
        return emit_float_exp2_safe(y);
    }

    std::string Frontend::emit_float_log(const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        return tmp_expr("fmul float " + emit_float_log2(x) + ", " +
                        flit(0.6931471805599453f));
    }

    std::string Frontend::emit_float_sincos(const std::string& x,
                                            bool cosine) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string bits = tmp_expr("bitcast float " + x + " to i32");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string is_special = tmp_expr(
            "icmp uge i32 " + absb + ", 2139095040");
        const std::string nanv =
            tmp_expr("bitcast i32 2143289344 to float");
        const std::string y = tmp_expr(
            "fmul float " + x + ", " + flit(0.6366197723675814f));
        const std::string nf = tmp_expr(
            "call float @aurora.ffloor(float " + tmp_expr(
                "fadd float " + y + ", " + flit(0.5f)) + ")");
        const std::string r1 = tmp_expr(
            "fsub float " + x + ", " + tmp_expr(
                "fmul float " + nf + ", " + flit(1.5707962512969971f)));
        const std::string r = tmp_expr(
            "fsub float " + r1 + ", " + tmp_expr(
                "fmul float " + nf + ", " + flit(7.549789415861596e-08f)));
        const std::string r2 = tmp_expr("fmul float " + r + ", " + r);
        // sin(r) = r + r^3*(s1 + r^2*(s2 + ...))
        std::string sp = flit(-2.50521084e-08f);
        for (float c : {2.75573192e-06f, -1.98412698e-04f, 8.33333333e-03f,
                        -1.66666667e-01f}) {
            const std::string prod = tmp_expr("fmul float " + r2 + ", " + sp);
            sp = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        {
            const std::string prod = tmp_expr("fmul float " + r2 + ", " + sp);
            sp = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
        }
        const std::string sv = tmp_expr("fmul float " + r + ", " + sp);
        // cos(r) = 1 + r^2*(c1 + r^2*(c2 + ...))
        std::string cp = flit(-2.75573192e-07f);
        for (float c : {2.48015873e-05f, -1.38888889e-03f, 4.16666667e-02f,
                        -0.5f}) {
            const std::string prod = tmp_expr("fmul float " + r2 + ", " + cp);
            cp = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        {
            const std::string prod = tmp_expr("fmul float " + r2 + ", " + cp);
            cp = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
        }
        const std::string cv = cp;
        const std::string qi = tmp_expr("fptosi float " + nf + " to i32");
        const std::string q = tmp_expr("and i32 " + qi + ", 3");
        const std::string neg_sv = tmp_expr("fneg float " + sv);
        const std::string neg_cv = tmp_expr("fneg float " + cv);
        std::string res;
        if (!cosine) {
            const std::string q1 = tmp_expr("icmp eq i32 " + q + ", 1");
            const std::string q2 = tmp_expr("icmp eq i32 " + q + ", 2");
            const std::string q3 = tmp_expr("icmp eq i32 " + q + ", 3");
            res = tmp_expr("select i1 " + q1 + ", float " + cv + ", float " +
                           sv);
            res = tmp_expr("select i1 " + q2 + ", float " + neg_sv +
                           ", float " + res);
            res = tmp_expr("select i1 " + q3 + ", float " + neg_cv +
                           ", float " + res);
        } else {
            const std::string q1 = tmp_expr("icmp eq i32 " + q + ", 1");
            const std::string q2 = tmp_expr("icmp eq i32 " + q + ", 2");
            const std::string q3 = tmp_expr("icmp eq i32 " + q + ", 3");
            res = tmp_expr("select i1 " + q1 + ", float " + neg_sv +
                           ", float " + cv);
            res = tmp_expr("select i1 " + q2 + ", float " + neg_cv +
                           ", float " + res);
            res = tmp_expr("select i1 " + q3 + ", float " + sv + ", float " +
                           res);
        }
        res = tmp_expr("select i1 " + is_special + ", float " + nanv +
                       ", float " + res);
        return res;
    }

    std::string Frontend::emit_float_atan(const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string bits = tmp_expr("bitcast float " + x + " to i32");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string is_nan = tmp_expr(
            "icmp ugt i32 " + absb + ", 2139095040");
        const std::string is_inf = tmp_expr(
            "icmp eq i32 " + absb + ", 2139095040");
        const std::string neg = tmp_expr("icmp slt i32 " + bits + ", 0");
        const std::string ax = tmp_expr(
            "bitcast i32 " + absb + " to float");
        const std::string gt1 = tmp_expr(
            "fcmp ogt float " + ax + ", " + flit(1.0f));
        const std::string one = flit(1.0f);
        const std::string inv = tmp_expr("fdiv float " + one + ", " + ax);
        const std::string z = tmp_expr(
            "select i1 " + gt1 + ", float " + inv + ", float " + ax);
        const std::string big = tmp_expr(
            "fcmp ogt float " + z + ", " + flit(0.4142135623730950f));
        const std::string num =
            tmp_expr("fsub float " + z + ", " + flit(1.0f));
        const std::string den =
            tmp_expr("fadd float " + z + ", " + flit(1.0f));
        const std::string frac = tmp_expr("fdiv float " + num + ", " + den);
        const std::string u = tmp_expr(
            "select i1 " + big + ", float " + frac + ", float " + z);
        const std::string u2 = tmp_expr("fmul float " + u + ", " + u);
        std::string poly = flit(0.06666666667f);  // +1/15
        // Horner: 1/15 is wrong sign; atan series coefficients:
        // -1/3, +1/5, -1/7, +1/9, -1/11, +1/13, -1/15.
        poly = flit(-1.0f / 15.0f);
        for (float c : {1.0f / 13.0f, -1.0f / 11.0f, 1.0f / 9.0f,
                        -1.0f / 7.0f, 1.0f / 5.0f, -1.0f / 3.0f}) {
            const std::string prod = tmp_expr("fmul float " + u2 + ", " + poly);
            poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        {
            const std::string prod = tmp_expr("fmul float " + u2 + ", " + poly);
            poly = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
        }
        const std::string at = tmp_expr("fmul float " + u + ", " + poly);
        const std::string base = tmp_expr(
            "select i1 " + big + ", float " + flit(0.7853981633974483f) +
            ", float " + flit(0.0f));
        const std::string r0 = tmp_expr("fadd float " + base + ", " + at);
        const std::string r1 = tmp_expr(
            "fsub float " + flit(1.5707963267948966f) + ", " + r0);
        const std::string r = tmp_expr(
            "select i1 " + gt1 + ", float " + r1 + ", float " + r0);
        const std::string nr = tmp_expr("fneg float " + r);
        std::string res = tmp_expr(
            "select i1 " + neg + ", float " + nr + ", float " + r);
        const std::string inf_neg =
            tmp_expr("fneg float " + flit(1.5707963267948966f));
        const std::string inf_res = tmp_expr(
            "select i1 " + neg + ", float " + inf_neg + ", float " +
            flit(1.5707963267948966f));
        res = tmp_expr("select i1 " + is_inf + ", float " + inf_res +
                       ", float " + res);
        res = tmp_expr("select i1 " + is_nan + ", float " + x + ", float " +
                       res);
        return res;
    }

    std::string Frontend::emit_float_atan2(const std::string& y,
                                           const std::string& x) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string ybits = tmp_expr("bitcast float " + y + " to i32");
        const std::string xbits = tmp_expr("bitcast float " + x + " to i32");
        const std::string yabs = tmp_expr("and i32 " + ybits + ", 2147483647");
        const std::string xabs = tmp_expr("and i32 " + xbits + ", 2147483647");
        const std::string ynan = tmp_expr("icmp ugt i32 " + yabs + ", 2139095040");
        const std::string xnan = tmp_expr("icmp ugt i32 " + xabs + ", 2139095040");
        const std::string anynan = tmp_expr("or i1 " + ynan + ", " + xnan);
        const std::string yneg = tmp_expr("icmp slt i32 " + ybits + ", 0");
        const std::string xneg = tmp_expr("icmp slt i32 " + xbits + ", 0");
        const std::string xzero = tmp_expr("icmp eq i32 " + xabs + ", 0");
        const std::string yzero = tmp_expr("icmp eq i32 " + yabs + ", 0");
        const std::string ay = tmp_expr("bitcast i32 " + yabs + " to float");
        const std::string ax = tmp_expr("bitcast i32 " + xabs + " to float");
        const std::string both_inf = tmp_expr(
            "and i1 " + tmp_expr("icmp eq i32 " + yabs + ", 2139095040") +
            ", " + tmp_expr("icmp eq i32 " + xabs + ", 2139095040"));
        const std::string ax_ge_ay = tmp_expr(
            "fcmp oge float " + ax + ", " + ay);
        const std::string q_big = tmp_expr(
            "fdiv float " + ay + ", " + ax);
        const std::string q_small = tmp_expr(
            "fdiv float " + ax + ", " + ay);
        const std::string ratio = tmp_expr(
            "select i1 " + ax_ge_ay + ", float " + q_big + ", float " +
            q_small);
        const std::string ratio_safe = tmp_expr(
            "select i1 " + both_inf + ", float " + flit(1.0f) + ", float " +
            ratio);
        const std::string at = emit_float_atan(ratio_safe);
        const std::string comp = tmp_expr(
            "fsub float " + flit(1.5707963267948966f) + ", " + at);
        const std::string mag0 = tmp_expr(
            "select i1 " + ax_ge_ay + ", float " + at + ", float " + comp);
        const std::string pi_minus = tmp_expr(
            "fsub float " + flit(3.1415926535897932f) + ", " + mag0);
        const std::string mag = tmp_expr(
            "select i1 " + xneg + ", float " + pi_minus + ", float " + mag0);
        const std::string nmag = tmp_expr("fneg float " + mag);
        const std::string signed_mag = tmp_expr(
            "select i1 " + yneg + ", float " + nmag + ", float " + mag);
        const std::string pi2_neg =
            tmp_expr("fneg float " + flit(1.5707963267948966f));
        const std::string xaxis = tmp_expr(
            "select i1 " + yneg + ", float " + pi2_neg + ", float " +
            flit(1.5707963267948966f));
        const std::string zero_res = tmp_expr(
            "select i1 " + yneg + ", float " + flit(-0.0f) + ", float " +
            flit(0.0f));
        const std::string pi_neg =
            tmp_expr("fneg float " + flit(3.1415926535897932f));
        const std::string xaxis_neg = tmp_expr(
            "select i1 " + yneg + ", float " + pi_neg + ", float " +
            flit(3.1415926535897932f));
        const std::string both_zero = tmp_expr(
            "select i1 " + xneg + ", float " + xaxis_neg + ", float " +
            zero_res);
        const std::string x_axis_res = tmp_expr(
            "select i1 " + yzero + ", float " + both_zero + ", float " +
            xaxis);
        std::string ax_res = tmp_expr(
            "select i1 " + xzero + ", float " + x_axis_res + ", float " +
            signed_mag);
        const std::string nanv =
            tmp_expr("bitcast i32 2143289344 to float");
        ax_res = tmp_expr("select i1 " + anynan + ", float " + nanv +
                          ", float " + ax_res);
        return ax_res;
    }

    void Frontend::emit_modf_f32(const std::string& x, std::string* frac,
                                 std::string* intpart) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string bits = tmp_expr("bitcast float " + x + " to i32");
        const std::string sign =
            tmp_expr("and i32 " + bits + ", 2147483648");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string exp = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + absb + ", 23") + ", 255");
        const std::string lt_one = tmp_expr("icmp slt i32 " + exp + ", 127");
        const std::string ge_23 = tmp_expr("icmp sge i32 " + exp + ", 150");
        const std::string shift = tmp_expr("sub i32 150, " + exp);
        const std::string one = tmp_expr("shl i32 1, " + shift);
        const std::string mask = tmp_expr("sub i32 " + one + ", 1");
        const std::string frac_bits = tmp_expr("and i32 " + absb + ", " + mask);
        const std::string trunc_abs = tmp_expr("sub i32 " + absb + ", " +
                                               frac_bits);
        const std::string trunc_bits = tmp_expr(
            "or i32 " + trunc_abs + ", " + sign);
        const std::string trunc_mid = tmp_expr(
            "bitcast i32 " + trunc_bits + " to float");
        const std::string frac_mid = tmp_expr(
            "fsub float " + x + ", " + trunc_mid);
        const std::string signed_zero = tmp_expr(
            "bitcast i32 " + sign + " to float");
        std::string ip = tmp_expr(
            "select i1 " + lt_one + ", float " + signed_zero + ", float " +
            trunc_mid);
        ip = tmp_expr("select i1 " + ge_23 + ", float " + x + ", float " + ip);
        std::string fp = tmp_expr(
            "select i1 " + lt_one + ", float " + x + ", float " + frac_mid);
        fp = tmp_expr(
            "select i1 " + ge_23 + ", float " + signed_zero + ", float " + fp);
        (void)flit;
        *frac = fp;
        *intpart = ip;
    }

    void Frontend::emit_frexp_f32(const std::string& x, std::string* sig,
                                  std::string* exp_i32) {
        const std::string bits = tmp_expr("bitcast float " + x + " to i32");
        const std::string sign =
            tmp_expr("and i32 " + bits + ", 2147483648");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string exp = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + absb + ", 23") + ", 255");
        const std::string mant =
            tmp_expr("and i32 " + absb + ", 8388607");
        const std::string mant_nz = tmp_expr("icmp ne i32 " + mant + ", 0");
        const std::string exp_zero = tmp_expr("icmp eq i32 " + exp + ", 0");
        const std::string exp_spec = tmp_expr("icmp eq i32 " + exp + ", 255");
        const std::string is_sub = tmp_expr(
            "and i1 " + exp_zero + ", " + mant_nz);
        const std::string is_norm = tmp_expr(
            "and i1 " + tmp_expr("xor i1 " + exp_zero + ", true") + ", " +
            tmp_expr("xor i1 " + exp_spec + ", true"));
        const std::string norm_bits = tmp_expr(
            "or i32 " + tmp_expr("or i32 " + sign + ", 1056964608") + ", " +
            mant);
        const std::string norm_exp = tmp_expr("sub i32 " + exp + ", 126");
        const std::string lz =
            tmp_expr("call i32 @aurora.clz(i32 " + mant + ")");
        const std::string p = tmp_expr("sub i32 31, " + lz);
        const std::string shift = tmp_expr("sub i32 23, " + p);
        const std::string norm_mant = tmp_expr(
            "and i32 " + tmp_expr("shl i32 " + mant + ", " + shift) +
            ", 8388607");
        const std::string sub_bits = tmp_expr(
            "or i32 " + tmp_expr("or i32 " + sign + ", 1056964608") + ", " +
            norm_mant);
        const std::string sub_exp = tmp_expr("sub i32 " + p + ", 148");
        const std::string sig_bits = tmp_expr(
            "select i1 " + is_sub + ", i32 " + sub_bits + ", i32 " +
            tmp_expr("select i1 " + is_norm + ", i32 " + norm_bits +
                     ", i32 " + bits));
        const std::string exp_val = tmp_expr(
            "select i1 " + is_sub + ", i32 " + sub_exp + ", i32 " +
            tmp_expr("select i1 " + is_norm + ", i32 " + norm_exp +
                     ", i32 0"));
        *sig = tmp_expr("bitcast i32 " + sig_bits + " to float");
        *exp_i32 = exp_val;
    }

    std::string Frontend::emit_ldexp_f32(const std::string& x,
                                         const std::string& exp_i32) {
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        (void)flit;
        auto clamp_exp = [&](const std::string& v, const char* lo_pred,
                             const char* hi_pred, int lo, int hi) {
            const std::string is_lo =
                tmp_expr(std::string("icmp ") + lo_pred + " i32 " + v + ", " +
                         std::to_string(lo));
            const std::string is_hi =
                tmp_expr(std::string("icmp ") + hi_pred + " i32 " + v + ", " +
                         std::to_string(hi));
            const std::string low = tmp_expr(
                "select i1 " + is_lo + ", i32 " + std::to_string(lo) +
                ", i32 " + v);
            return tmp_expr("select i1 " + is_hi + ", i32 " +
                            std::to_string(hi) + ", i32 " + low);
        };
        const std::string exp0 =
            clamp_exp(exp_i32, "slt", "sgt", -500, 500);
        const std::string e1 = clamp_exp(exp0, "slt", "sgt", -126, 127);
        const std::string r1 = tmp_expr("sub i32 " + exp0 + ", " + e1);
        const std::string e2 = clamp_exp(r1, "slt", "sgt", -126, 127);
        const std::string r2 = tmp_expr("sub i32 " + r1 + ", " + e2);
        const std::string e3 = clamp_exp(r2, "slt", "sgt", -126, 127);
        const std::string r3 = tmp_expr("sub i32 " + r2 + ", " + e3);
        const std::string e4 = clamp_exp(r3, "slt", "sgt", -126, 127);
        auto pow2 = [&](const std::string& e) {
            const std::string eb = tmp_expr("add i32 " + e + ", 127");
            return tmp_expr("bitcast i32 " +
                            tmp_expr("shl i32 " + eb + ", 23") + " to float");
        };
        const std::string v1 = tmp_expr(
            "fmul float " + x + ", " + pow2(e1));
        const std::string v2 = tmp_expr(
            "fmul float " + v1 + ", " + pow2(e2));
        const std::string v3 = tmp_expr(
            "fmul float " + v2 + ", " + pow2(e3));
        return tmp_expr("fmul float " + v3 + ", " + pow2(e4));
    }

    bool Frontend::glsl_scalar(uint32_t op, uint32_t type_id,
                     const std::vector<Emitted>& a, Emitted* out,
                     std::string* error, const Type* type_override) {
        const Type* t = type_override ? type_override : type_of(type_id);
        if (!t) return fail(error, "GLSL ext result has an unknown type");
        auto need = [&](size_t n) -> bool {
            if (a.size() != n)
                return fail(error, "GLSL.std.450 op " + std::to_string(op) +
                                       " expects " + std::to_string(n) +
                                       " operand(s)");
            return true;
        };
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const bool half_result =
            t->kind == Type::Float && t->width == 16;
        // Half-precision scalar GLSL.std.450 operations are evaluated by
        // widening the raw binary16 operands to binary32, running the
        // existing exact 32-bit lowering, and converting the result back to
        // binary16.  f16<->f32 conversion is exact for finite/Inf/NaN inputs
        // in the widening direction, so all rounding happens once at the
        // result conversion (or per operation, matching half arithmetic).
        if (half_result && !a.empty()) {
            bool all_half = true;
            for (const Emitted& e : a)
                if (e.is_vector() || e.is_matrix() || e.ty != "i16")
                    all_half = false;
            if (all_half) {
                Type f32;
                f32.kind = Type::Float;
                f32.width = 32;
                std::vector<Emitted> fa;
                fa.reserve(a.size());
                for (const Emitted& e : a) {
                    Emitted f;
                    f.ty = "float";
                    f.uniform = e.uniform;
                    f.text = f16_to_f32_value(e.text);
                    fa.push_back(f);
                }
                Emitted r;
                if (!glsl_scalar(op, 0, fa, &r, error, &f32)) return false;
                out->ty = "i16";
                out->uniform = r.uniform;
                out->text = f32_to_f16_value(r.text);
                return true;
            }
        }
        // GLSL.std.450 integer operations on 8/16-bit declared types run on
        // the promoted i32 representation; normalize the low bits back into
        // that representation according to the declared result signedness.
        auto wrap_narrow_int = [&](Emitted* e) {
            if (!e || e->ty != "i32" || t->kind != Type::Int ||
                t->width >= 32)
                return;
            const uint32_t w = t->width;
            const std::string sh = std::to_string(32 - w);
            const std::string l =
                tmp_expr("shl i32 " + e->text + ", " + sh);
            e->text = tmp_expr(
                std::string(t->is_signed ? "ashr i32 " : "lshr i32 ") + l +
                ", " + sh);
        };
        auto float_unary = [&](const char* fn) -> bool {
            if (!need(1)) return false;
            if (a[0].ty != "float") {
                if (a[0].ty == "i16" && half_result) {
                    const std::string f = f16_to_f32_value(a[0].text);
                    const std::string r = tmp_expr(
                        std::string("call float @aurora.") + fn +
                        "(float " + f + ")");
                    out->ty = "i16";
                    out->uniform = a[0].uniform;
                    out->text = f32_to_f16_value(r);
                    return true;
                }
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs a 32-bit float operand");
            }
            out->ty = "float";
            out->uniform = a[0].uniform;
            out->text = tmp_expr(std::string("call float @aurora.") + fn +
                                 "(float " + a[0].text + ")");
            return true;
        };
        auto float_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            const bool x16 = a[0].ty == "i16" && a[1].ty == "i16" &&
                             half_result;
            if (a[0].ty != "float" && !x16)
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit float operands");
            if (a[1].ty != "float" && !x16)
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit float operands");
            const std::string x =
                x16 ? f16_to_f32_value(a[0].text) : a[0].text;
            const std::string y =
                x16 ? f16_to_f32_value(a[1].text) : a[1].text;
            const std::string r = tmp_expr(
                std::string("call float @aurora.") + fn + "(float " + x +
                ", float " + y + ")");
            out->ty = x16 ? "i16" : "float";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = x16 ? f32_to_f16_value(r) : r;
            return true;
        };
        auto int_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            if (a[0].ty == "i64" || a[1].ty == "i64") {
                if (a[0].ty != "i64" || a[1].ty != "i64")
                    return fail(error, std::string("GLSL.std.450 ") + fn +
                                           " needs matching integer widths");
                const bool is_min =
                    std::strcmp(fn, "imin") == 0 ||
                    std::strcmp(fn, "umin") == 0;
                const bool is_signed =
                    std::strcmp(fn, "imin") == 0 ||
                    std::strcmp(fn, "imax") == 0;
                const std::string pred = is_min
                    ? (is_signed ? "slt" : "ult")
                    : (is_signed ? "sgt" : "ugt");
                const std::string c = tmp_expr(
                    "icmp " + pred + " i64 " + a[0].text + ", " +
                    a[1].text);
                out->ty = "i64";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = tmp_expr(
                    "select i1 " + c + ", i64 " + a[0].text + ", i64 " +
                    a[1].text);
                return true;
            }
            if (a[0].ty != "i32" || a[1].ty != "i32")
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32/64-bit integer operands");
            out->ty = "i32";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = tmp_expr(std::string("call i32 @aurora.") + fn +
                                 "(i32 " + a[0].text + ", i32 " + a[1].text +
                                 ")");
            wrap_narrow_int(out);
            return true;
        };
        auto find_bit = [&](uint32_t which) -> bool {
            if (!need(1)) return false;
            const Emitted& v = a[0];
            if (v.ty != "i32" && v.ty != "i64")
                return fail(error, "GLSL.std.450 FindILsb/FindSMsb/FindUMsb "
                                   "needs a 32/64-bit integer operand");
            if (t->kind != Type::Int || (t->width != 32 && t->width != 64))
                return fail(error, "GLSL.std.450 Find* result must be a "
                                   "32/64-bit integer");
            const bool wide = v.ty == "i64";
            std::string lo = v.text;
            std::string hi;
            if (wide) {
                const std::string hi_sh =
                    tmp_expr("lshr i64 " + v.text + ", 32");
                lo = tmp_expr("trunc i64 " + v.text + " to i32");
                hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
            }
            std::string idx;
            if (which == GlslFindILsb) {
                if (!wide) {
                    const std::string nz =
                        tmp_expr("icmp ne i32 " + v.text + ", 0");
                    const std::string ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + v.text +
                                 ")");
                    idx = tmp_expr("select i1 " + nz + ", i32 " + ctz +
                                   ", i32 -1");
                } else {
                    const std::string lo_nz =
                        tmp_expr("icmp ne i32 " + lo + ", 0");
                    const std::string hi_nz =
                        tmp_expr("icmp ne i32 " + hi + ", 0");
                    const std::string lo_ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + lo + ")");
                    const std::string hi_ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + hi + ")");
                    const std::string hi_pos =
                        tmp_expr("add i32 " + hi_ctz + ", 32");
                    const std::string pick_hi = tmp_expr(
                        "select i1 " + hi_nz + ", i32 " + hi_pos +
                        ", i32 -1");
                    idx = tmp_expr("select i1 " + lo_nz + ", i32 " +
                                   lo_ctz + ", i32 " + pick_hi);
                }
            } else {
                std::string src = v.text;
                if (which == GlslFindSMsb) {
                    const std::string neg =
                        tmp_expr("icmp slt " + v.ty + " " + v.text + ", 0");
                    const std::string inv = tmp_expr(
                        "xor " + v.ty + " " + v.text + ", -1");
                    src = tmp_expr("select i1 " + neg + ", " + v.ty + " " +
                                   inv + ", " + v.ty + " " + v.text);
                    if (wide) {
                        const std::string hi_sh =
                            tmp_expr("lshr i64 " + src + ", 32");
                        lo = tmp_expr("trunc i64 " + src + " to i32");
                        hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
                    }
                }
                if (!wide) {
                    const std::string nz =
                        tmp_expr("icmp ne i32 " + src + ", 0");
                    const std::string clz =
                        tmp_expr("call i32 @aurora.clz(i32 " + src + ")");
                    const std::string msb =
                        tmp_expr("sub i32 31, " + clz);
                    idx = tmp_expr("select i1 " + nz + ", i32 " + msb +
                                   ", i32 -1");
                } else {
                    const std::string lo_nz =
                        tmp_expr("icmp ne i32 " + lo + ", 0");
                    const std::string hi_nz =
                        tmp_expr("icmp ne i32 " + hi + ", 0");
                    const std::string clz_lo =
                        tmp_expr("call i32 @aurora.clz(i32 " + lo + ")");
                    const std::string clz_hi =
                        tmp_expr("call i32 @aurora.clz(i32 " + hi + ")");
                    const std::string msb_lo =
                        tmp_expr("sub i32 31, " + clz_lo);
                    const std::string msb_hi =
                        tmp_expr("sub i32 63, " + clz_hi);
                    const std::string pick_lo = tmp_expr(
                        "select i1 " + lo_nz + ", i32 " + msb_lo +
                        ", i32 -1");
                    idx = tmp_expr("select i1 " + hi_nz + ", i32 " +
                                   msb_hi + ", i32 " + pick_lo);
                }
            }
            out->ty = t->width == 64 ? "i64" : "i32";
            out->uniform = v.uniform;
            if (t->width == 64)
                out->text = tmp_expr("sext i32 " + idx + " to i64");
            else
                out->text = idx;
            return true;
        };
        switch (op) {
            case GlslFAbs:
                return float_unary("fabs");
            case GlslRound: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Round needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string neg = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(0.0f));
                const std::string adj = tmp_expr(
                    "select i1 " + neg + ", float " + flit(-0.5f) +
                    ", float " + flit(0.5f));
                const std::string shifted =
                    tmp_expr("fadd float " + x + ", " + adj);
                const std::string fl = tmp_expr(
                    "call float @aurora.ffloor(float " + shifted + ")");
                const std::string ce = tmp_expr(
                    "call float @aurora.fceil(float " + shifted + ")");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("select i1 " + neg + ", float " + ce +
                                     ", float " + fl);
                return true;
            }
            case GlslRoundEven: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 RoundEven needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string fl = tmp_expr(
                    "call float @aurora.ffloor(float " + x + ")");
                const std::string frac = tmp_expr("fsub float " + x + ", " +
                                                  fl);
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + frac + ", " + flit(0.5f));
                const std::string eq = tmp_expr(
                    "fcmp oeq float " + frac + ", " + flit(0.5f));
                const std::string ni =
                    tmp_expr("fptosi float " + fl + " to i32");
                const std::string odd = tmp_expr(
                    "icmp ne i32 " + tmp_expr("and i32 " + ni + ", 1") +
                    ", 0");
                const std::string tie =
                    tmp_expr("and i1 " + eq + ", " + odd);
                const std::string bump =
                    tmp_expr("or i1 " + gt + ", " + tie);
                const std::string inc =
                    tmp_expr("fadd float " + fl + ", " + flit(1.0f));
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("select i1 " + bump + ", float " + inc +
                                     ", float " + fl);
                return true;
            }
            case GlslRadians:
            case GlslDegrees: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Radians/Degrees needs a "
                                       "32-bit float operand");
                const float pi = 3.14159265358979323846f;
                const float k = op == GlslRadians ? pi / 180.0f
                                                  : 180.0f / pi;
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fmul float " + a[0].text + ", " +
                                     flit(k));
                return true;
            }
            case GlslInverseSqrt: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 InverseSqrt needs a "
                                       "32-bit float operand");
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + a[0].text + ")");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fdiv float " + flit(1.0f) + ", " + sq);
                return true;
            }
            case GlslFSign: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 FSign needs a 32-bit "
                                       "float operand");
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + a[0].text + ", " + flit(0.0f));
                const std::string lt = tmp_expr(
                    "fcmp olt float " + a[0].text + ", " + flit(0.0f));
                const std::string one =
                    tmp_expr("select i1 " + gt + ", float " + flit(1.0f) +
                             ", float " + flit(0.0f));
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text =
                    tmp_expr("select i1 " + lt + ", float " + flit(-1.0f) +
                             ", float " + one);
                return true;
            }
            case GlslFMix: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 FMix needs 32-bit "
                                           "float operands");
                const std::string inv = tmp_expr(
                    "fsub float " + flit(1.0f) + ", " + a[2].text);
                const std::string p0 =
                    tmp_expr("fmul float " + a[0].text + ", " + inv);
                const std::string p1 =
                    tmp_expr("fmul float " + a[1].text + ", " + a[2].text);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr("fadd float " + p0 + ", " + p1);
                return true;
            }
            case GlslStep: {
                if (!need(2)) return false;
                if (a[0].ty != "float" || a[1].ty != "float")
                    return fail(error, "GLSL.std.450 Step needs 32-bit float "
                                       "operands");
                const std::string ge = tmp_expr(
                    "fcmp oge float " + a[1].text + ", " + a[0].text);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = tmp_expr("select i1 " + ge + ", float " +
                                     flit(1.0f) + ", float " + flit(0.0f));
                return true;
            }
            case GlslSmoothStep: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 SmoothStep needs "
                                           "32-bit float operands");
                const std::string span =
                    tmp_expr("fsub float " + a[1].text + ", " + a[0].text);
                const std::string dx =
                    tmp_expr("fsub float " + a[2].text + ", " + a[0].text);
                const std::string q = tmp_expr("fdiv float " + dx + ", " +
                                               span);
                const std::string lo = tmp_expr(
                    "call float @aurora.fmax(float " + q + ", float " +
                    flit(0.0f) + ")");
                const std::string t = tmp_expr(
                    "call float @aurora.fmin(float " + lo + ", float " +
                    flit(1.0f) + ")");
                const std::string t2 = tmp_expr("fmul float " + t + ", " + t);
                const std::string two_t =
                    tmp_expr("fmul float " + flit(2.0f) + ", " + t);
                const std::string c = tmp_expr(
                    "fsub float " + flit(3.0f) + ", " + two_t);
                out->ty = "float";
                out->uniform =
                    a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr("fmul float " + t2 + ", " + c);
                return true;
            }
            case GlslFma: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 Fma needs 32-bit "
                                           "float operands");
                out->ty = "float";
                out->uniform =
                    a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    "call float @aurora.ffma(float " + a[0].text +
                    ", float " + a[1].text + ", float " + a[2].text + ")");
                return true;
            }
            case GlslExp2: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Exp2 needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                // Range reduction x = n + t, n = floor(x), t in [0,1).
                // 2^t uses a degree-5 minimax/Taylor polynomial around 1
                // (max relative error ~1e-5 on [0,1]); 2^n is built directly
                // from the IEEE-754 exponent field, so integer exponents are
                // exact.
                const std::string n = tmp_expr(
                    "call float @aurora.ffloor(float " + x + ")");
                const std::string t =
                    tmp_expr("fsub float " + x + ", " + n);
                std::string poly = flit(0.00133335581f);
                for (float c : {0.00961812911f, 0.05550410866f,
                                0.24022650696f, 0.69314718056f}) {
                    const std::string prod =
                        tmp_expr("fmul float " + t + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
                }
                {
                    const std::string prod =
                        tmp_expr("fmul float " + t + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(1.0f) + ", " +
                                    prod);
                }
                const std::string nc = tmp_expr(
                    "call float @aurora.fmin(float " +
                    tmp_expr("call float @aurora.fmax(float " + n +
                             ", float " + flit(-126.0f) + ")") +
                    ", float " + flit(127.0f) + ")");
                const std::string ni =
                    tmp_expr("fptosi float " + nc + " to i32");
                const std::string bits = tmp_expr(
                    "shl i32 " + tmp_expr("add i32 " + ni + ", 127") +
                    ", 23");
                const std::string pow2n =
                    tmp_expr("bitcast i32 " + bits + " to float");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fmul float " + poly + ", " + pow2n);
                return true;
            }
            case GlslLog2: {
                if (!need(1)) return false;
                if (a[0].is_vector())
                    return fail(error, "GLSL.std.450 Log2 scalar result "
                                       "requires a scalar operand");
                if (a[0].ty == "i16" && half_result) {
                    const std::string f = f16_to_f32_value(a[0].text);
                    const std::string r = emit_float_log2(f);
                    out->ty = "i16";
                    out->uniform = a[0].uniform;
                    out->text = f32_to_f16_value(r);
                    return true;
                }
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Log2 needs a 32-bit "
                                       "float operand");
                if (t->kind != Type::Float || t->width != 32)
                    return fail(error, "GLSL.std.450 Log2 result must be a "
                                       "32-bit float");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = emit_float_log2(a[0].text);
                return true;
            }
            case GlslSqrt:
                return float_unary("fsqrt");
            case GlslTrunc:
                return float_unary("ftrunc");
            case GlslFloor:
                return float_unary("ffloor");
            case GlslCeil:
                return float_unary("fceil");
            case GlslFract:
                return float_unary("ffract");
            case GlslSSign:
                if (!need(1)) return false;
                if (a[0].ty != "i32" && a[0].ty != "i64")
                    return fail(error, "GLSL.std.450 SSign needs a 32/64-bit "
                                       "integer operand");
                {
                    const std::string ty = a[0].ty;
                    const std::string neg = tmp_expr(
                        "icmp slt " + ty + " " + a[0].text + ", 0");
                    const std::string pos = tmp_expr(
                        "icmp sgt " + ty + " " + a[0].text + ", 0");
                    const std::string nz = tmp_expr(
                        "select i1 " + neg + ", " + ty + " -1, " + ty +
                        " 0");
                    out->ty = ty;
                    out->uniform = a[0].uniform;
                    out->text = tmp_expr(
                        "select i1 " + pos + ", " + ty + " 1, " + ty + " " +
                        nz);
                    wrap_narrow_int(out);
                    return true;
                }
            case GlslSAbs:
                if (!need(1)) return false;
                if (a[0].ty == "i64") {
                    const std::string neg =
                        tmp_expr("sub i64 0, " + a[0].text);
                    const std::string lt =
                        tmp_expr("icmp slt i64 " + a[0].text + ", 0");
                    out->ty = "i64";
                    out->uniform = a[0].uniform;
                    out->text = tmp_expr(
                        "select i1 " + lt + ", i64 " + neg + ", i64 " +
                        a[0].text);
                    return true;
                }
                if (a[0].ty != "i32")
                    return fail(error, "GLSL.std.450 SAbs needs a 32/64-bit "
                                       "integer operand");
                out->ty = "i32";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("call i32 @aurora.iabs(i32 " +
                                     a[0].text + ")");
                wrap_narrow_int(out);
                return true;
            case GlslFMin:
                return float_binary("fmin");
            case GlslFMax:
                return float_binary("fmax");
            case GlslSMin:
                return int_binary("imin");
            case GlslSMax:
                return int_binary("imax");
            case GlslUMin:
                return int_binary("umin");
            case GlslUMax:
                return int_binary("umax");
            case GlslFClamp: {
                if (!need(3)) return false;
                const bool half_clamp = half_result && a[0].ty == "i16" &&
                                        a[1].ty == "i16" && a[2].ty == "i16";
                for (const Emitted& e : a)
                    if (e.ty != "float" && !half_clamp)
                        return fail(error, "GLSL.std.450 FClamp needs "
                                           "32-bit float operands");
                auto to_f32 = [&](const Emitted& e) {
                    return half_clamp ? f16_to_f32_value(e.text) : e.text;
                };
                const std::string lo = tmp_expr(
                    "call float @aurora.fmax(float " + to_f32(a[0]) +
                    ", float " + to_f32(a[1]) + ")");
                const std::string r = tmp_expr(
                    "call float @aurora.fmin(float " + lo + ", float " +
                    to_f32(a[2]) + ")");
                out->ty = half_clamp ? "i16" : "float";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = half_clamp ? f32_to_f16_value(r) : r;
                return true;
            }
            case GlslSClamp:
            case GlslUClamp: {
                if (!need(3)) return false;
                if (a[0].ty == "i64" || a[1].ty == "i64" || a[2].ty == "i64") {
                    for (const Emitted& e : a)
                        if (e.ty != "i64")
                            return fail(error, "GLSL.std.450 i64 clamp needs "
                                               "matching 64-bit integer "
                                               "operands");
                    const bool sign = op == GlslSClamp;
                    const std::string hi_pred = tmp_expr(
                        std::string("icmp ") + (sign ? "sgt" : "ugt") +
                        " i64 " + a[0].text + ", " + a[1].text);
                    const std::string lo = tmp_expr(
                        "select i1 " + hi_pred + ", i64 " + a[0].text +
                        ", i64 " + a[1].text);
                    const std::string lo_pred = tmp_expr(
                        std::string("icmp ") + (sign ? "slt" : "ult") +
                        " i64 " + lo + ", " + a[2].text);
                    out->ty = "i64";
                    out->uniform =
                        a[0].uniform && a[1].uniform && a[2].uniform;
                    out->text = tmp_expr(
                        "select i1 " + lo_pred + ", i64 " + lo + ", i64 " +
                        a[2].text);
                    return true;
                }
                for (const Emitted& e : a)
                    if (e.ty != "i32")
                        return fail(error, "GLSL.std.450 integer clamp needs "
                                           "32-bit integer operands");
                const bool sign = op == GlslSClamp;
                const std::string lo = tmp_expr(
                    std::string("call i32 @aurora.") +
                    (sign ? "imax" : "umax") + "(i32 " + a[0].text +
                    ", i32 " + a[1].text + ")");
                out->ty = "i32";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    std::string("call i32 @aurora.") +
                    (sign ? "imin" : "umin") + "(i32 " + lo + ", i32 " +
                    a[2].text + ")");
                wrap_narrow_int(out);
                return true;
            }
            case GlslFindILsb:
            case GlslFindSMsb:
            case GlslFindUMsb:
                return find_bit(op);
            case GlslNMin:
            case GlslNMax: {
                if (!need(2)) return false;
                if (a[0].ty != "float" || a[1].ty != "float")
                    return fail(error, "GLSL.std.450 NMin/NMax needs 32-bit "
                                       "float operands");
                const char* fn = op == GlslNMin ? "fmin" : "fmax";
                const std::string xnan =
                    tmp_expr("fcmp uno float " + a[0].text + ", " +
                             a[0].text);
                const std::string ynan =
                    tmp_expr("fcmp uno float " + a[1].text + ", " +
                             a[1].text);
                const std::string anynan =
                    tmp_expr("or i1 " + xnan + ", " + ynan);
                const std::string nmin = tmp_expr(
                    std::string("call float @aurora.") + fn + "(float " +
                    a[0].text + ", float " + a[1].text + ")");
                const std::string nanval = tmp_expr(
                    "select i1 " + xnan + ", float " + a[0].text +
                    ", float " + a[1].text);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = tmp_expr(
                    "select i1 " + anynan + ", float " + nanval +
                    ", float " + nmin);
                return true;
            }
            case GlslNClamp: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 NClamp needs 32-bit "
                                           "float operands");
                const std::string inner = tmp_expr(
                    "call float @aurora.fmax(float " + a[0].text +
                    ", float " + a[1].text + ")");
                out->ty = "float";
                out->uniform =
                    a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    "call float @aurora.fmin(float " + inner + ", float " +
                    a[2].text + ")");
                return true;
            }
            case GlslSin:
            case GlslCos: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Sin/Cos needs a 32-bit "
                                       "float operand");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = emit_float_sincos(a[0].text, op == GlslCos);
                return true;
            }
            case GlslTan: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Tan needs a 32-bit "
                                       "float operand");
                const std::string s =
                    emit_float_sincos(a[0].text, false);
                const std::string c =
                    emit_float_sincos(a[0].text, true);
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fdiv float " + s + ", " + c);
                return true;
            }
            case GlslAsin: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Asin needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ax =
                    tmp_expr("call float @aurora.fabs(float " + x + ")");
                const std::string one = flit(1.0f);
                const std::string a1 = tmp_expr("fsub float " + one + ", " + x);
                const std::string a2 = tmp_expr("fadd float " + one + ", " + x);
                const std::string prod = tmp_expr("fmul float " + a1 + ", " + a2);
                const std::string clamped = tmp_expr(
                    "call float @aurora.fmax(float " + prod + ", float " +
                    flit(0.0f) + ")");
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + clamped + ")");
                const std::string ratio = tmp_expr("fdiv float " + x + ", " + sq);
                const std::string at = emit_float_atan(ratio);
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + ax + ", " + flit(1.0f));
                const std::string is_one = tmp_expr(
                    "fcmp oge float " + ax + ", " + flit(1.0f));
                const std::string negx = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(0.0f));
                const std::string neg_pi2 = tmp_expr(
                    "fneg float " + flit(1.5707963267948966f));
                const std::string one_res = tmp_expr(
                    "select i1 " + negx + ", float " + neg_pi2 + ", float " +
                    flit(1.5707963267948966f));
                const std::string nanv =
                    tmp_expr("bitcast i32 2143289344 to float");
                std::string res = tmp_expr(
                    "select i1 " + is_one + ", float " + one_res +
                    ", float " + at);
                res = tmp_expr("select i1 " + gt + ", float " + nanv +
                               ", float " + res);
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = res;
                return true;
            }
            case GlslAcos: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Acos needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ax =
                    tmp_expr("call float @aurora.fabs(float " + x + ")");
                const std::string one = flit(1.0f);
                const std::string a1 = tmp_expr("fsub float " + one + ", " + x);
                const std::string a2 = tmp_expr("fadd float " + one + ", " + x);
                const std::string ratio = tmp_expr("fdiv float " + a1 + ", " + a2);
                const std::string clamped = tmp_expr(
                    "call float @aurora.fmax(float " + ratio + ", float " +
                    flit(0.0f) + ")");
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + clamped + ")");
                const std::string at = emit_float_atan(sq);
                std::string res = tmp_expr("fmul float " + flit(2.0f) + ", " +
                                           at);
                const std::string eq_m1 = tmp_expr(
                    "fcmp oeq float " + x + ", " + flit(-1.0f));
                res = tmp_expr("select i1 " + eq_m1 + ", float " +
                               flit(3.1415926535897932f) + ", float " + res);
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + ax + ", " + flit(1.0f));
                const std::string nanv =
                    tmp_expr("bitcast i32 2143289344 to float");
                res = tmp_expr("select i1 " + gt + ", float " + nanv +
                               ", float " + res);
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = res;
                return true;
            }
            case GlslAtan: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Atan needs a 32-bit "
                                       "float operand");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = emit_float_atan(a[0].text);
                return true;
            }
            case GlslAtan2: {
                if (!need(2)) return false;
                if (a[0].ty != "float" || a[1].ty != "float")
                    return fail(error, "GLSL.std.450 Atan2 needs 32-bit float "
                                       "operands");
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = emit_float_atan2(a[0].text, a[1].text);
                return true;
            }
            case GlslExp: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Exp needs a 32-bit "
                                       "float operand");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = emit_float_exp(a[0].text);
                return true;
            }
            case GlslLog: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Log needs a 32-bit "
                                       "float operand");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = emit_float_log(a[0].text);
                return true;
            }
            case GlslSinh:
            case GlslCosh: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Sinh/Cosh needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ex = emit_float_exp(x);
                const std::string nx = tmp_expr("fneg float " + x);
                const std::string enx = emit_float_exp(nx);
                if (op == GlslCosh) {
                    const std::string sum = tmp_expr("fadd float " + ex +
                                                     ", " + enx);
                    out->text = tmp_expr("fmul float " + flit(0.5f) + ", " +
                                         sum);
                } else {
                    const std::string diff = tmp_expr("fsub float " + ex +
                                                      ", " + enx);
                    const std::string big = tmp_expr(
                        "fmul float " + flit(0.5f) + ", " + diff);
                    const std::string ax = tmp_expr(
                        "call float @aurora.fabs(float " + x + ")");
                    const std::string small = tmp_expr(
                        "fcmp olt float " + ax + ", " + flit(0.5f));
                    const std::string x2 = tmp_expr("fmul float " + x + ", " + x);
                    std::string poly = flit(1.0f / 39916800.0f);
                    for (float c : {1.0f / 362880.0f, 1.0f / 5040.0f,
                                    1.0f / 120.0f, 1.0f / 6.0f}) {
                        const std::string prod =
                            tmp_expr("fmul float " + x2 + ", " + poly);
                        poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
                    }
                    {
                        const std::string prod =
                            tmp_expr("fmul float " + x2 + ", " + poly);
                        poly = tmp_expr("fadd float " + flit(1.0f) + ", " +
                                        prod);
                    }
                    const std::string psmall = tmp_expr(
                        "fmul float " + x + ", " + poly);
                    out->text = tmp_expr(
                        "select i1 " + small + ", float " + psmall +
                        ", float " + big);
                }
                out->ty = "float";
                out->uniform = a[0].uniform;
                return true;
            }
            case GlslTanh: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Tanh needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ax = tmp_expr(
                    "call float @aurora.fabs(float " + x + ")");
                const std::string small = tmp_expr(
                    "fcmp olt float " + ax + ", " + flit(0.25f));
                const std::string x2 = tmp_expr("fmul float " + x + ", " + x);
                std::string poly = flit(-1382.0f / 155925.0f);
                for (float c : {62.0f / 2835.0f, -17.0f / 315.0f,
                                2.0f / 15.0f, -1.0f / 3.0f}) {
                    const std::string prod =
                        tmp_expr("fmul float " + x2 + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
                }
                {
                    const std::string prod =
                        tmp_expr("fmul float " + x2 + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
                }
                const std::string psmall = tmp_expr("fmul float " + x +
                                                    ", " + poly);
                const std::string two_x = tmp_expr("fmul float " + flit(2.0f) +
                                                   ", " + x);
                const std::string e = emit_float_exp(two_x);
                const std::string num = tmp_expr("fsub float " + e + ", " +
                                                 flit(1.0f));
                const std::string den = tmp_expr("fadd float " + e + ", " +
                                                 flit(1.0f));
                const std::string mid = tmp_expr("fdiv float " + num + ", " +
                                                 den);
                std::string res = tmp_expr(
                    "select i1 " + small + ", float " + psmall + ", float " +
                    mid);
                const std::string big = tmp_expr(
                    "fcmp ogt float " + x + ", " + flit(10.0f));
                const std::string negbig = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(-10.0f));
                res = tmp_expr("select i1 " + big + ", float " + flit(1.0f) +
                               ", float " + res);
                res = tmp_expr("select i1 " + negbig + ", float " +
                               flit(-1.0f) + ", float " + res);
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = res;
                return true;
            }
            case GlslAsinh: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Asinh needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ax = tmp_expr(
                    "call float @aurora.fabs(float " + x + ")");
                const std::string x2 = tmp_expr("fmul float " + ax + ", " + ax);
                const std::string x2p1 = tmp_expr(
                    "fadd float " + x2 + ", " + flit(1.0f));
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + x2p1 + ")");
                const std::string sum = tmp_expr("fadd float " + ax + ", " + sq);
                const std::string l = emit_float_log(sum);
                const std::string bits =
                    tmp_expr("bitcast float " + x + " to i32");
                const std::string neg = tmp_expr("icmp slt i32 " + bits + ", 0");
                const std::string nl = tmp_expr("fneg float " + l);
                out->text = tmp_expr(
                    "select i1 " + neg + ", float " + nl + ", float " + l);
                out->ty = "float";
                out->uniform = a[0].uniform;
                return true;
            }
            case GlslAcosh: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Acosh needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string a1 = tmp_expr("fsub float " + x + ", " +
                                                flit(1.0f));
                const std::string a2 = tmp_expr("fadd float " + x + ", " +
                                                flit(1.0f));
                const std::string prod = tmp_expr("fmul float " + a1 + ", " + a2);
                const std::string clamped = tmp_expr(
                    "call float @aurora.fmax(float " + prod + ", float " +
                    flit(0.0f) + ")");
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + clamped + ")");
                const std::string sum = tmp_expr("fadd float " + x + ", " + sq);
                const std::string l = emit_float_log(sum);
                const std::string lt1 = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(1.0f));
                const std::string nanv =
                    tmp_expr("bitcast i32 2143289344 to float");
                out->text = tmp_expr(
                    "select i1 " + lt1 + ", float " + nanv + ", float " + l);
                out->ty = "float";
                out->uniform = a[0].uniform;
                return true;
            }
            case GlslAtanh: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Atanh needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string ax = tmp_expr(
                    "call float @aurora.fabs(float " + x + ")");
                const std::string small = tmp_expr(
                    "fcmp olt float " + ax + ", " + flit(0.5f));
                const std::string x2 = tmp_expr("fmul float " + x + ", " + x);
                std::string poly = flit(1.0f / 15.0f);
                for (float c : {1.0f / 13.0f, 1.0f / 11.0f, 1.0f / 9.0f,
                                1.0f / 7.0f, 1.0f / 5.0f, 1.0f / 3.0f}) {
                    const std::string prod =
                        tmp_expr("fmul float " + x2 + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
                }
                {
                    const std::string prod =
                        tmp_expr("fmul float " + x2 + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
                }
                const std::string psmall = tmp_expr(
                    "fmul float " + x + ", " + poly);
                const std::string num = tmp_expr("fadd float " + flit(1.0f) +
                                                 ", " + x);
                const std::string den = tmp_expr("fsub float " + flit(1.0f) +
                                                 ", " + x);
                const std::string ratio = tmp_expr("fdiv float " + num +
                                                   ", " + den);
                const std::string l = emit_float_log(ratio);
                const std::string half = tmp_expr("fmul float " + flit(0.5f) +
                                                  ", " + l);
                std::string res = tmp_expr(
                    "select i1 " + small + ", float " + psmall + ", float " +
                    half);
                const std::string xbits =
                    tmp_expr("bitcast float " + x + " to i32");
                const std::string negx = tmp_expr("icmp slt i32 " + xbits +
                                                  ", 0");
                const std::string infv =
                    tmp_expr("bitcast i32 2139095040 to float");
                const std::string ninfv =
                    tmp_expr("fneg float " + infv);
                const std::string eq1 = tmp_expr(
                    "fcmp oeq float " + ax + ", " + flit(1.0f));
                const std::string at1 = tmp_expr(
                    "select i1 " + negx + ", float " + ninfv + ", float " +
                    infv);
                res = tmp_expr("select i1 " + eq1 + ", float " + at1 +
                               ", float " + res);
                const std::string gt1 = tmp_expr(
                    "fcmp ogt float " + ax + ", " + flit(1.0f));
                const std::string nanv =
                    tmp_expr("bitcast i32 2143289344 to float");
                res = tmp_expr("select i1 " + gt1 + ", float " + nanv +
                               ", float " + res);
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = res;
                return true;
            }
            case GlslPow: {
                if (!need(2)) return false;
                if (a[0].ty != "float" || a[1].ty != "float")
                    return fail(error, "GLSL.std.450 Pow needs 32-bit float "
                                       "operands");
                const std::string x = a[0].text;
                const std::string y = a[1].text;
                const std::string xbits =
                    tmp_expr("bitcast float " + x + " to i32");
                const std::string xabs =
                    tmp_expr("and i32 " + xbits + ", 2147483647");
                const std::string ybits =
                    tmp_expr("bitcast float " + y + " to i32");
                const std::string yabs =
                    tmp_expr("and i32 " + ybits + ", 2147483647");
                const std::string xnan = tmp_expr(
                    "icmp ugt i32 " + xabs + ", 2139095040");
                const std::string ynan = tmp_expr(
                    "icmp ugt i32 " + yabs + ", 2139095040");
                const std::string anynan = tmp_expr("or i1 " + xnan + ", " +
                                                    ynan);
                const std::string xneg = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(0.0f));
                const std::string xone = tmp_expr(
                    "fcmp oeq float " + x + ", " + flit(1.0f));
                const std::string yzero = tmp_expr(
                    "fcmp oeq float " + y + ", " + flit(0.0f));
                const std::string one_case = tmp_expr("or i1 " + xone + ", " +
                                                      yzero);
                const std::string l2 = emit_float_log2(x);
                const std::string prod = tmp_expr("fmul float " + y + ", " +
                                                  l2);
                std::string res = emit_float_exp2_safe(prod);
                res = tmp_expr("select i1 " + one_case + ", float " +
                               flit(1.0f) + ", float " + res);
                const std::string nanv =
                    tmp_expr("bitcast i32 2143289344 to float");
                res = tmp_expr("select i1 " + xneg + ", float " + nanv +
                               ", float " + res);
                res = tmp_expr("select i1 " + anynan + ", float " + nanv +
                               ", float " + res);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = res;
                return true;
            }
            case GlslLdexp: {
                if (!need(2)) return false;
                if (a[1].ty != "i32")
                    return fail(error, "GLSL.std.450 Ldexp exponent must be a "
                                       "32-bit integer");
                const bool x16 = a[0].ty == "i16" && half_result;
                if (a[0].ty != "float" && !x16)
                    return fail(error, "GLSL.std.450 Ldexp needs a 16/32-bit "
                                       "float significand");
                const std::string xf =
                    x16 ? f16_to_f32_value(a[0].text) : a[0].text;
                const std::string r = emit_ldexp_f32(xf, a[1].text);
                out->ty = x16 ? "i16" : "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = x16 ? f32_to_f16_value(r) : r;
                return true;
            }
            default:
                return fail(error, "GLSL.std.450 instruction " +
                                       std::to_string(op) +
                                       " is not supported by the Aurora "
                                       "shader front-end");
        }
    }

    bool Frontend::interpolation_ext_inst(const Insn& ins, uint32_t op,
                                          uint32_t result_type,
                                          uint32_t result_id,
                                          std::string* error) {
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error,
                        "InterpolateAt* instructions are only valid in a "
                        "fragment shader");
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "InterpolateAt has an unknown result type");
        if (op == GlslInterpolateAtCentroid)
            return fail(error,
                        "InterpolateAtCentroid is not supported by the "
                        "bounded fragment interpolation subset (use "
                        "InterpolateAtOffset/Sample)");
        const size_t extra_arg =
            op == GlslInterpolateAtOffset ? 5u : 5u;
        if (ins.args.size() <= extra_arg)
            return fail(error, "malformed InterpolateAt instruction");
        Emitted input;
        const uint32_t operand_id = ins.args[4];
        if (ptrs_.count(operand_id) && !values_.count(operand_id)) {
            Insn fake;
            fake.op = OpLoad;
            fake.args = {result_type, temp_value_id_, operand_id};
            if (!load(fake, error)) return false;
            auto vit = values_.find(temp_value_id_);
            if (vit == values_.end())
                return fail(error,
                            "InterpolateAt operand load produced no value");
            input = vit->second;
            values_.erase(vit);
        } else {
            if (!operand(operand_id, &input, error)) return false;
        }
        if (input.ty == "i16" || (!input.is_vector() &&
                                  input.ty != "float"))
            return fail(error,
                        "InterpolateAt operand must be a 32-bit float "
                        "scalar/vector input");
        uint32_t comps = 1;
        if (input.is_vector()) comps = input.count();
        if (rt->kind == Type::Vector) {
            if (rt->count != comps)
                return fail(error,
                            "InterpolateAt result width does not match the "
                            "interpolant");
        } else if (rt->kind != Type::Float || rt->width != 32 || comps != 1) {
            return fail(error,
                        "InterpolateAt result must be a 32-bit float "
                        "scalar/vector matching the interpolant");
        }
        if (sample_builtins_offset_ == 0)
            return fail(error,
                        "InterpolateAt requires the fragment sample-anchor "
                        "staging block");
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string spx = tmp_expr(
            "call ptr @aurora.stage_in(i32 " +
            std::to_string(sample_builtins_offset_ + 4) + ")");
        const std::string spy = tmp_expr(
            "call ptr @aurora.stage_in(i32 " +
            std::to_string(sample_builtins_offset_ + 8) + ")");
        const std::string anchor_x =
            tmp_expr("load float, ptr " + spx + ", align 4");
        const std::string anchor_y =
            tmp_expr("load float, ptr " + spy + ", align 4");
        std::string dx, dy;
        if (op == GlslInterpolateAtOffset) {
            Emitted off;
            if (!operand(ins.args[5], &off, error)) return false;
            if (!off.is_vector() || off.count() != 2 ||
                off.comp(0).ty != "float" || off.comp(1).ty != "float")
                return fail(error,
                            "InterpolateAtOffset requires a 32-bit float "
                            "vec2 offset");
            const std::string ax =
                tmp_expr("fsub float " + anchor_x + ", " + flit(0.5f));
            const std::string ay =
                tmp_expr("fsub float " + anchor_y + ", " + flit(0.5f));
            dx = tmp_expr("fsub float " + off.comp(0).text + ", " + ax);
            dy = tmp_expr("fsub float " + off.comp(1).text + ", " + ay);
        } else {
            Emitted sid;
            if (!operand(ins.args[5], &sid, error)) return false;
            if (sid.is_vector() || (sid.ty != "i32" && sid.ty != "i64"))
                return fail(error,
                            "InterpolateAtSample sample id must be a 32-bit "
                            "integer");
            std::string sid32 = sid.text;
            if (sid.ty == "i64")
                sid32 = tmp_expr("trunc i64 " + sid.text + " to i32");
            const uint32_t samples = opts_.fragment_samples;
            if (samples != 1 && samples != 4 && samples != 8)
                return fail(error,
                            "InterpolateAtSample requires fragment_samples "
                            "1, 4 or 8");
            static const float kPos4[4][2] = {
                {0.375f, 0.125f}, {0.875f, 0.375f},
                {0.125f, 0.625f}, {0.625f, 0.875f}};
            static const float kPos8[8][2] = {
                {0.5625f, 0.3125f}, {0.4375f, 0.6875f},
                {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
                {0.1875f, 0.8125f}, {0.0625f, 0.4375f},
                {0.6875f, 0.9375f}, {0.9375f, 0.0625f}};
            std::string tx = flit(0.5f), ty = flit(0.5f);
            if (samples > 1) {
                const float (*pos)[2] = samples == 4 ? kPos4 : kPos8;
                tx = flit(pos[0][0]);
                ty = flit(pos[0][1]);
                const std::string idx = tmp_expr(
                    "and i32 " + sid32 + ", " +
                    std::to_string(samples - 1));
                for (uint32_t k = 1; k < samples; ++k) {
                    const std::string cond = tmp_expr(
                        "icmp eq i32 " + idx + ", " + std::to_string(k));
                    tx = tmp_expr("select i1 " + cond + ", float " +
                                  flit(pos[k][0]) + ", float " + tx);
                    ty = tmp_expr("select i1 " + cond + ", float " +
                                  flit(pos[k][1]) + ", float " + ty);
                }
            }
            dx = tmp_expr("fsub float " + tx + ", " + anchor_x);
            dy = tmp_expr("fsub float " + ty + ", " + anchor_y);
        }
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        for (uint32_t c = 0; c < comps; ++c) {
            const Emitted& comp = input.is_vector() ? input.comp(c) : input;
            std::string ddx, ddy;
            if (!value_derivative(comp, false, &ddx, error) ||
                !value_derivative(comp, true, &ddy, error))
                return fail(error,
                            "InterpolateAt operand has no fragment-input "
                            "interpolation plane");
            const std::string tx =
                tmp_expr("fmul float " + dx + ", " + ddx);
            const std::string ty =
                tmp_expr("fmul float " + dy + ", " + ddy);
            const std::string sum =
                tmp_expr("fadd float " + comp.text + ", " + tx);
            Emitted ce;
            ce.ty = "float";
            ce.uniform = false;
            ce.text = tmp_expr("fadd float " + sum + ", " + ty);
            out.comps.push_back(ce);
        }
        if (!input.is_vector()) {
            Emitted scalar = out.comps[0];
            values_[result_id] = scalar;
        } else {
            values_[result_id] = out;
        }
        return true;
    }

    bool Frontend::glsl_ext_inst(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpExtInst");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t set_id = ins.args[2];
        const uint32_t op = ins.args[3];
        auto sit = ext_imports_.find(set_id);
        if (sit == ext_imports_.end() || sit->second != "GLSL.std.450")
            return fail(error, "OpExtInst references an unknown "
                               "extended-instruction set");
        if (op == GlslInterpolateAtCentroid ||
            op == GlslInterpolateAtSample ||
            op == GlslInterpolateAtOffset)
            return interpolation_ext_inst(ins, op, result_type, result_id,
                                          error);
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "OpExtInst has an unknown result type");
        // Modf/Frexp write one of their results through an output pointer;
        // their Struct variants return both parts as an aggregate.
        if (op == GlslModf || op == GlslFrexp) {
            if (ins.args.size() != 6)
                return fail(error, "GLSL.std.450 Modf/Frexp expects two "
                                   "operands");
            Emitted x;
            if (!operand(ins.args[4], &x, error)) return false;
            auto pit = ptrs_.find(ins.args[5]);
            if (pit == ptrs_.end())
                return fail(error,
                            "GLSL.std.450 Modf/Frexp output operand is not a "
                            "pointer");
            const Ptr out_ptr = pit->second;
            const Type* pointee = type_of(out_ptr.cur_type);
            if (!pointee)
                return fail(error,
                            "GLSL.std.450 Modf/Frexp output has an unknown "
                            "pointee type");
            const bool vec = x.is_vector();
            const uint32_t components = vec ? x.count() : 1;
            Emitted result, out_value;
            result.uniform = x.uniform;
            out_value.uniform = x.uniform;
            for (uint32_t c = 0; c < components; ++c) {
                const Emitted& in = vec ? x.comp(c) : x;
                if (in.ty != "float" && in.ty != "i16")
                    return fail(error,
                                "GLSL.std.450 Modf/Frexp requires float "
                                "operands");
                const bool half = in.ty == "i16";
                const std::string xf =
                    half ? f16_to_f32_value(in.text) : in.text;
                std::string a_f32, b_f32;
                if (op == GlslModf) {
                    emit_modf_f32(xf, &a_f32, &b_f32);
                } else {
                    emit_frexp_f32(xf, &a_f32, &b_f32);
                }
                Emitted rc, oc;
                rc.uniform = in.uniform;
                oc.uniform = in.uniform;
                if (op == GlslModf) {
                    rc.ty = half ? "i16" : "float";
                    oc.ty = half ? "i16" : "float";
                    rc.text = half ? f32_to_f16_value(a_f32) : a_f32;
                    oc.text = half ? f32_to_f16_value(b_f32) : b_f32;
                } else {
                    rc.ty = half ? "i16" : "float";
                    rc.text = half ? f32_to_f16_value(a_f32) : a_f32;
                    oc.ty = "i32";
                    oc.text = b_f32;
                }
                if (vec) {
                    result.comps.push_back(rc);
                    out_value.comps.push_back(oc);
                } else {
                    result = rc;
                    out_value = oc;
                }
            }
            if (vec) {
                result.ty = result.comps[0].ty;
                out_value.ty = out_value.comps[0].ty;
            }
            if (!emitted_matches_type(result, rt))
                return fail(error,
                            "GLSL.std.450 Modf/Frexp result type does not "
                            "match the operand type");
            if (!emitted_matches_type(out_value, pointee))
                return fail(error,
                            "GLSL.std.450 Modf/Frexp output pointer type does "
                            "not match the result type");
            if (!store_ptr_value(out_ptr, out_ptr.cur_type, out_value, error))
                return false;
            values_[result_id] = result;
            return true;
        }
        if (op == GlslModfStruct || op == GlslFrexpStruct) {
            if (ins.args.size() != 5)
                return fail(error, "GLSL.std.450 ModfStruct/FrexpStruct "
                                   "expects one operand");
            if (rt->kind != Type::Struct || rt->members.size() != 2)
                return fail(error,
                            "GLSL.std.450 ModfStruct/FrexpStruct result must "
                            "be a two-member struct");
            Emitted x;
            if (!operand(ins.args[4], &x, error)) return false;
            const bool vec = x.is_vector();
            const uint32_t components = vec ? x.count() : 1;
            std::vector<Emitted> first_parts, second_parts;
            for (uint32_t c = 0; c < components; ++c) {
                const Emitted& in = vec ? x.comp(c) : x;
                if (in.ty != "float" && in.ty != "i16")
                    return fail(error,
                                "GLSL.std.450 ModfStruct/FrexpStruct "
                                "requires float operands");
                const bool half = in.ty == "i16";
                const std::string xf =
                    half ? f16_to_f32_value(in.text) : in.text;
                std::string a_f32, b_f32;
                if (op == GlslModfStruct)
                    emit_modf_f32(xf, &a_f32, &b_f32);
                else
                    emit_frexp_f32(xf, &a_f32, &b_f32);
                Emitted a, b;
                a.uniform = in.uniform;
                b.uniform = in.uniform;
                if (op == GlslModfStruct) {
                    a.ty = half ? "i16" : "float";
                    b.ty = half ? "i16" : "float";
                    a.text = half ? f32_to_f16_value(a_f32) : a_f32;
                    b.text = half ? f32_to_f16_value(b_f32) : b_f32;
                } else {
                    a.ty = half ? "i16" : "float";
                    a.text = half ? f32_to_f16_value(a_f32) : a_f32;
                    b.ty = "i32";
                    b.text = b_f32;
                }
                first_parts.push_back(a);
                second_parts.push_back(b);
            }
            Emitted out;
            out.struct_value = true;
            out.aggregate_type = result_type;
            out.uniform = x.uniform;
            for (const Emitted& e : first_parts) out.comps.push_back(e);
            for (const Emitted& e : second_parts) out.comps.push_back(e);
            out.ty = out.comps.empty() ? "" : out.comps[0].ty;
            if (!validate_emitted_comps(result_type, out.comps, error))
                return false;
            values_[result_id] = out;
            return true;
        }
        std::vector<Emitted> args;
        for (size_t k = 4; k < ins.args.size(); ++k) {
            Emitted e;
            if (!operand(ins.args[k], &e, error)) return false;
            args.push_back(std::move(e));
        }
        if (op == GlslLength || op == GlslDistance || op == GlslCross ||
            op == GlslNormalize || op == GlslFaceForward ||
            op == GlslReflect || op == GlslRefract ||
            op == GlslDeterminant || op == GlslMatrixInverse)
            return glsl_vector_op(op, result_type, args, result_id, error);
        if (op == GlslPackSnorm4x8 || op == GlslPackUnorm4x8 ||
            op == GlslPackSnorm2x16 || op == GlslPackUnorm2x16 ||
            op == GlslPackHalf2x16 || op == GlslUnpackSnorm2x16 ||
            op == GlslUnpackUnorm2x16 || op == GlslUnpackHalf2x16 ||
            op == GlslUnpackSnorm4x8 || op == GlslUnpackUnorm4x8)
            return glsl_pack_unpack(op, result_type, args, result_id, error);
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = promoted_ty(*type_of(rt->elem));
            for (uint32_t c = 0; c < rt->count; ++c) {
                std::vector<Emitted> comps;
                for (const Emitted& e : args) {
                    if (!e.is_vector())
                        return fail(error,
                                    "GLSL.std.450 vector/scalar width mismatch");
                    if (e.count() != rt->count)
                        return fail(error,
                                    "GLSL.std.450 vector width mismatch");
                    comps.push_back(e.comp(c));
                }
                Emitted ce;
                if (!glsl_scalar(op, rt->elem, comps, &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        if (!glsl_scalar(op, result_type, args, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool Frontend::lower_switch(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2 || (ins.args.size() % 2) != 0)
            return fail(error, "malformed OpSwitch");
        Emitted sel;
        if (!operand(ins.args[0], &sel, error)) return false;
        if (sel.is_vector() || (sel.ty != "i32" && sel.ty != "i64"))
            return fail(error, "OpSwitch selector must be a 32-bit integer");
        if (sel.ty != "i32")
            return fail(error, "OpSwitch on 64-bit selectors is not supported");
        if (sel.text.empty())
            return fail(error, "OpSwitch selector has no value");
        const uint32_t id = switch_counter_++;
        std::string default_lbl = "%bb" + std::to_string(ins.args[1]);
        const size_t cases = (ins.args.size() - 2) / 2;
        emit_line("br label %sw" + std::to_string(id) + "_0");
        for (size_t k = 0; k < cases + 1; ++k) {
            std::string b = "sw" + std::to_string(id) + "_" +
                            std::to_string(k) + ":\n";
            if (k == cases) {
                b += "  br label " + default_lbl + "\n";
                switch_blocks_.push_back(b);
                break;
            }
            const std::string lit = std::to_string(
                static_cast<int32_t>(ins.args[2 + 2 * k]));
            const std::string cmp = "%swc" + std::to_string(id) + "_" +
                                    std::to_string(k);
            b += "  " + cmp + " = icmp eq i32 " + sel.text + ", " + lit +
                 "\n";
            b += "  br i1 " + cmp + ", label %bb" +
                 std::to_string(ins.args[3 + 2 * k]) + ", label %sw" +
                 std::to_string(id) + "_" + std::to_string(k + 1) + "\n";
            switch_blocks_.push_back(b);
        }
        return true;
    }

    // ----- G6.2d fragment derivatives --------------------------------------
    // OpDPdx/OpDPdy/OpFwidth (and the Fine/Coarse forms) read the ddx/ddy
    // staging words the rasterizer writes for each interpolated varying. The
    // operand must be a direct fragment-input value (a load, possibly of a
    // vector component); anything else fails loudly instead of silently
    // producing a fabricated gradient. Flat inputs are rejected because this
    // increment has no interpolated gradient for them.
    bool Frontend::derivative_load(uint32_t loc, uint32_t comp, bool ddy, Emitted* out,
                         std::string* error) {
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error,
                        "dFdx/dFdy/fwidth are only valid in a fragment "
                        "shader");
        if (flat_input_locations_.count(loc))
            return fail(error,
                        "dFdx/dFdy/fwidth of flat-qualified fragment input "
                        "location " +
                            std::to_string(loc) +
                            " is not supported (flat inputs have no "
                            "interpolated gradient)");
        // G6.5i: centroid-qualified inputs carry a derivative of their
        // unqualified interpolation plane, so they are accepted here.
        derivative_locations_.insert(loc);
        if (comp > 3)
            return fail(error, "derivative component is outside the vec4");
        const uint32_t off =
            deriv_base_ + 32u * loc + (ddy ? 16u : 0u) + 4u * comp;
        const std::string sp = tmp_expr(
            "call ptr @aurora.stage_in(i32 " + std::to_string(off) + ")");
        Emitted e;
        e.ty = "float";
        e.uniform = false;
        e.text = tmp_expr("load float, ptr " + sp + ", align 4");
        *out = e;
        return true;
    }

    bool Frontend::derivative_insn(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed derivative");
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error,
                        "dFdx/dFdy/fwidth are only valid in a fragment "
                        "shader");
        const Type* rt = type_of(ins.args[0]);
        if (!rt) return fail(error, "derivative has an unknown result type");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const bool fwidth = ins.op == OpFwidth || ins.op == OpFwidthFine ||
                            ins.op == OpFwidthCoarse;
        const bool ddy = ins.op == OpDPdy || ins.op == OpDPdyFine ||
                         ins.op == OpDPdyCoarse;
        auto scalar = [&](const Emitted& c, Emitted* out) -> bool {
            if (c.ty == "i16")
                return fail(error,
                            "dFdx/dFdy/fwidth of 16-bit fragment inputs is "
                            "not supported by the bounded "
                            "StorageInputOutput16 subset");
            if (c.ty != "float")
                return fail(error,
                            "dFdx/dFdy/fwidth operands must be 32-bit floats");
            if (c.deriv_uses_flat)
                return fail(error,
                            "dFdx/dFdy/fwidth of a flat-qualified fragment "
                            "input is not supported (flat inputs have no "
                            "interpolated gradient)");
            std::string gx, gy;
            if (!fwidth) {
                const bool ok = value_derivative(c, ddy, &gx, error);
                if (!ok) {
                    if (error->empty())
                        return fail(error,
                                    "dFdx/dFdy/fwidth of an expression that is "
                                    "not a direct fragment input (or a linear "
                                    "expression of one) is not supported by "
                                    "the Aurora front-end");
                    return false;
                }
                out->ty = "float";
                out->uniform = false;
                out->text = gx;
                return true;
            }
            if (!value_derivative(c, false, &gx, error) ||
                !value_derivative(c, true, &gy, error)) {
                if (error->empty())
                    return fail(error,
                                "fwidth of an expression with no known "
                                "fragment-input gradient is not supported by "
                                "the Aurora front-end");
                return false;
            }
            out->ty = "float";
            out->uniform = false;
            const std::string absx =
                tmp_expr("call float @aurora.fabs(float " + gx + ")");
            const std::string absy =
                tmp_expr("call float @aurora.fabs(float " + gy + ")");
            out->text = tmp_expr("fadd float " + absx + ", " + absy);
            return true;
        };
        if (rt->kind == Type::Vector) {
            if (!a.is_vector() || a.count() != rt->count)
                return fail(error, "derivative vector width mismatch");
            Emitted out;
            out.ty = promoted_ty(*type_of(rt->elem));
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!scalar(a.comp(c), &ce)) return false;
                out.comps.push_back(ce);
            }
            values_[ins.args[1]] = out;
            return true;
        }
        Emitted out;
        if (!scalar(a, &out)) return false;
        values_[ins.args[1]] = out;
        return true;
    }

    // ----- pointer comparisons / differences ------------------------------
    bool Frontend::pointer_compare(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed pointer comparison/difference");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "pointer operation has unknown result type");
        std::string a, b;
        Ptr pa, pb;
        if (!pointer_operand_i64(ins.args[2], &a, &pa, error) ||
            !pointer_operand_i64(ins.args[3], &b, &pb, error))
            return false;
        if (ins.op == 401 || ins.op == 402) {
            if (rt->kind != Type::Bool)
                return fail(error,
                            "OpPtrEqual/OpPtrNotEqual result must be bool");
            const char* pred = ins.op == 401 ? "eq" : "ne";
            Emitted e;
            e.ty = "i1";
            e.uniform = false;
            e.text = tmp_expr("icmp " + std::string(pred) + " i64 " + a +
                              ", " + b);
            values_[result_id] = e;
            return true;
        }
        // OpPtrDiff: element-granularity signed difference, independent of
        // the signedness of the result type (SPIR-V 1.4 OpPtrDiff: the result
        // is the low N bits of the signed element count).
        if (rt->kind != Type::Int || (rt->width != 32 && rt->width != 64))
            return fail(error,
                        "OpPtrDiff result must be a 32/64-bit integer");
        const uint32_t size = size_bytes(pa.cur_type);
        if (size == 0)
            return fail(error,
                        "OpPtrDiff pointee type has unknown size");
        std::string val = tmp_expr("sub i64 " + a + ", " + b);
        if (size > 1)
            val = tmp_expr("sdiv i64 " + val + ", " +
                           std::to_string(size));
        Emitted e;
        e.ty = rt->width == 64 ? "i64" : "i32";
        if (rt->width == 32)
            val = tmp_expr("trunc i64 " + val + " to i32");
        e.text = val;
        e.uniform = false;
        values_[result_id] = e;
        return true;
    }

    // ----- instruction dispatch -------------------------------------------
    // Demoted helper invocations must not have memory side effects (stores,
    // atomics and image writes).  Wrap only the externally visible effects;
    // private/function locals and stage output staging remain available so
    // control flow and the ROP discard-status word keep working.
    bool Frontend::guarded_store(const Insn& ins, std::string* error) {
        bool side_effect = false;
        if (may_demote_ && !ins.args.empty()) {
            auto pit = ptrs_.find(ins.args[0]);
            if (pit != ptrs_.end()) {
                const Ptr::Space sp = pit->second.space;
                side_effect = sp == Ptr::Space::Storage ||
                              sp == Ptr::Space::Physical ||
                              sp == Ptr::Space::Shared;
            }
        }
        if (!side_effect) return store(ins, error);
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        (void)dblk;
        if (!store(ins, error)) return false;
        helper_guard_end(skip, merge);
        return true;
    }
    bool Frontend::guarded_image_write(const Insn& ins, std::string* error) {
        if (!may_demote_) return image_write_storage(ins, error);
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        (void)dblk;
        if (!image_write_storage(ins, error)) return false;
        helper_guard_end(skip, merge);
        return true;
    }
    bool Frontend::guarded_atomic(const Insn& ins, bool via_extra, std::string* error) {
        if (!may_demote_ || ins.op == OpAtomicLoad) {
            return via_extra ? atomic_extra(ins, error)
                             : atomic(ins, error);
        }
        const bool has_result =
            ins.op != OpAtomicStore && ins.op != OpAtomicFlagClear;
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        if (!(via_extra ? atomic_extra(ins, error) : atomic(ins, error)))
            return false;
        if (!has_result) {
            helper_guard_end(skip, merge);
            return true;
        }
        if (ins.args.size() < 2)
            return fail(error, "guarded atomic has no result id");
        auto vit = values_.find(ins.args[1]);
        if (vit == values_.end())
            return fail(error, "guarded atomic did not produce its result");
        const std::string ty = vit->second.ty;
        const std::string old = vit->second.text;
        emit_line("br label %" + merge);
        os_ << skip << ":\n";
        emit_line("br label %" + merge);
        os_ << merge << ":\n";
        const std::string phi = tmp_expr(
            "phi " + ty + " [ " + old + ", %" + dblk + " ], [ 0, %" + skip +
            " ]");
        vit->second.text = phi;
        vit->second.uniform = false;
        vit->second.integer_constant = false;
        return true;
    }

    bool Frontend::lower_insn(const Insn& ins, std::string* error) {
        current_op_ = ins.op;
        if (produces_result(ins.op) && ins.args.size() >= 2)
            value_type_ids_[ins.args[1]] = ins.args[0];
        switch (ins.op) {
            case OpDPdx:
            case OpDPdy:
            case OpFwidth:
            case OpDPdxFine:
            case OpDPdyFine:
            case OpFwidthFine:
            case OpDPdxCoarse:
            case OpDPdyCoarse:
            case OpFwidthCoarse:
                return derivative_insn(ins, error);
            case OpVariable:
                return true;  // prologue
            case OpConvertUToPtr:
                return convert_u_to_ptr(ins, error);
            case OpConvertPtrToU:
                return convert_ptr_to_u(ins, error);
            case OpBitcast: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpBitcast");
                const Type* rt = type_of(ins.args[0]);
                if (rt && rt->kind == Type::Pointer)
                    return convert_u_to_ptr(ins, error);
                if (ptrs_.count(ins.args[2]))
                    return convert_ptr_to_u(ins, error);
                return convert(ins, error);
            }
            case OpLoad: return load(ins, error);
            case OpStore: return guarded_store(ins, error);
            case OpCopyMemory: return copy_memory(ins, error);
            case OpAccessChain:
            case OpInBoundsAccessChain: return access_chain(ins, error, false);
            case OpArrayLength: return array_length(ins, error);
            case OpPtrAccessChain:
            case OpInBoundsPtrAccessChain:
                return access_chain(ins, error, true);
            case OpPtrEqual:
            case OpPtrNotEqual:
            case OpPtrDiff:
                return pointer_compare(ins, error);
            case OpCopyLogical: {
                if (ins.args.size() != 3)
                    return fail(error, "malformed OpCopyLogical");
                if (env_.version() < kSpirvVersion14)
                    return fail(error,
                                "OpCopyLogical requires SPIR-V 1.4 or later");
                const Type* crt = type_of(ins.args[0]);
                if (!crt)
                    return fail(error,
                                "OpCopyLogical result type is unknown (id " +
                                    std::to_string(ins.args[0]) + ")");
                if (crt->kind == Type::Pointer)
                    return fail(error,
                                "OpCopyLogical does not support pointer "
                                "results");
                auto ocit = constants_.find(ins.args[2]);
                if (ocit != constants_.end()) {
                    const Type* ot = type_of(ocit->second.type);
                    if (!types_logically_match(crt, ot))
                        return fail(error,
                                    "OpCopyLogical result type does not "
                                    "logically match its operand type");
                }
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                if (!emitted_matches_type(v, crt))
                    return fail(error,
                                "OpCopyLogical result type does not logically "
                                "match its operand type");
                values_[ins.args[1]] = v;
                return true;
            }
            case OpCopyObject: {
                if (ins.args.size() < 3) return fail(error, "malformed copy");
                const Type* crt = type_of(ins.args[0]);
                if (crt && crt->kind == Type::Pointer) {
                    const uint32_t src = ins.args[2];
                    Ptr np;
                    bool require_variable_pointer = pointer_constant_null(src);
                    if (!require_variable_pointer) {
                        auto spit = ptrs_.find(src);
                        if (spit == ptrs_.end())
                            return fail(error,
                                        "pointer OpCopyObject operand has no "
                                        "pointer definition");
                        require_variable_pointer =
                            spit->second.variable_pointer;
                    }
                    if (require_variable_pointer &&
                        !validate_pointer_value_type(
                            ins.args[0], "OpCopyObject pointer", error))
                        return false;
                    if (pointer_constant_null(src)) {
                        if (crt->width == StorageStorageBuffer) {
                            if (!pointer_from_components(
                                    ins.args[0], "0",
                                    opts_.robust_buffer_access ? "0" : "",
                                    opts_.robust_buffer_access ? "0" : "",
                                    "", &np, error))
                                return false;
                        } else if (crt->width == StorageWorkgroup) {
                            if (!pointer_from_components(ins.args[0], "", "",
                                                         "", "-1", &np, error))
                                return false;
                        } else {
                            if (!pointer_from_components(ins.args[0], "0", "",
                                                         "", "", &np, error))
                                return false;
                        }
                    } else {
                        auto spit = ptrs_.find(src);
                        if (spit == ptrs_.end())
                            return fail(error,
                                        "pointer OpCopyObject operand has no "
                                        "pointer definition");
                        np = spit->second;
                        if (np.variable_pointer && !np.pointer_value_ready) {
                            Ptr sp = np;
                            if (!materialize_pointer_value(src, &sp, error))
                                return false;
                            ptrs_[src] = sp;
                            np = sp;
                        }
                        np.cur_type = crt->elem;
                    }
                    auto oit = ptr_origin_.find(ins.args[1]);
                    np.origin_var = oit == ptr_origin_.end() ? 0u : oit->second;
                    ptrs_[ins.args[1]] = np;
                    auto vit = values_.find(src);
                    if (vit != values_.end())
                        values_[ins.args[1]] = vit->second;
                    return true;
                }
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                values_[ins.args[1]] = v;
                return true;
            }
            case OpExpectKHR: {
                // SPV_KHR_expect_assume: OpExpectKHR copies Value and
                // optionally tells an optimizer that ExpectedValue is the
                // probable value.  The hint has no observable semantics, so
                // the result aliases Value unchanged and emits no AISA/LLVM
                // instructions.  Result Type must be a scalar or vector of
                // integer type or Boolean type, and both Value and
                // ExpectedValue must have the same type as Result Type.
                if (ins.args.size() != 4)
                    return fail(error,
                                "malformed OpExpectKHR (expected Result Type, "
                                "Result, Value and ExpectedValue operands)");
                if (!env_.has_capability(CapExpectAssumeKHR))
                    return fail(error,
                                "OpExpectKHR requires the SPIR-V "
                                "ExpectAssumeKHR capability");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const uint32_t value_id = ins.args[2];
                const uint32_t expected_id = ins.args[3];
                const Type* rt = type_of(result_type);
                if (!rt)
                    return fail(error,
                                "OpExpectKHR has an unknown result type");
                bool allowed = rt->kind == Type::Bool ||
                               rt->kind == Type::Int;
                if (rt->kind == Type::Vector) {
                    const Type* et = type_of(rt->elem);
                    allowed = et && (et->kind == Type::Bool ||
                                     et->kind == Type::Int);
                }
                if (!allowed)
                    return fail(error,
                                "OpExpectKHR Result Type must be a scalar or "
                                "vector of integer type or Boolean type");
                auto type_matches = [&](uint32_t operand_id,
                                        const char* what) -> bool {
                    const uint32_t tid = value_type_id(operand_id);
                    const Type* ot = type_of(tid);
                    if (!ot)
                        return fail(error,
                                    std::string("OpExpectKHR ") + what +
                                        " operand has no defined type");
                    if (tid != result_type && !types_logically_match(ot, rt))
                        return fail(error,
                                    std::string("Type of ") + what +
                                        " operand of OpExpectKHR does not "
                                        "match the result type");
                    return true;
                };
                if (!type_matches(value_id, "Value")) return false;
                if (!type_matches(expected_id, "ExpectedValue")) return false;
                Emitted v, expected;
                if (!operand(value_id, &v, error)) return false;
                if (!emitted_matches_type(v, rt))
                    return fail(error,
                                "Type of Value operand of OpExpectKHR does "
                                "not match the result type");
                if (!operand(expected_id, &expected, error)) return false;
                if (!emitted_matches_type(expected, rt))
                    return fail(error,
                                "Type of ExpectedValue operand of OpExpectKHR "
                                "does not match the result type");
                values_[result_id] = v;
                return true;
            }
            case OpAssumeTrueKHR: {
                // SPV_KHR_expect_assume: the condition must be a scalar
                // Boolean value.  The assumption is a hint only and has no
                // observable runtime effect; emit no code.
                if (ins.args.size() != 1)
                    return fail(error,
                                "malformed OpAssumeTrueKHR (expected one "
                                "Condition operand)");
                if (!env_.has_capability(CapExpectAssumeKHR))
                    return fail(error,
                                "OpAssumeTrueKHR requires the SPIR-V "
                                "ExpectAssumeKHR capability");
                const uint32_t condition_id = ins.args[0];
                const Type* ct = type_of(value_type_id(condition_id));
                if (!ct || ct->kind != Type::Bool)
                    return fail(error,
                                "Value operand of OpAssumeTrueKHR must be a "
                                "boolean scalar");
                Emitted condition;
                if (!operand(condition_id, &condition, error)) return false;
                if (condition.ty != "i1" || condition.is_vector() ||
                    condition.is_matrix() || condition.is_array() ||
                    condition.is_struct() || condition.tuple)
                    return fail(error,
                                "Value operand of OpAssumeTrueKHR must be a "
                                "boolean scalar");
                return true;
            }
            case OpIAdd:
            case OpISub:
            case OpIMul:
            case OpFAdd:
            case OpFSub:
            case OpFMul:
            case OpFDiv:
            case OpUDiv:
            case OpSDiv:
            case OpUMod:
            case OpSRem:
            case OpSMod:
            case OpFRem:
            case OpFMod:
            case OpShiftLeftLogical:
            case OpShiftRightLogical:
            case OpShiftRightArithmetic:
            case OpBitwiseAnd:
            case OpBitwiseOr:
            case OpBitwiseXor:
                return binary(ins, error);
            case OpAll:
            case OpAny: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpAll/OpAny");
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                if (!v.is_vector())
                    return fail(error, "OpAll/OpAny requires a bool vector");
                const char* lop = ins.op == OpAll ? "and" : "or";
                std::string acc = v.comp(0).text;
                for (uint32_t c = 1; c < v.count(); ++c)
                    acc = tmp_expr(std::string(lop) + " i1 " + acc + ", " +
                                   v.comp(c).text);
                Emitted e;
                e.ty = "i1";
                e.uniform = v.uniform;
                e.text = acc;
                values_[ins.args[1]] = e;
                return true;
            }
            case OpLogicalAnd:
            case OpLogicalOr:
            case OpLogicalEqual:
            case OpLogicalNotEqual: {
                if (ins.args.size() < 4)
                    return fail(error, "malformed logical binary op");
                Emitted a, b;
                if (!operand(ins.args[2], &a, error) ||
                    !operand(ins.args[3], &b, error))
                    return false;
                auto emit_bool_bin = [&](const Emitted& ca, const Emitted& cb,
                                         Emitted* out) -> bool {
                    std::string expr;
                    if (ins.op == OpLogicalAnd)
                        expr = "and i1 " + ca.text + ", " + cb.text;
                    else if (ins.op == OpLogicalOr)
                        expr = "or i1 " + ca.text + ", " + cb.text;
                    else
                        expr = std::string("icmp ") +
                               (ins.op == OpLogicalEqual ? "eq" : "ne") +
                               " i1 " + ca.text + ", " + cb.text;
                    out->ty = "i1";
                    out->uniform = ca.uniform && cb.uniform;
                    out->text = tmp_expr(expr);
                    return true;
                };
                Emitted out;
                if (a.is_vector() || b.is_vector()) {
                    if (!a.is_vector() || !b.is_vector() ||
                        a.count() != b.count())
                        return fail(error,
                                    "logical vector operands need equal size");
                    out.ty = "i1";
                    out.uniform = a.uniform && b.uniform;
                    for (uint32_t c = 0; c < a.count(); ++c) {
                        Emitted ce;
                        if (!emit_bool_bin(a.comp(c), b.comp(c), &ce))
                            return false;
                        out.comps.push_back(ce);
                        out.uniform = out.uniform && ce.uniform;
                    }
                } else if (!emit_bool_bin(a, b, &out)) {
                    return false;
                }
                values_[ins.args[1]] = out;
                return true;
            }
            case OpBitFieldInsert:
            case OpBitFieldSExtract:
            case OpBitFieldUExtract:
                return bitfield_insn(ins, error);
            case OpBitReverse:
            case OpBitCount:
                return bit_ops(ins, error);
            case OpIAddCarry:
            case OpISubBorrow:
            case OpUMulExtended:
            case OpSMulExtended:
                return extended_arith(ins, error);
            case OpNot: {
                if (ins.args.size() < 3 || ins.args[2] == 0)
                    return fail(error, "malformed OpNot");
                Emitted a;
                if (!operand(ins.args[2], &a, error)) return false;
                const Type* rt = type_of(ins.args[0]);
                if (!rt) return fail(error, "OpNot has an unknown result type");
                const Type* elem =
                    rt->kind == Type::Vector ? type_of(rt->elem) : rt;
                if (!elem || elem->kind != Type::Int)
                    return fail(error,
                                "OpNot result must be an integer scalar or "
                                "vector");
                auto scalar_not = [&](const Emitted& ca, Emitted* out)
                    -> bool {
                    if (ca.ty == "i64") {
                        out->ty = "i64";
                        out->text =
                            tmp_expr("xor i64 " + ca.text + ", -1");
                        out->uniform = ca.uniform;
                        return true;
                    }
                    if (ca.ty != "i32" && ca.ty != "i16" && ca.ty != "i8")
                        return fail(error,
                                    "OpNot operand is not an integer");
                    out->ty = "i32";
                    std::string raw = tmp_expr(
                        "xor i32 " + ca.text + ", 4294967295");
                    if (elem->width < 32) {
                        const std::string tr = tmp_expr(
                            "trunc i32 " + raw + " to i" +
                            std::to_string(elem->width));
                        raw = tmp_expr(
                            (elem->is_signed ? "sext i" : "zext i") +
                            std::to_string(elem->width) + " " + tr +
                            " to i32");
                    }
                    out->text = raw;
                    out->uniform = ca.uniform;
                    return true;
                };
                if (rt->kind == Type::Vector) {
                    if (!a.is_vector() || a.count() != rt->count)
                        return fail(error,
                                    "OpNot vector width mismatch");
                    Emitted out;
                    out.ty = elem->width == 64 ? "i64"
                           : elem->kind == Type::Int && elem->width == 16
                               ? "i16"
                               : "i32";
                    out.uniform = a.uniform;
                    for (uint32_t c = 0; c < a.count(); ++c) {
                        Emitted ce;
                        if (!scalar_not(a.comp(c), &ce)) return false;
                        out.comps.push_back(ce);
                        out.uniform = out.uniform && ce.uniform;
                    }
                    values_[ins.args[1]] = out;
                    return true;
                }
                Emitted e;
                if (!scalar_not(a, &e)) return false;
                values_[ins.args[1]] = e;
                return true;
            }
            case OpLogicalNot: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpLogicalNot");
                Emitted a;
                if (!operand(ins.args[2], &a, error)) return false;
                if (a.is_vector()) {
                    Emitted out;
                    out.ty = "i1";
                    out.uniform = a.uniform;
                    for (uint32_t c = 0; c < a.count(); ++c) {
                        Emitted ce;
                        ce.ty = "i1";
                        ce.uniform = a.comp(c).uniform;
                        ce.text = tmp_expr("xor i1 " + a.comp(c).text +
                                           ", true");
                        out.comps.push_back(ce);
                    }
                    values_[ins.args[1]] = out;
                    return true;
                }
                Emitted e;
                e.ty = "i1";
                e.uniform = a.uniform;
                e.text = tmp_expr("xor i1 " + a.text + ", true");
                values_[ins.args[1]] = e;
                return true;
            }
            case OpIsNan:
            case OpIsInf:
            case OpIsFinite:
            case OpIsNormal:
            case OpSignBitSet:
                return float_class_insn(ins, error);
            case OpIEqual:
            case OpINotEqual:
            case OpUGreaterThan:
            case OpSGreaterThan:
            case OpUGreaterThanEqual:
            case OpSGreaterThanEqual:
            case OpULessThan:
            case OpSLessThan:
            case OpULessThanEqual:
            case OpSLessThanEqual:
            case OpFOrdEqual:
            case OpFUnordEqual:
            case OpFOrdNotEqual:
            case OpFUnordNotEqual:
            case OpFOrdLessThan:
            case OpFUnordLessThan:
            case OpFOrdGreaterThan:
            case OpFUnordGreaterThan:
            case OpFOrdLessThanEqual:
            case OpFUnordLessThanEqual:
            case OpFOrdGreaterThanEqual:
            case OpFUnordGreaterThanEqual:
                return comparison(ins, error);
            case OpSelect:
                return select(ins, error);
            case OpConvertFToU:
            case OpConvertFToS:
            case OpConvertSToF:
            case OpConvertUToF:
            case OpSNegate:
            case OpFNegate:
            case OpFConvert:
            case OpQuantizeToF16:
            case OpSConvert:
            case OpUConvert:
                return convert(ins, error);
            case OpCompositeConstruct:
                return composite_construct(ins, error);
            case OpCompositeConstructReplicateEXT:
                return composite_construct_replicate(ins, error);
            case OpCompositeExtract:
                return composite_extract(ins, error);
            case OpCompositeInsert:
                return composite_insert(ins, error);
            case OpVectorShuffle:
                return vector_shuffle(ins, error);
            case OpVectorExtractDynamic:
            case OpVectorInsertDynamic:
                return vector_dynamic_index(ins, error);
            case OpTranspose:
            case OpOuterProduct:
            case OpMatrixTimesScalar:
            case OpMatrixTimesVector:
            case OpVectorTimesMatrix:
            case OpMatrixTimesMatrix:
                return matrix_math(ins, error);
            case OpDot:
                return dot_product(ins, error);
            case OpFunctionCall:
                return function_call(ins, error);
            case OpSDot:
                return dot(ins, true, true, false, false, error);
            case OpUDot:
                return dot(ins, false, false, false, false, error);
            case OpSUDot:
                return dot(ins, true, false, false, false, error);
            case OpSDotAccSat:
                return dot(ins, true, true, true, true, error);
            case OpUDotAccSat:
                return dot(ins, false, false, true, true, error);
            case OpSUDotAccSat:
                return dot(ins, true, false, true, true, error);
            case OpCooperativeMatrixLoadKHR:
                return coop_load(ins, error);
            case OpCooperativeMatrixStoreKHR:
                return coop_store(ins, error);
            case OpCooperativeMatrixMulAddKHR:
                return coop_muladd(ins, error);
            case OpCooperativeMatrixLengthKHR:
                return coop_length(ins, error);
            case OpImageSampleImplicitLod:
            case OpImageSampleProjImplicitLod:
                return image_sample(ins, false, error);
            case OpImageSampleExplicitLod:
            case OpImageSampleProjExplicitLod:
                return image_sample(ins, true, error);
            case OpImageSampleDrefImplicitLod:
            case OpImageSampleProjDrefImplicitLod:
                return image_sample_dref(ins, false, error);
            case OpImageSampleDrefExplicitLod:
            case OpImageSampleProjDrefExplicitLod:
                return image_sample_dref(ins, true, error);
            case OpImageFetch:
                return image_fetch(ins, error);
            case OpImageGather:
                return image_gather(ins, false, error);
            case OpImageDrefGather:
                return image_gather(ins, true, error);
            case OpImage:
                return image_extract(ins, error);
            case OpImageRead:
                return image_read_storage(ins, error);
            case OpImageWrite:
                return guarded_image_write(ins, error);
            case OpImageQuerySize:
                return image_query_size_storage(ins, error);
            case OpImageTexelPointer:
                return image_texel_pointer(ins, error);
            case OpImageQuerySizeLod:
                return image_query_sampled(ins, false, error);
            case OpImageQueryLod:
                return image_query_lod(ins, error);
            case OpImageQueryLevels:
                return image_query_sampled(ins, true, error);
            case OpImageQuerySamples:
                return image_query_samples(ins, error);
            case OpVectorTimesScalar:
                return vector_times_scalar(ins, error);
            case OpExtInst:
                return glsl_ext_inst(ins, error);
            case OpSampledImage:
                return sampled_image_combine(ins, error);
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
                return subgroup_insn(ins, error);
            case OpControlBarrier:
            case OpMemoryBarrier:
                return barrier_insn(ins, error);
            case OpAtomicExchange:
            case OpAtomicCompareExchange:
            case OpAtomicIAdd:
            case OpAtomicISub:
            case OpAtomicSMin:
            case OpAtomicUMin:
            case OpAtomicSMax:
            case OpAtomicUMax:
            case OpAtomicAnd:
            case OpAtomicOr:
            case OpAtomicXor:
                return guarded_atomic(ins, false, error);
            case OpAtomicLoad:
            case OpAtomicStore:
            case OpAtomicCompareExchangeWeak:
            case OpAtomicIIncrement:
            case OpAtomicIDecrement:
            case OpAtomicFlagTestAndSet:
            case OpAtomicFlagClear:
                return guarded_atomic(ins, true, error);
            case OpAtomicFAddEXT:
            case OpAtomicFMinEXT:
            case OpAtomicFMaxEXT:
                return guarded_atomic(ins, false, error);
            case OpPhi: {
                if (ins.args.size() < 3 || (ins.args.size() - 2) % 2 != 0)
                    return fail(error, "malformed OpPhi");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const Type* t = type_of(result_type);
                if (!t) return fail(error, "OpPhi has an unknown type");
                if (t->kind == Type::Vector || t->kind == Type::Matrix ||
                    t->kind == Type::Array || t->kind == Type::Struct) {
                    std::vector<uint32_t> leaf_types;
                    if (!leaf_scalar_types(result_type, &leaf_types, error))
                        return false;
                    if (leaf_types.empty())
                        return fail(error,
                                    "aggregate OpPhi has no scalar leaves");
                    std::vector<std::string> lines;
                    lines.reserve(leaf_types.size());
                    for (size_t k = 0; k < leaf_types.size(); ++k) {
                        const Type* lt = type_of(leaf_types[k]);
                        const std::string ty =
                            lt ? promoted_ty(*lt) : "";
                        if (ty.empty())
                            return fail(error,
                                        "aggregate OpPhi leaf type is "
                                        "unsupported");
                        lines.push_back(
                            "%vphi" + std::to_string(result_id) + "_" +
                            std::to_string(k) + " = phi " + ty);
                    }
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                        Emitted ev;
                        if (!operand(ins.args[k], &ev, error)) return false;
                        std::vector<Emitted> flat;
                        if (!flatten_emitted_scalars(ev, &flat, error))
                            return false;
                        if (flat.size() != leaf_types.size())
                            return fail(error,
                                        "aggregate OpPhi incoming value "
                                        "shape does not match its type");
                        for (size_t c = 0; c < leaf_types.size(); ++c) {
                            const std::string want =
                                promoted_ty(*type_of(leaf_types[c]));
                            if (flat[c].ty != want)
                                return fail(error,
                                            "aggregate OpPhi incoming "
                                            "element type mismatch");
                            lines[c] += " [ " + flat[c].text + ", %bb" +
                                        std::to_string(ins.args[k + 1]) +
                                        " ]";
                            if (k + 3 < ins.args.size()) lines[c] += ",";
                        }
                    }
                    std::vector<Emitted> comps;
                    comps.reserve(leaf_types.size());
                    for (size_t k = 0; k < leaf_types.size(); ++k) {
                        emit_line(lines[k]);
                        Emitted ce;
                        ce.ty = promoted_ty(*type_of(leaf_types[k]));
                        ce.uniform = false;
                        ce.text = "%vphi" + std::to_string(result_id) + "_" +
                                  std::to_string(k);
                        comps.push_back(ce);
                    }
                    Emitted out;
                    if (!build_aggregate_emitted(result_type, comps, &out,
                                                 error))
                        return false;
                    out.uniform = false;
                    values_[result_id] = out;
                    return true;
                }
                if (t->kind == Type::Pointer &&
                    t->width != StoragePhysicalStorageBuffer) {
                    if (!validate_pointer_value_type(result_type,
                                                     "OpPhi pointer", error))
                        return false;
                    const uint32_t sc = t->width;
                    std::vector<std::string> suffixes;
                    std::vector<std::string> tys;
                    uint32_t phi_origin = 0;
                    {
                        auto oit = ptr_origin_.find(result_id);
                        if (oit != ptr_origin_.end()) phi_origin = oit->second;
                    }
                    const bool shared_window =
                        sc == StorageStorageBuffer &&
                        opts_.robust_buffer_access && phi_origin != 0;
                    if (sc == StorageStorageBuffer) {
                        suffixes.push_back("addr");
                        tys.push_back("i64");
                        if (opts_.robust_buffer_access && !shared_window) {
                            suffixes.push_back("base");
                            tys.push_back("i64");
                            suffixes.push_back("end");
                            tys.push_back("i64");
                        }
                    } else if (sc == StorageWorkgroup) {
                        suffixes.push_back("wg");
                        tys.push_back("i32");
                    } else {
                        return fail(error,
                                    "pointer OpPhi has unsupported storage "
                                    "class " + std::to_string(sc));
                    }
                    const size_t ncomp = suffixes.size();
                    std::vector<std::string> lines(ncomp);
                    for (size_t ci = 0; ci < ncomp; ++ci) {
                        lines[ci] = pointer_component_name(result_id,
                                                           suffixes[ci].c_str()) +
                                    " = phi " + tys[ci];
                    }
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                        const uint32_t operand_id = ins.args[k];
                        std::vector<std::string> vals(ncomp);
                        if (pointer_constant_null(operand_id)) {
                            for (size_t ci = 0; ci < ncomp; ++ci)
                                vals[ci] =
                                    (suffixes[ci] == "wg") ? "-1" : "0";
                        } else {
                            auto pit = ptrs_.find(operand_id);
                            if (pit != ptrs_.end()) {
                                Ptr op = pit->second;
                                if (shared_window) {
                                    if (!materialize_pointer_address(&op,
                                                                     error))
                                        return false;
                                    ptrs_[operand_id] = op;
                                } else if (!op.pointer_value_ready) {
                                    if (!materialize_pointer_value(
                                            operand_id, &op, error))
                                        return false;
                                    ptrs_[operand_id] = op;
                                }
                                if (sc == StorageStorageBuffer) {
                                    if (op.space != Ptr::Space::Storage ||
                                        op.storage != StorageStorageBuffer)
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "value has a mismatched "
                                                    "storage class");
                                    if (shared_window &&
                                        op.val_addr.empty()) {
                                        if (!materialize_pointer_address(
                                                &op, error))
                                            return false;
                                        ptrs_[operand_id] = op;
                                    }
                                    vals[0] = op.val_addr;
                                    if (ncomp > 1) {
                                        vals[1] = op.val_base;
                                        vals[2] = op.val_end;
                                    }
                                    if (vals[0].empty() ||
                                        (ncomp > 1 &&
                                         (vals[1].empty() ||
                                          vals[2].empty())))
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "StorageBuffer value is "
                                                    "missing canonical "
                                                    "components");
                                } else {
                                    if (op.space != Ptr::Space::Shared)
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "value has a mismatched "
                                                    "storage class");
                                    vals[0] = op.val_wg;
                                    if (vals[0].empty())
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "Workgroup value has no "
                                                    "offset");
                                }
                            } else if (constants_.count(operand_id) == 0) {
                                forward_ids_.insert(operand_id);
                                for (size_t ci = 0; ci < ncomp; ++ci)
                                    vals[ci] = pointer_component_name(
                                        operand_id, suffixes[ci].c_str());
                            } else {
                                return fail(error,
                                            "pointer OpPhi constant must be "
                                            "OpConstantNull or a pointer "
                                            "value");
                            }
                        }
                        for (size_t ci = 0; ci < ncomp; ++ci) {
                            lines[ci] += " [ " + vals[ci] + ", %bb" +
                                         std::to_string(ins.args[k + 1]) +
                                         " ]";
                            if (k + 3 < ins.args.size()) lines[ci] += ",";
                        }
                    }
                    for (size_t ci = 0; ci < ncomp; ++ci)
                        emit_line(lines[ci]);
                    Ptr np;
                    np.cur_type = t->elem;
                    np.pointer_value_ready = true;
                    np.variable_pointer = true;
                    np.origin_var = phi_origin;
                    if (sc == StorageStorageBuffer) {
                        np.space = Ptr::Space::Storage;
                        np.storage = StorageStorageBuffer;
                        np.val_addr = pointer_component_name(result_id, "addr");
                        if (ncomp > 1) {
                            np.val_base =
                                pointer_component_name(result_id, "base");
                            np.val_end =
                                pointer_component_name(result_id, "end");
                        }
                    } else {
                        np.space = Ptr::Space::Shared;
                        np.storage = StorageWorkgroup;
                        np.val_wg = pointer_component_name(result_id, "wg");
                    }
                    ptrs_[result_id] = np;
                    return true;
                }
                if (t->kind == Type::Pointer) {
                    if (t->width != StoragePhysicalStorageBuffer)
                        return fail(error,
                                    "pointer OpPhi is supported only for "
                                    "PhysicalStorageBuffer pointers");
                    std::string line = "%v" + std::to_string(result_id) +
                                       " = phi i64";
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                        std::string text;
                        const uint32_t operand_id = ins.args[k];
                        auto pit = ptrs_.find(operand_id);
                        if (pit != ptrs_.end()) {
                            Ptr p = pit->second;
                            ensure_base(&p);
                            flush_ptr(&p);
                            if (p.llvm.empty())
                                return fail(error,
                                            "pointer OpPhi incoming value has "
                                            "no base address");
                            text = tmp_expr(
                                "ptrtoint ptr " + p.llvm + " to i64");
                        } else if (values_.count(operand_id)) {
                            text = values_[operand_id].text;
                        } else if (constants_.count(operand_id) == 0) {
                            forward_ids_.insert(operand_id);
                            text = "%v" + std::to_string(operand_id);
                        } else {
                            Emitted pe;
                            if (!operand(operand_id, &pe, error))
                                return false;
                            if (pe.ty != "i64")
                                return fail(error,
                                            "pointer OpPhi constant must be "
                                            "a 64-bit null/address");
                            text = pe.text;
                        }
                        line += " [ " + text + ", %bb" +
                                std::to_string(ins.args[k + 1]) + " ]";
                        if (k + 3 < ins.args.size()) line += ",";
                    }
                    emit_line(line);
                    Emitted e;
                    e.ty = "i64";
                    e.text = "%v" + std::to_string(result_id);
                    values_[result_id] = e;
                    Ptr np;
                    np.space = Ptr::Space::Physical;
                    np.cur_type = t->elem;
                    np.llvm = tmp_expr(
                        "inttoptr i64 " + e.text + " to ptr");
                    ptrs_[result_id] = np;
                    uses_bda_ = true;
                    return true;
                }
                const std::string ty = promoted_ty(*t);
                std::string line = "%v" + std::to_string(result_id) +
                                   " = phi " + ty;
                for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                    std::string text;
                    auto vit = values_.find(ins.args[k]);
                    if (vit != values_.end()) {
                        text = vit->second.text;
                    } else if (constants_.count(ins.args[k]) == 0) {
                        forward_ids_.insert(ins.args[k]);
                        text = "%v" + std::to_string(ins.args[k]);
                    } else {
                        Emitted e;
                        if (!operand(ins.args[k], &e, error)) return false;
                        text = e.text;
                    }
                    line += " [ " + text + ", %bb" +
                            std::to_string(ins.args[k + 1]) + " ]";
                    if (k + 3 < ins.args.size()) line += ",";
                }
                Emitted e;
                e.ty = ty;
                e.text = "%v" + std::to_string(result_id);
                values_[result_id] = e;
                emit_line(line);
                if (t->kind == Type::Pointer) {
                    if (t->width != StoragePhysicalStorageBuffer)
                        return fail(error,
                                    "pointer OpPhi supports only the "
                                    "PhysicalStorageBuffer storage class");
                    Ptr np;
                    np.space = Ptr::Space::Physical;
                    np.cur_type = t->elem;
                    np.llvm = tmp_expr("inttoptr i64 " + e.text +
                                       " to ptr");
                    ptrs_[result_id] = np;
                    uses_bda_ = true;
                }
                return true;
            }
            case OpSelectionMerge:
            case OpLoopMerge:
                return true;
            case OpBranch: {
                if (ins.args.empty()) return fail(error, "malformed OpBranch");
                emit_line("br label %bb" + std::to_string(ins.args[0]));
                return true;
            }
            case OpBranchConditional: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpBranchConditional");
                Emitted c;
                if (!operand(ins.args[0], &c, error)) return false;
                // Uniformity is re-analysed on the optimized LLVM IR; the
                // AISA backend keeps uniform branches on the fast path and
                // lowers structured non-uniform branches to BSSY/BSYNC.
                emit_line("br i1 " + c.text + ", label %bb" +
                          std::to_string(ins.args[1]) + ", label %bb" +
                          std::to_string(ins.args[2]));
                return true;
            }
            case OpSwitch:
                return lower_switch(ins, error);
            case OpReturn:
                if (graphics_ && emit_fn_ == entry_fn_)
                    emit_line("br label %gfx_exit");
                else
                    emit_line("ret void");
                return true;
            case OpReturnValue: {
                if (ins.args.empty())
                    return fail(error, "malformed OpReturnValue");
                const Function* cur = emit_fn_;
                if (!cur)
                    return fail(error, "OpReturnValue outside a function");
                const Type* rt = type_of(cur->return_type);
                if (!rt || rt->kind == Type::Void)
                    return fail(error, "OpReturnValue in a void function");
                if (rt->kind == Type::Pointer) {
                    PointerReturnAbi abi;
                    if (!pointer_return_abi_for(cur->return_type, &abi,
                                                error))
                        return false;
                    std::string addr, base, end, wg;
                    if (!pointer_value_components(ins.args[0],
                                                  cur->return_type, &addr,
                                                  &base, &end, &wg, error))
                        return false;
                    if (rt->width == StorageStorageBuffer &&
                        opts_.robust_buffer_access &&
                        (base.empty() || end.empty()))
                        return fail(error,
                                    "StorageBuffer pointer return is missing "
                                    "its robust range window");
                    const std::string packed = pack_pointer_return_value(
                        abi, addr, base, end, wg, error);
                    if (packed.empty()) return false;
                    emit_line("ret " + abi.llvm_type + " " + packed);
                    return true;
                }
                if (rt->kind == Type::Vector || rt->kind == Type::Matrix ||
                    rt->kind == Type::Array || rt->kind == Type::Struct) {
                    if (cur->id == entry_id_)
                        return fail(error,
                                    "entry point cannot return an aggregate");
                    Emitted v;
                    if (!operand(ins.args[0], &v, error)) return false;
                    std::vector<Emitted> flat;
                    if (!flatten_emitted_scalars(v, &flat, error))
                        return false;
                    std::vector<uint32_t> leaf_ids;
                    if (!leaf_scalar_types(cur->return_type, &leaf_ids,
                                           error))
                        return false;
                    if (flat.size() != leaf_ids.size())
                        return fail(error,
                                    "helper aggregate return shape mismatch");
                    if (leaf_ids.empty()) {
                        emit_line("ret void");
                        return true;
                    }
                    std::string sig;
                    if (!signature_type(rt, &sig, error)) return false;
                    for (size_t k = 0; k < leaf_ids.size(); ++k) {
                        const Type* lt = type_of(leaf_ids[k]);
                        const std::string sty = lt ? promoted_ty(*lt) : "";
                        if (sty.empty() || flat[k].ty != sty)
                            return fail(error,
                                        "helper aggregate return element "
                                        "type mismatch");
                        if (leaf_ids.size() == 1) {
                            emit_line("store " + sty + " " + flat[k].text +
                                      ", ptr %ret_out, align " +
                                      std::to_string(align_of(sty)));
                        } else {
                            const std::string ptr = tmp_expr(
                                "getelementptr inbounds " + sig +
                                ", ptr %ret_out, i32 0, i32 " +
                                std::to_string(k));
                            emit_line("store " + sty + " " + flat[k].text +
                                      ", ptr " + ptr + ", align " +
                                      std::to_string(align_of(sty)));
                        }
                    }
                    emit_line("ret void");
                    return true;
                }
                Emitted v;
                if (!operand(ins.args[0], &v, error)) return false;
                std::string text;
                if (!pack_value(rt, v, &text, error)) return false;
                std::string sig;
                if (!signature_type(rt, &sig, error)) return false;
                emit_line("ret " + sig + " " + text);
                return true;
            }
            case OpUnreachable:
                emit_line("unreachable");
                return true;
            case OpKill:
            case OpTerminateInvocation: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                ins.op == OpKill
                                    ? "OpKill is only valid in a fragment "
                                      "shader"
                                    : "OpTerminateInvocation is only valid "
                                      "in a fragment shader");
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 " +
                             std::to_string(discard_offset_) + ")");
                emit_line("store i32 1, ptr " + ptr + ", align 4");
                emit_line("call void @aurora.discard()");
                if (graphics_ && emit_fn_ == entry_fn_)
                    emit_line("br label %gfx_exit");
                else
                    emit_line("ret void");
                return true;
            }
            case OpDemoteToHelperInvocation: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error, "OpDemoteToHelperInvocation is only "
                                       "valid in a fragment shader");
                if (!opts_.shader_demote_to_helper_invocation)
                    return fail(error,
                                "OpDemoteToHelperInvocation requires the "
                                "shaderDemoteToHelperInvocation feature");
                // Mark the fragment for ROP discard (outputs written by a
                // demoted invocation are not visible) and latch the helper
                // state; execution continues so derivatives/group operations
                // still observe the invocation.
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 " +
                             std::to_string(discard_offset_) + ")");
                emit_line("store i32 1, ptr " + ptr + ", align 4");
                emit_line("store i32 1, ptr " + helper_state_ptr_ +
                          ", align 4");
                return true;
            }
            case OpIsHelperInvocationEXT: {
                if (ins.args.size() != 2)
                    return fail(error,
                                "malformed OpIsHelperInvocationEXT");
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "OpIsHelperInvocationEXT is only valid in a "
                                "fragment shader");
                const Type* rt = type_of(ins.args[0]);
                if (!rt || rt->kind != Type::Bool)
                    return fail(error,
                                "OpIsHelperInvocationEXT result must be bool");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = helper_state_query();
                values_[ins.args[1]] = e;
                return true;
            }
            case OpUndef: {
                if (ins.args.size() != 2)
                    return fail(error, "malformed OpUndef");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const Type* t = type_of(result_type);
                if (!t) return fail(error, "OpUndef has an unknown type");
                // Opaque, pointer and runtime-array undefined values have no
                // representable data.  Materialise an empty marker: unused
                // OpUndef instructions (the CTS OpUndef matrix only checks
                // acceptance) succeed, while any use that needs a real value
                // still fails loudly.
                if (t->kind == Type::Pointer || t->kind == Type::Image ||
                    t->kind == Type::Sampler ||
                    t->kind == Type::SampledImage ||
                    t->kind == Type::Coop ||
                    t->kind == Type::RuntimeArray ||
                    t->kind == Type::Function) {
                    values_[result_id] = Emitted{};
                    return true;
                }
                Emitted out;
                if (!materialize_zero_value(result_type, &out, error))
                    return false;
                values_[result_id] = out;
                return true;
            }
            case OpNop:
            case OpLine:
            case OpNoLine:
                return true;
            default:
                return fail(error, "SPIR-V opcode " + std::to_string(ins.op) +
                                       " is not supported by the Aurora "
                                       "shader front-end");
        }
    }

    void Frontend::note_push_access(int64_t offset, uint32_t bytes) {
        if (offset < 0) return;
        const uint32_t begin = static_cast<uint32_t>(offset);
        push_access_min_ = std::min(push_access_min_, begin);
        push_access_end_ = std::max(push_access_end_, begin + bytes);
    }

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
